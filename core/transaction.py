from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from typing import Literal

from pydantic import BaseModel, Field
from send2trash import send2trash

from core.config import AppConfig
from core.db import Database, utc_now_iso
from core.dedup import same_file_contents
from core.path_utils import (
    checked_path,
    ensure_parent_dir,
    file_identity,
    file_digest,
    is_subpath,
    normalize_path,
    path_key,
    safe_move_file,
    retained_copy,
    to_os_path,
    unique_candidate_path,
)
from core.rules import ExecutionPlan, PlanItem
from core.scanner import FileScanner

logger = logging.getLogger(__name__)


def recycle_available() -> bool:
    return os.name != "nt" or send2trash.__module__ == "send2trash.win.modern"


def recycle_file(path: str) -> None:
    if not recycle_available():
        raise OSError('This Windows recycle provider cannot confirm recycling; use quarantine')
    send2trash(to_os_path(path))
    if os.path.lexists(to_os_path(path)):
        raise OSError('Recycle operation did not remove the source path')


class TxLogEntry(BaseModel):
    id: int
    batch_id: str
    seq: int
    op_type: str
    src_path: str
    dst_path: str | None = None
    conflict_strategy: str
    backup_path: str | None = None
    restored_path: str | None = None
    restored_backup_path: str | None = None
    status: str
    rollback_supported: bool
    error_message: str | None = None
    executed_at: str | None = None
    rolled_back_at: str | None = None


class BatchExecutionResult(BaseModel):
    batch_id: str
    plan_id: str | None = None
    status: str
    summary: str
    total_items: int
    succeeded_items: int
    skipped_items: int
    failed_items: int
    created_dirs: list[str] = Field(default_factory=list)
    logs: list[TxLogEntry] = Field(default_factory=list)


class RollbackResult(BaseModel):
    batch_id: str
    status: str
    restored_items: int
    skipped_items: int
    failed_items: int
    cleaned_dirs: list[str] = Field(default_factory=list)
    logs: list[TxLogEntry] = Field(default_factory=list)


class TxProgress(BaseModel):
    """Live progress snapshot for batch execution or rollback."""

    is_running: bool = False
    operation: Literal["idle", "execute", "rollback"] = "idle"
    phase: Literal["idle", "running", "completed", "error"] = "idle"
    batch_id: str | None = None
    plan_id: str | None = None
    summary: str = ""
    total_items: int = 0
    processed_items: int = 0
    succeeded_items: int = 0
    skipped_items: int = 0
    failed_items: int = 0
    current_path: str = ""
    percent: float = 0.0
    elapsed_ms: float = 0.0
    error: str | None = None


def _to_tx_log_entry(row: dict) -> TxLogEntry:
    return TxLogEntry(
        id=int(row["id"]),
        batch_id=row["batch_id"],
        seq=int(row["seq"]),
        op_type=row["op_type"],
        src_path=row["src_path"],
        dst_path=row.get("dst_path"),
        conflict_strategy=row["conflict_strategy"],
        backup_path=row.get("backup_path"),
        restored_path=row.get("restored_path"),
        restored_backup_path=row.get("restored_backup_path"),
        status=row["status"],
        rollback_supported=bool(row["rollback_supported"]),
        error_message=row.get("error_message"),
        executed_at=row.get("executed_at"),
        rolled_back_at=row.get("rolled_back_at"),
    )


class TransactionEngine:
    """Executes verified Dry-Run plans with persisted logs and reverse rollback."""

    def __init__(
        self,
        config: AppConfig,
        db: Database,
        scanner: FileScanner | None = None,
    ) -> None:
        self.config = config
        self.db = db
        self.scanner = scanner or FileScanner(config, db)
        self._tx_lock = threading.RLock()
        self._retained: tuple[str, tuple] | None = None
        self._progress_lock = threading.Lock()
        self._progress = TxProgress()
        self._started_perf: float | None = None

    def get_progress(self) -> TxProgress:
        with self._progress_lock:
            snap = self._progress.model_copy()
            if snap.is_running and self._started_perf is not None:
                snap.elapsed_ms = round((time.perf_counter() - self._started_perf) * 1000.0, 1)
            return snap

    @staticmethod
    def _identity_if_present(path: str) -> tuple[int, int, int, int] | None:
        try:
            return file_identity(path)
        except FileNotFoundError:
            return None

    def _move_step(self, log_id: int, step: str, src: str, dst: str, expected: tuple | None = None) -> None:
        identity = file_identity(src)
        if expected is not None and identity != expected:
            raise OSError(f"File changed before {step}: {src}")
        original = "backup" if step in {"backup", "restore_backup", "compensate"} else "apply"
        snapshot = self.db.file_snapshot(log_id, original)
        self.db.record_file_step(log_id, step, src, dst, identity)

        def recheck():
            if step in ("apply", "backup"):
                self.config.authorize_file(src, archive=step == "backup")
                if not is_subpath(dst, self.config.resolved_quarantine_dir):
                    self.config.authorize_file(dst, archive=True)
                if step == "apply" and self._retained:
                    self.config.authorize_file(self._retained[0])

        digest = snapshot.get("digest")
        with retained_copy(self._retained if step == "apply" else None, digest):
            result = safe_move_file(
                src, dst, expected=identity, digest=digest, before_publish=recheck,
                on_staged=lambda path, staged_id: self.db.record_file_step(
                    log_id, f"{step}_staged", path, dst, staged_id,
                ),
            )
        self.db.finish_file_step(log_id, step, result)

    def _step_result(self, step: dict | None) -> tuple | None:
        if not step:
            return None
        if step["result_identity"]:
            return tuple(json.loads(step["result_identity"]))
        identity = tuple(json.loads(step["source_identity"]))
        staged = self.db.get_file_steps(int(step["log_id"])).get(f"{step['step']}_staged")
        if staged:
            identity = tuple(json.loads(staged["source_identity"]))
        dst = step["dst_path"]
        same_key = path_key(step["src_path"]) == path_key(dst)
        renamed = same_key and os.path.basename(dst) in os.listdir(to_os_path(os.path.dirname(dst)))
        if ((renamed or self._identity_if_present(step["src_path"]) is None)
                and self._identity_if_present(step["dst_path"]) == identity):
            self.db.finish_file_step(int(step["log_id"]), step["step"], identity)
            return identity
        return None

    def _reconcile_execution(self, batch_id: str) -> dict:
        batch = self.db.get_batch_with_logs(batch_id)
        assert batch is not None
        counts = {"applied": 0, "skipped": 0, "failed": 0}
        for row in batch["logs"]:
            status = row["status"]
            if status in ("pending", "failed"):
                log_id = int(row["id"])
                steps = self.db.get_file_steps(log_id)
                try:
                    applied = self._step_result(steps.get("apply"))
                    backed_up = self._step_result(steps.get("backup"))
                    compensated = self._step_result(steps.get("compensate"))
                except (OSError, ValueError):
                    applied = backed_up = compensated = None
                if applied:
                    status = "applied"
                    self.db.update_tx_log(log_id, status=status, dst_path=steps["apply"]["dst_path"],
                                          executed_at=utc_now_iso(), error_message="")
                    try:
                        self._refresh_index(row["src_path"], None if row["op_type"] == "quarantine" else steps["apply"]["dst_path"])
                    except Exception:
                        logger.exception("Could not reconcile index for %s", row["src_path"])
                elif compensated:
                    status = "compensated"
                    self.db.update_tx_log(log_id, status=status, rollback_supported=False)
                elif backed_up:
                    status = "backup_pending"
                    self.db.update_tx_log(log_id, status=status, backup_path=steps["backup"]["dst_path"])
                elif status == "pending":
                    status = "needs_attention"
                    self.db.update_tx_log(log_id, status=status, error_message="Interrupted operation; filesystem outcome unconfirmed")
            counts[status if status in counts else "failed"] += 1
        if batch["status"] in ("running", "failed", "partial_failed"):
            failed = counts["failed"] + max(0, batch["total_items"] - len(batch["logs"]))
            status = "completed" if not failed else "partial_failed"
            self.db.finish_batch(batch_id=batch_id, status=status, succeeded_items=counts["applied"],
                                 skipped_items=counts["skipped"], failed_items=failed,
                                 created_dirs=batch["created_dirs"])
        if batch["status"] == "rolling_back":
            self.db.update_batch_status(batch_id, "rollback_partial_failed")
        return self.db.get_batch_with_logs(batch_id) or batch

    def recover_interrupted(self) -> None:
        with self._tx_lock:
            for batch_id in self.db.interrupted_batch_ids():
                self._reconcile_execution(batch_id)

    def execute_plan(
        self,
        *,
        plan: ExecutionPlan | None = None,
        plan_id: str | None = None,
        verify_unchanged: bool = True,
        continue_on_error: bool = True,
        selected_seqs: list[int] | None = None,
    ) -> BatchExecutionResult:
        with self._tx_lock:
            if plan is None and plan_id is None:
                raise ValueError("Either plan or plan_id must be provided")

            resolved_plan_id = plan_id or (plan.plan_id if plan else None)
            if plan is None:
                assert plan_id is not None
                saved = self.db.get_plan(plan_id)
                if saved is None:
                    raise KeyError(f"Plan not found: {plan_id}")
                if saved["status"] != "draft":
                    raise ValueError(f"Plan {plan_id} has already been executed")
                plan = ExecutionPlan.model_validate_json(saved["plan_json"])
                if any(item.will_execute and (not item.source_digest or (item.target_identity and not item.target_digest))
                       for item in plan.items):
                    raise ValueError("旧计划缺少内容指纹，请重新预览")
                if plan.source == "dedup" and any(item.will_execute and not item.retained_identity for item in plan.items):
                    raise ValueError("Duplicate cleanup must be previewed again to identify the retained file")

            if selected_seqs is not None:
                selected = set(selected_seqs)
                eligible = {item.seq for item in plan.items if item.will_execute}
                if len(selected) != len(selected_seqs) or not selected <= eligible:
                    raise ValueError("Selection contains duplicate or ineligible plan items")
                plan = plan.model_copy(update={"items": [item for item in plan.items if item.seq in selected]})

            # Validate the entire selected scope before consuming the draft.
            if plan_id is not None:
                for item in plan.items:
                    if item.will_execute:
                        try:
                            self.config.authorize_file(item.src_path)
                        except OSError as exc:
                            raise ValueError(f"Source unavailable: {exc}") from exc
                        if item.retained_path:
                            self.config.authorize_file(item.retained_path)
                        if item.op_type in ("move", "rename") and item.resolved_dst_path:
                            self.config.authorize_file(item.resolved_dst_path, archive=True)

            batch_id = str(uuid.uuid4())
            self.db.create_batch(
                batch_id=batch_id,
                plan_id=resolved_plan_id,
                summary=plan.summary,
                total_items=len(plan.items),
                claim_plan=plan_id is not None and self.db.get_plan(plan_id) is not None,
            )

            created_dirs: list[str] = []
            created_dir_keys: set[str] = set()
            succeeded = 0
            skipped = 0
            failed = 0

            def _track_dirs(dirs: list[str]) -> None:
                added = False
                for d in dirs:
                    k = path_key(d)
                    if k not in created_dir_keys:
                        info = os.lstat(to_os_path(checked_path(d)))
                        self.db.record_created_directory(batch_id, d, info.st_dev, info.st_ino)
                        created_dir_keys.add(k)
                        created_dirs.append(d)
                        added = True
                if added:
                    self.db.update_batch_created_dirs(batch_id, created_dirs)

            aborted = False
            unexpected_error = False
            unexpected_exc_msg: str | None = None
            started = time.perf_counter()
            total_items = len(plan.items)
            with self._progress_lock:
                self._started_perf = started
                self._progress = TxProgress(
                    is_running=True,
                    operation="execute",
                    phase="running",
                    batch_id=batch_id,
                    plan_id=resolved_plan_id,
                    summary=plan.summary,
                    total_items=total_items,
                    percent=0.0 if total_items > 0 else 100.0,
                )
            try:
                for idx_item, item in enumerate(plan.items, start=1):
                    with self._progress_lock:
                        self._progress.current_path = str(item.src_path)
                    if aborted:
                        self.db.insert_tx_log(
                            batch_id=batch_id,
                            seq=item.seq,
                            op_type=item.op_type,
                            src_path=normalize_path(item.src_path),
                            dst_path=item.resolved_dst_path,
                            conflict_strategy=item.conflict_policy,
                            backup_path=None,
                            file_size=item.file_size,
                            file_mtime_ns=item.file_mtime_ns,
                            status="skipped",
                            rollback_supported=item.op_type != "trash",
                            error_message="Skipped after previous batch failure",
                        )
                        skipped += 1
                    else:
                        outcome = self._execute_single_item(
                            batch_id=batch_id,
                            item=item,
                            verify_unchanged=verify_unchanged,
                            track_dirs=_track_dirs,
                        )
                        if outcome == "applied":
                            succeeded += 1
                        elif outcome == "skipped":
                            skipped += 1
                        else:
                            failed += 1
                            if not continue_on_error:
                                aborted = True

                    with self._progress_lock:
                        self._progress.processed_items = idx_item
                        self._progress.succeeded_items = succeeded
                        self._progress.skipped_items = skipped
                        self._progress.failed_items = failed
                        self._progress.percent = round((idx_item / total_items) * 100.0, 1) if total_items > 0 else 100.0
                        self._progress.elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)
            except Exception as exc:
                unexpected_error = True
                unexpected_exc_msg = str(exc)
                raise
            finally:
                with self._progress_lock:
                    self._progress.is_running = False
                    self._progress.phase = "error" if unexpected_error else "completed"
                    self._progress.error = unexpected_exc_msg
                    self._progress.succeeded_items = succeeded
                    self._progress.skipped_items = skipped
                    self._progress.failed_items = failed
                    if not unexpected_error:
                        self._progress.percent = 100.0
                    self._progress.elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)
                    self._started_perf = None

                if unexpected_error:
                    batch_status = "partial_failed" if succeeded > 0 else "failed"
                elif failed == 0:
                    batch_status = "completed"
                elif succeeded > 0:
                    batch_status = "partial_failed"
                else:
                    batch_status = "failed"

                self.db.finish_batch(
                    batch_id=batch_id,
                    status=batch_status,
                    succeeded_items=succeeded,
                    skipped_items=skipped,
                    failed_items=failed,
                    created_dirs=created_dirs,
                )

            if resolved_plan_id and self.db.get_plan(resolved_plan_id) is not None:
                self.db.mark_plan_executed(resolved_plan_id, batch_id)

            batch_data = self.db.get_batch_with_logs(batch_id)
            assert batch_data is not None
            return BatchExecutionResult(
                batch_id=batch_id,
                plan_id=resolved_plan_id,
                status=batch_status,
                summary=plan.summary,
                total_items=len(plan.items),
                succeeded_items=succeeded,
                skipped_items=skipped,
                failed_items=failed,
                created_dirs=created_dirs,
                logs=[_to_tx_log_entry(r) for r in batch_data["logs"]],
            )

    def _execute_single_item(
        self,
        *,
        batch_id: str,
        item: PlanItem,
        verify_unchanged: bool,
        track_dirs,
    ) -> Literal["applied", "skipped", "failed"]:
        try:
            src_norm = self.config.authorize_file(item.src_path)
        except (ValueError, OSError) as exc:
            self.db.insert_tx_log(
                batch_id=batch_id,
                seq=item.seq,
                op_type=item.op_type,
                src_path=str(item.src_path),
                dst_path=item.resolved_dst_path,
                conflict_strategy=item.conflict_policy,
                backup_path=None,
                file_size=item.file_size,
                file_mtime_ns=item.file_mtime_ns,
                status="failed",
                rollback_supported=item.op_type != "trash",
                error_message=f"Invalid source path: {exc}",
            )
            return "failed"

        rollback_supported = item.op_type != "trash"

        if not item.will_execute:
            self.db.insert_tx_log(
                batch_id=batch_id,
                seq=item.seq,
                op_type=item.op_type,
                src_path=src_norm,
                dst_path=item.resolved_dst_path,
                conflict_strategy=item.conflict_policy,
                backup_path=None,
                file_size=item.file_size,
                file_mtime_ns=item.file_mtime_ns,
                status="skipped",
                rollback_supported=rollback_supported,
                error_message=item.note,
            )
            return "skipped"

        log_id = self.db.insert_tx_log(
            batch_id=batch_id,
            seq=item.seq,
            op_type=item.op_type,
            src_path=src_norm,
            dst_path=item.resolved_dst_path,
            conflict_strategy=item.conflict_policy,
            backup_path=None,
            file_size=item.file_size,
            file_mtime_ns=item.file_mtime_ns,
            status="pending",
            rollback_supported=rollback_supported,
        )

        # Verify source file existence & state
        try:
            self._retained = None
            identity = file_identity(src_norm)
            if item.source_identity is not None and identity != item.source_identity:
                raise ValueError("Source identity changed since the preview")
            if item.retained_path is not None:
                retained = self.config.authorize_file(item.retained_path)
                if item.retained_identity is None or not same_file_contents(
                    src_norm, retained, identity, item.retained_identity,
                ):
                    raise ValueError("Retained duplicate changed since the preview")
                self._retained = (retained, item.retained_identity)
            digest = item.source_digest or file_digest(src_norm, identity)
            if item.target_identity and file_digest(src_norm, identity) != digest:
                raise ValueError("Source contents changed before backup")
            if item.op_type != "trash":
                self.db.snapshot_file(log_id, "apply", src_norm, digest)
        except (ValueError, OSError) as exc:
            self.db.update_tx_log(log_id, status="failed", error_message=f"Source unavailable: {exc}")
            return "failed"

        actual_size, actual_mtime = identity[2:]
        if verify_unchanged and (actual_size != item.file_size or actual_mtime != item.file_mtime_ns):
            self.db.update_tx_log(
                log_id,
                status="failed",
                error_message="Source file changed since Dry-Run plan was generated",
            )
            return "failed"

        if item.op_type == "trash":
            try:
                self.config.authorize_file(src_norm)
                with retained_copy(self._retained, digest):
                    if file_digest(src_norm, identity) != digest:
                        raise ValueError("Source contents changed since preview")
                    recycle_file(src_norm)
            except Exception as exc:
                self.db.update_tx_log(log_id, status="failed", error_message=str(exc))
                return "failed"
            self.db.update_tx_log(
                log_id,
                dst_path=None,
                status="applied",
                rollback_supported=False,
                executed_at=utc_now_iso(),
            )
            self._refresh_index(src_norm)
            return "applied"

        if item.op_type == "quarantine":
            filename = os.path.basename(src_norm)
            q_batch_dir = normalize_path(os.path.join(self.config.resolved_quarantine_dir, batch_id))
            try:
                q_dst = unique_candidate_path(self._check_quarantine_path(os.path.join(q_batch_dir, f"{item.seq:04d}_{filename}")))
                new_dirs = ensure_parent_dir(q_dst)
                track_dirs(new_dirs)
                self._move_step(log_id, "apply", src_norm, q_dst, identity)
            except (ValueError, OSError) as exc:
                self.db.update_tx_log(log_id, status="failed", rollback_supported=False, error_message=str(exc))
                return "failed"
            self.db.update_tx_log(
                log_id,
                dst_path=q_dst,
                status="applied",
                rollback_supported=True,
                executed_at=utc_now_iso(),
            )
            self._refresh_index(src_norm)
            return "applied"

        # move / rename
        target = item.resolved_dst_path or item.dst_path
        if not target:
            self.db.update_tx_log(log_id, status="failed", error_message="Missing target destination")
            return "failed"

        try:
            dst_norm = self.config.authorize_file(target, archive=True)
        except (ValueError, OSError) as exc:
            self.db.update_tx_log(log_id, status="failed", error_message=str(exc))
            return "failed"

        if self.config.is_protected_internal_path(dst_norm):
            self.db.update_tx_log(
                log_id,
                dst_path=dst_norm,
                status="failed",
                error_message=f"Target path is inside protected internal directory: {dst_norm}",
            )
            return "failed"

        dst_os = to_os_path(dst_norm)
        backup_path: str | None = None

        case_only_rename = path_key(dst_norm) == path_key(src_norm) and dst_norm != src_norm
        if item.conflict_policy == "quarantine_existing" and not case_only_rename:
            try:
                if self._identity_if_present(dst_norm) != item.target_identity:
                    raise ValueError("Existing destination changed since the preview")
            except (ValueError, OSError) as exc:
                self.db.update_tx_log(log_id, status="failed", error_message=str(exc))
                return "failed"

        if os.path.lexists(dst_os) and not (path_key(dst_norm) == path_key(src_norm) and dst_norm != src_norm):
            if item.conflict_policy == "skip":
                self.db.update_tx_log(
                    log_id,
                    dst_path=dst_norm,
                    status="skipped",
                    error_message="Destination already exists at execution time; skipped",
                )
                return "skipped"
            if item.conflict_policy == "rename":
                self.db.update_tx_log(log_id, status="skipped", error_message="Preview destination is occupied; preview again")
                return "skipped"
            elif item.conflict_policy == "quarantine_existing":
                backup_dir = normalize_path(os.path.join(self.config.resolved_quarantine_dir, batch_id))
                backup_candidate = unique_candidate_path(
                    os.path.join(backup_dir, f"backup_{item.seq:04d}_{os.path.basename(dst_norm)}")
                )
                try:
                    self._check_quarantine_path(backup_candidate)
                    track_dirs(ensure_parent_dir(backup_candidate))
                    self.db.update_tx_log(log_id, dst_path=dst_norm, backup_path=backup_candidate)
                    self.db.snapshot_file(log_id, "backup", dst_norm,
                                          item.target_digest or file_digest(dst_norm, item.target_identity))
                    self._move_step(log_id, "backup", dst_norm, backup_candidate, item.target_identity)
                    backup_path = backup_candidate
                except (ValueError, OSError) as exc:
                    self.db.update_tx_log(
                        log_id,
                        dst_path=dst_norm,
                        status="failed",
                        rollback_supported=False,
                        error_message=f"Failed moving existing target to backup: {exc}",
                    )
                    return "failed"

        try:
            track_dirs(ensure_parent_dir(dst_norm))
            self._move_step(log_id, "apply", src_norm, dst_norm, identity)
        except (ValueError, OSError) as exc:
            compensated = False
            # If we quarantined an existing file first, restore it immediately
            if backup_path and os.path.exists(to_os_path(backup_path)) and not os.path.exists(dst_os):
                try:
                    backed_up = self._step_result(self.db.get_file_steps(log_id).get("backup"))
                    if not backed_up:
                        raise ValueError("Missing backup identity")
                    self._move_step(log_id, "compensate", backup_path, dst_norm, backed_up)
                    self._index_restored(dst_norm, log_id, "backup")
                    compensated = True
                    backup_path = None
                except (ValueError, OSError):
                    pass
            self.db.update_tx_log(
                log_id,
                dst_path=dst_norm,
                backup_path=backup_path,
                status="backup_pending" if backup_path else "compensated" if compensated else "failed",
                rollback_supported=bool(backup_path),
                error_message=str(exc),
            )
            return "failed"

        self.db.update_tx_log(log_id, dst_path=dst_norm, backup_path=backup_path, status="applied",
                              rollback_supported=True, executed_at=utc_now_iso())
        self._refresh_index(src_norm, dst_norm)
        return "applied"

    def _refresh_index(self, src_norm: str, dst_norm: str | None = None) -> None:
        try:
            with self.scanner._scan_lock:
                if dst_norm is not None:
                    transfer_record = not os.path.lexists(to_os_path(src_norm))
                    if not transfer_record:
                        old = self.db.get_file_by_path(src_norm)
                        transfer_record = old is not None and old["disk_identity"] == json.dumps(file_identity(dst_norm))
                    if transfer_record:
                        self.db.move_file_record(src_norm, dst_norm)
                    if self.scanner.scan_single_file(dst_norm) == "ignored":
                        self.db.delete_file_by_path(dst_norm)
                if not dst_norm or path_key(src_norm) != path_key(dst_norm):
                    self.scanner.scan_single_file(src_norm)
        except Exception:
            logger.exception("Index refresh failed for %s", src_norm)

    def rollback_batch(
        self,
        batch_id: str,
        *,
        conflict_policy: Literal["skip", "rename_restored"] = "skip",
    ) -> RollbackResult:
        with self._tx_lock:
            batch = self.db.get_batch_with_logs(batch_id)
            if batch is None:
                raise KeyError(f"Transaction batch not found: {batch_id}")
            batch = self._reconcile_execution(batch_id)
            valid_statuses = ("applied", "rollback_failed", "backup_pending")
            entries = [row for row in reversed(batch["logs"]) if row["status"] in valid_statuses]
            if not entries and batch["status"] in ("rolled_back", "rolled_back_with_skipped"):
                raise ValueError(f"Batch {batch_id} has already been rolled back")

            self.db.update_batch_status(batch_id, "rolling_back")
            restored_items = 0
            skipped_items = 0
            failed_items = sum(row["status"] == "needs_attention" for row in batch["logs"])
            started = time.perf_counter()
            total_entries = len(entries)
            with self._progress_lock:
                self._started_perf = started
                self._progress = TxProgress(
                    is_running=True,
                    operation="rollback",
                    phase="running",
                    batch_id=batch_id,
                    summary=str(batch.get("summary") or ""),
                    total_items=total_entries,
                    failed_items=failed_items,
                    percent=0.0 if total_entries > 0 else 100.0,
                )

            rollback_error: str | None = None
            try:
                for idx_entry, entry in enumerate(entries, start=1):
                    with self._progress_lock:
                        self._progress.current_path = str(entry.get("src_path") or "")
                    log_id = int(entry["id"])
                    if not entry["rollback_supported"]:
                        self.db.update_tx_log(log_id, status="rollback_skipped",
                                              error_message="OS Recycle Bin items cannot be automatically restored",
                                              rolled_back_at=utc_now_iso())
                        skipped_items += 1
                    else:
                        try:
                            self._rollback_item(entry, conflict_policy)
                        except (OSError, ValueError) as exc:
                            self.db.update_tx_log(log_id, status="rollback_failed", error_message=str(exc))
                            failed_items += 1
                        else:
                            self.db.update_tx_log(log_id, status="rolled_back", error_message="",
                                                  rolled_back_at=utc_now_iso())
                            restored_items += 1

                    with self._progress_lock:
                        self._progress.processed_items = idx_entry
                        self._progress.succeeded_items = restored_items
                        self._progress.skipped_items = skipped_items
                        self._progress.failed_items = failed_items
                        self._progress.percent = (
                            round((idx_entry / total_entries) * 100.0, 1) if total_entries > 0 else 100.0
                        )
                        self._progress.elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)

                cleaned_dirs = self._cleanup_directories(batch_id)
                if failed_items:
                    new_status = "rollback_partial_failed"
                elif skipped_items:
                    new_status = "rolled_back_with_skipped"
                else:
                    new_status = "rolled_back"
                self.db.update_batch_rollback(batch_id=batch_id, status=new_status)

                refreshed = self.db.get_batch_with_logs(batch_id)
                assert refreshed is not None
                return RollbackResult(
                    batch_id=batch_id,
                    status=new_status,
                    restored_items=restored_items,
                    skipped_items=skipped_items,
                    failed_items=failed_items,
                    cleaned_dirs=cleaned_dirs,
                    logs=[_to_tx_log_entry(r) for r in refreshed["logs"]],
                )
            except Exception as exc:
                rollback_error = str(exc)
                try:
                    self.db.update_batch_status(batch_id, "rollback_partial_failed")
                except Exception:
                    pass
                raise
            finally:
                with self._progress_lock:
                    self._progress.is_running = False
                    self._progress.phase = "error" if rollback_error is not None else "completed"
                    self._progress.error = rollback_error
                    self._progress.succeeded_items = restored_items
                    self._progress.skipped_items = skipped_items
                    self._progress.failed_items = failed_items
                    if rollback_error is None:
                        self._progress.percent = 100.0
                    self._progress.elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)
                    self._started_perf = None


    def _rollback_item(self, entry: dict, conflict_policy: str) -> None:
        log_id = int(entry["id"])
        steps = self.db.get_file_steps(log_id)
        src = self.config.authorize_path(entry["src_path"])
        dst = entry["dst_path"]
        backup = entry["backup_path"]

        if dst:
            if entry["op_type"] == "quarantine":
                dst = self._check_quarantine_path(dst)
            else:
                dst = self.config.authorize_path(dst, archive=True)
        if backup:
            backup = self._check_quarantine_path(backup)

        copied = self._step_result(steps.get("apply"))
        restored = self._step_result(steps.get("restore"))
        if restored:
            restored_path = steps["restore"]["dst_path"]
            if self._identity_if_present(restored_path) != restored:
                raise ValueError(f"Previously restored file changed: {restored_path}")
            if entry["op_type"] == "quarantine":
                self._index_restored(restored_path, log_id, "apply")
            elif dst:
                self._refresh_index(dst, restored_path)
        elif copied or (entry["status"] in ("applied", "rollback_failed")
                        and set(steps).issubset({"restore", "restore_staged"})):
            if not dst:
                raise ValueError("Missing destination in history")
            actual = file_identity(dst)
            if copied is None:
                if "restore" in steps:
                    copied = tuple(json.loads(steps["restore"]["source_identity"]))
                elif actual[2:] == (entry["file_size"], entry["file_mtime_ns"]):
                    copied = actual
            if copied != actual:
                raise ValueError(f"File at destination has changed: {dst}")
            if path_key(dst) == path_key(src) and dst != src:
                restore_path = src
            else:
                restore_path = self._restore_destination(src, conflict_policy)
            self._move_step(log_id, "restore", dst, restore_path, copied)
            if entry["op_type"] == "quarantine":
                self._index_restored(restore_path, log_id, "apply")
            else:
                self._refresh_index(dst, restore_path)
        elif "apply" in steps and self._identity_if_present(src) is None:
            raise ValueError(f"Unable to identify the moved file: {src}")

        if backup and not self._step_result(steps.get("compensate")):
            recovered_backup = self._step_result(steps.get("restore_backup"))
            if recovered_backup:
                restored_backup_path = steps["restore_backup"]["dst_path"]
                if self._identity_if_present(restored_backup_path) != recovered_backup:
                    raise ValueError("Previously restored backup has changed")
                self._index_restored(restored_backup_path, log_id, "backup")
                return
            backup_identity = self._step_result(steps.get("backup"))
            if backup_identity is None or self._identity_if_present(backup) != backup_identity:
                raise ValueError(f"Backup could not be verified: {backup}")
            if not dst:
                raise ValueError("Missing backup restore destination")
            restore_path = self._restore_destination(dst, conflict_policy)
            self._move_step(log_id, "restore_backup", backup, restore_path, backup_identity)
            self._index_restored(restore_path, log_id, "backup")

    def _check_quarantine_path(self, path: str) -> str:
        norm = checked_path(path)
        root = checked_path(self.config.resolved_quarantine_dir)
        if not is_subpath(norm, root) or path_key(norm) == path_key(root):
            raise ValueError("Quarantine path is outside the quarantine root")
        return norm

    @staticmethod
    def _restore_destination(path: str, policy: str) -> str:
        if os.path.lexists(to_os_path(path)):
            if policy != "rename_restored":
                raise FileExistsError(f"Restore destination occupied: {path}")
            path = unique_candidate_path(path)
        ensure_parent_dir(path)
        return checked_path(path)

    def _index_restored(self, path: str, log_id: int, step: str) -> None:
        try:
            self.scanner.scan_single_file(path)
            snapshot = self.db.file_snapshot(log_id, step)
            identity = file_identity(path)
            if snapshot and file_digest(path, identity) == snapshot["digest"]:
                self.db.restore_metadata(path, snapshot, identity)
        except Exception:
            logger.exception("Could not index restored file %s", path)

    def _cleanup_directories(self, batch_id: str) -> list[str]:
        cleaned = []
        directories = self.db.get_created_directories(batch_id)
        for path in sorted(directories, key=len, reverse=True):
            try:
                norm = to_os_path(checked_path(path))
                info = os.lstat(norm)
                if (info.st_dev, info.st_ino) == directories[path]:
                    os.rmdir(norm)
                    cleaned.append(path)
            except (OSError, ValueError):
                continue
        return cleaned
