from __future__ import annotations

import json
import logging
import os
import uuid
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Callable, Literal

import xxhash
from pydantic import BaseModel, Field

from core.db import Database
from core.config import AppConfig
from core.path_utils import change_stamp, file_digest, file_identity, is_subpath, path_key, to_os_path

logger = logging.getLogger(__name__)

QUICK_HASH_CHUNK = 64 * 1024
FULL_HASH_CHUNK = 1024 * 1024


def same_file_contents(left: str, right: str, left_id: tuple, right_id: tuple) -> bool:
    if left_id[:2] == right_id[:2] or left_id[2] != right_id[2]:
        return False
    if file_identity(left) != left_id or file_identity(right) != right_id:
        return False
    with open(to_os_path(left), "rb") as first, open(to_os_path(right), "rb") as second:
        for chunk in iter(lambda: first.read(FULL_HASH_CHUNK), b""):
            if chunk != second.read(FULL_HASH_CHUNK):
                return False
        if second.read(1):
            return False
    return file_identity(left) == left_id and file_identity(right) == right_id


class DuplicateFileEntry(BaseModel):
    identity: tuple[int, int, int, int] = Field(exclude=True)
    id: int
    path: str
    filename: str
    size: int
    mtime_ns: int
    quick_hash: str
    full_hash: str


class DuplicateGroup(BaseModel):
    full_hash: str
    size: int
    count: int
    wasted_bytes: int
    files: list[DuplicateFileEntry] = Field(default_factory=list)


class DedupReport(BaseModel):
    report_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    groups: list[DuplicateGroup] = Field(default_factory=list)
    total_groups: int = 0
    total_duplicate_files: int = 0
    wasted_bytes: int = 0
    stage1_candidates: int = 0
    stage2_quick_hash_computed: int = 0
    stage3_full_hash_computed: int = 0
    warnings: list[str] = Field(default_factory=list)


class DedupProgress(BaseModel):
    """Live progress snapshot for duplicate file detection."""

    job_id: int = 0
    is_running: bool = False
    phase: Literal[
        "idle",
        "starting",
        "grouping",
        "quick_hash",
        "full_hash",
        "completed",
        "cancelled",
        "error",
    ] = "idle"
    stage1_candidates: int = 0
    quick_hash_total: int = 0
    quick_hash_processed: int = 0
    quick_hash_computed: int = 0
    full_hash_total: int = 0
    full_hash_processed: int = 0
    full_hash_computed: int = 0
    bytes_hashed: int = 0
    bytes_total: int = 0
    groups_found: int = 0
    wasted_bytes: int = 0
    current_path: str = ""
    percent: float = 0.0
    elapsed_ms: float = 0.0
    started_at: str | None = None
    finished_at: str | None = None
    cancel_requested: bool = False
    error: str | None = None


def compute_quick_hash(path: str, size: int) -> str:
    """Compute xxhash64 over file size plus head 64KB and tail 64KB."""
    os_path = to_os_path(path)
    h = xxhash.xxh64()
    h.update(size.to_bytes(8, "little", signed=False))
    with open(os_path, "rb") as f:
        if size <= QUICK_HASH_CHUNK * 2:
            while True:
                chunk = f.read(QUICK_HASH_CHUNK)
                if not chunk:
                    break
                h.update(chunk)
        else:
            head = f.read(QUICK_HASH_CHUNK)
            h.update(head)
            f.seek(size - QUICK_HASH_CHUNK)
            tail = f.read(QUICK_HASH_CHUNK)
            h.update(tail)
    return h.hexdigest()


def compute_full_hash(
    path: str,
    *,
    on_chunk: Callable[[int], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> str | None:
    """Compute streaming full-file xxhash64 with optional chunk progress and cancellation."""
    os_path = to_os_path(path)
    h = xxhash.xxh64()
    with open(os_path, "rb") as f:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                return None
            chunk = f.read(FULL_HASH_CHUNK)
            if not chunk:
                break
            h.update(chunk)
            if on_chunk is not None:
                on_chunk(len(chunk))
    return h.hexdigest()


class DedupEngine:
    """Two-stage exact duplicate detector (size -> quick_hash -> full_hash)."""

    def __init__(self, db: Database, config: AppConfig | None = None) -> None:
        self.db = db
        self.config = config
        self._dedup_lock = threading.RLock()
        self._state_lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._is_running = False
        self._job_id = 0
        self._pending_bg_job_id: int | None = None
        self._started_perf: float | None = None
        self._progress = DedupProgress()
        self._last_report: DedupReport | None = None
        self._bg_thread: threading.Thread | None = None

    def get_progress(self) -> DedupProgress:
        with self._state_lock:
            snap = self._progress.model_copy()
            if snap.is_running and self._started_perf is not None:
                snap.elapsed_ms = round((time.perf_counter() - self._started_perf) * 1000.0, 1)
            return snap

    def get_last_report(self) -> DedupReport | None:
        with self._state_lock:
            return self._last_report

    def cancel_dedup(self) -> DedupProgress:
        self._cancel_event.set()
        with self._state_lock:
            if self._is_running:
                self._progress.cancel_requested = True
        return self.get_progress()

    def start_background_dedup(
        self,
        *,
        min_size: int = 1,
        dir_prefix: str | None = None,
        include_empty: bool = False,
    ) -> tuple[bool, int]:
        """Start duplicate detection in a background thread if not already running."""
        with self._state_lock:
            if self._is_running:
                return False, self._job_id
            self._job_id += 1
            job_id = self._job_id
            self._pending_bg_job_id = job_id
            self._is_running = True
            self._cancel_event.clear()
            self._started_perf = time.perf_counter()
            self._last_report = None
            self._progress = DedupProgress(
                job_id=job_id,
                is_running=True,
                phase="starting",
                started_at=datetime.now(timezone.utc).isoformat(),
            )

        t = threading.Thread(
            target=self._run_background_dedup,
            args=(min_size, dir_prefix, include_empty, job_id),
            name="file-assistant-dedup",
            daemon=True,
        )
        with self._state_lock:
            self._bg_thread = t
        try:
            t.start()
        except Exception as exc:
            with self._state_lock:
                if self._pending_bg_job_id == job_id:
                    self._pending_bg_job_id = None
                self._is_running = False
                self._started_perf = None
                self._bg_thread = None
                self._progress.is_running = False
                self._progress.phase = "error"
                self._progress.error = str(exc)
                self._progress.finished_at = datetime.now(timezone.utc).isoformat()
            raise
        return True, job_id

    def _run_background_dedup(
        self,
        min_size: int,
        dir_prefix: str | None,
        include_empty: bool,
        job_id: int,
    ) -> None:
        try:
            self._execute_dedup(
                min_size=min_size,
                dir_prefix=dir_prefix,
                include_empty=include_empty,
                job_id=job_id,
                preallocated=True,
                track_progress=True,
            )
        except Exception:
            logger.exception("Background dedup job %s failed", job_id)

    def wait_for_dedup(self, timeout: float = 2.0) -> None:
        with self._state_lock:
            thread = self._bg_thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=timeout)

    def find_duplicates(
        self,
        *,
        min_size: int = 1,
        dir_prefix: str | None = None,
        include_empty: bool = False,
        track_progress: bool = False,
    ) -> DedupReport:
        return self._execute_dedup(
            min_size=min_size,
            dir_prefix=dir_prefix,
            include_empty=include_empty,
            job_id=None,
            preallocated=False,
            track_progress=track_progress,
        )

    def _execute_dedup(
        self,
        *,
        min_size: int = 1,
        dir_prefix: str | None = None,
        include_empty: bool = False,
        job_id: int | None = None,
        preallocated: bool = False,
        track_progress: bool = False,
    ) -> DedupReport:
        if not track_progress:
            with self._dedup_lock:
                report = self._compute_dedup_report(
                    min_size=min_size,
                    dir_prefix=dir_prefix,
                    include_empty=include_empty,
                    track_progress=False,
                    started=time.perf_counter(),
                )
                with self._state_lock:
                    self._last_report = report
                return report

        with self._dedup_lock:
            started = time.perf_counter()
            with self._state_lock:
                if preallocated:
                    if self._pending_bg_job_id == job_id:
                        self._pending_bg_job_id = None
                    active_job_id = int(job_id or self._job_id)
                    started_at = self._progress.started_at or datetime.now(timezone.utc).isoformat()
                else:
                    self._job_id += 1
                    active_job_id = self._job_id
                    self._cancel_event.clear()
                    started_at = datetime.now(timezone.utc).isoformat()
                self._is_running = True
                self._started_perf = started
                self._last_report = None
                self._progress = DedupProgress(
                    job_id=active_job_id,
                    is_running=True,
                    phase="grouping",
                    started_at=started_at,
                    cancel_requested=self._cancel_event.is_set(),
                )

            try:
                report = self._compute_dedup_report(
                    min_size=min_size,
                    dir_prefix=dir_prefix,
                    include_empty=include_empty,
                    track_progress=True,
                    started=started,
                )
                cancelled = self._cancel_event.is_set()
                finished_iso = datetime.now(timezone.utc).isoformat()
                elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
                with self._state_lock:
                    self._progress.is_running = False
                    self._progress.elapsed_ms = elapsed_ms
                    self._progress.finished_at = finished_iso
                    self._progress.cancel_requested = cancelled
                    if cancelled:
                        self._progress.phase = "cancelled"
                        self._last_report = None
                    else:
                        self._progress.phase = "completed"
                        self._progress.percent = 100.0
                        self._progress.groups_found = report.total_groups
                        self._progress.wasted_bytes = report.wasted_bytes
                        self._last_report = report
                return report
            except Exception as exc:
                finished_iso = datetime.now(timezone.utc).isoformat()
                with self._state_lock:
                    self._progress.is_running = False
                    self._progress.phase = "error"
                    self._progress.error = str(exc)
                    self._progress.elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
                    self._progress.finished_at = finished_iso
                raise
            finally:
                with self._state_lock:
                    if preallocated and self._pending_bg_job_id == job_id:
                        self._pending_bg_job_id = None
                    self._is_running = self._pending_bg_job_id is not None
                    self._progress.is_running = False
                    self._started_perf = None

    def _compute_dedup_report(
        self,
        *,
        min_size: int,
        dir_prefix: str | None,
        include_empty: bool,
        track_progress: bool,
        started: float,
    ) -> DedupReport:
        effective_min_size = max(1, min_size)
        warnings: list[str] = []

        # Stage 1: Group by file size
        with self.db.read_conn() as conn:
            rows = conn.execute(
                """
                SELECT * FROM files
                WHERE size IN (
                      SELECT size FROM files
                      WHERE size >= ? OR (? AND size = 0)
                      GROUP BY size
                      HAVING COUNT(*) > 1
                  )
                ORDER BY size DESC, path ASC
                """,
                (effective_min_size, include_empty),
            ).fetchall()

        candidates = [dict(r) for r in rows]
        if dir_prefix:
            candidates = [c for c in candidates if is_subpath(c["path"], dir_prefix)]
        if self.config is not None:
            candidates = [
                c
                for c in candidates
                if (
                    self.config.is_authorized_path(c["path"], archive=False)
                    or not self.config.is_authorized_path(c["path"], archive=True)
                )
            ]

        # Re-group after optional dir_prefix filter so singletons in subdir aren't processed
        by_size: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for item in candidates:
            by_size[int(item["size"])].append(item)
        size_groups = {sz: grp for sz, grp in by_size.items() if len(grp) > 1}

        stage1_candidates = sum(len(grp) for grp in size_groups.values())
        stage2_computed = 0
        stage3_computed = 0
        qhash_processed = 0

        if track_progress:
            with self._state_lock:
                self._progress.stage1_candidates = stage1_candidates
                self._progress.quick_hash_total = stage1_candidates
                self._progress.phase = "quick_hash" if stage1_candidates > 0 else "full_hash"
                self._progress.percent = 0.0 if stage1_candidates > 0 else 100.0
                self._progress.elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)

        # Stage 2: Compute/reuse quick_hash (head + tail 64KB)
        by_size_qhash: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
        seen_files: set[tuple[int, int]] = set()
        for sz, grp in size_groups.items():
            if track_progress and self._cancel_event.is_set():
                break
            for item in grp:
                if track_progress and self._cancel_event.is_set():
                    break
                if track_progress:
                    with self._state_lock:
                        self._progress.current_path = item["path"]
                try:
                    if self.config is not None:
                        self.config.authorize_file(item["path"])
                    identity = file_identity(item["path"])
                    stamp = change_stamp(item["path"], os.stat(to_os_path(item["path"])))
                except (ValueError, OSError) as exc:
                    warnings.append(f"Skipped inaccessible file {item['path']}: {exc}")
                    qhash_processed += 1
                    if track_progress:
                        self._update_quick_progress(qhash_processed, stage1_candidates, stage2_computed, started)
                    continue

                actual_size, actual_mtime = identity[2:]
                if actual_size < effective_min_size and not (include_empty and actual_size == 0):
                    qhash_processed += 1
                    if track_progress:
                        self._update_quick_progress(qhash_processed, stage1_candidates, stage2_computed, started)
                    continue
                if identity[:2] in seen_files:
                    qhash_processed += 1
                    if track_progress:
                        self._update_quick_progress(qhash_processed, stage1_candidates, stage2_computed, started)
                    continue
                qhash = item.get("quick_hash")
                fhash = item.get("full_hash")

                if item.get("change_stamp") != stamp or item.get("disk_identity") != json.dumps(identity) or identity[2:] != (item["size"], item["mtime_ns"]):
                    qhash = None
                    fhash = None
                    item["size"] = actual_size
                    item["mtime_ns"] = actual_mtime

                if not qhash:
                    try:
                        qhash = compute_quick_hash(item["path"], actual_size)
                        if file_identity(item["path"]) != identity:
                            qhash_processed += 1
                            if track_progress:
                                self._update_quick_progress(qhash_processed, stage1_candidates, stage2_computed, started)
                            continue
                        self.db.update_hashes(item["id"], quick_hash=qhash, expected_identity=identity)
                        stage2_computed += 1
                    except (ValueError, OSError) as exc:
                        warnings.append(f"Skipped quick_hash for {item['path']}: {exc}")
                        qhash_processed += 1
                        if track_progress:
                            self._update_quick_progress(qhash_processed, stage1_candidates, stage2_computed, started)
                        continue

                seen_files.add(identity[:2])
                item["quick_hash"] = qhash
                item["full_hash"] = fhash
                item["identity"] = identity
                by_size_qhash[(actual_size, qhash)].append(item)
                qhash_processed += 1
                if track_progress:
                    self._update_quick_progress(qhash_processed, stage1_candidates, stage2_computed, started)

        qhash_groups = {k: grp for k, grp in by_size_qhash.items() if len(grp) > 1}

        full_hash_total = sum(len(grp) for grp in qhash_groups.values())
        bytes_total = sum(
            int(item["size"])
            for grp in qhash_groups.values()
            for item in grp
            if not item.get("full_hash")
        )
        full_hash_processed = 0
        bytes_hashed = 0

        if track_progress and not self._cancel_event.is_set():
            with self._state_lock:
                self._progress.phase = "full_hash"
                self._progress.full_hash_total = full_hash_total
                self._progress.bytes_total = bytes_total
                if full_hash_total == 0:
                    self._progress.percent = 100.0
                else:
                    self._progress.percent = 50.0 if stage1_candidates > 0 else 0.0
                self._progress.elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)

        # Stage 3: Compute/reuse full_hash ONLY on quick_hash collisions
        by_size_fhash: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
        for (sz, _qhash), grp in qhash_groups.items():
            if track_progress and self._cancel_event.is_set():
                break
            for item in grp:
                if track_progress and self._cancel_event.is_set():
                    break
                if track_progress:
                    with self._state_lock:
                        self._progress.current_path = item["path"]
                fhash = item.get("full_hash")
                if not fhash:
                    def _on_chunk(chunk_len: int) -> None:
                        nonlocal bytes_hashed
                        bytes_hashed += chunk_len
                        self._update_full_progress(
                            full_hash_processed,
                            full_hash_total,
                            stage3_computed,
                            bytes_hashed,
                            bytes_total,
                            started,
                        )

                    try:
                        fhash = compute_full_hash(
                            item["path"],
                            on_chunk=_on_chunk if track_progress else None,
                            cancel_event=self._cancel_event if track_progress else None,
                        )
                        if fhash is None:
                            break
                        if file_identity(item["path"]) != item["identity"]:
                            full_hash_processed += 1
                            if track_progress:
                                self._update_full_progress(
                                    full_hash_processed, full_hash_total, stage3_computed, bytes_hashed, bytes_total, started
                                )
                            continue
                        self.db.update_hashes(item["id"], full_hash=fhash, expected_identity=item["identity"])
                        stage3_computed += 1
                    except (ValueError, OSError) as exc:
                        warnings.append(f"Skipped full_hash for {item['path']}: {exc}")
                        full_hash_processed += 1
                        if track_progress:
                            self._update_full_progress(
                                full_hash_processed, full_hash_total, stage3_computed, bytes_hashed, bytes_total, started
                            )
                        continue
                item["full_hash"] = fhash
                by_size_fhash[(sz, fhash)].append(item)
                full_hash_processed += 1
                if track_progress:
                    self._update_full_progress(
                        full_hash_processed, full_hash_total, stage3_computed, bytes_hashed, bytes_total, started
                    )

        groups: list[DuplicateGroup] = []
        total_dup_files = 0
        wasted_bytes = 0

        for (sz, fhash), grp in sorted(
            by_size_fhash.items(),
            key=lambda kv: (kv[0][0] * (len(kv[1]) - 1), kv[0][0]),
            reverse=True,
        ):
            if len(grp) < 2:
                continue
            entries = [
                DuplicateFileEntry(
                    identity=item["identity"],
                    id=int(item["id"]),
                    path=item["path"],
                    filename=item["filename"],
                    size=int(item["size"]),
                    mtime_ns=int(item["mtime_ns"]),
                    quick_hash=str(item["quick_hash"]),
                    full_hash=str(item["full_hash"]),
                )
                for item in sorted(grp, key=lambda x: x["path"])
            ]
            group_wasted = sz * (len(entries) - 1)
            total_dup_files += len(entries)
            wasted_bytes += group_wasted
            groups.append(
                DuplicateGroup(
                    full_hash=fhash,
                    size=sz,
                    count=len(entries),
                    wasted_bytes=group_wasted,
                    files=entries,
                )
            )

        return DedupReport(
            groups=groups,
            total_groups=len(groups),
            total_duplicate_files=total_dup_files,
            wasted_bytes=wasted_bytes,
            stage1_candidates=stage1_candidates,
            stage2_quick_hash_computed=stage2_computed,
            stage3_full_hash_computed=stage3_computed,
            warnings=warnings,
        )

    def _update_quick_progress(
        self,
        processed: int,
        total: int,
        computed: int,
        started: float,
    ) -> None:
        pct = round((processed / total) * 50.0, 1) if total > 0 else 50.0
        with self._state_lock:
            self._progress.quick_hash_processed = processed
            self._progress.quick_hash_computed = computed
            self._progress.percent = pct
            self._progress.elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)

    def _update_full_progress(
        self,
        processed: int,
        total: int,
        computed: int,
        bytes_hashed: int,
        bytes_total: int,
        started: float,
    ) -> None:
        if bytes_total > 0:
            ratio = min(1.0, bytes_hashed / bytes_total)
        elif total > 0:
            ratio = min(1.0, processed / total)
        else:
            ratio = 1.0
        pct = round(50.0 + ratio * 50.0, 1)
        with self._state_lock:
            self._progress.full_hash_processed = processed
            self._progress.full_hash_computed = computed
            self._progress.bytes_hashed = bytes_hashed
            self._progress.percent = pct
            self._progress.elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)

    def build_cleanup_plan_items(
        self,
        selected_paths: list[str],
        delete_mode: Literal["quarantine", "trash"],
        report_id: str | None = None,
    ) -> list[Any]:
        """Build verified dedup cleanup PlanItems by checking only same-size indexed peers."""
        from core.rules import PlanItem

        if self.config is None:
            raise ValueError("Configuration is required to build a cleanup plan")

        report = self.get_last_report()
        if report_id and (not report or report.report_id != report_id):
            raise ValueError("查重报告已失效，请重新查重")
        groups = {path_key(f.path): g for g in report.groups for f in g.files} if report else {}
        selected: dict[str, str] = {}
        selected_ids: dict[str, tuple[int, int, int, int]] = {}
        sizes_needed: set[int] = set()
        for raw in selected_paths:
            auth = self.config.authorize_file(raw)
            key = path_key(auth)
            if key in selected:
                continue
            ident = file_identity(auth)
            selected[key] = auth
            selected_ids[key] = ident
            sizes_needed.add(int(ident[2]))

        if report:
            checked_groups = set()
            for key in selected:
                group = groups.get(key)
                if group is None:
                    raise ValueError("所选文件不属于当前查重报告，请重新查重")
                if id(group) in checked_groups:
                    continue
                for member in group.files:
                    path = self.config.authorize_file(member.path)
                    row = self.db.get_file_by_path(path)
                    if (not row or row["id"] != member.id or file_identity(path) != member.identity
                            or compute_full_hash(path) != group.full_hash):
                        raise ValueError("重复组内文件已变更，请重新查重")
                checked_groups.add(id(group))
        rows = [] if report else self.db.get_files_by_sizes(list(sizes_needed))
        by_size: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_size[int(r["size"])].append(r)

        items: list[PlanItem] = []
        for key, src_path in selected.items():
            src_id = selected_ids[key]
            sz = int(src_id[2])
            candidates = ([{"path": f.path, "disk_identity": json.dumps(f.identity)} for f in groups[key].files]
                          if report else by_size.get(sz, []))
            if not any(path_key(r["path"]) == key and r["disk_identity"] == json.dumps(src_id) for r in candidates):
                raise ValueError("Selected file changed since indexing")
            digest = file_digest(src_path, src_id)
            retain_path: str | None = None
            retain_id: tuple[int, int, int, int] | None = None
            saw_selected_peer = False

            for cand in candidates:
                cand_raw = str(cand["path"])
                try:
                    cand_auth = self.config.authorize_file(cand_raw)
                    cand_key = path_key(cand_auth)
                    if cand_key == key:
                        continue
                    cand_id = file_identity(cand_auth)
                except (ValueError, OSError):
                    continue
                if cand.get("disk_identity") != json.dumps(cand_id) or cand_id[:2] == src_id[:2] or cand_id[2] != sz:
                    continue
                if cand_key in selected:
                    saw_selected_peer = True
                    continue
                if not same_file_contents(src_path, cand_auth, src_id, cand_id):
                    continue
                retain_path = cand_auth
                retain_id = cand_id
                break

            if retain_path is None or retain_id is None:
                if saw_selected_peer:
                    raise ValueError("Select at least one file to retain in each duplicate group")
                raise ValueError("Selected files must still have an indexed duplicate")

            items.append(
                PlanItem(
                    seq=len(items) + 1,
                    rule_id="dedup-cleanup",
                    rule_name="Duplicate Cleanup",
                    op_type=delete_mode,
                    src_path=src_path,
                    source_identity=src_id,
                    source_digest=digest,
                    retained_path=retain_path,
                    retained_identity=retain_id,
                    file_size=sz,
                    file_mtime_ns=src_id[3],
                    note=f"Retain {retain_path}",
                )
            )
        return items
