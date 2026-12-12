from __future__ import annotations

import json
import os
import re
import string
import threading
import time
import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from core.config import AppConfig
from core.db import Database, utc_now_iso
from core.path_utils import (
    has_traversal_segment,
    file_identity,
    file_digest,
    change_stamp,
    is_subpath,
    normalize_path,
    path_key,
    sanitize_filename_part,
    to_os_path,
    unique_candidate_path,
    validate_safe_target_path,
)

ConflictPolicy = Literal["skip", "rename", "quarantine_existing"]
ConflictStatus = Literal["none", "no_op", "disk_exists", "batch_collision"]


def compile_filename_regex(pattern: str, *, case_insensitive: bool = False) -> re.Pattern[str]:
    """Allow ordinary filters while rejecting expensive backtracking constructs."""
    flags = re.IGNORECASE if case_insensitive else 0
    parsed = re._parser.parse(pattern, flags)
    repetitions = 0

    def inspect(nodes) -> None:
        nonlocal repetitions
        for op, argument in nodes:
            if op in (re._constants.MAX_REPEAT, re._constants.MIN_REPEAT, re._constants.POSSESSIVE_REPEAT):
                repetitions += 1
                _, _, repeated = argument
                if repetitions > 8 or len(repeated) != 1 or repeated[0][0] not in (
                    re._constants.LITERAL, re._constants.NOT_LITERAL, re._constants.IN, re._constants.ANY,
                ):
                    raise re.error("Filename regex uses an unsupported repetition")
            elif op is re._constants.SUBPATTERN:
                inspect(argument[-1])
            elif op is re._constants.BRANCH:
                for branch in argument[1]:
                    inspect(branch)
            elif op not in (re._constants.LITERAL, re._constants.NOT_LITERAL, re._constants.IN,
                            re._constants.ANY, re._constants.AT, re._constants.CATEGORY):
                raise re.error("Filename regex uses an unsupported construct")

    inspect(parsed)
    return re.compile(pattern, flags)


class RuleCondition(BaseModel):
    """Structured matching conditions for a file organization rule."""

    model_config = ConfigDict(extra="forbid")

    extensions: list[str] | None = Field(default=None, max_length=100)
    min_size_bytes: int | None = Field(default=None, ge=0)
    max_size_bytes: int | None = Field(default=None, ge=0)
    older_than_days: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    newer_than_days: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    filename_regex: str | None = Field(default=None, max_length=256)
    case_insensitive: bool = False
    path_prefix: str | None = None
    has_exif_date: bool | None = None
    logic: Literal["all", "any"] = "all"


class RuleAction(BaseModel):
    """Action template executed when a rule matches a file."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["move", "rename", "archive", "quarantine", "trash"]
    target_dir: str | None = Field(default=None, max_length=1024)
    filename_template: str | None = Field(default=None, max_length=255)
    date_source: Literal["exif_or_mtime", "mtime", "exif_only"] = "exif_or_mtime"
    conflict_policy: ConflictPolicy = "skip"

    @field_validator("target_dir", "filename_template")
    @classmethod
    def check_template(cls, value: str | None) -> str | None:
        fields = {"year", "month", "day", "ext", "ext_dot", "stem", "filename", "parent", "camera"}
        if value:
            for _, name, spec, conversion in string.Formatter().parse(value):
                if name is not None and (name not in fields or spec or conversion):
                    raise ValueError("Unsupported rule template placeholder")
        return value


class Rule(BaseModel):
    """Named rule combining conditions and an action."""

    model_config = ConfigDict(extra="forbid")

    id: str | None = None
    name: str = Field(min_length=1, max_length=200)
    enabled: bool = True
    condition: RuleCondition = Field(default_factory=RuleCondition)
    action: RuleAction


def prepare_rule(rule: Rule, index: int) -> re.Pattern[str] | None:
    if not rule.enabled:
        return None
    action = rule.action
    if action.type in ("move", "archive") and not (action.target_dir or "").strip():
        raise ValueError(f"Rule '{rule.name}' with action '{action.type}' requires target_dir")
    if action.type == "rename" and not (action.filename_template or "").strip():
        raise ValueError(f"Rule '{rule.name}' with action 'rename' requires filename_template")
    if rule.condition.filename_regex:
        try:
            return compile_filename_regex(
                rule.condition.filename_regex,
                case_insensitive=rule.condition.case_insensitive,
            )
        except re.error as exc:
            raise ValueError(f"Invalid filename_regex in rule '{rule.name}' (#{index}): {exc}") from exc
    return None


def has_effective_scope(condition: RuleCondition, regex: re.Pattern[str] | None) -> bool:
    """Check whether an AI rule's conditions can limit which files match."""
    checks: list[bool] = []
    if condition.extensions is not None:
        checks.append(True)
    if condition.min_size_bytes is not None:
        checks.append(condition.min_size_bytes > 0)
    if condition.max_size_bytes is not None:
        checks.append(True)
    if condition.older_than_days is not None:
        checks.append(condition.older_than_days > 0)
    if condition.newer_than_days is not None:
        checks.append(True)
    if regex is not None:
        # A regex can serve as the scope if it excludes at least one valid filename.
        probes = ("a", "0", "Z", "文件", "file.txt", "photo.jpg", "report.pdf", "_")
        checks.append(any(regex.search(name) is None for name in probes))
    if condition.path_prefix is not None:
        checks.append(bool(condition.path_prefix.strip()) and os.path.isabs(condition.path_prefix))
    if condition.has_exif_date is not None:
        checks.append(True)
    return bool(checks) and (all(checks) if condition.logic == "any" else any(checks))


class PlanItem(BaseModel):
    """Single planned file operation inside a read-only Dry-Run plan."""

    seq: int
    rule_id: str | None = None
    rule_name: str
    op_type: Literal["move", "rename", "quarantine", "trash"]
    src_path: str
    dst_path: str | None = None
    resolved_dst_path: str | None = None
    conflict_policy: ConflictPolicy = "skip"
    conflict: ConflictStatus = "none"
    will_execute: bool = True
    note: str | None = None
    file_size: int
    file_mtime_ns: int
    source_digest: str | None = None
    target_digest: str | None = None
    source_identity: tuple[int, int, int, int] | None = None
    target_identity: tuple[int, int, int, int] | None = None
    retained_path: str | None = None
    retained_identity: tuple[int, int, int, int] | None = None


class ExecutionPlan(BaseModel):
    """Read-only Dry-Run plan returned by RuleEngine and consumed by TransactionEngine."""

    plan_id: str
    source: str = "rules"
    summary: str
    created_at: str
    total_matched: int = 0
    executable_count: int = 0
    skipped_count: int = 0
    conflict_count: int = 0
    stale_skipped_count: int = 0
    warnings: list[str] = Field(default_factory=list)
    items: list[PlanItem] = Field(default_factory=list)


class RulePlanProgress(BaseModel):
    """Live progress snapshot while building a Dry-Run organization plan."""

    is_running: bool = False
    phase: Literal["idle", "loading", "evaluating", "completed", "error"] = "idle"
    total_files: int = 0
    processed_files: int = 0
    matched_files: int = 0
    current_path: str = ""
    percent: float = 0.0
    elapsed_ms: float = 0.0
    error: str | None = None


def _normalize_ext_set(extensions: list[str] | None) -> set[str] | None:
    if extensions is None:
        return None
    normalized: set[str] = set()
    for ext in extensions:
        cleaned = ext.strip().lower()
        if not cleaned:
            continue
        if not cleaned.startswith("."):
            cleaned = "." + cleaned
        normalized.add(cleaned)
    return normalized


def _parse_taken_at(metadata: dict[str, Any]) -> datetime | None:
    raw = metadata.get("taken_at")
    if not raw or not isinstance(raw, str):
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y:%m:%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(raw.strip(), fmt)
        except ValueError:
            continue
    return None


def _resolve_date_for_file(
    row: dict[str, Any],
    metadata: dict[str, Any],
    date_source: str,
) -> datetime | None:
    taken_dt = _parse_taken_at(metadata)
    if date_source == "exif_only":
        return taken_dt
    if date_source == "exif_or_mtime" and taken_dt is not None:
        return taken_dt
    return datetime.fromtimestamp(int(row["mtime_ns"]) / 1_000_000_000)


class _SafeDict(dict):
    def __missing__(self, key: str) -> str:
        return ""


class RuleEngine:
    """Evaluates structured JSON rules against indexed files and produces Dry-Run plans."""

    def __init__(self, config: AppConfig, db: Database) -> None:
        self.config = config
        self.db = db
        self._progress_lock = threading.Lock()
        self._progress = RulePlanProgress()
        self._started_perf: float | None = None
        self._active_run_id = 0

    def get_progress(self) -> RulePlanProgress:
        with self._progress_lock:
            snap = self._progress.model_copy()
            if snap.is_running and self._started_perf is not None:
                snap.elapsed_ms = round((time.perf_counter() - self._started_perf) * 1000.0, 1)
            return snap

    def build_plan(
        self,
        rules: list[Rule],
        *,
        dir_prefix: str | None = None,
        now: datetime | None = None,
        persist: bool = True,
        source: str = "rules",
    ) -> ExecutionPlan:
        """Evaluate rules read-only and return (and optionally persist) an ExecutionPlan."""
        started = time.perf_counter()
        with self._progress_lock:
            self._active_run_id += 1
            run_id = self._active_run_id
            self._started_perf = started
            self._progress = RulePlanProgress(
                is_running=True,
                phase="loading",
            )

        try:
            eval_now = now or datetime.now()
            compiled_rules: list[tuple[Rule, set[str] | None, re.Pattern[str] | None]] = []
            for idx, rule in enumerate(rules, start=1):
                if not rule.enabled:
                    continue
                compiled_rules.append((rule, _normalize_ext_set(rule.condition.extensions), prepare_rule(rule, idx)))

            raw_files = self.db.get_files_under_dir(dir_prefix=dir_prefix)
            files = [
                row
                for row in raw_files
                if (
                    self.config.is_authorized_path(row["path"], archive=False)
                    or not self.config.is_authorized_path(row["path"], archive=True)
                )
            ]
            total_files = len(files)
            with self._progress_lock:
                if run_id == self._active_run_id:
                    self._progress.phase = "evaluating"
                    self._progress.total_files = total_files
                    self._progress.percent = 0.0 if total_files > 0 else 100.0
                    self._progress.elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)

            plan_id = str(uuid.uuid4())
            items: list[PlanItem] = []
            reserved_target_keys: set[str] = set()
            seq = 1
            stale_skipped = 0

            for idx_file, row in enumerate(files, start=1):
                prev_matched = len(items)
                try:
                    source_path = self.config.authorize_file(row["path"])
                    source_identity = file_identity(source_path)
                    if row.get("change_stamp") and change_stamp(source_path, os.stat(to_os_path(source_path))) != row["change_stamp"]:
                        source_identity = None
                except (OSError, ValueError):
                    source_identity = None
                if (
                    source_identity is not None
                    and source_identity[2:] == (int(row["size"]), int(row["mtime_ns"]))
                    and not (row.get("disk_identity") and row["disk_identity"] != json.dumps(source_identity))
                ):
                    try:
                        metadata = json.loads(row.get("metadata_json") or "{}")
                    except json.JSONDecodeError:
                        metadata = {}

                    for rule, ext_set, regex in compiled_rules:
                        if not self._matches_rule(row, metadata, rule.condition, ext_set, regex, eval_now):
                            continue

                        rendered = self._render_target(row, metadata, rule.action, seq=seq)
                        if rendered is None:
                            # e.g., date_source == "exif_only" without EXIF date
                            continue

                        op_type, dst_path = rendered
                        src_path = source_path

                        if op_type in ("move", "rename"):
                            assert dst_path is not None
                            dst_norm = normalize_path(dst_path)
                            dst_key = path_key(dst_norm)
                            src_key = path_key(src_path)

                            if dst_norm == src_path:
                                items.append(
                                    PlanItem(
                                        seq=seq,
                                        rule_id=rule.id,
                                        rule_name=rule.name,
                                        op_type=op_type,
                                        src_path=src_path,
                                        dst_path=dst_norm,
                                        resolved_dst_path=dst_norm,
                                        conflict_policy=rule.action.conflict_policy,
                                        conflict="no_op",
                                        will_execute=False,
                                        note="Source and target paths are identical",
                                        file_size=int(row["size"]),
                                        file_mtime_ns=int(row["mtime_ns"]),
                                    )
                                )
                                seq += 1
                                break

                            case_only_rename = dst_key == src_key and dst_norm != src_path
                            disk_exists = False if case_only_rename else os.path.lexists(to_os_path(dst_norm))
                            batch_collision = dst_key in reserved_target_keys

                            conflict: ConflictStatus = "none"
                            resolved_dst: str | None = dst_norm
                            will_execute = True
                            note: str | None = None
                            target_identity = None

                            if batch_collision or disk_exists:
                                conflict = "batch_collision" if batch_collision else "disk_exists"
                                policy = rule.action.conflict_policy
                                if policy == "skip":
                                    resolved_dst = None
                                    will_execute = False
                                    note = (
                                        "Target collides with an earlier item in this plan; skipped"
                                        if batch_collision
                                        else "Target already exists on disk; skipped"
                                    )
                                elif policy == "rename":
                                    resolved_dst = unique_candidate_path(
                                        dst_norm, reserved_keys=reserved_target_keys
                                    )
                                    reserved_target_keys.add(path_key(resolved_dst))
                                    note = f"Auto-renamed due to {conflict}"
                                elif policy == "quarantine_existing":
                                    if batch_collision:
                                        resolved_dst = None
                                        will_execute = False
                                        note = (
                                            "Intra-batch target collision cannot quarantine an item "
                                            "from the same batch; skipped"
                                        )
                                    else:
                                        try:
                                            target_identity = file_identity(dst_norm)
                                        except (OSError, ValueError):
                                            will_execute = False
                                            note = "Existing target is unavailable or is not an ordinary file"
                                        else:
                                            resolved_dst = dst_norm
                                            reserved_target_keys.add(dst_key)
                                            note = "Existing target on disk will be moved to quarantine backup"
                            else:
                                reserved_target_keys.add(dst_key)

                            items.append(
                                PlanItem(
                                    seq=seq,
                                    rule_id=rule.id,
                                    rule_name=rule.name,
                                    op_type=op_type,
                                    src_path=src_path,
                                    dst_path=dst_norm,
                                    resolved_dst_path=resolved_dst,
                                    conflict_policy=rule.action.conflict_policy,
                                    conflict=conflict,
                                    will_execute=will_execute,
                                    note=note,
                                    file_size=int(row["size"]),
                                    file_mtime_ns=int(row["mtime_ns"]),
                                    source_identity=source_identity,
                                    target_identity=target_identity,
                                )
                            )
                            seq += 1
                            break

                        # quarantine or trash
                        items.append(
                            PlanItem(
                                seq=seq,
                                rule_id=rule.id,
                                rule_name=rule.name,
                                op_type=op_type,
                                src_path=src_path,
                                dst_path=dst_path,
                                resolved_dst_path=dst_path,
                                conflict_policy=rule.action.conflict_policy,
                                conflict="none",
                                will_execute=True,
                                note=(
                                    "Move to controlled quarantine directory (reversible)"
                                    if op_type == "quarantine"
                                    else "Move to OS Recycle Bin via send2trash (not auto-reversible)"
                                ),
                                file_size=int(row["size"]),
                                file_mtime_ns=int(row["mtime_ns"]),
                                source_identity=source_identity,
                            )
                        )
                        seq += 1
                        break

                else:
                    stale_skipped += 1

                if idx_file == 1 or idx_file == total_files or idx_file % 25 == 0 or len(items) != prev_matched:
                    with self._progress_lock:
                        if run_id == self._active_run_id:
                            self._progress.processed_files = idx_file
                            self._progress.matched_files = len(items)
                            self._progress.current_path = str(row.get("path") or "")
                            self._progress.percent = round((idx_file / total_files) * 100.0, 1) if total_files > 0 else 100.0
                            self._progress.elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)

            for item in items:
                if not item.will_execute:
                    continue
                try:
                    item.source_digest = file_digest(item.src_path, item.source_identity)
                    if item.op_type in ("move", "rename") and item.resolved_dst_path:
                        self.config.authorize_file(item.resolved_dst_path, archive=True)
                        if item.target_identity:
                            item.target_digest = file_digest(item.resolved_dst_path, item.target_identity)
                except (OSError, ValueError) as exc:
                    item.will_execute = False
                    item.note = str(exc)
                    stale_skipped += 1

            executable_count = sum(1 for item in items if item.will_execute)
            skipped_count = len(items) - executable_count
            conflict_count = sum(1 for item in items if item.conflict != "none")
            warnings: list[str] = []
            if stale_skipped > 0:
                warnings.append(f"有 {stale_skipped} 个文件自上次扫描后在磁盘上发生变更或已移除，已跳过；建议先刷新索引后重新预览。")
            plan = ExecutionPlan(
                plan_id=plan_id,
                source=source,
                summary=f"{len(items)} matched ({executable_count} executable, {skipped_count} skipped)",
                created_at=utc_now_iso(),
                total_matched=len(items),
                executable_count=executable_count,
                skipped_count=skipped_count,
                conflict_count=conflict_count,
                stale_skipped_count=stale_skipped,
                warnings=warnings,
                items=items,
            )

            if persist:
                req_json = json.dumps(
                    [r.model_dump() for r in rules],
                    ensure_ascii=False,
                )
                self.db.save_plan(
                    plan_id=plan.plan_id,
                    source=source,
                    request_json=req_json,
                    plan_json=plan.model_dump_json(),
                )
            with self._progress_lock:
                if run_id == self._active_run_id:
                    self._progress.is_running = False
                    self._progress.phase = "completed"
                    self._progress.processed_files = total_files
                    self._progress.matched_files = len(items)
                    self._progress.percent = 100.0
                    self._progress.elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)
            return plan
        except Exception as exc:
            with self._progress_lock:
                if run_id == self._active_run_id:
                    self._progress.is_running = False
                    self._progress.phase = "error"
                    self._progress.error = str(exc)
                    self._progress.elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)
            raise
        finally:
            with self._progress_lock:
                if run_id == self._active_run_id:
                    self._progress.is_running = False
                    self._started_perf = None

    def _matches_rule(
        self,
        row: dict[str, Any],
        metadata: dict[str, Any],
        cond: RuleCondition,
        ext_set: set[str] | None,
        regex: re.Pattern[str] | None,
        eval_now: datetime,
    ) -> bool:
        checks: list[bool] = []

        if ext_set is not None:
            checks.append(row["ext"].lower() in ext_set)

        if cond.min_size_bytes is not None:
            checks.append(int(row["size"]) >= cond.min_size_bytes)

        if cond.max_size_bytes is not None:
            checks.append(int(row["size"]) <= cond.max_size_bytes)

        if cond.older_than_days is not None or cond.newer_than_days is not None:
            file_dt = datetime.fromtimestamp(int(row["mtime_ns"]) / 1_000_000_000)
            age_days = (eval_now - file_dt).total_seconds() / 86400.0
            if cond.older_than_days is not None:
                checks.append(age_days >= cond.older_than_days)
            if cond.newer_than_days is not None:
                checks.append(age_days <= cond.newer_than_days)

        if regex is not None:
            checks.append(regex.search(row["filename"]) is not None)

        if cond.path_prefix is not None:
            checks.append(is_subpath(row["path"], cond.path_prefix))

        if cond.has_exif_date is not None:
            has_date = _parse_taken_at(metadata) is not None
            checks.append(has_date is cond.has_exif_date)

        if not checks:
            return True
        if cond.logic == "any":
            return any(checks)
        return all(checks)

    def _render_target(
        self,
        row: dict[str, Any],
        metadata: dict[str, Any],
        action: RuleAction,
        *,
        seq: int,
    ) -> tuple[Literal["move", "rename", "quarantine", "trash"], str | None] | None:
        if action.type == "trash":
            return "trash", None

        if action.type == "quarantine":
            preview_dst = os.path.join(
                self.config.resolved_quarantine_dir,
                "<batch_id>",
                f"{seq:04d}_{row['filename']}",
            )
            return "quarantine", normalize_path(preview_dst)

        dt = _resolve_date_for_file(row, metadata, action.date_source)
        if dt is None:
            return None

        ext_dot = row["ext"]
        ext_no_dot = ext_dot[1:] if ext_dot.startswith(".") else ext_dot
        camera_raw = metadata.get("camera_model") or metadata.get("camera_make") or "unknown"
        parent_name = os.path.basename(row["dir_path"]) or "root"

        vars_map = _SafeDict(
            {
                "year": f"{dt.year:04d}",
                "month": f"{dt.month:02d}",
                "day": f"{dt.day:02d}",
                "ext": ext_no_dot,
                "ext_dot": ext_dot,
                "stem": row["stem"],
                "filename": row["filename"],
                "parent": sanitize_filename_part(parent_name, "root"),
                "camera": sanitize_filename_part(str(camera_raw), "unknown"),
            }
        )

        if action.filename_template:
            rendered_name = action.filename_template.format_map(vars_map)
            rendered_name = sanitize_filename_part(rendered_name, row["filename"])
        else:
            rendered_name = row["filename"]

        if action.type == "rename":
            rendered_dir = row["dir_path"]
        elif action.target_dir:
            if has_traversal_segment(action.target_dir):
                raise ValueError("Path traversal ('..') is not allowed in target_dir")
            dir_vars_map = _SafeDict(
                {
                    **vars_map,
                    "stem": sanitize_filename_part(row["stem"], "file"),
                    "filename": sanitize_filename_part(row["filename"], "file"),
                }
            )
            rendered_dir = action.target_dir.format_map(dir_vars_map)
            if has_traversal_segment(rendered_dir):
                raise ValueError("Path traversal ('..') is not allowed in rendered target_dir")
        else:
            rendered_dir = row["dir_path"]

        dst_path = validate_safe_target_path(os.path.join(rendered_dir, rendered_name))
        if self.config.is_protected_internal_path(dst_path):
            raise ValueError(
                f"Target path cannot point inside protected internal directories: {dst_path}"
            )
        op_type: Literal["move", "rename"] = "rename" if action.type == "rename" else "move"
        try:
            authorized_dst = self.config.authorize_path(dst_path, archive=True)
        except ValueError as exc:
            raise ValueError(
                f"目标目录未在授权范围内（{dst_path}）。如需归档到监听目录之外，请先在「设置 → 允许归档到的外部目录」中添加该目录。"
            ) from exc
        return op_type, authorized_dst
