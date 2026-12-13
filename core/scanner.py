from __future__ import annotations

import json
import logging
import os
import stat
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Iterator, Literal

from pydantic import BaseModel
from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from core import usn
from core.config import AppConfig
from core.db import Database
from core.parsers import DOCUMENT_EXTENSIONS, parse_file
from core.path_utils import change_stamp, checked_path, file_identity, is_subpath, normalize_path, path_key, to_os_path

logger = logging.getLogger(__name__)


class ScanStats(BaseModel):
    """Summary counters produced by a scan run."""

    journal_roots: int = 0
    full_roots: int = 0
    scanned: int = 0
    indexed: int = 0
    skipped_unchanged: int = 0
    changed_during_scan: int = 0
    removed: int = 0
    locked: int = 0
    errors: int = 0
    duration_ms: float = 0.0
    cancelled: bool = False


class ScanProgress(BaseModel):
    """Live progress snapshot for an active or recently finished scan."""

    scan_id: int = 0
    is_scanning: bool = False
    phase: Literal[
        "idle",
        "starting",
        "discovering",
        "indexing",
        "reconciling",
        "completed",
        "cancelled",
        "error",
    ] = "idle"
    source: str = "manual"
    journal_roots: int = 0
    full_roots: int = 0
    roots_total: int = 0
    roots_completed: int = 0
    current_root: str = ""
    current_path: str = ""
    discovered_dirs: int = 0
    discovered_files: int = 0
    total_files: int = 0
    processed_files: int = 0
    indexed: int = 0
    skipped_unchanged: int = 0
    changed_during_scan: int = 0
    removed: int = 0
    locked: int = 0
    errors: int = 0
    percent: float = 0.0
    elapsed_ms: float = 0.0
    started_at: str | None = None
    finished_at: str | None = None
    cancel_requested: bool = False
    error: str | None = None


class FileScanner:
    """Incremental filesystem scanner that safely indexes files into SQLite."""

    def __init__(
        self,
        config: AppConfig,
        db: Database,
        *,
        on_file_indexed: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.config = config
        self.db = db
        self._on_file_indexed = on_file_indexed
        self._scan_lock = threading.RLock()
        self._state_lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._is_scanning = False
        self._scan_id = 0
        self._pending_bg_scan_id: int | None = None
        self._started_perf: float | None = None
        self._last_scan_at: str | None = None
        self._last_scan_stats: ScanStats | None = None
        self._progress = ScanProgress()
        self._bg_thread: threading.Thread | None = None

    def set_on_file_indexed(self, callback: Callable[[dict[str, Any]], None] | None) -> None:
        self._on_file_indexed = callback

    @property
    def is_scanning(self) -> bool:
        with self._state_lock:
            return self._is_scanning

    @property
    def scan_id(self) -> int:
        with self._state_lock:
            return self._scan_id

    @property
    def last_scan_at(self) -> str | None:
        with self._state_lock:
            return self._last_scan_at

    @property
    def last_scan_stats(self) -> ScanStats | None:
        with self._state_lock:
            return self._last_scan_stats

    def get_progress(self) -> ScanProgress:
        with self._state_lock:
            snap = self._progress.model_copy()
            if snap.is_scanning and self._started_perf is not None:
                snap.elapsed_ms = round((time.perf_counter() - self._started_perf) * 1000.0, 1)
            return snap

    def cancel_scan(self) -> ScanProgress:
        self._cancel_event.set()
        with self._state_lock:
            if self._is_scanning:
                self._progress.cancel_requested = True
        return self.get_progress()

    def start_background_scan(
        self,
        paths: list[str] | None = None,
        *,
        source: str = "manual",
    ) -> tuple[bool, int]:
        """Spawn a background scan thread if no scan is currently active."""
        with self._state_lock:
            if self._is_scanning:
                return False, self._scan_id
            self._scan_id += 1
            scan_id = self._scan_id
            self._pending_bg_scan_id = scan_id
            self._is_scanning = True
            self._cancel_event.clear()
            self._started_perf = time.perf_counter()
            self._progress = ScanProgress(
                scan_id=scan_id,
                is_scanning=True,
                phase="starting",
                source=source,
                started_at=datetime.now(timezone.utc).isoformat(),
            )

        t = threading.Thread(
            target=self._run_background_scan,
            args=(paths, scan_id, source),
            name="file-assistant-scan",
            daemon=True,
        )
        with self._state_lock:
            self._bg_thread = t
        try:
            t.start()
        except Exception as exc:
            with self._state_lock:
                if self._pending_bg_scan_id == scan_id:
                    self._pending_bg_scan_id = None
                self._is_scanning = False
                self._started_perf = None
                self._bg_thread = None
                self._progress.is_scanning = False
                self._progress.phase = "error"
                self._progress.error = str(exc)
                self._progress.finished_at = datetime.now(timezone.utc).isoformat()
            raise
        return True, scan_id

    def _run_background_scan(
        self,
        paths: list[str] | None,
        scan_id: int,
        source: str,
    ) -> None:
        try:
            self._execute_scan(paths, scan_id=scan_id, source=source, preallocated=True)
        except Exception:
            logger.exception("Background scan %s failed", scan_id)

    def wait_for_scan(self, timeout: float = 2.0) -> None:
        with self._state_lock:
            thread = self._bg_thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=timeout)

    def scan_paths(self, paths: list[str] | None = None, *, source: str = "manual") -> ScanStats:
        """Scan target directories incrementally, reconciling deleted files."""
        return self._execute_scan(paths, scan_id=None, source=source, preallocated=False)

    def _execute_scan(
        self,
        paths: list[str] | None,
        *,
        scan_id: int | None,
        source: str,
        preallocated: bool,
    ) -> ScanStats:
        with self._scan_lock:
            started = time.perf_counter()
            stats = ScanStats()
            with self._state_lock:
                if preallocated:
                    if self._pending_bg_scan_id == scan_id:
                        self._pending_bg_scan_id = None
                    started_at = self._progress.started_at or datetime.now(timezone.utc).isoformat()
                    active_scan_id = int(scan_id or self._scan_id)
                else:
                    self._scan_id += 1
                    active_scan_id = self._scan_id
                    self._cancel_event.clear()
                    started_at = datetime.now(timezone.utc).isoformat()
                self._is_scanning = True
                self._started_perf = started
                self._progress = ScanProgress(
                    scan_id=active_scan_id,
                    is_scanning=True,
                    phase="discovering",
                    source=source,
                    started_at=started_at,
                    cancel_requested=self._cancel_event.is_set(),
                )

            try:
                raw_roots = [
                    normalize_path(p)
                    for p in (paths if paths is not None else self.config.deduplicated_watch_dirs())
                ]
                valid_roots: list[str] = []
                for root in raw_roots:
                    try:
                        auth_root = self.config.authorize_path(root, archive=True)
                    except (OSError, ValueError):
                        continue
                    os_root = to_os_path(auth_root)
                    if not os.path.isdir(os_root):
                        continue
                    if self.config.should_ignore_dir(auth_root) or self.config.should_ignore_path_ancestors(auth_root):
                        continue
                    valid_roots.append(auth_root)

                with self._state_lock:
                    self._progress.roots_total = len(valid_roots)

                # Phase 1: discover candidate files across roots so Phase 2 has an accurate denominator.
                discovered_roots: list[tuple[str, list[str], set[str], bool]] = []
                checkpoints = {}
                deltas = set()
                local_reconcile = {}
                for root in valid_roots:
                    if self._cancel_event.is_set():
                        break
                    with self._state_lock:
                        self._progress.phase = "discovering"
                        self._progress.current_root = root
                        self._progress.current_path = root
                    seen_keys: set[str] = set()
                    checkpoint, candidates, reason = (None, None, "partial")
                    if paths is None:
                        checkpoint, candidates, reason = usn.prepare(
                            self.db, self.config, root, source == "startup", self._cancel_event.is_set,
                        )
                        checkpoints[root] = checkpoint
                    if self._cancel_event.is_set():
                        break
                    if source == "startup":
                        logger.info("Startup scan %s: %s", root, reason)
                    if candidates is not None:
                        candidate_files, complete = candidates, False
                        deltas.add(root)
                        stats.journal_roots += 1
                        with self._state_lock:
                            self._progress.journal_roots += 1
                            self._progress.discovered_files += len(candidates)
                        for directory, exists in checkpoint.pop("subtrees", {}).items():
                            if self._cancel_event.is_set():
                                break
                            local_seen = set()
                            if exists:
                                files, ok = self._discover_dir(directory, local_seen, stats, started, checkpoint)
                                candidate_files.extend(files)
                                if not ok:
                                    # Do not prune an unreadable subtree or persist an incomplete map.
                                    checkpoints[root] = None
                                    continue
                            local_reconcile.setdefault(root, []).append((directory, local_seen))
                    else:
                        stats.full_roots += 1
                        with self._state_lock:
                            self._progress.full_roots += 1
                        candidate_files, complete = self._discover_dir(
                            root, seen_keys, stats, started, checkpoint,
                        )
                        if not complete and root in checkpoints:
                            checkpoints[root] = None
                    discovered_roots.append((root, candidate_files, seen_keys, complete))

                # External archives are not discovery roots. Only revisit known files.
                if paths is None:
                    registered = set()
                    for archive in self.config.resolved_archive_dirs:
                        if self._cancel_event.is_set() or not os.path.isdir(to_os_path(archive)):
                            continue
                        files = []
                        for row in self.db.get_files_under_dir(archive):
                            key = row["path_norm"]
                            if key not in registered and not any(is_subpath(row["path"], root) for root in valid_roots):
                                registered.add(key)
                                files.append(row["path"])
                        if files:
                            discovered_roots.append((archive, files, set(), False))
                            with self._state_lock:
                                self._progress.roots_total += 1
                                self._progress.discovered_files += len(files)

                total_files = sum(len(files) for _, files, _, _ in discovered_roots)
                if not self._cancel_event.is_set():
                    with self._state_lock:
                        self._progress.phase = "indexing"
                        self._progress.total_files = total_files
                        self._progress.percent = 0.0 if total_files > 0 else 100.0
                        self._progress.elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)

                # Phase 2: index discovered files and reconcile deletions for completed roots.
                with self.db.batch_session():
                    for root, candidate_files, seen_keys, complete in discovered_roots:
                        if self._cancel_event.is_set():
                            break
                        with self._state_lock:
                            self._progress.phase = "indexing"
                            self._progress.current_root = root

                        retry = []
                        candidates = (((path, None) for path in candidate_files) if root in deltas
                                      else self._scan_candidates(candidate_files))
                        for entry_path, existing in candidates:
                            if self._cancel_event.is_set():
                                break
                            with self._state_lock:
                                self._progress.current_path = entry_path
                            stats.scanned += 1
                            if root in deltas:
                                outcome = self._scan_single_file(entry_path)
                            elif existing and self._still_unchanged(entry_path, existing):
                                outcome = "unchanged"
                            else:
                                outcome = self._process_file(entry_path)
                            if outcome in ("locked", "error", "changed", "ignored"):
                                retry.append(entry_path)
                            if outcome == "unchanged":
                                stats.skipped_unchanged += 1
                            elif outcome == "locked":
                                stats.locked += 1
                            elif outcome == "error":
                                stats.errors += 1
                            elif outcome == "removed":
                                stats.removed += 1
                            elif outcome == "changed":
                                stats.changed_during_scan += 1
                            elif outcome == "indexed":
                                stats.indexed += 1

                            with self._state_lock:
                                self._progress.processed_files = stats.scanned
                                self._progress.indexed = stats.indexed
                                self._progress.skipped_unchanged = stats.skipped_unchanged
                                self._progress.changed_during_scan = stats.changed_during_scan
                                self._progress.removed = stats.removed
                                self._progress.locked = stats.locked
                                self._progress.errors = stats.errors
                                self._progress.percent = (
                                    round((stats.scanned / total_files) * 100.0, 1)
                                    if total_files > 0
                                    else 100.0
                                )
                                self._progress.elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)

                        if self._cancel_event.is_set():
                            break
                        if complete:
                            with self._state_lock:
                                self._progress.phase = "reconciling"
                                self._progress.current_path = root
                            stats.removed += self.db.delete_files_not_in(root, seen_keys)
                        # Only fully enumerated subtrees have a complete seen-set.
                        for directory, local_seen in local_reconcile.get(root, ()):
                            if self._cancel_event.is_set():
                                break
                            stats.removed += self.db.delete_files_not_in(directory, local_seen)
                        if root in checkpoints and not self._cancel_event.is_set():
                            checkpoint = checkpoints[root]
                            if checkpoint:
                                checkpoint["retry"] = retry
                            usn.commit(self.db, self.config, root, checkpoint)
                        with self._state_lock:
                            self._progress.roots_completed += 1
                            self._progress.removed = stats.removed

                cancelled = self._cancel_event.is_set()
                stats.cancelled = cancelled
                stats.duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
                finished_iso = datetime.now(timezone.utc).isoformat()
                with self._state_lock:
                    self._last_scan_at = finished_iso
                    self._last_scan_stats = stats
                    self._progress.is_scanning = False
                    self._progress.phase = "cancelled" if cancelled else "completed"
                    self._progress.cancel_requested = cancelled
                    self._progress.processed_files = stats.scanned
                    self._progress.indexed = stats.indexed
                    self._progress.skipped_unchanged = stats.skipped_unchanged
                    self._progress.changed_during_scan = stats.changed_during_scan
                    self._progress.removed = stats.removed
                    self._progress.locked = stats.locked
                    self._progress.errors = stats.errors
                    if not cancelled:
                        self._progress.percent = 100.0
                    self._progress.elapsed_ms = stats.duration_ms
                    self._progress.finished_at = finished_iso
                return stats
            except Exception as exc:
                finished_iso = datetime.now(timezone.utc).isoformat()
                with self._state_lock:
                    self._progress.is_scanning = False
                    self._progress.phase = "error"
                    self._progress.error = str(exc)
                    self._progress.elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
                    self._progress.finished_at = finished_iso
                raise
            finally:
                with self._state_lock:
                    if preallocated and self._pending_bg_scan_id == scan_id:
                        self._pending_bg_scan_id = None
                    self._is_scanning = self._pending_bg_scan_id is not None
                    self._progress.is_scanning = False
                    self._started_perf = None

    def _discover_dir(
        self,
        root: str,
        seen_keys: set[str],
        stats: ScanStats,
        started: float,
        checkpoint: dict | None = None,
    ) -> tuple[list[str], bool]:
        stack = [root]
        visited = set()
        candidate_files: list[str] = []
        complete = True
        while stack:
            if self._cancel_event.is_set():
                complete = False
                break
            curr_dir = stack.pop()
            try:
                directory = to_os_path(checked_path(curr_dir))
                st = os.stat(directory)
                if checkpoint is not None:
                    checkpoint["dirs"][str(st.st_ino)] = curr_dir
                if st.st_ino:
                    identity = (st.st_dev, st.st_ino)
                    if identity in visited:
                        continue
                    visited.add(identity)
                with os.scandir(directory) as it:
                    entries = list(it)
            except (ValueError, OSError) as exc:
                logger.warning("Skipping inaccessible directory %s: %s", curr_dir, exc)
                stats.locked += 1
                complete = False
                with self._state_lock:
                    self._progress.locked = stats.locked
                continue

            with self._state_lock:
                self._progress.discovered_dirs += 1
                self._progress.current_path = curr_dir
                self._progress.elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)

            for entry in entries:
                if self._cancel_event.is_set():
                    complete = False
                    break
                entry_path = normalize_path(os.path.join(curr_dir, entry.name))
                try:
                    if entry.is_symlink() or getattr(entry, 'is_junction', lambda: False)():
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        if self.config.should_ignore_dir(entry_path, entry.name):
                            continue
                        stack.append(entry_path)
                        continue
                    if not entry.is_file(follow_symlinks=False):
                        continue
                except (PermissionError, OSError) as exc:
                    logger.warning("Failed inspecting entry %s: %s", entry_path, exc)
                    stats.locked += 1
                    complete = False
                    with self._state_lock:
                        self._progress.locked = stats.locked
                    continue

                if self.config.should_ignore_file(entry.name):
                    continue

                seen_keys.add(path_key(entry_path))
                candidate_files.append(entry_path)
                with self._state_lock:
                    self._progress.discovered_files += 1
                    self._progress.current_path = entry_path
                    self._progress.elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)
        return candidate_files, complete

    def _scan_candidates(self, paths: list[str]) -> Iterator[tuple[str, dict[str, Any] | None]]:
        # Snapshots may only skip work. Any parsing, move or write goes through
        # _process_file with fresh authorization and a current database lookup.
        cfg = self.config

        def scope_key():
            return (tuple(cfg.watch_dirs), tuple(cfg.archive_dirs), cfg.data_dir,
                    cfg.db_path, cfg.models_dir, cfg.quarantine_dir)

        for start in range(0, len(paths), 256):
            if self._cancel_event.is_set():
                return
            batch = paths[start:start + 256]
            rows = self.db.scan_metadata(batch)
            key = scope_key()
            try:
                roots = cfg.authorized_roots(archive=True)
                excluded = cfg.excluded_roots()
            except (OSError, ValueError):
                roots, excluded = [], []
            for path in batch:
                row = rows.get(path)
                if row and (key != scope_key() or not any(is_subpath(path, r) for r in roots)
                            or any(is_subpath(path, r) for r in excluded)
                            or cfg.has_ignored_ancestor(path, roots)
                            or cfg.should_ignore_file(os.path.basename(path))):
                    row = None
                yield path, row

    def _parse_profile(self, path: str, size: int) -> str | None:
        ext = os.path.splitext(path)[1].lower()
        if ext not in DOCUMENT_EXTENSIONS:
            return None
        if size > self.config.max_parse_size_bytes:
            return "skipped_too_large"
        return f"{ext}:{self.config.max_extracted_chars}"

    def _still_unchanged(self, path: str, row: dict[str, Any]) -> bool:
        if (row["index_state"] in ("pending", "locked", "error")
                or row["parse_profile"] != self._parse_profile(path, row["size"])):
            return False
        try:
            # file_identity revalidates the path and rejects links on every visit.
            identity = file_identity(path)
            if (identity[2:] != (row["size"], row["mtime_ns"])
                    or row["disk_identity"] != json.dumps(identity)):
                return False
            return row["change_stamp"] == change_stamp(path, os.stat(to_os_path(path)))
        except (OSError, ValueError):
            return False

    def _process_file(self, file_path: str) -> str:
        try:
            return self._index_file(file_path)
        except OverflowError:
            logger.warning("Time or size outside SQLite signed 64-bit range: %s", file_path)
            return "error"

    def _index_file(self, file_path: str) -> str:
        try:
            norm = self.config.authorize_file(file_path, archive=True)
        except (OSError, ValueError):
            self.db.delete_file_by_path(file_path)
            return "ignored"
        os_path = to_os_path(norm)
        try:
            identity = file_identity(norm)
            st = os.stat(os_path)
            stamp = change_stamp(norm, st)
        except ValueError:
            return "error"
        except (PermissionError, OSError) as exc:
            if isinstance(exc, FileNotFoundError):
                return "removed" if self.db.delete_file_by_path(norm) else "missing"
            existing = self.db.get_file_by_path(norm)
            existing_meta: dict[str, Any] = {}
            if existing is not None:
                try:
                    existing_meta = json.loads(existing.get("metadata_json") or "{}")
                except json.JSONDecodeError:
                    existing_meta = {}
            with self.db._write_lock:
                try:
                    self.config.authorize_file(norm, archive=True)
                except (ValueError, OSError):
                    return "ignored"
                self.db.upsert_file(
                    path=norm,
                    size=existing["size"] if existing else 0,
                    mtime_ns=existing["mtime_ns"] if existing else 0,
                    ctime_ns=existing["ctime_ns"] if existing else None,
                    metadata=existing_meta,
                    index_state="locked",
                    index_error=str(exc),
                    content=None if existing is not None else "",
                    clear_hashes_if_changed=False,
                )
            return "locked"

        size = int(st.st_size)
        mtime_ns = int(st.st_mtime_ns)
        ctime_ns = int(getattr(st, "st_ctime_ns", 0)) or None
        if any(v is not None and not -(1 << 63) <= v < (1 << 63) for v in (mtime_ns, ctime_ns, size)):
            raise OverflowError
        max_bytes = self.config.max_parse_size_bytes
        max_chars = self.config.max_extracted_chars
        parse_profile = self._parse_profile(norm, size)

        existing = self.db.get_file_by_path(norm)
        if (
            existing is not None
            and (existing.get("change_stamp") == stamp or existing["path"] != norm)
            and existing["size"] == size
            and existing["mtime_ns"] == mtime_ns
            and existing.get("disk_identity") == json.dumps(identity)
            and existing.get("parse_profile") == parse_profile
            and existing["index_state"] not in ("pending", "locked", "error")
        ):
            if existing["path"] == norm:
                return "unchanged"
            # A case-only rename changes the displayed path but preserves parsed content and OCR.
            if self.db.move_file_record(existing["path"], norm, stamp=stamp):
                if self._on_file_indexed:
                    info = self.db.get_file_by_id(existing["id"])
                    if info:
                        info["has_content"] = bool(info.get("content"))
                        self._on_file_indexed(info)
                return "indexed"

        parsed = parse_file(
            norm,
            size,
            max_parse_size_bytes=max_bytes,
            max_extracted_chars=max_chars,
        )
        try:
            self.config.authorize_path(norm, archive=True)
        except (OSError, ValueError):
            self.db.delete_file_by_path(norm)
            return "ignored"
        try:
            if file_identity(norm) != identity or change_stamp(norm, os.stat(os_path)) != stamp:
                return "changed"
        except FileNotFoundError:
            return "removed" if self.db.delete_file_by_path(norm) else "missing"
        except (OSError, ValueError):
            return "error"
        with self.db._write_lock:
            try:
                self.config.authorize_file(norm, archive=True)
            except (ValueError, OSError):
                return "ignored"
            file_id = self.db.upsert_file(
                path=norm,
                size=size,
                mtime_ns=mtime_ns,
                ctime_ns=ctime_ns,
                metadata=parsed.metadata,
                index_state=parsed.index_state,
                index_error=parsed.error,
                content=parsed.content,
                clear_hashes_if_changed=True,
                disk_identity=json.dumps(identity),
                parse_profile=parse_profile,
                change_stamp=stamp,
            )
        if parsed.index_state == "locked":
            return "locked"
        if parsed.index_state == "error":
            return "error"
        if self._on_file_indexed is not None:
            try:
                self._on_file_indexed(
                    {
                        "id": file_id,
                        "path": norm,
                        "ext": os.path.splitext(norm)[1].lower(),
                        "mtime_ns": mtime_ns,
                        "index_state": parsed.index_state,
                        "metadata": parsed.metadata,
                        "has_content": bool((parsed.content or "").strip()),
                    }
                )
            except Exception as exc:
                logger.debug("on_file_indexed hook failed for %s: %s", norm, exc)
        return "indexed"

    def scan_single_file(self, path: str) -> str:
        """Index or update a single file path, or remove it if it no longer exists."""
        with self._scan_lock:
            return self._scan_single_file(path)

    def _scan_single_file(self, path: str) -> str:
        try:
            norm = self.config.authorize_path(path, archive=True)
        except (OSError, ValueError):
            return "ignored"
        filename = os.path.basename(norm)
        if self.config.should_ignore_path_ancestors(norm) or self.config.should_ignore_file(filename):
            return "ignored"
        os_path = to_os_path(norm)
        try:
            os.lstat(os_path)
        except FileNotFoundError:
            removed = self.db.delete_file_by_path(norm)
            return "removed" if removed else "missing"
        except OSError:
            return "locked"
        if os.path.isdir(os_path):
            return "ignored"
        if os.name == "nt":
            # A delayed event can still contain the old spelling after a case-only rename.
            real = normalize_path(os.path.realpath(os_path))
            if path_key(real) == path_key(norm):
                norm = real
        return self._process_file(norm)


class _DebouncedWatchHandler(FileSystemEventHandler):
    def __init__(self, watcher: DirectoryWatcher) -> None:
        super().__init__()
        self.watcher = watcher

    def on_created(self, event: FileSystemEvent) -> None:
        self.watcher.enqueue_event("dir_created" if event.is_directory else "upsert", event.src_path)

    def on_modified(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self.watcher.enqueue_event("upsert", event.src_path)

    def on_deleted(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            self.watcher.enqueue_event("dir_deleted", event.src_path)
        else:
            self.watcher.enqueue_event("delete", event.src_path)

    def on_moved(self, event: FileSystemEvent) -> None:
        dest_path = getattr(event, "dest_path", None)
        if not dest_path:
            return
        if event.is_directory:
            self.watcher.enqueue_event("dir_moved", event.src_path, dest_path)
        else:
            self.watcher.enqueue_event("move", event.src_path, dest_path)


class DirectoryWatcher:
    """Watchdog-based real-time directory monitor with debounced SQLite synchronization."""

    def __init__(self, config: AppConfig, scanner: FileScanner, db: Database) -> None:
        self.config = config
        self.scanner = scanner
        self.db = db
        self._observer: Observer | None = None
        self._worker_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._pending_lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self._want_running = False
        self._restart_pending = False
        self._pending: dict[str, tuple[float, str, str, str | None]] = {}
        self._watched_dirs: list[str] = []

    @property
    def is_running(self) -> bool:
        return self._observer is not None and self._observer.is_alive()

    @property
    def watched_dirs(self) -> list[str]:
        return list(self._watched_dirs)

    def start(self) -> None:
        with self._lifecycle_lock:
            self._want_running = True
            self._start()

    def _resume_after_stop(self, threads) -> None:
        for thread in threads:
            thread.join()
        with self._lifecycle_lock:
            self._restart_pending = False
            if self._want_running:
                self._start()

    def _start(self) -> None:
        live = [t for t in (self._worker_thread, self._observer) if t and t.is_alive()]
        if live:
            if self._stop_event.is_set() and not self._restart_pending:
                self._restart_pending = True
                threading.Thread(target=self._resume_after_stop, args=(live,), daemon=True).start()
            return
        self._stop_event.clear()
        observer = Observer()
        handler = _DebouncedWatchHandler(self)
        watched: list[str] = []

        for watch_dir in self.config.deduplicated_watch_dirs():
            os_dir = to_os_path(watch_dir)
            if (
                os.path.isdir(os_dir)
                and not self.config.is_protected_internal_path(watch_dir)
                and not self.config.is_system_path(watch_dir)
                and not self.config.should_ignore_dir(watch_dir)
            ):
                try:
                    observer.schedule(handler, os_dir, recursive=True)
                    watched.append(watch_dir)
                except OSError as exc:
                    logger.warning("Failed scheduling watchdog on %s: %s", watch_dir, exc)

        self._watched_dirs = watched
        if not watched:
            self._observer = None
            return
        self._observer = observer
        try:
            observer.start()
        except Exception as exc:
            self._observer = None
            self._watched_dirs = []
            logger.warning("Failed starting directory watcher: %s", exc)
            return

        self._worker_thread = threading.Thread(
            target=self._process_loop,
            name="file-assistant-watch-worker",
            daemon=True,
        )
        self._worker_thread.start()

    def stop(self) -> None:
        with self._lifecycle_lock:
            self._want_running = False
            self._stop()

    def _stop(self) -> None:
        self._stop_event.set()
        observer = self._observer
        if observer is not None:
            try:
                observer.stop()
                observer.join(timeout=3.0)
                if not observer.is_alive():
                    self._observer = None
            except Exception as exc:
                logger.warning("Error stopping watchdog observer: %s", exc)
        thread = self._worker_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=3.0)
            if not thread.is_alive():
                self._worker_thread = None
        with self._pending_lock:
            self._pending.clear()
        self._watched_dirs = []

    def enqueue_event(self, kind: str, src_path: str, dst_path: str | None = None) -> None:
        norm_src = normalize_path(src_path)
        norm_dst = normalize_path(dst_path) if dst_path else None
        is_directory = kind.startswith("dir_")
        if self._is_ignored(norm_src, is_directory) and (norm_dst is None or self._is_ignored(norm_dst, is_directory)):
            return
        due_at = time.monotonic() + max(0.05, self.config.watchdog_debounce_seconds)
        event_key = f"{kind}:{path_key(norm_src)}"
        if norm_dst:
            event_key += f":{path_key(norm_dst)}"
        if kind in ("upsert", "delete"):
            # Coalesce upsert/delete on the exact same path
            event_key = f"file:{path_key(norm_src)}"
        with self._pending_lock:
            if len(self._pending) >= 2048:
                self._pending.clear()
                for root in self.watched_dirs:
                    self._pending[f"reconcile:{path_key(root)}"] = (due_at, "reconcile", root, None)
                return
            self._pending[event_key] = (due_at, kind, norm_src, norm_dst)

    def _is_ignored(self, target_path: str, is_directory: bool = False) -> bool:
        if self.config.should_ignore_path_ancestors(target_path):
            return True
        if is_directory:
            return self.config.should_ignore_dir(target_path)
        filename = os.path.basename(target_path)
        return bool(filename and self.config.should_ignore_file(filename))

    def _process_loop(self) -> None:
        while not self._stop_event.is_set():
            now = time.monotonic()
            ready: list[tuple[str, str, str | None]] = []
            with self._pending_lock:
                expired_keys = [
                    k for k, (due_at, _, _, _) in self._pending.items() if due_at <= now
                ]
                for k in expired_keys:
                    _, kind, src_path, dst_path = self._pending.pop(k)
                    ready.append((kind, src_path, dst_path))

            for kind, src_path, dst_path in ready:
                if self._stop_event.is_set():
                    break
                try:
                    self._apply_event(kind, src_path, dst_path)
                except Exception as exc:
                    logger.warning(
                        "Watchdog event handling failed (%s %s -> %s): %s",
                        kind,
                        src_path,
                        dst_path,
                        exc,
                    )

            self._stop_event.wait(0.05)

    def _apply_event(self, kind: str, src_path: str, dst_path: str | None) -> None:
        if kind in ("upsert", "delete"):
            if self.scanner.scan_single_file(src_path) == "changed":
                self.enqueue_event("upsert", src_path)
        elif kind == "move" and dst_path:
            dst_ok = False
            try:
                auth_dst = self.config.authorize_path(dst_path, archive=True)
                dst_ok = (
                    not self._is_ignored(auth_dst)
                    and os.path.isfile(to_os_path(auth_dst))
                    and not os.path.lexists(to_os_path(src_path))
                )
            except (ValueError, OSError):
                auth_dst = dst_path
            if dst_ok:
                self.db.move_file_record(src_path, auth_dst)
            if path_key(src_path) != path_key(dst_path):
                self.scanner.scan_single_file(src_path)
            if not self._is_ignored(dst_path):
                self.scanner.scan_single_file(dst_path)
        elif kind in ("dir_created", "dir_deleted", "dir_moved"):
            with self.scanner._scan_lock:
                if kind == "dir_moved" and dst_path and not self._is_ignored(dst_path, is_directory=True):
                    try:
                        auth_src = self.config.authorize_path(src_path)
                        auth_dst = self.config.authorize_path(dst_path)
                        if (
                            os.path.isdir(to_os_path(auth_dst))
                            and not os.path.lexists(to_os_path(auth_src))
                        ):
                            self.db.move_dir_records(auth_src, auth_dst)
                    except (ValueError, OSError):
                        pass
                for path in (src_path, dst_path):
                    if path is None or self._is_ignored(path, is_directory=True):
                        continue
                    try:
                        path = self.config.authorize_path(path)
                    except (ValueError, OSError):
                        continue
                    try:
                        info = os.lstat(to_os_path(path))
                    except FileNotFoundError:
                        self.db.delete_files_not_in(path, set())
                        continue
                    except OSError:
                        continue
                    if stat.S_ISDIR(info.st_mode):
                        self.scanner.scan_paths([path], source="watcher")
                    else:
                        self.db.delete_files_not_in(path, {path_key(path)})
                        self.scanner.scan_single_file(path)
        elif kind == "reconcile":
            self.scanner.scan_paths([src_path], source="watcher")
