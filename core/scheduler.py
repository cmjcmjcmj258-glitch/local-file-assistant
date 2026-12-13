from __future__ import annotations

from contextlib import contextmanager
from functools import cache
import hashlib
import os
import json
import logging
import threading
import time
from typing import Any

import psutil

from ai.embedder import LocalEmbedder
from ai.ocr import OfflineOCREngine, OCRResult
from core.config import AppConfig
from core.db import Database
from core.path_utils import change_stamp, file_digest, file_identity, to_os_path
from core.parsers import (
    DOCX_EXTENSIONS,
    IMAGE_EXTENSIONS,
    PDF_EXTENSIONS,
    PRESENTATION_EXTENSIONS,
    SPREADSHEET_EXTENSIONS,
    TEXT_EXTENSIONS,
)

logger = logging.getLogger(__name__)

_TEXT_LIKE_EXTS = (
    TEXT_EXTENSIONS | PDF_EXTENSIONS | DOCX_EXTENSIONS | SPREADSHEET_EXTENSIONS | PRESENTATION_EXTENSIONS
)
_PASSAGE_EXTS = {".txt", ".md"} | PDF_EXTENSIONS | DOCX_EXTENSIONS | PRESENTATION_EXTENSIONS


class BackgroundAIScheduler:
    """Low-priority background queue that pauses above 60% CPU or in Do-Not-Disturb mode."""

    def __init__(
        self,
        config: AppConfig,
        db: Database,
        ocr: OfflineOCREngine,
        embedder: LocalEmbedder,
    ) -> None:
        self.config = config
        self.db = db
        self.ocr = ocr
        self.embedder = embedder

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._state_lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self._state: str = "stopped"
        self._last_cpu_percent: float = 0.0
        self._processed_count: int = 0
        self._batch_cap = 4
        self._low_memory = False
        self._searches = 0
        self._resume_after = 0.0
        self._task_order = ("text_embed", "image_embed", "ocr", "text_passage")
        self._current_task: dict[str, Any] | None = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        with self._lifecycle_lock:
            self._start()

    def _start(self) -> None:
        if self.is_running:
            # Re-enable the existing worker if it is still finishing a task after stop().
            self._stop_event.clear()
            return
        recovered = self.db.reset_interrupted_ai_tasks()
        if recovered:
            logger.info("Recovered %d interrupted AI tasks back to pending", recovered)
        self._stop_event.clear()
        with self._state_lock:
            self._state = "idle"
        # Prime psutil CPU baseline once
        try:
            psutil.cpu_percent(interval=None)
        except Exception:
            pass
        self._thread = threading.Thread(
            target=self._run_loop,
            name="file-assistant-ai-scheduler",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        with self._lifecycle_lock:
            self._stop_event.set()
            thread = self._thread
            if thread is None:
                self._finish_stop()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=3.0)

    def _finish_stop(self) -> None:
        try:
            self.db.reset_interrupted_ai_tasks()
        except Exception as exc:
            logger.warning("Could not return interrupted tasks to the queue: %s", exc)
        self._thread = None
        with self._state_lock:
            self._state = "stopped"

    def set_dnd(self, enabled: bool) -> None:
        self.config.do_not_disturb = bool(enabled)
        with self._state_lock:
            if enabled and self._state != "stopped":
                self._state = "paused_dnd"
            elif not enabled and self._state == "paused_dnd":
                self._state = "processing" if self._current_task else "idle"

    def enqueue_for_file(self, file_info: dict[str, Any], *, connection=None, readiness=None) -> int:
        if file_info.get("index_state") != "indexed":
            return 0
        file_id = int(file_info["id"])
        ext = str(file_info.get("ext") or "").lower()
        mtime_ns = int(file_info.get("mtime_ns") or 0)
        metadata = file_info.get("metadata") or {}
        has_content = bool(file_info.get("has_content"))
        count = 0
        ocr_ready, text_ready, image_ready = readiness or (
            self.ocr.is_ready, self.embedder.is_text_ready, self.embedder.is_clip_image_ready,
        )

        if ext in IMAGE_EXTENSIONS:
            if ocr_ready():
                count += self.db.enqueue_ai_task(
                    file_id=file_id,
                    task_type="ocr",
                    file_mtime_ns=mtime_ns,
                    priority=5,
                    connection=connection,
                )
            if has_content and self.db.vec_available and text_ready():
                count += self.db.enqueue_ai_task(
                    file_id=file_id,
                    task_type="text_embed",
                    file_mtime_ns=mtime_ns,
                    priority=9,
                    connection=connection,
                )
            if self.db.vec_available and image_ready():
                count += self.db.enqueue_ai_task(
                    file_id=file_id,
                    task_type="image_embed",
                    file_mtime_ns=mtime_ns,
                    priority=10,
                    connection=connection,
                )
        elif ext in PDF_EXTENSIONS:
            if metadata.get("needs_ocr") and ocr_ready():
                count += self.db.enqueue_ai_task(
                    file_id=file_id,
                    task_type="ocr",
                    file_mtime_ns=mtime_ns,
                    priority=6,
                    connection=connection,
                )
            if self.db.vec_available and text_ready():
                count += self.db.enqueue_ai_task(
                    file_id=file_id,
                    task_type="text_embed",
                    file_mtime_ns=mtime_ns,
                    priority=8,
                    connection=connection,
                )
        elif ext in _TEXT_LIKE_EXTS:
            if self.db.vec_available and text_ready():
                count += self.db.enqueue_ai_task(
                    file_id=file_id,
                    task_type="text_embed",
                    file_mtime_ns=mtime_ns,
                    priority=8,
                    connection=connection,
                )
        return count

    def enqueue_all_indexed(self) -> int:
        # Resolve model paths once per sweep, not once per indexed file.
        readiness = tuple(cache(check) for check in (
            self.ocr.is_ready, self.embedder.is_text_ready, self.embedder.is_clip_image_ready,
        ))
        rows = self.db.get_files_for_ai_enqueue(content_exts=IMAGE_EXTENSIONS)
        total = 0
        with self.db.write_tx() as conn:
            for row in rows:
                total += self.enqueue_for_file(row, connection=conn, readiness=readiness)
        return total + self.enqueue_passages(retry=True)

    def enqueue_passages(self, *, retry: bool = False) -> int:
        if not self.db.vec_available or not self.embedder.is_text_ready():
            return 0
        return self.db.enqueue_missing_passages(_PASSAGE_EXTS, retry=retry)

    def _sample_cpu_percent(self) -> float:
        try:
            cpu = float(psutil.cpu_percent(interval=0.05))
        except Exception:
            cpu = 0.0
        with self._state_lock:
            self._last_cpu_percent = cpu
        return cpu

    @contextmanager
    def foreground_search(self):
        with self._state_lock:
            self._searches += 1
        try:
            yield
        finally:
            with self._state_lock:
                self._searches -= 1
                self._resume_after = time.monotonic() + 0.35

    def _yield_to_search(self) -> bool:
        with self._state_lock:
            return self._searches > 0 or time.monotonic() < self._resume_after

    def _cooldown(self, elapsed: float) -> float:
        # Longer jobs get more recovery time; never block shutdown on a sleep.
        if self.config.scheduler_mode == "eco":
            return min(3.0, 0.2 + elapsed)
        if self.config.scheduler_mode == "fast":
            return 0.0
        return min(1.0, 0.05 + elapsed * 0.25)

    def memory_pressure(self) -> bool:
        try:
            memory = psutil.virtual_memory()
        except (OSError, psutil.Error):
            return False
        # Leave headroom for a model session, with hysteresis to avoid reload loops.
        with self._state_lock:
            threshold = max(768 * 2**20, min(memory.total // 12, 2 * 2**30))
            if self._low_memory:
                threshold += 512 * 2**20
            self._low_memory = memory.available < threshold
            return self._low_memory

    def reap_models(self):
        if self.memory_pressure():
            if not self._yield_to_search():
                self.ocr.unload(wait=False)
                self.embedder.unload_all(wait=False)
        else:
            self.ocr.unload_if_idle()
            self.embedder.unload_if_idle()

    def process_one_batch(self) -> dict[str, Any]:
        """Run one resource-gated batch step; returns status & processed count."""
        if self.config.do_not_disturb:
            with self._state_lock:
                self._state = "paused_dnd"
            return {"status": "paused_dnd", "processed": 0}

        if self._yield_to_search():
            return {"status": "yielding", "processed": 0}
        if self.memory_pressure():
            with self._state_lock:
                self._state = "paused_memory"
            return {"status": "paused_memory", "processed": 0}
        cpu = self._sample_cpu_percent()
        if cpu > self.config.scheduler_cpu_threshold_percent:
            with self._state_lock:
                self._state = "paused_high_cpu"
            return {"status": "paused_high_cpu", "cpu_percent": cpu, "processed": 0}

        processed = 0
        budget = max(1, self.config.scheduler_batch_size)
        while processed < budget:
            if self._stop_event.is_set() or self.config.do_not_disturb:
                break
            if self._yield_to_search():
                break
            if processed:
                if self.memory_pressure():
                    break
                cpu = self._sample_cpu_percent()
            if cpu > self.config.scheduler_cpu_threshold_percent:
                break
            pressure = cpu / max(1, self.config.scheduler_cpu_threshold_percent)
            mode_cap = {"eco": 2, "balanced": 4, "fast": 8}[self.config.scheduler_mode]
            width = min(budget - processed, self._batch_cap, mode_cap,
                        1 if pressure >= .8 else 2 if pressure >= .6 else 8)
            if not self.db.vec_available or not self.embedder.is_text_ready():
                width = 1
            tasks = self.db.claim_pending_ai_tasks(limit=width, task_order=self._task_order)
            if not tasks:
                break
            task = tasks[0]
            if self._stop_event.is_set() or self.config.do_not_disturb or self._yield_to_search():
                for claimed in tasks:
                    self.db.finish_ai_claim(claimed, status="pending")
                break
            with self._state_lock:
                self._state = "processing"
            # Continue after the family actually claimed, even across single-task batches.
            next_pos = self._task_order.index(task["task_type"]) + 1
            self._task_order = self._task_order[next_pos:] + self._task_order[:next_pos]
            started = time.monotonic()
            if task["task_type"] in ("text_embed", "text_passage"):
                with self._state_lock:
                    self._current_task = {key: task[key] for key in ("id", "task_type", "filename", "path")}
                try:
                    if len(tasks) == 1:
                        self._execute_task(task)
                    else:
                        self._execute_text_tasks(tasks)
                finally:
                    with self._state_lock:
                        self._current_task = None
                elapsed = time.monotonic() - started
                if elapsed > .75 or pressure >= .8:
                    self._batch_cap = max(1, width // 2)
                elif elapsed < .35 and pressure < .6:
                    self._batch_cap = min(8, self._batch_cap + 1)
            else:
                self._execute_task(task)
            processed += len(tasks)
            with self._state_lock:
                self._processed_count += len(tasks)
            self._stop_event.wait(self._cooldown(time.monotonic() - started))
        if not processed:
            with self._state_lock:
                self._state = "paused_dnd" if self.config.do_not_disturb else "idle"
        return {"status": "processed" if processed else self._state, "processed": processed}

    def _execute_text_tasks(self, tasks):
        prepared = []
        missing = {}
        vectors = {}
        for task in tasks:
            try:
                self.config.authorize_path(task["path"], archive=True)
                if not self.db.vec_available or not self.embedder.is_text_ready():
                    self.db.finish_ai_claim(task, status="skipped", error_message="Model unavailable")
                    continue
                body = task.get("fts_content") or ""
                absolute = None
                if task["task_type"] == "text_passage":
                    offset = task["resume_at"]
                    window = self.embedder.passage_window(body, 0) if offset is not None else None
                    if window is None or (task["ordinal"] == 1 and window[2] is None):
                        self.db.finish_ai_claim(task)
                        continue
                    start, end, resume = window
                    absolute = (offset + start, offset + end, offset + resume if resume is not None else None)
                    text = body[start:end].strip()
                else:
                    text = f"{task['filename']}\n{body}".strip()
                digest = hashlib.sha256(text.encode("utf-8")).digest()
                if digest not in vectors:
                    lookup = self.db.passage_embedding if absolute else self.db.reusable_text_embedding
                    vectors[digest] = lookup(digest)
                    if vectors[digest] is None:
                        missing[digest] = text
                prepared.append((task, absolute, digest))
            except Exception as exc:
                self.db.finish_ai_claim(task, status="failed", error_message=str(exc))

        if self._stop_event.is_set() or self.config.do_not_disturb or self._yield_to_search():
            for task, _, _ in prepared:
                self.db.finish_ai_claim(task, status="pending")
            return
        if missing:
            try:
                texts = list(missing.values())
                if len(texts) > 1 and hasattr(self.embedder, "encode_text_batch"):
                    results = self.embedder.encode_text_batch(texts)
                else:
                    results = [self.embedder.encode_text(t) for t in texts]
                vectors.update(zip(missing, results, strict=True))
            except Exception:
                logger.exception("Text batch failed")

        for task, absolute, digest in prepared:
            try:
                vector = vectors[digest]
                if vector is None:
                    raise ValueError("Text encoding returned no vector")
                if task.get("disk_identity") and json.dumps(file_identity(task["path"])) != task["disk_identity"]:
                    self.db.finish_ai_claim(task, status="skipped", error_message="Source changed")
                    continue

                def apply(conn):
                    if absolute:
                        self.db.save_passage(conn, task, absolute, digest, vector)
                        return
                    file_id = task["file_id"]
                    self.db.upsert_text_embedding(file_id, vector, connection=conn)
                    conn.execute("INSERT INTO text_embedding_inputs(task_id, digest) VALUES (?, ?)",
                                 (task["id"], digest))
                    if task["ext"] in _PASSAGE_EXTS and len(task.get("fts_content") or "") > 384:
                        self.db.enqueue_ai_task(file_id=file_id, task_type="text_passage",
                                                file_mtime_ns=task["current_mtime_ns"], connection=conn)

                status = "pending" if absolute and absolute[2] is not None else "completed"
                self.db.finish_ai_claim(task, status=status, apply=apply)
            except Exception as exc:
                self.db.finish_ai_claim(task, status="failed", error_message=str(exc))

    def _media_profile(self, kind: str, pdf: bool) -> str:
        if kind == "ocr":
            fields = ("ocr_det_model_path", "ocr_rec_model_path", "ocr_cls_model_path")
            profile = [1, "pdf" if pdf else "image"]
        else:
            fields = ("clip_image_model_path",)
            profile = [1, self.config.clip_embedding_dim]
        for field in fields:
            path = self.config.model_path(field)
            profile.append((path, file_identity(path), change_stamp(path, os.stat(to_os_path(path))))
                           if path else None)
        return hashlib.sha256(json.dumps(profile).encode()).hexdigest()

    def _execute_task(self, task: dict[str, Any]) -> None:
        if task["task_type"] in ("text_embed", "text_passage"):
            self._execute_text_tasks([task])
            return
        file_id = task["file_id"]
        task_type = task["task_type"]
        path = task["path"]
        with self._state_lock:
            self._current_task = {
                "id": task["id"],
                "task_type": task_type,
                "filename": task.get("filename") or "",
                "path": path,
            }

        try:
            self.config.authorize_path(path, archive=True)
            ready = ((task_type == "ocr" and self.ocr.is_ready()) or
                     (task_type == "image_embed" and self.db.vec_available and self.embedder.is_clip_image_ready()))
            if not ready:
                self.db.finish_ai_claim(task, status="skipped", error_message="Model unavailable")
                return

            pdf = str(task.get("ext") or "").lower() in PDF_EXTENSIONS
            profile = self._media_profile(task_type, pdf)
            identity = file_identity(path)
            stamp = change_stamp(path, os.stat(to_os_path(path)))
            if ((task.get("disk_identity") and json.dumps(identity) != task["disk_identity"])
                    or (task.get("change_stamp") and stamp != task["change_stamp"])):
                self.db.finish_ai_claim(task, status="skipped", error_message="Source changed")
                return
            digest = None
            if task.get("disk_identity") and task.get("change_stamp"):
                digest = self.db.media_digest(file_id, task["file_revision"])
            if digest is None:
                digest = file_digest(path, identity)
            cached = self.db.reusable_media(digest, profile, task_type)
            if task_type == "ocr":
                if cached is not None:
                    result = OCRResult.model_validate_json(cached)
                else:
                    result = self.ocr.extract_pdf_text(path) if pdf else self.ocr.extract_text(path)
                if result.skipped_reason:
                    status = "pending" if result.skipped_reason == "paused_dnd" else "skipped"
                    self.db.finish_ai_claim(task, status=status, error_message=result.skipped_reason)
                    return

                def apply(conn):
                    self.db.update_file_ocr_content(file_id, result.text, {
                        "ocr_line_count": result.line_count,
                        "ocr_avg_confidence": result.avg_confidence,
                    }, connection=conn)
                    if result.text.strip() and self.db.vec_available and self.embedder.is_text_ready():
                        self.db.enqueue_ai_task(file_id=file_id, task_type="text_embed",
                                                file_mtime_ns=task["current_mtime_ns"], priority=9,
                                                connection=conn)
            else:
                vector = cached if cached is not None else self.embedder.encode_image(path)
                if vector is None:
                    raise ValueError("Image encoding returned no vector")

                def apply(conn):
                    self.db.upsert_image_embedding(file_id, vector, connection=conn)

            def publish(conn):
                apply(conn)
                conn.execute("""INSERT OR REPLACE INTO media_inputs(task_id,digest,profile,ocr_result)
                                VALUES(?,?,?,?)""",
                             (task["id"], digest, profile,
                              result.model_dump_json() if task_type == "ocr" else None))

            if file_identity(path) != identity or change_stamp(path, os.stat(to_os_path(path))) != stamp:
                self.db.finish_ai_claim(task, status="skipped", error_message="Source changed")
                return
            self.db.finish_ai_claim(task, apply=publish)
        except Exception as exc:
            logger.warning("AI task %s (%s) failed: %s", task["id"], task_type, exc)
            self.db.finish_ai_claim(task, status="failed", error_message=f"{type(exc).__name__}: {exc}")
        finally:
            with self._state_lock:
                self._current_task = None

    def _run_loop(self) -> None:
        if os.name == "nt":
            # Only lower this worker's priority. UI and search retain normal priority.
            import ctypes
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.GetCurrentThread.restype = ctypes.c_void_p
            kernel.SetThreadPriority.argtypes = (ctypes.c_void_p, ctypes.c_int)
            if not kernel.SetThreadPriority(kernel.GetCurrentThread(), -1):  # BELOW_NORMAL
                logger.warning("Unable to lower AI worker priority: %s", ctypes.get_last_error())
        while True:
            with self._lifecycle_lock:
                if self._stop_event.is_set():
                    self._finish_stop()
                    return
            try:
                res = self.process_one_batch()
                if res["status"] == "idle" and not self._yield_to_search() and self.db.index_pending_han():
                    self._stop_event.wait(0.05)
                    continue
                if res["status"] in ("paused_dnd", "paused_high_cpu", "paused_memory", "idle"):
                    self._stop_event.wait(max(0.2, self.config.scheduler_idle_sleep_seconds))
                else:
                    # Brief yield between small batches to keep desktop snappy
                    self._stop_event.wait(0.05)
            except Exception as exc:
                logger.warning("BackgroundAIScheduler loop error: %s", exc)
                self._stop_event.wait(1.0)

    def status(self) -> dict[str, Any]:
        with self._state_lock:
            state = self._state
            last_cpu = self._last_cpu_percent
            processed = self._processed_count
            current_task = dict(self._current_task) if self._current_task is not None else None
        queue = dict(self.db.get_ai_queue_stats())
        total = sum(int(v) for v in queue.values())
        finished = int(queue.get("completed", 0)) + int(queue.get("skipped", 0)) + int(queue.get("failed", 0))
        queue["total"] = total
        queue["finished"] = finished
        queue["percent"] = round((finished / total) * 100.0, 1) if total > 0 else 100.0
        return {
            "enabled": self.config.scheduler_enabled,
            "running": self.is_running,
            "state": state,
            "do_not_disturb": self.config.do_not_disturb,
            "cpu_percent": round(last_cpu, 1),
            "cpu_threshold_percent": self.config.scheduler_cpu_threshold_percent,
            "processed_since_start": processed,
            "current_task": current_task,
            "queue": queue,
        }
