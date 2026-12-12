from __future__ import annotations

from functools import cache
import json
import logging
import threading
import time
from typing import Any

import psutil

from ai.embedder import LocalEmbedder
from ai.ocr import OfflineOCREngine
from core.config import AppConfig
from core.db import Database
from core.path_utils import file_identity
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
        if enabled:
            with self._state_lock:
                if self._state != "stopped":
                    self._state = "paused_dnd"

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
        rows = self.db.get_files_for_ai_enqueue()
        total = 0
        with self.db.write_tx() as conn:
            for row in rows:
                total += self.enqueue_for_file(row, connection=conn, readiness=readiness)
        return total

    def _sample_cpu_percent(self) -> float:
        try:
            cpu = float(psutil.cpu_percent(interval=0.05))
        except Exception:
            cpu = 0.0
        with self._state_lock:
            self._last_cpu_percent = cpu
        return cpu

    def process_one_batch(self) -> dict[str, Any]:
        """Run one resource-gated batch step; returns status & processed count."""
        if self.config.do_not_disturb:
            with self._state_lock:
                self._state = "paused_dnd"
            return {"status": "paused_dnd", "processed": 0}

        cpu = self._sample_cpu_percent()
        if cpu > self.config.scheduler_cpu_threshold_percent:
            with self._state_lock:
                self._state = "paused_high_cpu"
            return {"status": "paused_high_cpu", "cpu_percent": cpu, "processed": 0}

        processed = 0
        for _ in range(max(1, self.config.scheduler_batch_size)):
            if self._stop_event.is_set() or self.config.do_not_disturb:
                break
            if processed and self._sample_cpu_percent() > self.config.scheduler_cpu_threshold_percent:
                break
            tasks = self.db.claim_pending_ai_tasks(limit=1)
            if not tasks:
                break
            task = tasks[0]
            if self._stop_event.is_set() or self.config.do_not_disturb:
                self.db.finish_ai_claim(task, status="pending")
                break
            with self._state_lock:
                self._state = "processing"
            self._execute_task(task)
            processed += 1
            with self._state_lock:
                self._processed_count += 1
        if not processed:
            with self._state_lock:
                self._state = "paused_dnd" if self.config.do_not_disturb else "idle"
        return {"status": "processed" if processed else self._state, "processed": processed}

    def _execute_task(self, task: dict[str, Any]) -> None:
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
            if task_type == "ocr" and self.ocr.is_ready():
                ext = str(task.get("ext") or "").lower()
                result = self.ocr.extract_pdf_text(path) if ext in PDF_EXTENSIONS else self.ocr.extract_text(path)
                if result.skipped_reason:
                    self.db.finish_ai_claim(task, status="skipped", error_message=result.skipped_reason)
                    return

                def apply(conn):
                    self.db.update_file_ocr_content(file_id, result.text, {
                        "ocr_line_count": result.line_count,
                        "ocr_avg_confidence": result.avg_confidence,
                    }, connection=conn)
                    if result.text.strip() and self.db.vec_available and self.embedder.is_text_ready():
                        self.db.enqueue_ai_task(file_id=file_id, task_type="text_embed",
                                                file_mtime_ns=task["current_mtime_ns"], priority=9,
                                                force=True, connection=conn)
            elif task_type == "text_embed" and self.db.vec_available and self.embedder.is_text_ready():
                text = f"{task['filename']}\n{task.get('fts_content') or ''}".strip()
                vector = self.embedder.encode_text(text)
                if vector is None:
                    raise ValueError("Text encoding returned no vector")

                def apply(conn):
                    self.db.upsert_text_embedding(file_id, vector, connection=conn)
            elif task_type == "image_embed" and self.db.vec_available and self.embedder.is_clip_image_ready():
                vector = self.embedder.encode_image(path)
                if vector is None:
                    raise ValueError("Image encoding returned no vector")

                def apply(conn):
                    self.db.upsert_image_embedding(file_id, vector, connection=conn)
            else:
                self.db.finish_ai_claim(task, status="skipped", error_message="Model unavailable")
                return

            if task.get("disk_identity") and json.dumps(file_identity(path)) != task["disk_identity"]:
                self.db.finish_ai_claim(task, status="skipped", error_message="Source changed")
                return
            self.db.finish_ai_claim(task, apply=apply)
        except Exception as exc:
            logger.warning("AI task %s (%s) failed: %s", task["id"], task_type, exc)
            self.db.finish_ai_claim(task, status="failed", error_message=f"{type(exc).__name__}: {exc}")
        finally:
            with self._state_lock:
                self._current_task = None

    def _run_loop(self) -> None:
        while True:
            with self._lifecycle_lock:
                if self._stop_event.is_set():
                    self._finish_stop()
                    return
            try:
                res = self.process_one_batch()
                if res["status"] in ("paused_dnd", "paused_high_cpu", "idle"):
                    self._stop_event.wait(max(0.2, self.config.scheduler_idle_sleep_seconds))
                else:
                    # Brief yield between small batches to keep desktop snappy
                    time.sleep(0.05)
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
