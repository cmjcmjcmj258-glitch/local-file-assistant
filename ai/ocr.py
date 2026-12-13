from __future__ import annotations

import gc
import importlib.util
import logging
import math
import os
import threading
import time
from typing import Any

import numpy as np
from PIL import Image, ImageOps
from pydantic import BaseModel

from core.config import AppConfig
from core.offline import configure_offline
from core.parsers import check_image_budget
from core.path_utils import checked_path, to_os_path

logger = logging.getLogger(__name__)


class OCRResult(BaseModel):
    text: str = ""
    line_count: int = 0
    avg_confidence: float | None = None
    skipped_reason: str | None = None


class OfflineOCREngine:
    """Lazy-loading, idle-unloading offline OCR wrapper around rapidocr-onnxruntime."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._lock = threading.RLock()
        self._engine: Any = None
        self._engine_threads = 1
        self._last_used_at: float | None = None
        self._last_error: str | None = None

    @staticmethod
    def dependency_available() -> bool:
        return importlib.util.find_spec("rapidocr_onnxruntime") is not None

    def is_ready(self) -> bool:
        return bool(self.config.ocr_enabled and self.dependency_available() and self._models_configured())

    def _models_configured(self) -> bool:
        return all(self.config.local_model_file(f"ocr_{kind}_model_path")
                   for kind in ("det", "rec", "cls"))

    def extract_text(self, image_path: str) -> OCRResult:
        if not self.config.ocr_enabled:
            return OCRResult(skipped_reason="ocr_disabled")
        if not self.dependency_available():
            return OCRResult(skipped_reason="missing_dependency")

        with self._lock:
            os_path = to_os_path(checked_path(image_path))
            if not os.path.exists(os_path):
                return OCRResult(skipped_reason="file_missing")

            with Image.open(os_path) as img:
                try:
                    check_image_budget(img)
                except ValueError:
                    return OCRResult(skipped_reason="image_budget_exceeded")
                if max(img.size) <= 48:
                    return OCRResult(skipped_reason="tiny_image")
                engine = self._ensure_loaded()
                if engine is None:
                    return OCRResult(skipped_reason=self._last_error or "load_failed")
                # Bound the RGB buffer before copying and EXIF rotation.
                img.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
                transposed = ImageOps.exif_transpose(img)
                try:
                    with transposed.convert("RGB") as rgb:
                        rgb_arr = np.asarray(rgb)
                finally:
                    if transposed is not img:
                        transposed.close()

            raw_result, _elapse = engine(rgb_arr)
            self._last_used_at = time.monotonic()

        return self._format_ocr_result(raw_result)

    def extract_pdf_text(self, pdf_path: str, *, max_pages: int = 20) -> OCRResult:
        """Render scanned PDF pages offline via PyMuPDF and run RapidOCR."""
        if not self.config.ocr_enabled:
            return OCRResult(skipped_reason="ocr_disabled")
        if not self.dependency_available():
            return OCRResult(skipped_reason="missing_dependency")

        import pymupdf

        all_lines: list[str] = []
        all_scores: list[float] = []
        with self._lock:
            engine = self._ensure_loaded()
            if engine is None:
                return OCRResult(skipped_reason=self._last_error or "load_failed")

            os_path = to_os_path(checked_path(pdf_path))
            if not os.path.exists(os_path):
                return OCRResult(skipped_reason="file_missing")

            with pymupdf.open(os_path) as doc:
                if getattr(doc, "needs_pass", False):
                    return OCRResult(skipped_reason="pdf_encrypted")
                for idx, page in enumerate(doc):
                    if self.config.do_not_disturb:
                        # Never commit partially recognized pages as a complete document.
                        return OCRResult(skipped_reason="paused_dnd")
                    if idx >= max_pages:
                        break
                    width, height = page.rect.width, page.rect.height
                    if (not math.isfinite(width * height) or min(width, height) <= 0
                            or max(width, height) > 32 * min(width, height)):
                        raise ValueError("Unsupported PDF page dimensions")
                    scale = min(150 / 72, 1600 / max(width, height))
                    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale))
                    with Image.frombytes("RGB", [pix.width, pix.height], pix.samples) as page_img:
                        check_image_budget(page_img)
                        arr = np.asarray(page_img)
                    raw_result, _elapse = engine(arr)
                    self._last_used_at = time.monotonic()
                    if not raw_result:
                        continue
                    for item in raw_result:
                        if not isinstance(item, (list, tuple)) or len(item) < 2:
                            continue
                        txt = str(item[1]).strip()
                        if txt:
                            all_lines.append(txt)
                        if len(item) >= 3:
                            try:
                                all_scores.append(float(item[2]))
                            except (TypeError, ValueError):
                                pass

        avg_conf = round(sum(all_scores) / len(all_scores), 4) if all_scores else None
        return OCRResult(
            text="\n".join(all_lines),
            line_count=len(all_lines),
            avg_confidence=avg_conf,
        )

    @staticmethod
    def _format_ocr_result(raw_result: Any) -> OCRResult:
        if not raw_result:
            return OCRResult(text="", line_count=0, avg_confidence=None)

        lines: list[str] = []
        scores: list[float] = []
        for item in raw_result:
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            txt = str(item[1]).strip()
            if txt:
                lines.append(txt)
            if len(item) >= 3:
                try:
                    scores.append(float(item[2]))
                except (TypeError, ValueError):
                    pass

        avg_conf = round(sum(scores) / len(scores), 4) if scores else None
        return OCRResult(
            text="\n".join(lines),
            line_count=len(lines),
            avg_confidence=avg_conf,
        )

    def _ensure_loaded(self) -> Any:
        threads = 2 if self.config.scheduler_mode == "fast" else 1
        if self._engine is not None:
            if self._engine_threads == threads:
                return self._engine
            self._release()
        try:
            kwargs = {}
            for kind in ("det", "rec", "cls"):
                path = self.config.local_model_file(f"ocr_{kind}_model_path")
                if not path:
                    raise ValueError(f"Configure a local OCR {kind} model before inference")
                kwargs[f"{kind}_model_path"] = to_os_path(checked_path(path))

            configure_offline()
            import onnxruntime as ort
            ort.disable_telemetry_events()
            from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-untyped]

            import cv2

            # RapidOCR defaults to enlarging the short edge (even on narrow banners).
            cv2.setNumThreads(1)
            self._engine = RapidOCR(**kwargs, intra_op_num_threads=threads, inter_op_num_threads=1,
                                    det_limit_type="max", max_side_len=1600)
            self._engine_threads = threads
            self._last_used_at = time.monotonic()
            self._last_error = None
            return self._engine
        except Exception as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            logger.warning("Failed initializing RapidOCR: %s", exc)
            return None

    def unload_if_idle(self) -> bool:
        with self._lock:
            if self._engine is None or self._last_used_at is None:
                return False
            idle_sec = time.monotonic() - self._last_used_at
            if idle_sec >= max(5, self.config.embedder_idle_unload_seconds):
                self.unload()
                return True
            return False

    def _release(self) -> bool:
        if self._engine is None:
            return False
        self._engine = None
        self._last_used_at = None
        gc.collect()
        return True

    def unload(self, *, wait: bool = True) -> bool:
        """Release the engine. With wait=False, skip when inference holds the lock."""
        if wait:
            with self._lock:
                return self._release()
        if not self._lock.acquire(blocking=False):
            logger.debug("OCR unload skipped: inference in progress")
            return False
        try:
            return self._release()
        finally:
            self._lock.release()

    def status(self) -> dict[str, Any]:
        loaded, last_used = self._engine is not None, self._last_used_at
        # Read telemetry only. Never wait for inference or run a model from this snapshot.
        if not self.config.ocr_enabled:
            state = "disabled"
            detail = "OCR 已禁用"
        elif not self.dependency_available():
            state = "missing_dependency"
            detail = "未安装 rapidocr-onnxruntime（当前环境保持优雅降级）"
        elif not self._models_configured():
            state = "unconfigured"
            detail = "请配置三个本地 OCR 模型文件"
        elif loaded:
            state = "loaded"
            detail = "RapidOCR 已加载"
        else:
            state = "unloaded"
            detail = "按需懒加载待命"

        remaining: int | None = None
        if loaded and last_used is not None:
            elapsed = time.monotonic() - last_used
            remaining = max(0, int(self.config.embedder_idle_unload_seconds - elapsed))

        return {
            "state": state,
            "detail": detail,
            "last_error": self._last_error,
            "idle_seconds_remaining": remaining,
        }
