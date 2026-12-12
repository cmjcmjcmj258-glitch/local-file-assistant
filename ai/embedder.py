from __future__ import annotations

import gc
import importlib.util
import logging
import threading
import time
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from core.config import AppConfig
from core.offline import configure_offline
from core.parsers import check_image_budget
from core.path_utils import checked_path, to_os_path

logger = logging.getLogger(__name__)

_CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
_CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr


def _pool_text_output(outputs: list[np.ndarray], attention_mask: np.ndarray, *, mode: str = "text") -> np.ndarray:
    """Extract normalized 1D embedding from ONNX text model outputs."""
    for out in outputs:
        arr = np.asarray(out, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[0] == 1:
            return _l2_normalize(arr[0])

    first = np.asarray(outputs[0], dtype=np.float32)
    if first.ndim == 2:
        return _l2_normalize(first[0])
    if first.ndim == 3:
        if mode == "clip":
            eos_idx = max(0, min(first.shape[1] - 1, int(np.sum(attention_mask)) - 1))
            return _l2_normalize(first[0, eos_idx])
        # Mean pooling masked by attention_mask (supports BGE / BERT ONNX exports)
        mask = attention_mask.astype(np.float32)[..., None]
        summed = np.sum(first * mask, axis=1)
        denom = np.clip(np.sum(mask, axis=1), 1e-9, None)
        return _l2_normalize((summed / denom)[0])
    return _l2_normalize(first.reshape(-1))


def _preprocess_clip_image(image_path: str, image_size: int = 224) -> np.ndarray:
    with Image.open(to_os_path(checked_path(image_path))) as img:
        check_image_budget(img)
        transposed = ImageOps.exif_transpose(img)
        rgb = None
        resized = None
        cropped = None
        try:
            rgb = transposed.convert("RGB")
            w, h = rgb.size
            scale = image_size / min(w, h)
            new_w, new_h = max(image_size, int(round(w * scale))), max(image_size, int(round(h * scale)))
            resized = rgb.resize((new_w, new_h), Image.Resampling.BICUBIC)
            left = (new_w - image_size) // 2
            top = (new_h - image_size) // 2
            cropped = resized.crop((left, top, left + image_size, top + image_size))
            arr = np.asarray(cropped, dtype=np.float32) / 255.0
        finally:
            for obj in (cropped, resized, rgb):
                if obj is not None:
                    try:
                        obj.close()
                    except Exception:
                        pass
            if transposed is not img:
                try:
                    transposed.close()
                except Exception:
                    pass
    arr = (arr - _CLIP_MEAN) / _CLIP_STD
    # HWC -> NCHW
    arr = np.transpose(arr, (2, 0, 1))[None, ...]
    return arr.astype(np.float32)


class LocalEmbedder:
    """ONNXRuntime-based text & multimodal CLIP embedder with lazy load and idle unload."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._lock = threading.RLock()
        self._text_session: Any = None
        self._text_tokenizer: Any = None
        self._clip_text_session: Any = None
        self._clip_image_session: Any = None
        self._clip_tokenizer: Any = None

        self._last_used_text: float | None = None
        self._last_used_clip_text: float | None = None
        self._last_used_clip_image: float | None = None
        self._last_error: str | None = None

    @staticmethod
    def dependency_available() -> bool:
        return (
            importlib.util.find_spec("onnxruntime") is not None
            and importlib.util.find_spec("tokenizers") is not None
        )

    def _text_paths_configured(self) -> bool:
        return bool(self.config.local_model_file("text_embedding_model_path")
                    and self.config.local_model_file("text_embedding_tokenizer_path"))

    def _clip_text_paths_configured(self) -> bool:
        return bool(self.config.local_model_file("clip_text_model_path")
                    and self.config.local_model_file("clip_tokenizer_path"))

    def _clip_image_paths_configured(self) -> bool:
        return bool(self.config.local_model_file("clip_image_model_path"))

    def is_text_ready(self) -> bool:
        return self.dependency_available() and self._text_paths_configured()

    def is_clip_text_ready(self) -> bool:
        return self.dependency_available() and self._clip_text_paths_configured()

    def is_clip_image_ready(self) -> bool:
        return self.dependency_available() and self._clip_image_paths_configured()

    @staticmethod
    def _create_session(model_path: str) -> Any:
        configure_offline()
        import onnxruntime as ort  # type: ignore[import-untyped]
        ort.disable_telemetry_events()

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        return ort.InferenceSession(
            to_os_path(checked_path(model_path)),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    @staticmethod
    def _load_tokenizer(tokenizer_path: str, max_length: int = 512, pad_to: int | None = None) -> Any:
        configure_offline()
        from tokenizers import Tokenizer  # type: ignore[import-untyped]

        tok = Tokenizer.from_file(to_os_path(checked_path(tokenizer_path)))
        tok.enable_truncation(max_length=max_length)
        if pad_to is not None and pad_to > 0:
            pad_id = tok.token_to_id("[PAD]")
            if pad_id is None:
                pad_id = 0
            tok.enable_padding(length=pad_to, pad_id=pad_id)
        return tok

    @staticmethod
    def _text_input_spec(session: Any, default_max: int) -> tuple[int, int | None]:
        """Return (max_length, pad_length).

        pad_length is the fixed sequence dimension for static-shape models
        (must be padded exactly), or None for dynamic-shape models.
        """
        try:
            for inp in session.get_inputs():
                if inp.name in ("input_ids", "text") and len(inp.shape) >= 2:
                    seq_dim = inp.shape[1]
                    if isinstance(seq_dim, int) and not isinstance(seq_dim, bool) and seq_dim > 0:
                        return min(default_max, seq_dim), seq_dim
        except Exception:
            pass
        return default_max, None

    @staticmethod
    def _run_text_session(session: Any, tokenizer: Any, text: str, *, mode: str = "text") -> np.ndarray:
        encoded = tokenizer.encode(text)
        ids = np.array([encoded.ids], dtype=np.int64)
        mask = np.array([encoded.attention_mask], dtype=np.int64)
        type_ids = np.array([getattr(encoded, "type_ids", [0] * len(encoded.ids))], dtype=np.int64)

        input_names = {inp.name for inp in session.get_inputs()}
        feed: dict[str, Any] = {}
        if "input_ids" in input_names:
            feed["input_ids"] = ids
        elif "text" in input_names:
            feed["text"] = ids
        if "attention_mask" in input_names:
            feed["attention_mask"] = mask
        if "token_type_ids" in input_names:
            feed["token_type_ids"] = type_ids

        outputs = session.run(None, feed)
        return _pool_text_output(outputs, mask, mode=mode)

    def encode_text(self, text: str) -> np.ndarray | None:
        cleaned = (text or "").strip()
        if not cleaned or not self.is_text_ready():
            return None
        with self._lock:
            try:
                if self._text_session is None:
                    assert self.config.text_embedding_model_path is not None
                    assert self.config.text_embedding_tokenizer_path is not None
                    session = self._create_session(self.config.model_path("text_embedding_model_path"))
                    eff_len, pad_len = self._text_input_spec(session, 512)
                    tokenizer = self._load_tokenizer(
                        self.config.model_path("text_embedding_tokenizer_path"),
                        max_length=eff_len,
                        pad_to=pad_len,
                    )
                    self._text_session, self._text_tokenizer = session, tokenizer
                    self._last_used_text = time.monotonic()
                vec = self._run_text_session(self._text_session, self._text_tokenizer, cleaned[:4000], mode="text")
                expected_dim = int(self.config.text_embedding_dim)
                if vec.shape[0] != expected_dim:
                    self._last_error = f"text_embed: dimension mismatch (got {vec.shape[0]}, expected {expected_dim})"
                    logger.warning("%s", self._last_error)
                    return None
                self._last_used_text = time.monotonic()
                self._last_error = None
                return vec
            except Exception as exc:
                self._last_error = f"text_embed: {type(exc).__name__}: {exc}"
                logger.warning("Text embedding failed: %s", exc)
                return None

    def encode_clip_text(self, text: str) -> np.ndarray | None:
        cleaned = (text or "").strip()
        if not cleaned or not self.is_clip_text_ready():
            return None
        with self._lock:
            try:
                if self._clip_text_session is None:
                    assert self.config.clip_text_model_path is not None
                    assert self.config.clip_tokenizer_path is not None
                    self._clip_text_session = self._create_session(self.config.model_path("clip_text_model_path"))
                    self._last_used_clip_text = time.monotonic()
                if self._clip_tokenizer is None:
                    assert self.config.clip_tokenizer_path is not None
                    eff_len, pad_len = self._text_input_spec(self._clip_text_session, 77)
                    self._clip_tokenizer = self._load_tokenizer(
                        self.config.model_path("clip_tokenizer_path"),
                        max_length=eff_len,
                        pad_to=pad_len,
                    )
                vec = self._run_text_session(self._clip_text_session, self._clip_tokenizer, cleaned[:512], mode="clip")
                expected_dim = int(self.config.clip_embedding_dim)
                if vec.shape[0] != expected_dim:
                    self._last_error = f"clip_text: dimension mismatch (got {vec.shape[0]}, expected {expected_dim})"
                    logger.warning("%s", self._last_error)
                    return None
                self._last_used_clip_text = time.monotonic()
                self._last_error = None
                return vec
            except Exception as exc:
                self._last_error = f"clip_text: {type(exc).__name__}: {exc}"
                logger.warning("CLIP text embedding failed: %s", exc)
                return None

    @staticmethod
    def _clip_image_size(session: Any, default: int = 224) -> int:
        """Read the fixed square H/W from the ONNX image input, else fall back to default."""
        try:
            shape = session.get_inputs()[0].shape
        except Exception:
            return default
        if shape and len(shape) >= 2:
            h, w = shape[-2], shape[-1]
            if isinstance(h, int) and not isinstance(h, bool) and h > 0 \
                    and isinstance(w, int) and not isinstance(w, bool) and w > 0:
                if h != w:
                    raise ValueError(f"CLIP image model requires a fixed square input, got {h}x{w}")
                return h
        return default

    def encode_image(self, image_path: str) -> np.ndarray | None:
        if not self.is_clip_image_ready():
            return None
        with self._lock:
            try:
                if self._clip_image_session is None:
                    assert self.config.clip_image_model_path is not None
                    self._clip_image_session = self._create_session(self.config.model_path("clip_image_model_path"))
                    self._last_used_clip_image = time.monotonic()
                pixel_values = _preprocess_clip_image(image_path, self._clip_image_size(self._clip_image_session))
                inp_name = self._clip_image_session.get_inputs()[0].name
                outputs = self._clip_image_session.run(None, {inp_name: pixel_values})
                vec = _l2_normalize(np.asarray(outputs[0], dtype=np.float32).reshape(-1))
                expected_dim = int(self.config.clip_embedding_dim)
                if vec.shape[0] != expected_dim:
                    self._last_error = f"clip_image: dimension mismatch (got {vec.shape[0]}, expected {expected_dim})"
                    logger.warning("%s", self._last_error)
                    return None
                self._last_used_clip_image = time.monotonic()
                self._last_error = None
                return vec
            except Exception as exc:
                self._last_error = f"clip_image: {type(exc).__name__}: {exc}"
                logger.warning("CLIP image embedding failed: %s", exc)
                return None

    def unload_if_idle(self) -> list[str]:
        unloaded: list[str] = []
        timeout = max(5, self.config.embedder_idle_unload_seconds)
        now = time.monotonic()
        with self._lock:
            if self._text_session is not None and self._last_used_text is not None:
                if now - self._last_used_text >= timeout:
                    self._text_session = None
                    self._text_tokenizer = None
                    self._last_used_text = None
                    unloaded.append("text_embedder")
            if self._clip_text_session is not None and self._last_used_clip_text is not None:
                if now - self._last_used_clip_text >= timeout:
                    self._clip_text_session = None
                    self._last_used_clip_text = None
                    unloaded.append("clip_text")
            if self._clip_image_session is not None and self._last_used_clip_image is not None:
                if now - self._last_used_clip_image >= timeout:
                    self._clip_image_session = None
                    self._last_used_clip_image = None
                    unloaded.append("clip_image")
            if self._clip_text_session is None and self._clip_image_session is None:
                self._clip_tokenizer = None
            if unloaded:
                gc.collect()
        return unloaded

    def _release_all(self) -> bool:
        had_any = any(
            x is not None
            for x in (
                self._text_session,
                self._text_tokenizer,
                self._clip_text_session,
                self._clip_image_session,
                self._clip_tokenizer,
            )
        )
        self._text_session = None
        self._text_tokenizer = None
        self._clip_text_session = None
        self._clip_image_session = None
        self._clip_tokenizer = None
        self._last_used_text = None
        self._last_used_clip_text = None
        self._last_used_clip_image = None
        if had_any:
            gc.collect()
        return had_any

    def unload_all(self, *, wait: bool = True) -> bool:
        """Release all sessions. With wait=False, skip when inference holds the lock."""
        if wait:
            with self._lock:
                return self._release_all()
        if not self._lock.acquire(blocking=False):
            logger.debug("Embedder unload skipped: inference in progress")
            return False
        try:
            return self._release_all()
        finally:
            self._lock.release()

    def status(self) -> dict[str, Any]:
        deps_ok = self.dependency_available()
        with self._lock:
            def _state(configured: bool, loaded: bool) -> dict[str, str]:
                if not deps_ok:
                    return {"state": "missing_dependency", "detail": "未安装 onnxruntime / tokenizers"}
                if not configured:
                    return {"state": "unconfigured", "detail": "未配置本地 ONNX 模型文件"}
                if loaded:
                    return {"state": "loaded", "detail": "ONNX 会话已加载"}
                return {"state": "unloaded", "detail": "按需懒加载待命"}

            return {
                "dependency_available": deps_ok,
                "text_embedder": _state(self._text_paths_configured(), self._text_session is not None),
                "clip_embedder": _state(
                    self._clip_text_paths_configured() or self._clip_image_paths_configured(),
                    self._clip_text_session is not None or self._clip_image_session is not None,
                ),
                "last_error": self._last_error,
            }
