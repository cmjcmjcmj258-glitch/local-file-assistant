from __future__ import annotations

import gc
import importlib.util
import logging
import threading
import time
from collections import OrderedDict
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
        self._query_cache: OrderedDict[tuple[bool, str], np.ndarray] = OrderedDict()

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
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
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

    def encode_query(self, query: str, *, clip: bool) -> np.ndarray | None:
        """Keep only successful query vectors in memory for the life of the loaded models."""
        key = (clip, query.strip()[:512 if clip else 4000])
        with self._lock:
            cached = self._query_cache.get(key)
            if cached is not None:
                self._query_cache.move_to_end(key)
                return cached
            vec = self.encode_clip_text(query) if clip else self.encode_text(query)
            if vec is None:
                # After an inference error, recheck the model on the next search.
                self._query_cache.clear()
            else:
                self._query_cache[key] = vec
                if len(self._query_cache) > 64:
                    self._query_cache.popitem(last=False)
            return vec

    def _ensure_text_session(self) -> None:
        if self._text_session is None:
            session = self._create_session(self.config.model_path("text_embedding_model_path"))
            eff_len, pad_len = self._text_input_spec(session, 512)
            tokenizer = self._load_tokenizer(
                self.config.model_path("text_embedding_tokenizer_path"), max_length=eff_len, pad_to=pad_len,
            )
            self._text_session, self._text_tokenizer = session, tokenizer
        self._last_used_text = time.monotonic()

    def passage_window(self, content: str, offset: int) -> tuple[int, int, int | None] | None:
        """Character offsets in the extracted body. Tokenize just the next bounded window."""
        while offset < len(content) and content[offset].isspace():
            offset += 1
        if offset >= len(content):
            return None
        window = content[offset:offset + 4000]
        with self._lock:
            self._ensure_text_session()
            encoded = self._text_tokenizer.encode(window)
            spans = [(a, b) for a, b in encoded.offsets if b > a]
        if not spans:
            raise ValueError("Text tokenizer returned no usable passage offsets")
        if len(spans) <= 384 and not encoded.overflowing and offset + len(window) == len(content):
            return offset, len(content), None

        count = min(384, len(spans))
        # Prefer a paragraph or sentence boundary in the last quarter of the window.
        for i in range(count - 1, count * 3 // 4, -1):
            if window[spans[i][1] - 1] in "。！？.!?" or "\n" in window[spans[i][1]:spans[i + 1][0] if i + 1 < len(spans) else None]:
                count = i + 1
                break
        end = offset + spans[count - 1][1]
        overlap = min(64, count // 3)
        resume = offset + spans[count - overlap][0] if overlap else end
        return offset, end, resume if resume > offset else end

    def encode_text_batch(self, texts: list[str]) -> list[np.ndarray | None]:
        """Use one dynamic ONNX batch, retaining scalar support for static exports."""
        cleaned = [t.strip()[:4000] for t in texts]
        if len(texts) > 1 and all(cleaned) and self.is_text_ready():
            with self._lock:
                try:
                    self._ensure_text_session()
                    session, tok = self._text_session, self._text_tokenizer
                    inputs = session.get_inputs()
                    if not any(isinstance(inp.shape[0], int) for inp in inputs):
                        items = tok.encode_batch(cleaned)
                        names = {inp.name for inp in inputs}
                        # Avoid padding a short query to the length of a long document.
                        groups = {}
                        for i, item in enumerate(items):
                            size = len(item.ids)
                            bucket = (max(16, size) - 1).bit_length() if "attention_mask" in names else size
                            groups.setdefault(bucket, []).append(i)
                        result = [None] * len(items)
                        for indices in groups.values():
                            width = max(len(items[i].ids) for i in indices)
                            ids = np.full((len(indices), width), tok.token_to_id("[PAD]") or 0, dtype=np.int64)
                            mask = np.zeros_like(ids)
                            types = np.zeros_like(ids)
                            for row, i in enumerate(indices):
                                item = items[i]
                                n = len(item.ids)
                                ids[row, :n] = item.ids
                                mask[row, :n] = item.attention_mask
                                types[row, :n] = item.type_ids
                            data = {"input_ids": ids, "text": ids, "attention_mask": mask, "token_type_ids": types}
                            outputs = session.run(None, {name: data[name] for name in names})
                            for row, i in enumerate(indices):
                                result[i] = _pool_text_output([out[row:row+1] for out in outputs], mask[row:row+1])
                        if all(v.size == self.config.text_embedding_dim for v in result):
                            self._last_used_text = time.monotonic()
                            self._last_error = None
                            return result
                except Exception as exc:
                    logger.debug("Retrying text batch individually: %s", exc)
        return [self.encode_text(t) for t in texts]

    def encode_text(self, text: str) -> np.ndarray | None:
        cleaned = (text or "").strip()
        if not cleaned or not self.is_text_ready():
            return None
        with self._lock:
            try:
                self._ensure_text_session()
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
                self._query_cache.clear()
                gc.collect()
        return unloaded

    def _release_all(self) -> bool:
        self._query_cache.clear()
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
        # Read telemetry only. Never wait for inference or run a model from this snapshot.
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
