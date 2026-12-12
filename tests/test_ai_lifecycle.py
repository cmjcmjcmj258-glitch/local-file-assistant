from __future__ import annotations

import threading

import numpy as np

import ai.embedder as embedder_module
from ai.embedder import LocalEmbedder
from ai.ocr import OfflineOCREngine


class _FakeInput:
    def __init__(self, name: str, shape):
        self.name = name
        self.shape = shape


class FakeSession:
    """Minimal onnxruntime.InferenceSession stand-in recording feeds."""

    def __init__(self, inputs, output: np.ndarray) -> None:
        self._inputs = inputs
        self._output = output
        self.feeds: list[dict] = []

    def get_inputs(self):
        return self._inputs

    def run(self, _outputs, feed):
        self.feeds.append(feed)
        return [self._output]


class _FakeEncoding:
    def __init__(self, ids, attention_mask, type_ids):
        self.ids = ids
        self.attention_mask = attention_mask
        self.type_ids = type_ids


class FakeTokenizer:
    """Mimics the tokenizers API surface LocalEmbedder relies on."""

    PAD_ID = 1

    def __init__(self):
        self.max_length: int | None = None
        self.pad_length: int | None = None

    def enable_truncation(self, *, max_length: int, **_kw) -> None:
        self.max_length = max_length

    def enable_padding(self, *, length: int, pad_id: int = 0, **_kw) -> None:
        assert pad_id == self.PAD_ID
        self.pad_length = length

    def encode(self, text: str) -> _FakeEncoding:
        ids = [2 + (i % 2) for i, _ in enumerate(text.split())]
        if self.max_length is not None:
            ids = ids[: self.max_length]
        mask = [1] * len(ids)
        if self.pad_length is not None:
            pad = self.pad_length - len(ids)
            ids = ids + [self.PAD_ID] * pad
            mask = mask + [0] * pad
        return _FakeEncoding(ids, mask, [0] * len(ids))


def _touch(path) -> str:
    path = str(path)
    with open(path, "wb") as fh:
        fh.write(b"placeholder")
    return path


def _embedder_with_fake_session(env, monkeypatch, *, input_shape, output_dim=512, mode="clip"):
    config = env["config"]
    fake = FakeSession(
        [_FakeInput("input_ids", input_shape), _FakeInput("attention_mask", input_shape)],
        np.ones((1, output_dim), dtype=np.float32),
    )
    monkeypatch.setattr(LocalEmbedder, "dependency_available", staticmethod(lambda: True))
    monkeypatch.setattr(LocalEmbedder, "_create_session", staticmethod(lambda _path: fake))
    tokenizer_loads: list[dict] = []

    def fake_load_tokenizer(_path, max_length: int = 512, pad_to=None):
        tokenizer_loads.append({"max_length": max_length, "pad_to": pad_to})
        tok = FakeTokenizer()
        tok.enable_truncation(max_length=max_length)
        if pad_to is not None:
            tok.enable_padding(length=pad_to, pad_id=FakeTokenizer.PAD_ID)
        return tok

    monkeypatch.setattr(LocalEmbedder, "_load_tokenizer", staticmethod(fake_load_tokenizer))
    if mode == "clip":
        config.clip_text_model_path = _touch(env["tmp_path"] / "clip_text.onnx")
        config.clip_tokenizer_path = _touch(env["tmp_path"] / "clip_tok.json")
    else:
        config.text_embedding_model_path = _touch(env["tmp_path"] / "text.onnx")
        config.text_embedding_tokenizer_path = _touch(env["tmp_path"] / "text_tok.json")
    embedder = LocalEmbedder(config)
    return embedder, fake, tokenizer_loads


def test_clip_static_77_pads_to_fixed_length(env, monkeypatch):
    embedder, fake, loads = _embedder_with_fake_session(env, monkeypatch, input_shape=[1, 77])
    vec = embedder.encode_clip_text("hello")
    assert vec is not None and vec.shape == (512,)
    assert loads[0] == {"max_length": 77, "pad_to": 77}

    ids = fake.feeds[0]["input_ids"]
    mask = fake.feeds[0]["attention_mask"]
    assert ids.shape == (1, 77)
    assert mask.shape == (1, 77)
    assert int(mask.sum()) == 1  # single real token, rest zero-padded
    assert int(ids[0, 0]) != 1  # not [PAD]

    # Long text is truncated to exactly 77 with a full attention mask
    embedder.encode_clip_text("hello world " * 40)
    ids2 = fake.feeds[1]["input_ids"]
    assert ids2.shape == (1, 77)
    assert int(fake.feeds[1]["attention_mask"].sum()) == 77


def test_dynamic_model_does_not_pad(env, monkeypatch):
    embedder, fake, loads = _embedder_with_fake_session(
        env, monkeypatch, input_shape=[1, "seq"], mode="text", output_dim=512
    )
    embedder.config.text_embedding_dim = 512
    vec = embedder.encode_text("hello world hello world")
    assert vec is not None
    assert loads[0] == {"max_length": 512, "pad_to": None}
    ids = fake.feeds[0]["input_ids"]
    assert ids.shape == (1, 4)  # one id per word, no padding to max length
    assert int(fake.feeds[0]["attention_mask"].sum()) == 4


def test_static_text_model_pads_to_fixed_dim(env, monkeypatch):
    embedder, fake, loads = _embedder_with_fake_session(
        env, monkeypatch, input_shape=[1, 8], mode="text", output_dim=512
    )
    embedder.config.text_embedding_dim = 512
    vec = embedder.encode_text("hello")
    assert vec is not None
    assert loads[0] == {"max_length": 8, "pad_to": 8}
    assert fake.feeds[0]["input_ids"].shape == (1, 8)
    assert int(fake.feeds[0]["attention_mask"].sum()) == 1


def _embedder_with_image_session(env, monkeypatch, shape):
    config = env["config"]
    fake = FakeSession([_FakeInput("pixel_values", shape)], np.ones((1, 512), dtype=np.float32))
    monkeypatch.setattr(LocalEmbedder, "dependency_available", staticmethod(lambda: True))
    monkeypatch.setattr(LocalEmbedder, "_create_session", staticmethod(lambda _path: fake))
    captured: dict[str, int] = {}

    def fake_preprocess(_path, image_size: int = 224):
        captured["size"] = image_size
        return np.zeros((1, 3, image_size, image_size), dtype=np.float32)

    monkeypatch.setattr(embedder_module, "_preprocess_clip_image", fake_preprocess)
    config.clip_image_model_path = _touch(env["tmp_path"] / "clip_image.onnx")
    embedder = LocalEmbedder(config)
    return embedder, fake, captured


def test_clip_image_size_read_from_static_onnx_shape(env, monkeypatch):
    embedder, _fake, captured = _embedder_with_image_session(env, monkeypatch, [1, 3, 336, 336])
    vec = embedder.encode_image(str(env["workspace"] / "img.png"))
    assert vec is not None
    assert captured["size"] == 336


def test_clip_image_size_defaults_to_224_for_dynamic_shape(env, monkeypatch):
    embedder, _fake, captured = _embedder_with_image_session(env, monkeypatch, [None, 3, "height", "width"])
    vec = embedder.encode_image(str(env["workspace"] / "img.png"))
    assert vec is not None
    assert captured["size"] == 224


def test_clip_image_rejects_fixed_non_square_input(env, monkeypatch):
    embedder, _fake, _captured = _embedder_with_image_session(env, monkeypatch, [1, 3, 336, 224])
    assert embedder.encode_image(str(env["workspace"] / "img.png")) is None
    assert "square" in (embedder._last_error or "")


def _hold_lock_in_thread(lock, acquired: threading.Event, release: threading.Event):
    with lock:
        acquired.set()
        release.wait(timeout=5)


def test_ocr_unload_wait_false_skips_during_inference(env):
    ocr = OfflineOCREngine(env["config"])
    ocr._engine = object()
    acquired, release = threading.Event(), threading.Event()
    t = threading.Thread(target=_hold_lock_in_thread, args=(ocr._lock, acquired, release))
    t.start()
    assert acquired.wait(timeout=5)

    assert ocr.unload(wait=False) is False
    assert ocr._engine is not None  # engine untouched while inference runs

    release.set()
    t.join(timeout=5)
    assert ocr.unload() is True  # default path releases synchronously once idle
    assert ocr._engine is None


def test_embedder_unload_all_wait_false_skips_during_inference(env):
    embedder = LocalEmbedder(env["config"])
    embedder._text_session = object()
    embedder._text_tokenizer = object()
    acquired, release = threading.Event(), threading.Event()
    t = threading.Thread(target=_hold_lock_in_thread, args=(embedder._lock, acquired, release))
    t.start()
    assert acquired.wait(timeout=5)

    assert embedder.unload_all(wait=False) is False
    assert embedder._text_session is not None
    assert embedder._text_tokenizer is not None

    release.set()
    t.join(timeout=5)
    assert embedder.unload_all() is True
    assert embedder._text_session is None
    assert embedder._text_tokenizer is None
