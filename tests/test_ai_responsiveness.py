from concurrent.futures import ThreadPoolExecutor

import pytest
from PIL import Image

from ai.ocr import OfflineOCREngine
from conftest import local_client
from core.config import load_config
from main import create_app


def test_status_and_dnd_do_not_wait_for_inference(env):
    app = create_app(env["config"], start_scheduler=False, start_watcher=False)
    with local_client(app) as client, ThreadPoolExecutor(max_workers=1) as pool:
        def check_routes():
            assert client.get("/api/status").status_code == 200
            assert client.get("/api/ai/status").status_code == 200
            return client.post("/api/ai/dnd", json={"enabled": True}).json()

        with app.state.ocr._lock, app.state.embedder._lock:
            result = pool.submit(check_routes).result(timeout=2)
            assert result["scheduler"]["do_not_disturb"]


def test_mode_persistence_and_cooldown(env):
    app = create_app(env["config"], start_scheduler=False, start_watcher=False)
    scheduler = app.state.scheduler
    with local_client(app) as client:
        assert client.get("/api/config").json()["scheduler_mode"] == "balanced"
        normal = scheduler._cooldown(.5)
        assert 0 < normal < scheduler._cooldown(2)
        for mode in ("eco", "fast"):
            response = client.put("/api/config", json={"scheduler_mode": mode})
            assert response.json()["scheduler_mode"] == mode
            assert load_config(app.state.config_path).scheduler_mode == mode
            if mode == "eco":
                assert scheduler._cooldown(.5) > normal
            else:
                assert scheduler._cooldown(.5) < normal
        assert client.put("/api/config", json={"scheduler_mode": "invalid"}).status_code == 422


def test_search_defers_new_claims_even_when_queries_overlap(env, monkeypatch):
    scheduler = create_app(env["config"], start_scheduler=False).state.scheduler
    monkeypatch.setattr(scheduler, "_sample_cpu_percent", lambda: 0)
    with scheduler.foreground_search():
        with scheduler.foreground_search():
            assert scheduler.process_one_batch()["status"] == "yielding"
        assert scheduler._searches == 1
        assert scheduler.process_one_batch()["status"] == "yielding"
    assert scheduler._searches == 0
    assert scheduler.process_one_batch()["status"] == "yielding"
    scheduler._resume_after = 0
    assert scheduler.process_one_batch()["status"] == "idle"


def test_ocr_skips_icons_before_loading_and_caps_pixels(env, monkeypatch):
    ocr = OfflineOCREngine(env["config"])
    monkeypatch.setattr(ocr, "dependency_available", lambda: True)
    shapes = []

    def load():
        def infer(arr):
            shapes.append(arr.shape)
            return [], 0.0
        return infer

    path = env["workspace"] / "image.png"
    monkeypatch.setattr(ocr, "_ensure_loaded", lambda: pytest.fail("Unexpected model load"))
    for size, reason in [((32, 32), "tiny_image"), ((2048, 16), "image_budget_exceeded")]:
        Image.new("RGB", size).save(path)
        assert ocr.extract_text(str(path)).skipped_reason == reason
    monkeypatch.setattr(ocr, "_ensure_loaded", load)
    Image.new("RGB", (3200, 160)).save(path)
    assert not ocr.extract_text(str(path)).skipped_reason
    assert shapes == [(80, 1600, 3)]
