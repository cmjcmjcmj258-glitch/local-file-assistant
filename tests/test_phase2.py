from __future__ import annotations

import os
import re
from io import BytesIO
from pathlib import Path

import httpx
import pytest
from tests.conftest import local_client as TestClient
from PIL import Image

from app import UvicornServerThread, find_available_port
from core.config import load_config
from desktop.hotkey import normalize_hotkey_to_pynput
from desktop.tray import create_tray_icon_image
from main import create_app
from tests.conftest import create_docx, create_jpeg_with_exif, create_pdf


def test_offline_ui_bundle_has_zero_external_urls(env):
    ui_dir = Path(__file__).resolve().parent.parent / "ui"
    assert (ui_dir / "index.html").is_file()
    assert (ui_dir / "styles.css").is_file()
    assert (ui_dir / "app.js").is_file()

    url_pattern = re.compile(r"https?://", re.IGNORECASE)
    for asset in (ui_dir / "index.html", ui_dir / "styles.css", ui_dir / "app.js"):
        content = asset.read_text(encoding="utf-8")
        assert not url_pattern.search(content), f"Found external URL in {asset.name}"

    app = create_app(config=env["config"], start_watcher=False)
    with TestClient(app) as client:
        r_html = client.get("/")
        assert r_html.status_code == 200
        assert "FileVault" in r_html.text

        r_css = client.get("/static/styles.css")
        assert r_css.status_code == 200

        r_js = client.get("/static/app.js")
        assert r_js.status_code == 200


def test_file_preview_thumbnail_and_os_actions(env, monkeypatch):
    ws: Path = env["workspace"]
    config = env["config"]

    (ws / "readme.md").write_text("# 本地助手\n离线预览测试", encoding="utf-8")
    create_pdf(ws / "manual.pdf", "Offline PDF Preview Text")
    create_docx(ws / "notes.docx", ["Docx Summary Paragraph"])
    create_jpeg_with_exif(
        ws / "shot.jpg",
        size=(640, 480),
        taken_at="2025:11:02 10:20:30",
        make="Fujifilm",
        model="X-T5",
    )

    opened: list[str] = []
    revealed: list[str] = []
    monkeypatch.setattr("api.routes.open_with_default_app", lambda p: opened.append(str(p)))
    monkeypatch.setattr("api.routes.reveal_in_explorer", lambda p: revealed.append(str(p)))

    app = create_app(config=config, start_watcher=False)
    with TestClient(app) as client:
        scan_resp = client.post("/api/scan", json={})
        assert scan_resp.status_code == 200
        assert scan_resp.json()["stats"]["indexed"] == 4

        search_resp = client.get("/api/search", params={"q": ""})
        assert search_resp.status_code == 200
        items_by_name = {item["filename"]: item for item in search_resp.json()["items"]}
        assert items_by_name["readme.md"]["relative_path"] == "readme.md"

        # Preview markdown
        md_id = items_by_name["readme.md"]["id"]
        md_prev = client.get(f"/api/files/{md_id}/preview")
        assert md_prev.status_code == 200
        assert md_prev.json()["preview_type"] == "markdown"
        assert "离线预览测试" in md_prev.json()["content_excerpt"]

        # Preview image + thumbnail
        img_id = items_by_name["shot.jpg"]["id"]
        img_prev = client.get(f"/api/files/{img_id}/preview")
        assert img_prev.status_code == 200
        img_data = img_prev.json()
        assert img_data["preview_type"] == "image"
        assert img_data["metadata"]["camera_model"] == "X-T5"
        assert img_data["thumbnail_url"] == f"/api/files/{img_id}/thumbnail"

        thumb_resp = client.get(img_data["thumbnail_url"])
        assert thumb_resp.status_code == 200
        assert thumb_resp.headers["content-type"] == "image/jpeg"
        with Image.open(BytesIO(thumb_resp.content)) as thumb:
            assert thumb.format == "JPEG"
            assert max(thumb.size) <= 480

        # Non-image thumbnail returns 415
        assert client.get(f"/api/files/{md_id}/thumbnail").status_code == 415

        # Open and reveal endpoints
        md_path = items_by_name["readme.md"]["path"]
        assert client.post("/api/files/open", json={"path": md_path}).status_code == 200
        assert client.post("/api/files/reveal", json={"path": md_path}).status_code == 200
        assert len(opened) == 1
        assert len(revealed) == 1


def test_dedup_plan_execute_and_rollback_via_api(env):
    ws: Path = env["workspace"]
    config = env["config"]

    f_keep = ws / "keep.txt"
    f_dup = ws / "dup.txt"
    f_keep.write_text("identical duplicate payload", encoding="utf-8")
    f_dup.write_text("identical duplicate payload", encoding="utf-8")

    app = create_app(config=config, start_watcher=False)
    with TestClient(app) as client:
        client.post("/api/scan", json={})
        dedup_resp = client.get("/api/dedup")
        assert dedup_resp.status_code == 200
        assert dedup_resp.json()["total_groups"] == 1

        plan_resp = client.post(
            "/api/dedup/plan",
            json={"paths": [str(f_dup)], "delete_mode": "quarantine"},
        )
        assert plan_resp.status_code == 200
        plan_id = plan_resp.json()["plan_id"]
        assert f_dup.exists()

        exec_resp = client.post("/api/rules/execute", json={"plan_id": plan_id})
        assert exec_resp.status_code == 200
        batch_id = exec_resp.json()["batch_id"]
        assert not f_dup.exists()
        assert f_keep.exists()

        rb_resp = client.post(f"/api/tx/rollback/{batch_id}", json={})
        assert rb_resp.status_code == 200
        assert rb_resp.json()["status"] == "rolled_back"
        assert f_dup.exists()


def test_config_update_and_watcher_toggle_endpoints(env):
    ws: Path = env["workspace"]
    config = env["config"]
    config.enable_watchdog = True
    cfg_path = str(env["data_dir"] / "config.json")
    hotkey_updates: list[str] = []

    app = create_app(
        config=config,
        config_path=cfg_path,
        start_watcher=True,
        on_hotkey_change=lambda hk: hotkey_updates.append(hk),
    )
    with TestClient(app) as client:
        st1 = client.get("/api/status").json()
        assert st1["watcher"]["running"] is True

        # Pause watcher
        tog1 = client.post("/api/watcher/toggle", json={"action": "pause"})
        assert tog1.status_code == 200
        assert tog1.json()["running"] is False

        # Resume watcher
        tog2 = client.post("/api/watcher/toggle", json={"action": "resume"})
        assert tog2.status_code == 200
        assert tog2.json()["running"] is True

        # Invalid hotkey returns 400
        bad_cfg = client.put("/api/config", json={"hotkey": "Space"})
        assert bad_cfg.status_code == 400

        # Valid config update persists to JSON and triggers hotkey callback
        upd = client.put(
            "/api/config",
            json={
                "hotkey": "Ctrl+Shift+Space",
                "theme": "dark",
                "watch_dirs": [str(ws)],
                "saved_rules": [
                    {
                        "name": "Sample Rule",
                        "enabled": True,
                        "condition": {"extensions": [".txt"]},
                        "action": {"type": "quarantine"},
                    }
                ],
            },
        )
        assert upd.status_code == 200
        data = upd.json()
        assert data["hotkey"] == "Ctrl+Shift+Space"
        assert data["theme"] == "dark"
        assert len(data["saved_rules"]) == 1
        assert hotkey_updates == ["Ctrl+Shift+Space"]

        reloaded = load_config(cfg_path)
        assert reloaded.hotkey == "Ctrl+Shift+Space"
        assert reloaded.theme == "dark"


def test_hotkey_parser_and_tray_icon_generation():
    assert normalize_hotkey_to_pynput("Alt+Space") == ("Alt+Space", "<alt>+<space>")
    assert normalize_hotkey_to_pynput("ctrl+shift+k") == ("Ctrl+Shift+K", "<ctrl>+<shift>+k")
    assert normalize_hotkey_to_pynput("Alt+F2") == ("Alt+F2", "<alt>+<f2>")

    with pytest.raises(ValueError):
        normalize_hotkey_to_pynput("Space")
    with pytest.raises(ValueError):
        normalize_hotkey_to_pynput("Alt+Ctrl")

    icon_img = create_tray_icon_image(64)
    assert icon_img.size == (64, 64)


def test_uvicorn_background_thread_clean_start_and_stop(env):
    config = env["config"]
    config.enable_watchdog = True
    port = find_available_port("127.0.0.1", 18765)
    app = create_app(config=config, start_watcher=True, local_origin=f"http://127.0.0.1:{port}")
    server = UvicornServerThread(app, host="127.0.0.1", port=port)

    server.start_and_wait(timeout=8.0)
    try:
        assert server.is_alive
        assert app.state.watcher.is_running
        resp = httpx.get(f"{server.url}/api/status", timeout=3.0,
                         headers={"X-LFA-Session": app.state.session_token})
        assert resp.status_code == 200
        assert resp.json()["offline_only"] is True
    finally:
        server.stop(timeout=5.0)

    assert not server.is_alive
    assert not app.state.watcher.is_running


def test_multi_ext_search_filter_fast_and_semantic(env):
    ws: Path = env["workspace"]
    config = env["config"]

    (ws / "report.txt").write_text("quarterly financial summary", encoding="utf-8")
    (ws / "notes.md").write_text("quarterly project notes", encoding="utf-8")
    create_pdf(ws / "manual.pdf", "quarterly user manual")
    create_jpeg_with_exif(ws / "photo.jpg", size=(120, 90))

    app = create_app(config=config, start_watcher=False, start_scheduler=False)
    with TestClient(app) as client:
        scan = client.post("/api/scan", json={})
        assert scan.status_code == 200

        # Single extension filter still works identically
        r_single = client.get("/api/search", params={"q": "quarterly", "ext": ".txt"})
        assert r_single.status_code == 200
        assert [item["filename"] for item in r_single.json()["items"]] == ["report.txt"]

        # Comma-separated multi-extension filter in fast mode (empty and non-empty query)
        r_multi_all = client.get("/api/search", params={"q": "", "ext": ".txt,.md"})
        assert r_multi_all.status_code == 200
        names_all = {item["filename"] for item in r_multi_all.json()["items"]}
        assert names_all == {"report.txt", "notes.md"}

        r_multi_fast = client.get("/api/search", params={"q": "quarterly", "mode": "fast", "ext": "txt, .pdf"})
        assert r_multi_fast.status_code == 200
        names_fast = {item["filename"] for item in r_multi_fast.json()["items"]}
        assert names_fast == {"report.txt", "manual.pdf"}

        # Comma-separated multi-extension filter in semantic mode (falls back cleanly without models)
        r_multi_sem = client.get("/api/search", params={"q": "quarterly", "mode": "semantic", "ext": ".md,.pdf"})
        assert r_multi_sem.status_code == 200
        names_sem = {item["filename"] for item in r_multi_sem.json()["items"]}
        assert names_sem == {"notes.md", "manual.pdf"}


def test_common_dirs_endpoint_lists_existing_and_marks_watched(env, tmp_path, monkeypatch):
    fake_home = tmp_path / "home"
    desktop = fake_home / "Desktop"
    docs = fake_home / "Documents"
    desktop.mkdir(parents=True)
    docs.mkdir(parents=True)

    monkeypatch.setattr("api.routes.Path.home", lambda: fake_home)
    monkeypatch.delenv("OneDrive", raising=False)

    config = env["config"]
    config.watch_dirs = [str(desktop)]

    app = create_app(config=config, start_watcher=False, start_scheduler=False)
    with TestClient(app) as client:
        resp = client.get("/api/system/common-dirs")
        assert resp.status_code == 200
        items = resp.json()["items"]
        by_label = {item["label"]: item for item in items}
        assert "桌面" in by_label
        assert "文档" in by_label
        assert "下载" not in by_label
        assert by_label["桌面"]["already_watched"] is True
        assert by_label["文档"]["already_watched"] is False
