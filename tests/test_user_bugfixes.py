from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from ai.embedder import LocalEmbedder
from ai.ocr import OCRResult, OfflineOCREngine
from app import DesktopApplication, DesktopBridge
from core.dedup import DedupEngine
from core.rules import Rule, RuleAction, RuleCondition
from core.scheduler import BackgroundAIScheduler
from main import create_app
from tests.conftest import create_pdf, local_client as TestClient


def test_scanned_pdf_auto_enqueues_ocr_during_scan(env, monkeypatch):
    ws: Path = env["workspace"]
    pdf_path = create_pdf(ws / "scan_only.pdf", "")

    app = create_app(config=env["config"], start_watcher=False, start_scheduler=False)
    monkeypatch.setattr(app.state.ocr, "is_ready", lambda: True)

    with TestClient(app) as client:
        res = client.post("/api/scan", json={})
        assert res.status_code == 200
        assert res.json()["stats"]["indexed"] == 1

    with app.state.db.read_conn() as conn:
        rows = conn.execute(
            "SELECT task_type, status FROM ai_tasks"
        ).fetchall()
    tasks = {(r["task_type"], r["status"]) for r in rows}
    assert ("ocr", "pending") in tasks


def test_ocr_completion_forces_text_embed_reenqueue_when_previously_completed(env, monkeypatch):
    ws: Path = env["workspace"]
    pdf_path = create_pdf(ws / "late_ocr.pdf", "")
    env["scanner"].scan_paths()

    db = env["db"]
    row = db.get_file_by_path(str(pdf_path))
    assert row is not None
    fid = row["id"]

    # Simulate text_embed already completed before OCR existed
    db.enqueue_ai_task(file_id=fid, task_type="text_embed", file_mtime_ns=row["mtime_ns"])
    emb_task, = db.claim_pending_ai_tasks(limit=1)
    db.finish_ai_claim(emb_task, status="completed")

    ocr = OfflineOCREngine(env["config"])
    embedder = LocalEmbedder(env["config"])
    monkeypatch.setattr(ocr, "is_ready", lambda: True)
    monkeypatch.setattr(
        ocr,
        "extract_pdf_text",
        lambda _p: OCRResult(text="合同编号 2026-XYZ 识别成功", line_count=1, avg_confidence=0.98),
    )
    monkeypatch.setattr(embedder, "is_text_ready", lambda: True)
    monkeypatch.setattr(embedder, "encode_text", lambda _txt: np.ones(512, dtype=np.float32))

    scheduler = BackgroundAIScheduler(env["config"], db, ocr, embedder)
    assert db.enqueue_ai_task(file_id=fid, task_type="ocr", file_mtime_ns=row["mtime_ns"]) is True
    ocr_task, = db.claim_pending_ai_tasks(limit=1)
    scheduler._execute_task(ocr_task)

    # text_embed must be re-queued as pending despite previously being completed
    with db.read_conn() as conn:
        trow = conn.execute(
            "SELECT status FROM ai_tasks WHERE file_id = ? AND task_type = 'text_embed'",
            (fid,),
        ).fetchone()
    assert trow is not None and trow["status"] == "pending"


def test_external_archive_dir_files_do_not_trigger_stale_warnings_in_rules_or_dedup(env):
    ws: Path = env["workspace"]
    ext_archive = env["tmp_path"] / "ext_archive"
    ext_archive.mkdir()
    (ws / "active.txt").write_text("active content", encoding="utf-8")
    (ext_archive / "archived_a.txt").write_text("same archived payload", encoding="utf-8")
    (ext_archive / "archived_b.txt").write_text("same archived payload", encoding="utf-8")

    cfg = env["config"]
    cfg.archive_dirs = [str(ext_archive)]
    env["scanner"].scan_paths()
    assert env["scanner"].scan_single_file(str(ext_archive / "archived_a.txt")) == "indexed"
    assert env["scanner"].scan_single_file(str(ext_archive / "archived_b.txt")) == "indexed"

    plan = env["rules"].build_plan(
        [
            Rule(
                name="Match txt",
                condition=RuleCondition(extensions=[".txt"]),
                action=RuleAction(type="quarantine"),
            )
        ],
        persist=False,
    )
    assert plan.stale_skipped_count == 0
    assert plan.warnings == []
    assert [Path(item.src_path).name for item in plan.items] == ["active.txt"]

    dedup_report = DedupEngine(env["db"], cfg).find_duplicates()
    assert dedup_report.warnings == []
    assert dedup_report.total_groups == 0


def test_updating_ignore_dirs_prunes_existing_indexed_files(env):
    ws: Path = env["workspace"]
    keep_file = ws / "keep.txt"
    dist_dir = ws / "dist_out"
    dist_dir.mkdir()
    ignored_file = dist_dir / "bundle.txt"
    keep_file.write_text("shared keyword", encoding="utf-8")
    ignored_file.write_text("shared keyword", encoding="utf-8")

    cfg_path = str(env["data_dir"] / "config.json")
    app = create_app(config=env["config"], config_path=cfg_path, start_watcher=False, start_scheduler=False)
    with TestClient(app) as client:
        assert client.post("/api/scan", json={}).json()["stats"]["indexed"] == 2
        assert client.get("/api/search", params={"q": "shared"}).json()["total"] == 2

        new_ignores = [*app.state.config.ignore_dirs, "dist_out"]
        upd = client.put("/api/config", json={"ignore_dirs": new_ignores})
        assert upd.status_code == 200

        after = client.get("/api/search", params={"q": "shared"}).json()
        assert after["total"] == 1
        assert [i["filename"] for i in after["items"]] == ["keep.txt"]


def test_watcher_toggle_with_empty_dirs_and_callback(env):
    ws: Path = env["workspace"]
    cfg = env["config"]
    cfg.watch_dirs = []
    cfg.enable_watchdog = True
    cfg_path = str(env["data_dir"] / "config.json")
    callback_events: list[bool] = []
    app = create_app(
        config=cfg,
        config_path=cfg_path,
        start_watcher=True,
        start_scheduler=False,
        on_watcher_change=callback_events.append,
    )
    with TestClient(app) as client:
        # Toggling while no watch_dirs exist must not lock watcher_paused=True
        res = client.post("/api/watcher/toggle", json={"action": "toggle"})
        assert res.status_code == 200
        assert res.json()["running"] is False
        assert app.state.watcher_paused is False

        # Adding first watch_dir starts watcher automatically and triggers callback
        upd = client.put("/api/config", json={"watch_dirs": [str(ws)]})
        assert upd.status_code == 200
        assert app.state.watcher.is_running is True
        assert callback_events[-1] is True


def test_desktop_window_minimize_toggle_maximize_and_bridge_missing_file(env):
    ws: Path = env["workspace"]
    cfg_path = str(env["data_dir"] / "desktop_win_cfg.json")
    desk = DesktopApplication(config_path=cfg_path)
    try:
        fake_win = MagicMock()
        desk.window = fake_win

        # Minimize -> toggle_window should show/restore instead of hiding
        desk.minimize_window()
        fake_win.minimize.assert_called_once()
        desk.toggle_window()
        fake_win.show.assert_called_once()
        fake_win.restore.assert_called_once()
        fake_win.hide.assert_not_called()

        # Maximize -> hide -> show should re-apply maximize
        fake_win.reset_mock()
        assert desk.toggle_maximize() is True
        fake_win.maximize.assert_called_once()
        desk.hide_window()
        fake_win.reset_mock()
        desk.show_window()
        fake_win.show.assert_called_once()
        fake_win.maximize.assert_called_once()

        # DesktopBridge checks file existence before invoking OS shell
        desk.config.watch_dirs = [str(ws)]
        bridge = DesktopBridge(desk)
        missing = str(ws / "does_not_exist.txt")
        with pytest.raises(FileNotFoundError, match="文件不存在"):
            bridge.open_file(missing)
        with pytest.raises(FileNotFoundError, match="文件不存在"):
            bridge.reveal_in_explorer(missing)
    finally:
        desk._cleanup()


def test_unauthorized_rule_target_dir_gives_chinese_guidance(env):
    ws: Path = env["workspace"]
    outside = env["tmp_path"] / "unlisted_archive"
    outside.mkdir()
    (ws / "sample.txt").write_text("hello", encoding="utf-8")
    env["scanner"].scan_paths()

    with pytest.raises(ValueError, match="允许归档到的外部目录"):
        env["rules"].build_plan(
            [
                Rule(
                    name="Outside archive",
                    condition=RuleCondition(extensions=[".txt"]),
                    action=RuleAction(type="move", target_dir=str(outside)),
                )
            ],
            persist=False,
        )


def test_uvicorn_startup_default_timeout_accommodates_cold_boot():
    import inspect
    from app import UvicornServerThread

    sig = inspect.signature(UvicornServerThread.start_and_wait)
    assert sig.parameters["timeout"].default >= 30.0
