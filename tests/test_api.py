from __future__ import annotations

import threading
import time
from pathlib import Path

from tests.conftest import local_client as TestClient

from main import create_app


def test_fastapi_endpoints_end_to_end_and_offline_docs_disabled(env):
    ws: Path = env["workspace"]
    config = env["config"]

    (ws / "合同草案.txt").write_text("甲方与乙方签署本地文件助手技术合作合同。", encoding="utf-8")
    (ws / "dup_a.txt").write_text("duplicate payload 123456", encoding="utf-8")
    (ws / "dup_b.txt").write_text("duplicate payload 123456", encoding="utf-8")

    app = create_app(config=config, start_watcher=False)
    with TestClient(app) as client:
        # Offline check: /docs and /redoc must be disabled (404)
        assert client.get("/docs").status_code == 404
        assert client.get("/redoc").status_code == 404

        # 1. /api/status
        status_resp = client.get("/api/status")
        assert status_resp.status_code == 200
        status_data = status_resp.json()
        assert status_data["offline_only"] is True
        assert status_data["sqlite"]["journal_mode"].lower() == "wal"
        assert status_data["sqlite"]["busy_timeout"] == 10000

        # 2. /api/scan
        scan_resp = client.post("/api/scan", json={})
        assert scan_resp.status_code == 200
        assert scan_resp.json()["stats"]["indexed"] == 3

        # 3. /api/search (2-char Chinese + 3+-char Chinese)
        search_short = client.get("/api/search", params={"q": "合同"})
        assert search_short.status_code == 200
        assert search_short.json()["total"] == 1

        search_long = client.get("/api/search", params={"q": "技术合作合同"})
        assert search_long.status_code == 200
        assert search_long.json()["total"] == 1

        # 4. /api/dedup
        dedup_resp = client.get("/api/dedup")
        assert dedup_resp.status_code == 200
        dedup_data = dedup_resp.json()
        assert dedup_data["total_groups"] == 1
        assert dedup_data["total_duplicate_files"] == 2

        # 5. /api/rules/plan (Dry-Run)
        archive_dir = ws / "Contracts"
        plan_resp = client.post(
            "/api/rules/plan",
            json={
                "rules": [
                    {
                        "name": "Move Contracts",
                        "condition": {"filename_regex": r"^合同.*\.txt$"},
                        "action": {"type": "move", "target_dir": str(archive_dir)},
                    }
                ]
            },
        )
        assert plan_resp.status_code == 200
        plan_data = plan_resp.json()
        assert plan_data["total_matched"] == 1
        assert (ws / "合同草案.txt").exists()

        # 6. /api/rules/execute
        exec_resp = client.post(
            "/api/rules/execute",
            json={"plan_id": plan_data["plan_id"]},
        )
        assert exec_resp.status_code == 200
        exec_data = exec_resp.json()
        assert exec_data["status"] == "completed"
        batch_id = exec_data["batch_id"]
        assert (archive_dir / "合同草案.txt").exists()

        # 7. /api/tx/history & detail
        hist_resp = client.get("/api/tx/history")
        assert hist_resp.status_code == 200
        assert hist_resp.json()["total"] == 1

        detail_resp = client.get(f"/api/tx/history/{batch_id}")
        assert detail_resp.status_code == 200
        assert len(detail_resp.json()["logs"]) == 1

        # 8. /api/tx/rollback/{batch_id}
        rb_resp = client.post(f"/api/tx/rollback/{batch_id}", json={})
        assert rb_resp.status_code == 200
        assert rb_resp.json()["status"] == "rolled_back"
        assert (ws / "合同草案.txt").exists()
        assert not archive_dir.exists()


def test_background_scan_progress_and_cancel_endpoints(env, monkeypatch):
    from core import scanner as scanner_module

    ws: Path = env["workspace"]
    config = env["config"]
    (ws / "alpha.txt").write_text("alpha document", encoding="utf-8")
    (ws / "beta.txt").write_text("beta document", encoding="utf-8")

    app = create_app(config=config, start_watcher=False, start_scheduler=False)
    with TestClient(app) as client:
        idle = client.get("/api/scan/progress")
        assert idle.status_code == 200
        assert idle.json()["is_scanning"] is False
        assert idle.json()["phase"] == "idle"

        # 1. Background scan completes and updates /api/scan/progress + /api/status
        start_resp = client.post("/api/scan", json={"background": True})
        assert start_resp.status_code == 200
        start_data = start_resp.json()
        assert start_data["status"] == "started"
        assert start_data["scan_id"] >= 1

        deadline = time.monotonic() + 5.0
        final_prog = None
        while time.monotonic() < deadline:
            prog = client.get("/api/scan/progress").json()
            if not prog["is_scanning"] and prog["scan_id"] == start_data["scan_id"]:
                final_prog = prog
                break
            time.sleep(0.02)

        assert final_prog is not None
        assert final_prog["phase"] == "completed"
        assert final_prog["percent"] == 100.0
        assert final_prog["indexed"] == 2

        status_data = client.get("/api/status").json()
        assert status_data["scanner"]["progress"]["phase"] == "completed"
        assert status_data["scanner"]["progress"]["scan_id"] == start_data["scan_id"]

        # 2. Cancelling a blocked background scan stops cleanly
        time.sleep(0.02)
        (ws / "alpha.txt").write_text("alpha modified", encoding="utf-8")
        (ws / "beta.txt").write_text("beta modified", encoding="utf-8")

        entered = threading.Event()
        release = threading.Event()
        real_parse = scanner_module.parse_file

        def slow_parse(path, *args, **kwargs):
            entered.set()
            release.wait(timeout=5.0)
            return real_parse(path, *args, **kwargs)

        monkeypatch.setattr(scanner_module, "parse_file", slow_parse)
        cancel_start = client.post("/api/scan", json={"background": True}).json()
        assert cancel_start["status"] == "started"
        assert entered.wait(timeout=3.0)

        cancel_resp = client.post("/api/scan/cancel")
        assert cancel_resp.status_code == 200
        assert cancel_resp.json()["cancel_requested"] is True
        release.set()

        deadline = time.monotonic() + 5.0
        cancelled_prog = None
        while time.monotonic() < deadline:
            prog = client.get("/api/scan/progress").json()
            if not prog["is_scanning"] and prog["scan_id"] == cancel_start["scan_id"]:
                cancelled_prog = prog
                break
            time.sleep(0.02)

        assert cancelled_prog is not None
        assert cancelled_prog["phase"] == "cancelled"
        assert cancelled_prog["processed_files"] == 1


def test_dedup_rule_tx_progress_endpoints(env):
    ws: Path = env["workspace"]
    config = env["config"]
    (ws / "copy_a.txt").write_text("identical bytes 12345", encoding="utf-8")
    (ws / "copy_b.txt").write_text("identical bytes 12345", encoding="utf-8")

    app = create_app(config=config, start_watcher=False, start_scheduler=False)
    with TestClient(app) as client:
        assert client.post("/api/scan", json={}).status_code == 200

        # 1. Dedup background start + progress poll
        start_resp = client.post("/api/dedup/start", json={})
        assert start_resp.status_code == 200
        start_data = start_resp.json()
        assert start_data["status"] == "started"
        assert start_data["job_id"] >= 1

        deadline = time.monotonic() + 5.0
        final_dedup = None
        while time.monotonic() < deadline:
            prog_data = client.get("/api/dedup/progress").json()
            if not prog_data["progress"]["is_running"] and prog_data["progress"]["job_id"] == start_data["job_id"]:
                final_dedup = prog_data
                break
            time.sleep(0.02)

        assert final_dedup is not None
        assert final_dedup["progress"]["phase"] == "completed"
        assert final_dedup["progress"]["percent"] == 100.0
        assert final_dedup["report"]["total_groups"] == 1

        # 2. Rule plan progress & transaction progress endpoints
        dest = ws / "Moved"
        plan_resp = client.post(
            "/api/rules/plan",
            json={
                "rules": [
                    {
                        "name": "Move txt",
                        "condition": {"extensions": [".txt"]},
                        "action": {"type": "move", "target_dir": str(dest)},
                    }
                ]
            },
        )
        assert plan_resp.status_code == 200
        plan_prog = client.get("/api/rules/plan/progress").json()
        assert plan_prog["phase"] == "completed"
        assert plan_prog["percent"] == 100.0
        assert plan_prog["matched_files"] == 2

        exec_resp = client.post("/api/rules/execute", json={"plan_id": plan_resp.json()["plan_id"]})
        assert exec_resp.status_code == 200
        tx_prog = client.get("/api/tx/progress").json()
        assert tx_prog["operation"] == "execute"
        assert tx_prog["phase"] == "completed"
        assert tx_prog["percent"] == 100.0
        assert tx_prog["succeeded_items"] == 2
