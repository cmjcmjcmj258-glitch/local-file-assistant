from __future__ import annotations

import errno
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from tests.conftest import local_client as TestClient

from ai.llm_manager import OnDemandLLMManager
from app import DesktopApplication
from core.path_utils import (
    normalize_path,
    safe_move_file,
    sanitize_filename_part,
    validate_safe_target_path,
)
from core.rules import ExecutionPlan, PlanItem, Rule, RuleAction, RuleCondition
from desktop.tray import TrayController
from main import create_app


def test_windows_path_normalization_reserved_names_and_traversal_guards(env):
    ws: Path = env["workspace"]
    scanner = env["scanner"]
    rules_engine = env["rules"]
    tx = env["tx"]

    # 1) NUL byte & mixed separators with \\?\ prefix
    with pytest.raises(ValueError):
        normalize_path("C:\\temp\\bad\x00file.txt")
    with pytest.raises(ValueError):
        validate_safe_target_path(str(ws / "sub" / ".." / "escape.txt"))

    norm_unc = normalize_path("\\\\?\\C:/Users/test/文档.txt")
    assert norm_unc.endswith("C:\\Users\\test\\文档.txt")

    # 2) Windows reserved device names sanitized
    assert sanitize_filename_part("CON") == "_CON"
    assert sanitize_filename_part("nul.txt") == "_nul.txt"
    assert sanitize_filename_part("COM1") == "_COM1"
    assert sanitize_filename_part("..") == "unknown"

    # 3) Rule traversal and protected internal directory blocked in RuleEngine
    sample = ws / "doc.txt"
    sample.write_text("hello", encoding="utf-8")
    scanner.scan_paths()

    with pytest.raises(ValueError, match="Path traversal"):
        rules_engine.build_plan(
            [
                Rule(
                    name="Traversal",
                    condition=RuleCondition(extensions=[".txt"]),
                    action=RuleAction(type="move", target_dir=str(ws) + "\\..\\outside"),
                )
            ],
            persist=False,
        )

    with pytest.raises(ValueError, match="protected internal"):
        rules_engine.build_plan(
            [
                Rule(
                    name="Into Quarantine",
                    condition=RuleCondition(extensions=[".txt"]),
                    action=RuleAction(type="move", target_dir=str(env["data_dir"] / "quarantine")),
                )
            ],
            persist=False,
        )

    # 4) Inline Plan targeting protected internal directory is blocked by TransactionEngine
    st = os.stat(sample)
    bad_plan = ExecutionPlan(
        plan_id="inline-bad",
        summary="bad inline",
        created_at="2026-01-01T00:00:00Z",
        total_matched=1,
        executable_count=1,
        items=[
            PlanItem(
                seq=1,
                rule_name="Inline",
                op_type="move",
                src_path=str(sample),
                dst_path=str(env["data_dir"] / "hijack.txt"),
                resolved_dst_path=str(env["data_dir"] / "hijack.txt"),
                file_size=int(st.st_size),
                file_mtime_ns=int(st.st_mtime_ns),
            )
        ],
    )
    res = tx.execute_plan(plan=bad_plan)
    assert res.status == "failed"
    assert res.failed_items == 1
    assert sample.exists()


def test_file_open_and_reveal_reject_outside_watch_dirs_and_internal_paths(env):
    ws: Path = env["workspace"]
    outside_file = env["tmp_path"] / "outside.txt"
    outside_file.write_text("secret outside", encoding="utf-8")
    inside_file = ws / "inside.txt"
    inside_file.write_text("allowed inside", encoding="utf-8")

    app = create_app(config=env["config"], start_watcher=False, start_scheduler=False)
    with TestClient(app) as client:
        client.post("/api/scan", json={})

        # Outside watch_dirs -> 403
        r_out = client.post("/api/files/open", json={"path": str(outside_file)})
        assert r_out.status_code == 403

        # Protected data_dir (assistant.db) -> 403
        r_db = client.post("/api/files/reveal", json={"path": env["config"].resolved_db_path})
        assert r_db.status_code == 403


def test_safe_move_cross_volume_success_and_locked_source_rollback(tmp_path, monkeypatch):
    src = tmp_path / "src.bin"
    dst_dir = tmp_path / "dst_vol"
    dst_dir.mkdir()
    dst = dst_dir / "dst.bin"
    payload = b"cross-volume-payload-123456"
    src.write_bytes(payload)

    real_rename = os.rename

    def fake_exdev_rename(s, d):
        if Path(s) == src and Path(d) == dst:
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        return real_rename(s, d)

    monkeypatch.setattr("core.path_utils.os.rename", fake_exdev_rename)

    # 1) Cross-volume move succeeds cleanly with no staging leftovers
    safe_move_file(src, dst)
    assert not src.exists()
    assert dst.read_bytes() == payload
    assert [p.name for p in dst_dir.iterdir()] == ["dst.bin"]

    # 2) Cross-volume move when source unlink fails (file locked) -> dst must be rolled back (no duplicate!)
    src2 = tmp_path / "locked_src.bin"
    dst2 = dst_dir / "dst2.bin"
    src2.write_bytes(payload)

    def fake_exdev_rename2(s, d):
        if Path(s) == src2 and Path(d) == dst2:
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        return real_rename(s, d)

    real_unlink = Path.unlink

    def fake_unlink(self, missing_ok=False):
        if self.name == "locked_src.bin":
            raise PermissionError(32, "Locked by external process")
        return real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr("core.path_utils.os.rename", fake_exdev_rename2)
    monkeypatch.setattr(Path, "unlink", fake_unlink)
    monkeypatch.setattr("core.path_utils._delete_windows_move_source", lambda *_: fake_unlink(src2))

    with pytest.raises(PermissionError):
        safe_move_file(src2, dst2)

    assert src2.read_bytes() == payload
    assert not dst2.exists()
    assert [p.name for p in dst_dir.iterdir()] == ["dst.bin"]


def test_transaction_partial_failure_and_quarantine_existing_rollback_retry(env, monkeypatch):
    ws: Path = env["workspace"]
    scanner = env["scanner"]
    rules_engine = env["rules"]
    tx = env["tx"]

    # Test 1: mid-batch directory creation failure preserves created_dirs and rolls back applied items
    f1 = ws / "a_first.txt"
    f2 = ws / "b_second.txt"
    f1.write_text("first", encoding="utf-8")
    f2.write_text("second", encoding="utf-8")
    scanner.scan_paths()

    dest_ok = ws / "DestOK" / "Nested"
    dest_fail = ws / "DestFail"
    plan = ExecutionPlan(
        plan_id="p-mkdir-fail",
        summary="partial mkdir fail",
        created_at="2026-01-01T00:00:00Z",
        total_matched=2,
        executable_count=2,
        items=[
            PlanItem(
                seq=1,
                rule_name="R1",
                op_type="move",
                src_path=str(f1),
                dst_path=str(dest_ok / "a_first.txt"),
                resolved_dst_path=str(dest_ok / "a_first.txt"),
                file_size=5,
                file_mtime_ns=int(os.stat(f1).st_mtime_ns),
            ),
            PlanItem(
                seq=2,
                rule_name="R2",
                op_type="move",
                src_path=str(f2),
                dst_path=str(dest_fail / "b_second.txt"),
                resolved_dst_path=str(dest_fail / "b_second.txt"),
                file_size=6,
                file_mtime_ns=int(os.stat(f2).st_mtime_ns),
            ),
        ],
    )

    from core.path_utils import ensure_parent_dir as real_ensure_parent_dir

    def fake_ensure_parent(p):
        if "DestFail" in str(p):
            raise PermissionError(5, "Cannot create directory")
        return real_ensure_parent_dir(p)

    monkeypatch.setattr("core.transaction.ensure_parent_dir", fake_ensure_parent)

    res = tx.execute_plan(plan=plan, continue_on_error=True)
    assert res.status == "partial_failed"
    assert res.succeeded_items == 1
    assert res.failed_items == 1
    assert len(res.created_dirs) == 2  # DestOK and DestOK/Nested persisted

    monkeypatch.setattr("core.transaction.ensure_parent_dir", real_ensure_parent_dir)
    rb = tx.rollback_batch(res.batch_id)
    assert rb.status == "rolled_back"
    assert f1.exists() and f2.exists()
    assert not (ws / "DestOK").exists()

    # Test 2: quarantine_existing partial rollback retry when backup restore fails on first try
    src_dir = ws / "q_src"
    dst_dir = ws / "q_dst"
    src_dir.mkdir()
    dst_dir.mkdir()
    s_file = src_dir / "item.txt"
    d_file = dst_dir / "item.txt"
    s_file.write_text("NEW", encoding="utf-8")
    d_file.write_text("OLD_BACKUP", encoding="utf-8")
    scanner.scan_paths()

    q_plan = rules_engine.build_plan(
        [
            Rule(
                name="Replace with backup",
                condition=RuleCondition(extensions=[".txt"], path_prefix=str(src_dir)),
                action=RuleAction(
                    type="move",
                    target_dir=str(dst_dir),
                    conflict_policy="quarantine_existing",
                ),
            )
        ]
    )
    q_exec = tx.execute_plan(plan_id=q_plan.plan_id)
    assert q_exec.status == "completed"
    assert d_file.read_text(encoding="utf-8") == "NEW"

    real_safe_move = safe_move_file
    fail_once = {"flag": True}

    def fake_move_fail_backup(src_p, dst_p, **kwargs):
        if fail_once["flag"] and "backup_" in str(src_p):
            fail_once["flag"] = False
            raise PermissionError(32, "Backup locked temporarily")
        return real_safe_move(src_p, dst_p, **kwargs)

    monkeypatch.setattr("core.transaction.safe_move_file", fake_move_fail_backup)
    rb_partial = tx.rollback_batch(q_exec.batch_id)
    assert rb_partial.status == "rollback_partial_failed"
    assert s_file.read_text(encoding="utf-8") == "NEW"
    assert not d_file.exists()

    # Retry rollback now that lock is cleared -> Step B restores OLD_BACKUP back to d_file!
    monkeypatch.setattr("core.transaction.safe_move_file", real_safe_move)
    rb_retry = tx.rollback_batch(q_exec.batch_id)
    assert rb_retry.status == "rolled_back"
    assert rb_retry.restored_items == 1
    assert d_file.read_text(encoding="utf-8") == "OLD_BACKUP"


def test_sqlite_concurrent_readers_and_writers_no_database_locked(env):
    db = env["db"]
    ws: Path = env["workspace"]
    errors: list[BaseException] = []
    lock = threading.Lock()

    def writer_worker(worker_id: int) -> None:
        try:
            for i in range(20):
                p = str(ws / f"w{worker_id}_f{i}.txt")
                fid = db.upsert_file(
                    path=p,
                    size=100 + i,
                    mtime_ns=1_000_000 + i,
                    ctime_ns=None,
                    metadata={"worker": worker_id},
                    index_state="indexed",
                    content=f"并发写入测试文档 worker {worker_id} item {i}",
                )
                db.enqueue_ai_task(
                    file_id=fid,
                    task_type="text_embed",
                    file_mtime_ns=1_000_000 + i,
                )
        except BaseException as exc:
            with lock:
                errors.append(exc)

    def reader_worker() -> None:
        try:
            for _ in range(30):
                db.search_files(q="并发写入")
                db.get_status_stats()
                db.get_ai_queue_stats()
        except BaseException as exc:
            with lock:
                errors.append(exc)

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(writer_worker, idx) for idx in range(4)]
        futures.extend(pool.submit(reader_worker) for _ in range(4))
        for fut in futures:
            fut.result()

    assert errors == [], f"Unexpected SQLite concurrency errors: {errors}"
    assert db.get_status_stats()["total_files"] == 80


def test_tray_self_thread_stop_and_desktop_cleanup_isolation(env, monkeypatch):
    # 1) Calling TrayController.stop() from INSIDE its own thread must not raise RuntimeError
    holder: dict[str, TrayController] = {}
    stop_errors: list[BaseException] = []

    class _FakeIcon:
        def __init__(self, *args, **kwargs):
            self.stopped = False

        def run(self):
            try:
                holder["tray"].stop()
            except BaseException as exc:
                stop_errors.append(exc)

        def stop(self):
            self.stopped = True

        def update_menu(self):
            pass

    monkeypatch.setattr("desktop.tray.pystray.Icon", _FakeIcon)
    tray = TrayController(
        on_open=lambda: None,
        on_toggle_watcher=lambda: None,
        on_scan=lambda: None,
        on_quit=lambda: None,
        is_watcher_running=lambda: False,
        get_hotkey=lambda: "Alt+Space",
    )
    holder["tray"] = tray
    tray.start()
    time.sleep(0.15)
    assert stop_errors == []

    # 2) DesktopApplication._cleanup isolates errors so all components still shut down cleanly
    cfg_path = str(env["data_dir"] / "desktop_cfg.json")
    desk = DesktopApplication(config_path=cfg_path)
    calls: list[str] = []

    monkeypatch.setattr(desk.hotkey_ctrl, "stop", lambda: (_ for _ in ()).throw(RuntimeError("hotkey boom")))
    monkeypatch.setattr(desk.tray_ctrl, "stop", lambda: calls.append("tray"))
    monkeypatch.setattr(desk.api_app.state.watcher, "stop", lambda: calls.append("watcher"))
    monkeypatch.setattr(desk.api_app.state.scheduler, "stop", lambda: calls.append("scheduler"))
    monkeypatch.setattr(desk.api_app.state.llm, "shutdown", lambda: calls.append("llm"))
    monkeypatch.setattr(desk.server, "stop", lambda: calls.append("server"))

    desk._cleanup()
    assert calls == ["tray", "watcher", "scheduler", "llm", "server"]


def test_llm_concurrent_ensure_running_spawns_only_once(env, monkeypatch):
    config = env["config"]
    fake_bin = env["data_dir"] / "llama-server.exe"
    fake_gguf = env["data_dir"] / "model.gguf"
    fake_bin.write_text("stub", encoding="utf-8")
    fake_gguf.write_bytes(b"GGUF")
    config.llama_server_bin = str(fake_bin)
    config.llm_model_path = str(fake_gguf)

    class _HealthHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return None

        def do_GET(self):
            time.sleep(0.1)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')

    srv = HTTPServer(("127.0.0.1", 0), _HealthHandler)
    config.llm_port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    class _Proc:
        def __init__(self):
            self.pid = 55555
            self.terminated = False

        def poll(self):
            return 0 if self.terminated else None

        def terminate(self):
            self.terminated = True

        def kill(self):
            self.terminated = True

        def wait(self, timeout=None):
            return 0

    spawned: list[_Proc] = []
    monkeypatch.setattr(
        "ai.llm_manager.subprocess.Popen",
        lambda *a, **kw: (spawned.append(_Proc()) or spawned[-1]),
    )

    llm = OnDemandLLMManager(config, reaper_interval_seconds=1.0)
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(llm.ensure_running) for _ in range(4)]
            for f in futs:
                f.result()
        assert len(spawned) == 1
        assert llm.status()["running"] is True
    finally:
        llm.shutdown()
        srv.shutdown()
        srv.server_close()

    assert spawned[0].terminated is True
    assert llm.status()["running"] is False
