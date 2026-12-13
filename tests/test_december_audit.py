"""Regression cases from the December 12 handover. All fixtures are disposable."""
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from conftest import local_client
from core.config import AppConfig, default_config_path, save_config
from core.rules import Rule, RuleAction, RuleCondition
from core.scanner import DirectoryWatcher
from core.search import HybridSearchEngine
from main import create_app


def preview(env, kind="quarantine", target=None):
    env["scanner"].scan_paths()
    return env["rules"].build_plan([Rule(
        name="audit", condition=RuleCondition(filename_regex="^one[.]txt$"),
        action=RuleAction(type=kind, target_dir=str(target) if target else None,
                          conflict_policy="quarantine_existing"),
    )])


@pytest.mark.parametrize("step", ["apply", "restore", "backup", "restore_backup"])
def test_replacement_while_recording_step(env, monkeypatch, step):
    src = env["workspace"] / "one.txt"
    src.write_bytes(b"original")
    dest = env["workspace"] / "target"
    dest.mkdir()
    if "backup" in step:
        (dest / src.name).write_bytes(b"previous")
    plan = preview(env, "move", dest)
    record = env["db"].record_file_step
    replaced = []

    def replace(log_id, op, path, target, identity):
        record(log_id, op, path, target, identity)
        if op == step:
            new = env["tmp_path"] / "replacement"
            new.write_bytes(b"replaced")
            new.replace(path)
            replaced.append(Path(path))

    monkeypatch.setattr(env["db"], "record_file_step", replace)
    result = env["tx"].execute_plan(plan_id=plan.plan_id)
    if step.startswith("restore"):
        result = env["tx"].rollback_batch(result.batch_id)
    assert result.failed_items == 1
    assert replaced[0].read_bytes() == b"replaced"


def test_same_size_time_edit_and_stale_duplicate_report(env):
    root = env["workspace"]
    a, b, c = [root / name for name in ("one.txt", "two.txt", "three.txt")]
    a.write_bytes(b"original")
    b.write_bytes(a.read_bytes())
    c.write_bytes(b"replaced")
    app = create_app(env["config"], start_watcher=False, start_scheduler=False)
    with local_client(app) as client:
        plan = preview(env)
        report = client.get("/api/dedup").json()
        assert report["total_groups"] == 1
        old = a.stat()
        a.write_bytes(c.read_bytes())
        os.utime(a, ns=(old.st_atime_ns, old.st_mtime_ns))
        resp = client.post("/api/dedup/plan", json={"paths": [str(a)], "report_id": report["report_id"]})
        assert resp.status_code == 409
        assert env["tx"].execute_plan(plan_id=plan.plan_id).failed_items == 1
        assert a.exists()
        assert env["scanner"].scan_paths().indexed == 1
        assert env["db"].search_files(q="replaced")[1] == 2
        assert client.get("/api/dedup").json()["groups"][0]["files"][1]["path"] == str(c)


def test_scope_change_invalidates_preview_and_in_flight_scan(env, monkeypatch):
    import core.scanner as scanner

    folder = env["workspace"] / "ignore-me"
    folder.mkdir()
    path = folder / "one.txt"
    path.write_text("initial")
    plan = preview(env)
    path.write_text("updated")
    parse = scanner.parse_file
    app = create_app(env["config"], start_watcher=False, start_scheduler=False)
    with local_client(app) as client:
        def during_parse(*args, **kwargs):
            assert client.put("/api/config", json={"ignore_dirs": [folder.name]}).status_code == 200
            return parse(*args, **kwargs)

        monkeypatch.setattr(scanner, "parse_file", during_parse)
        app.state.scanner.scan_paths()
        assert env["db"].get_file_by_path(str(path)) is None
        path.write_text("initial")
        with pytest.raises(ValueError, match="excluded"):
            app.state.tx.execute_plan(plan_id=plan.plan_id)
        assert path.exists()


@pytest.mark.parametrize("conflict", [True, False])
def test_rollback_recovers_user_and_model_metadata(env, conflict):
    src = env["workspace"] / "one.txt"
    src.write_bytes(b"original")
    target = env["workspace"] / "sub"
    target.mkdir()
    tagged = target / src.name if conflict else src
    tagged.write_bytes(b"tagged")
    plan = preview(env, "move" if conflict else "quarantine", target if conflict else None)
    db = env["db"]
    fid = db.get_file_by_path(str(tagged))["id"]
    db.set_file_tags(fid, ["manual"])
    db.save_file_summary_and_tags(fid, "note", ["auto"], model_name="fixture")
    before = db.get_file_summary_and_tags(fid)
    result = env["tx"].execute_plan(plan_id=plan.plan_id)
    if not conflict:
        src.write_bytes(b"occupied")
        tagged = src.with_name("one_1.txt")
    rb = env["tx"].rollback_batch(result.batch_id, conflict_policy="rename_restored")
    assert rb.restored_items == 1
    assert (rb.logs[0].restored_backup_path if conflict else rb.logs[0].restored_path) == str(tagged)
    assert tagged.read_bytes() == b"tagged"
    fid = db.get_file_by_path(str(tagged))["id"]
    assert db.get_file_summary_and_tags(fid) == before


def test_archive_refresh_only_registered_files(env):
    src = env["workspace"] / "one.txt"
    src.write_text("before")
    archive = env["tmp_path"] / "external"
    archive.mkdir()
    env["config"].archive_dirs = [str(archive)]
    plan = preview(env, "move", archive)
    assert env["tx"].execute_plan(plan_id=plan.plan_id).succeeded_items == 1
    (archive / "private.txt").write_text("private")
    dst = archive / src.name
    dst.write_text("after")
    env["scanner"].scan_paths()
    assert env["db"].search_files(q="after")[1] == 1
    assert env["db"].search_files(q="private")[1] == 0
    dst.unlink()
    env["scanner"].scan_paths()
    assert env["db"].search_files(q="after")[1] == 0


def test_scan_continues_past_invalid_time(env, monkeypatch):
    root = env["workspace"]
    (root / "good.txt").write_text("good")
    (root / "bad.txt").write_text("bad")
    original = env["db"].upsert_file

    def overflow(**kwargs):
        if kwargs["path"].endswith("bad.txt"):
            raise OverflowError("out of range")
        return original(**kwargs)

    monkeypatch.setattr(env["db"], "upsert_file", overflow)
    stats = env["scanner"].scan_paths()
    assert stats.errors == stats.indexed == 1


def test_semantic_sql_paging_beyond_bind_limit(env, monkeypatch):
    db = env["db"]
    prefix = str(env["workspace"]) + os.sep
    with db.write_tx() as conn:
        conn.execute("""
            WITH RECURSIVE n(i) AS (VALUES(1) UNION ALL SELECT i+1 FROM n WHERE i<32767)
            INSERT INTO files(path,path_norm,dir_path,filename,stem,ext,size,mtime_ns,created_at,updated_at)
            SELECT ?||i, ?||i, ?, i, i, '', 1, i, '', '' FROM n
        """, (prefix, os.path.normcase(prefix), prefix))
        conn.execute("INSERT INTO files_fts(rowid,filename,content,path) SELECT id,filename,'orchard',path FROM files")
    db.set_file_tags(1, ["manual"])
    # Exercise actual hybrid pagination; an empty vector table now reports fallback.
    db.upsert_text_embedding(1, np.ones(512, dtype=np.float32))
    embedder = create_app(env["config"], start_watcher=False, start_scheduler=False).state.embedder
    monkeypatch.setattr(embedder, "is_text_ready", lambda: True)
    monkeypatch.setattr(embedder, "encode_text", lambda q: np.ones(512, dtype=np.float32))
    engine = HybridSearchEngine(env["config"], db, embedder)
    for offset, expected in [(0, 80), (32760, 7)]:
        result = engine.search(q="orchard", mode="semantic", offset=offset, limit=80)
        assert not result.degraded_reason and result.total == 32767 and len(result.items) == expected
    assert engine.search(q="orchard manual").total == 1


def test_vector_profile_invalidates_only_changed_family(env):
    db = env["db"]
    cfg = env["config"]
    db.sync_vector_models(cfg)
    (env["workspace"] / "one.txt").write_text("test")
    env["scanner"].scan_paths()
    fid = db.get_files_under_dir()[0]["id"]
    db.set_file_tags(fid, ["keep"])
    vec = np.ones(512, dtype=np.float32)
    db.upsert_text_embedding(fid, vec)
    db.upsert_image_embedding(fid, vec)
    cfg.text_embedding_model_path = "alternative.onnx"
    assert db.sync_vector_models(cfg)
    assert not db.search_text_embeddings(vec)
    assert db.search_image_embeddings(vec)
    assert db.get_file_summary_and_tags(fid)["tags"] == ["keep"]
    cfg.text_embedding_dim = 384
    assert db.sync_vector_models(cfg)
    db.upsert_text_embedding(fid, vec[:384])
    assert db.search_text_embeddings(vec[:384])


def test_source_config_and_portable_protection(tmp_path, monkeypatch):
    monkeypatch.delenv("LFA_CONFIG_PATH", raising=False)
    monkeypatch.setattr("core.paths.PROJECT_ROOT", tmp_path)
    assert Path(default_config_path()) == tmp_path / "data/config.json"
    save_config(AppConfig(watch_dirs=[str(tmp_path)]), tmp_path / "config.json")
    assert Path(default_config_path()) == tmp_path / "config.json"
    install = tmp_path / "app"
    install.mkdir()
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(install / "FileAssistant.exe"))
    cfg = AppConfig(watch_dirs=[str(tmp_path)])
    for name in ("FileAssistant.exe", "_internal/ui/app.js", "logs/file.log", "bin/llama-server.exe"):
        assert not cfg.is_authorized_path(install / name)


def test_watcher_resumes_after_slow_worker_exit(env):
    cfg = env["config"]
    watcher = DirectoryWatcher(cfg, env["scanner"], env["db"])
    release = threading.Event()
    worker = threading.Thread(target=release.wait, args=(10,), daemon=True)
    worker.start()
    watcher._worker_thread = worker
    watcher._stop_event.set()
    try:
        watcher.start()
        release.set()
        deadline = time.monotonic() + 6
        while not watcher.is_running and time.monotonic() < deadline:
            time.sleep(.05)
        path = env["workspace"] / "arrived.txt"
        path.write_text("signal")
        while time.monotonic() < deadline and not env["db"].get_file_by_path(str(path)):
            time.sleep(.05)
        assert env["db"].get_file_by_path(str(path))
    finally:
        release.set()
        watcher.stop()


def test_successful_compensation_is_not_undoable(env, monkeypatch):
    src = env["workspace"] / "one.txt"
    src.write_bytes(b"new")
    dest = env["workspace"] / "folder"
    dest.mkdir()
    old = dest / src.name
    old.write_bytes(b"old")
    plan = preview(env, "move", dest)
    move = env["tx"]._move_step

    def fail_apply(log_id, step, *args):
        if step == "apply":
            raise PermissionError("locked")
        move(log_id, step, *args)

    monkeypatch.setattr(env["tx"], "_move_step", fail_apply)
    result = env["tx"].execute_plan(plan_id=plan.plan_id)
    history = env["db"].get_batch_with_logs(result.batch_id)
    assert not history["can_rollback"]
    operation = next(row for row in history["logs"] if row["src_path"] == str(src))
    assert operation["status"] == "compensated"
    assert operation["backup_path"] is None
    assert old.read_bytes() == b"old" and src.read_bytes() == b"new"


@pytest.mark.skipif(os.name != "nt", reason="Windows case-insensitive paths")
def test_case_only_rename_recovers_interrupted_step(env, monkeypatch):
    src = env["workspace"] / "Report.TXT"
    src.write_text("example")
    env["scanner"].scan_paths()
    plan = env["rules"].build_plan([Rule(
        name="case", action=RuleAction(type="rename", filename_template="report.TXT")
    )])
    with monkeypatch.context() as patch:
        def interrupt(*args):
            raise RuntimeError("interrupted")
        patch.setattr(env["db"], "finish_file_step", interrupt)
        with pytest.raises(RuntimeError, match="interrupted"):
            env["tx"].execute_plan(plan_id=plan.plan_id)
    env["tx"].recover_interrupted()
    batch = env["db"].list_batches()[0][0]
    assert env["db"].get_file_by_path(str(src))["filename"] == "report.TXT"
    assert env["tx"].rollback_batch(batch["batch_id"]).restored_items == 1
    assert env["db"].get_file_by_path(str(src))["filename"] == "Report.TXT"


def test_missing_configuration_preserves_index(env):
    src = env["workspace"] / "one.txt"
    src.write_text("example")
    env["scanner"].scan_paths()
    db = env["db"]
    fid = db.get_file_by_path(str(src))["id"]
    db.set_file_tags(fid, ["manual"])
    config = AppConfig(data_dir=str(env["data_dir"]))
    app = create_app(config, start_watcher=False, start_scheduler=False)
    with local_client(app) as client:
        assert client.get("/api/search").json()["total"] == 0
    assert db.get_file_summary_and_tags(fid)["tags"] == ["manual"]
