from __future__ import annotations

import shutil
from pathlib import Path

from core.path_utils import safe_move_file
from core.rules import Rule, RuleAction, RuleCondition


def test_batch_move_and_complete_reverse_rollback_cleans_new_empty_dirs(env):
    ws: Path = env["workspace"]
    scanner = env["scanner"]
    rules_engine = env["rules"]
    tx = env["tx"]
    db = env["db"]

    inbox = ws / "Inbox"
    inbox.mkdir()
    f1 = inbox / "doc1.txt"
    f2 = inbox / "doc2.txt"
    f1.write_text("first document", encoding="utf-8")
    f2.write_text("second document", encoding="utf-8")

    # Pre-existing target root must remain after rollback; nested subfolder created by batch must be cleaned
    target_root = ws / "Organized"
    target_root.mkdir()
    nested_target = target_root / "2026" / "TextFiles"

    scanner.scan_paths()
    plan = rules_engine.build_plan(
        [
            Rule(
                name="Organize txt",
                condition=RuleCondition(extensions=[".txt"], path_prefix=str(inbox)),
                action=RuleAction(type="move", target_dir=str(nested_target)),
            )
        ]
    )

    exec_res = tx.execute_plan(plan_id=plan.plan_id)
    assert exec_res.status == "completed"
    assert exec_res.succeeded_items == 2
    assert not f1.exists() and not f2.exists()
    assert (nested_target / "doc1.txt").exists()
    assert (nested_target / "doc2.txt").exists()

    # Search finds files at new path
    hits, total = db.search_files(q="first document")
    assert total == 1
    assert Path(hits[0]["path"]) == nested_target / "doc1.txt"

    # Rollback by batch_id restores everything and removes empty newly-created folders
    rb_res = tx.rollback_batch(exec_res.batch_id)
    assert rb_res.status == "rolled_back"
    assert rb_res.restored_items == 2
    assert rb_res.failed_items == 0
    assert f1.read_text(encoding="utf-8") == "first document"
    assert f2.read_text(encoding="utf-8") == "second document"
    assert not nested_target.exists()
    assert not (target_root / "2026").exists()
    # Pre-existing directory stays untouched
    assert target_root.exists()

    # DB search reflects original path again
    hits_after, total_after = db.search_files(q="first document")
    assert total_after == 1
    assert Path(hits_after[0]["path"]) == f1


def test_conflict_quarantine_existing_and_lossless_rollback(env):
    ws: Path = env["workspace"]
    scanner = env["scanner"]
    rules_engine = env["rules"]
    tx = env["tx"]

    src_dir = ws / "src"
    dst_dir = ws / "dst"
    src_dir.mkdir()
    dst_dir.mkdir()

    src_file = src_dir / "report.txt"
    dst_file = dst_dir / "report.txt"
    src_file.write_text("NEW_CONTENT", encoding="utf-8")
    dst_file.write_text("OLD_TARGET_CONTENT", encoding="utf-8")

    scanner.scan_paths()
    plan = rules_engine.build_plan(
        [
            Rule(
                name="Overwrite with backup",
                condition=RuleCondition(extensions=[".txt"], path_prefix=str(src_dir)),
                action=RuleAction(
                    type="move",
                    target_dir=str(dst_dir),
                    conflict_policy="quarantine_existing",
                ),
            )
        ]
    )

    exec_res = tx.execute_plan(plan_id=plan.plan_id)
    assert exec_res.status == "completed"
    assert not src_file.exists()
    assert dst_file.read_text(encoding="utf-8") == "NEW_CONTENT"
    assert exec_res.logs[0].backup_path is not None

    rb_res = tx.rollback_batch(exec_res.batch_id)
    assert rb_res.status == "rolled_back"
    assert src_file.read_text(encoding="utf-8") == "NEW_CONTENT"
    assert dst_file.read_text(encoding="utf-8") == "OLD_TARGET_CONTENT"


def test_created_directory_ids_support_unsigned_windows_values(env):
    db = env["db"]
    batch_id = "windows-large-directory-ids"
    path = str(env["data_dir"] / "quarantine" / batch_id)
    device = 16755210599875940852
    inode = 14918173766262629

    db.create_batch(
        batch_id=batch_id,
        plan_id=None,
        summary="Large Windows directory IDs",
        total_items=0,
    )
    db.record_created_directory(batch_id, path, device, inode)

    assert db.get_created_directories(batch_id) == {path: (device, inode)}


def test_quarantine_delete_rollback_and_send2trash_behavior(env, monkeypatch):
    ws: Path = env["workspace"]
    scanner = env["scanner"]
    rules_engine = env["rules"]
    tx = env["tx"]
    db = env["db"]

    q_file = ws / "temp_a.txt"
    t_file = ws / "temp_b.log"
    q_file.write_text("recoverable quarantine", encoding="utf-8")
    t_file.write_text("recycle bin item", encoding="utf-8")

    scanner.scan_paths()

    # 1) Quarantine action is fully reversible inside the app
    q_plan = rules_engine.build_plan(
        [
            Rule(
                name="Quarantine txt",
                condition=RuleCondition(extensions=[".txt"]),
                action=RuleAction(type="quarantine"),
            )
        ]
    )
    q_exec = tx.execute_plan(plan_id=q_plan.plan_id)
    assert q_exec.status == "completed"
    assert not q_file.exists()
    assert db.get_file_by_path(str(q_file)) is None

    q_rb = tx.rollback_batch(q_exec.batch_id)
    assert q_rb.status == "rolled_back"
    assert q_rb.restored_items == 1
    assert q_file.read_text(encoding="utf-8") == "recoverable quarantine"
    assert db.get_file_by_path(str(q_file)) is not None

    # 2) Trash action calls send2trash (mocked) and marks rollback_supported=False
    trashed_paths: list[str] = []

    def fake_send2trash(path: str):
        trashed_paths.append(path)
        Path(path).rename(ws / "__mock_recycle_bin_item")

    monkeypatch.setattr("core.transaction.recycle_file", fake_send2trash)

    t_plan = rules_engine.build_plan(
        [
            Rule(
                name="Trash logs",
                condition=RuleCondition(extensions=[".log"]),
                action=RuleAction(type="trash"),
            )
        ]
    )
    t_exec = tx.execute_plan(plan_id=t_plan.plan_id)
    assert t_exec.status == "completed"
    assert len(trashed_paths) == 1
    assert t_exec.logs[0].rollback_supported is False
    assert db.get_file_by_path(str(t_file)) is None

    t_rb = tx.rollback_batch(t_exec.batch_id)
    assert t_rb.skipped_items == 1
    assert t_rb.logs[0].status == "rollback_skipped"


def test_locked_file_during_execution_degrades_and_rolls_back_applied(env, monkeypatch):
    ws: Path = env["workspace"]
    scanner = env["scanner"]
    rules_engine = env["rules"]
    tx = env["tx"]

    ok_file = ws / "a_ok.txt"
    locked_file = ws / "b_locked.txt"
    ok_file.write_text("ok content", encoding="utf-8")
    locked_file.write_text("locked content", encoding="utf-8")

    dest = ws / "Dest"
    dest.mkdir()
    scanner.scan_paths()

    plan = rules_engine.build_plan(
        [
            Rule(
                name="Move txt",
                condition=RuleCondition(extensions=[".txt"]),
                action=RuleAction(type="move", target_dir=str(dest)),
            )
        ]
    )

    real_move = safe_move_file

    def fake_move(src, dst, *args, **kwargs):
        if "b_locked.txt" in str(src):
            raise PermissionError(32, "File is locked by another process")
        return real_move(src, dst, *args, **kwargs)

    monkeypatch.setattr("core.transaction.safe_move_file", fake_move)

    res = tx.execute_plan(plan_id=plan.plan_id, continue_on_error=True)
    assert res.status == "partial_failed"
    assert res.succeeded_items == 1
    assert res.failed_items == 1
    assert (dest / "a_ok.txt").exists()
    assert locked_file.exists()

    # Applied items in a partial_failed batch can still be cleanly rolled back
    rb = tx.rollback_batch(res.batch_id)
    assert rb.status == "rolled_back"
    assert rb.restored_items == 1
    assert ok_file.exists()
    assert not (dest / "a_ok.txt").exists()


def test_rollback_conflict_when_source_recreated(env):
    ws: Path = env["workspace"]
    scanner = env["scanner"]
    rules_engine = env["rules"]
    tx = env["tx"]

    src = ws / "report.txt"
    src.write_text("original", encoding="utf-8")
    dest = ws / "Dest"
    dest.mkdir()

    scanner.scan_paths()
    plan = rules_engine.build_plan(
        [
            Rule(
                name="Move",
                condition=RuleCondition(extensions=[".txt"]),
                action=RuleAction(type="move", target_dir=str(dest)),
            )
        ]
    )
    exec_res = tx.execute_plan(plan_id=plan.plan_id)

    # Recreate a new file at original src path before rollback
    src.write_text("newly created after move", encoding="utf-8")

    rb_skip = tx.rollback_batch(exec_res.batch_id, conflict_policy="skip")
    assert rb_skip.status == "rollback_partial_failed"
    assert rb_skip.failed_items == 1
    assert src.read_text(encoding="utf-8") == "newly created after move"

    rb_rename = tx.rollback_batch(exec_res.batch_id, conflict_policy="rename_restored")
    assert rb_rename.status == "rolled_back"
    assert rb_rename.restored_items == 1
    assert (ws / "report_1.txt").read_text(encoding="utf-8") == "original"


def test_transaction_execute_and_rollback_progress(env, monkeypatch):
    ws: Path = env["workspace"]
    scanner = env["scanner"]
    rules_engine = env["rules"]
    tx = env["tx"]

    for idx in range(2):
        (ws / f"tx_{idx}.txt").write_text(f"payload {idx}", encoding="utf-8")
    dest = ws / "Out"
    dest.mkdir()
    scanner.scan_paths()

    plan = rules_engine.build_plan(
        [
            Rule(
                name="Move tx",
                condition=RuleCondition(extensions=[".txt"]),
                action=RuleAction(type="move", target_dir=str(dest)),
            )
        ]
    )

    exec_snapshots = []
    real_exec_item = tx._execute_single_item

    def spying_exec_item(*args, **kwargs):
        exec_snapshots.append(tx.get_progress())
        return real_exec_item(*args, **kwargs)

    monkeypatch.setattr(tx, "_execute_single_item", spying_exec_item)
    res = tx.execute_plan(plan_id=plan.plan_id)
    assert res.succeeded_items == 2
    assert len(exec_snapshots) == 2
    assert exec_snapshots[0].is_running is True
    assert exec_snapshots[0].operation == "execute"
    assert exec_snapshots[0].total_items == 2

    exec_done = tx.get_progress()
    assert exec_done.is_running is False
    assert exec_done.phase == "completed"
    assert exec_done.percent == 100.0
    assert exec_done.succeeded_items == 2

    rb_snapshots = []
    real_rb_item = tx._rollback_item

    def spying_rb_item(*args, **kwargs):
        rb_snapshots.append(tx.get_progress())
        return real_rb_item(*args, **kwargs)

    monkeypatch.setattr(tx, "_rollback_item", spying_rb_item)
    rb = tx.rollback_batch(res.batch_id)
    assert rb.restored_items == 2
    assert len(rb_snapshots) == 2
    assert rb_snapshots[0].is_running is True
    assert rb_snapshots[0].operation == "rollback"
    assert rb_snapshots[0].total_items == 2

    rb_done = tx.get_progress()
    assert rb_done.is_running is False
    assert rb_done.operation == "rollback"
    assert rb_done.phase == "completed"
    assert rb_done.percent == 100.0
    assert rb_done.succeeded_items == 2
