from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import pytest

from core.path_utils import normalize_path, to_os_path
from core.scanner import DirectoryWatcher
from tests.conftest import create_docx, create_jpeg_with_exif, create_pdf


def test_directory_move_reconciles_recreated_source_and_ignored_destination(env):
    ws = env["workspace"]
    source = ws / "incoming"
    source.mkdir()
    (source / "old.txt").write_text("old")
    env["scanner"].scan_paths()
    dest = ws / "node_modules" / "package"
    dest.parent.mkdir()
    source.rename(dest)
    source.mkdir()
    (source / "new.txt").write_text("new")
    watcher = DirectoryWatcher(env["config"], env["scanner"], env["db"])
    watcher._apply_event("dir_moved", str(source), str(dest))
    env["scanner"].scan_paths([str(dest)])
    assert [row["filename"] for row in env["db"].get_files_under_dir()] == ["new.txt"]


def test_scan_counts_files_changed_or_removed_while_parsing(env, monkeypatch):
    from core import scanner as scanner_module
    ws = env["workspace"]
    removed = ws / "removed.txt"
    removed.write_text("before")
    env["scanner"].scan_paths()
    removed.write_text("before removal")
    changed = ws / "changed.txt"
    changed.write_text("before")
    parse = scanner_module.parse_file

    def parse_then_change(path, *args, **kwargs):
        result = parse(path, *args, **kwargs)
        if Path(path) == removed:
            removed.unlink()
        else:
            changed.write_text("changed during parsing")
        return result

    monkeypatch.setattr(scanner_module, "parse_file", parse_then_change)
    stats = env["scanner"].scan_paths()
    assert stats.scanned == 2 and stats.indexed == 0
    assert stats.removed == stats.changed_during_scan == 1
    assert env["db"].get_files_under_dir() == []


@pytest.mark.skipif(os.name != "nt", reason="Case-insensitive Windows path keys")
def test_case_only_rename_refreshes_indexed_spelling(env):
    source = env["workspace"] / "file.txt"
    source.write_text("unchanged")
    env["scanner"].scan_paths()
    file_id = env["db"].get_file_by_path(str(source))["id"]
    env["db"].update_file_ocr_content(file_id, "recognised")
    renamed = source.with_name("FILE.txt")
    source.rename(renamed)
    env["scanner"].scan_paths()
    rows, count = env["db"].search_files(q="FILE")
    assert count == 1 and rows[0]["filename"] == "FILE.txt"
    assert env["db"].search_files(q="recognised")[1] == 1


def test_full_and_incremental_scan_all_supported_formats(env):
    ws: Path = env["workspace"]
    scanner = env["scanner"]
    db = env["db"]

    (ws / "notes.txt").write_text("Quarterly budget planning document", encoding="utf-8")
    (ws / "readme.md").write_text("# Architecture\nOffline SQLite WAL index", encoding="utf-8")
    (ws / "script.py").write_text("def hello():\n    return 'offline'\n", encoding="utf-8")
    (ws / "data.json").write_text(json.dumps({"project": "local-assistant"}), encoding="utf-8")
    create_pdf(ws / "report.pdf", "Annual financial audit summary 2026")
    create_docx(ws / "contract.docx", ["Service Agreement"], [["Clause", "Confidential"]])
    create_jpeg_with_exif(ws / "photo.jpg", size=(320, 240), taken_at="2025:03:21 09:15:00", make="Canon", model="R6")
    (ws / "archive.bin").write_bytes(b"\x00\x01\x02\x03")

    # Ignored directories and temp files should never be indexed
    git_dir = ws / ".git"
    git_dir.mkdir()
    (git_dir / "config").write_text("ignored", encoding="utf-8")
    (ws / "~$contract.docx").write_text("office lock temp", encoding="utf-8")

    stats1 = scanner.scan_paths()
    assert stats1.scanned == 8
    assert stats1.indexed == 8
    assert stats1.skipped_unchanged == 0
    assert stats1.errors == 0

    # Incremental second scan skips all unchanged supported files
    stats2 = scanner.scan_paths()
    assert stats2.scanned == 8
    assert stats2.skipped_unchanged == 8
    assert stats2.indexed == 0

    # Modify one file -> only that file is re-indexed
    time.sleep(0.02)
    (ws / "notes.txt").write_text("Updated quarterly budget planning v2", encoding="utf-8")
    stats3 = scanner.scan_paths()
    assert stats3.scanned == 8
    assert stats3.indexed == 1
    assert stats3.skipped_unchanged == 7

    # Check EXIF metadata extraction
    photo_row = db.get_file_by_path(str(ws / "photo.jpg"))
    assert photo_row is not None
    photo_meta = json.loads(photo_row["metadata_json"])
    assert photo_meta["width"] == 320
    assert photo_meta["height"] == 240
    assert photo_meta["camera_make"] == "Canon"
    assert photo_meta["camera_model"] == "R6"
    assert photo_meta["taken_at"] == "2025-03-21 09:15:00"

    # Unsupported binary file recorded cleanly
    bin_row = db.get_file_by_path(str(ws / "archive.bin"))
    assert bin_row is not None
    assert bin_row["index_state"] == "unsupported"

    # Delete a file from disk -> reconciled on next scan
    (ws / "script.py").unlink()
    stats4 = scanner.scan_paths()
    assert stats4.removed == 1
    assert db.get_file_by_path(str(ws / "script.py")) is None


def test_chinese_paths_and_short_and_long_fts_queries(env):
    ws: Path = env["workspace"]
    scanner = env["scanner"]
    db = env["db"]

    cn_dir = ws / "财务归档" / "2026年项目"
    cn_dir.mkdir(parents=True)
    (cn_dir / "报销发票清单.txt").write_text("北京差旅高铁发票金额850元，财务报表待核销。", encoding="utf-8")
    (cn_dir / "会议纪要.md").write_text("讨论本地离线文件助手阶段一架构。", encoding="utf-8")

    stats = scanner.scan_paths()
    assert stats.indexed == 2

    # 3+ char Chinese trigram FTS5 query
    hits_long, total_long = db.search_files(q="财务报表")
    assert total_long == 1
    assert hits_long[0]["filename"] == "报销发票清单.txt"

    # 2-char Chinese query (triggers LIKE fallback under trigram)
    hits_short, total_short = db.search_files(q="发票")
    assert total_short == 1
    assert "报销发票清单.txt" == hits_short[0]["filename"]

    # Search by filename
    hits_name, total_name = db.search_files(q="纪要")
    assert total_name == 1
    assert hits_name[0]["filename"] == "会议纪要.md"


def test_windows_long_path_support(env):
    ws: Path = env["workspace"]
    scanner = env["scanner"]
    db = env["db"]

    deep_dir = ws
    for i in range(6):
        deep_dir = deep_dir / f"very_long_directory_segment_number_{i}_padding_text"
    os.makedirs(to_os_path(deep_dir), exist_ok=True)
    long_file = deep_dir / "deeply_nested_document_for_long_path_test.txt"
    assert len(normalize_path(long_file)) > 260

    with open(to_os_path(long_file), "w", encoding="utf-8") as f:
        f.write("Long path content verified offline")

    stats = scanner.scan_paths()
    assert stats.indexed == 1
    assert stats.errors == 0

    hits, total = db.search_files(q="Long path content")
    assert total == 1
    assert hits[0]["filename"] == "deeply_nested_document_for_long_path_test.txt"


def test_locked_file_permission_error_degrades_gracefully(env, monkeypatch):
    ws: Path = env["workspace"]
    scanner = env["scanner"]
    db = env["db"]

    locked_file = ws / "locked_doc.txt"
    locked_file.write_text("secret", encoding="utf-8")
    healthy_file = ws / "healthy.txt"
    healthy_file.write_text("normal readable text", encoding="utf-8")

    real_open = open

    def fake_open(file, mode="r", *args, **kwargs):
        if "locked_doc.txt" in str(file):
            raise PermissionError(13, "The process cannot access the file because it is being used by another process")
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr("builtins.open", fake_open)
    stats = scanner.scan_paths()

    assert stats.scanned == 2
    assert stats.locked == 1
    assert stats.indexed == 1

    locked_row = db.get_file_by_path(str(locked_file))
    assert locked_row is not None
    assert locked_row["index_state"] == "locked"
    assert "being used" in (locked_row["index_error"] or "")

    healthy_row = db.get_file_by_path(str(healthy_file))
    assert healthy_row is not None
    assert healthy_row["index_state"] == "indexed"


def test_watchdog_realtime_sync_create_modify_move_delete(env):
    ws: Path = env["workspace"]
    config = env["config"]
    scanner = env["scanner"]
    db = env["db"]

    watcher = DirectoryWatcher(config, scanner, db)
    watcher.start()
    try:
        assert watcher.is_running

        target = ws / "realtime_note.txt"
        target.write_text("initial watchdog content", encoding="utf-8")

        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            row = db.get_file_by_path(str(target))
            if row and row["index_state"] == "indexed":
                break
            time.sleep(0.05)
        assert db.get_file_by_path(str(target)) is not None

        # Rename / move via OS
        moved = ws / "realtime_note_renamed.txt"
        target.rename(moved)
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            if db.get_file_by_path(str(moved)) is not None and db.get_file_by_path(str(target)) is None:
                break
            time.sleep(0.05)
        assert db.get_file_by_path(str(moved)) is not None
        assert db.get_file_by_path(str(target)) is None

        # Delete via OS
        moved.unlink()
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            if db.get_file_by_path(str(moved)) is None:
                break
            time.sleep(0.05)
        assert db.get_file_by_path(str(moved)) is None
    finally:
        watcher.stop()
        assert not watcher.is_running


def test_scan_progress_tracks_discovery_indexing_and_completion(env, monkeypatch):
    from core import scanner as scanner_module

    ws: Path = env["workspace"]
    scanner = env["scanner"]
    for idx in range(3):
        (ws / f"doc_{idx}.txt").write_text(f"sample content {idx}", encoding="utf-8")

    observed = []
    real_parse = scanner_module.parse_file

    def spying_parse(path, *args, **kwargs):
        observed.append(scanner.get_progress())
        return real_parse(path, *args, **kwargs)

    monkeypatch.setattr(scanner_module, "parse_file", spying_parse)
    stats = scanner.scan_paths()

    assert stats.cancelled is False
    assert stats.scanned == 3
    assert stats.indexed == 3
    assert len(observed) == 3
    assert observed[0].is_scanning is True
    assert observed[0].phase == "indexing"
    assert observed[0].total_files == 3
    assert observed[0].processed_files == 0
    assert observed[0].current_path != ""
    assert observed[-1].processed_files == 2

    final_progress = scanner.get_progress()
    assert final_progress.scan_id >= 1
    assert final_progress.is_scanning is False
    assert final_progress.phase == "completed"
    assert final_progress.percent == 100.0
    assert final_progress.total_files == 3
    assert final_progress.processed_files == 3
    assert final_progress.indexed == 3


def test_cancel_scan_stops_midway_without_deleting_unvisited_files(env, monkeypatch):
    from core import scanner as scanner_module

    ws: Path = env["workspace"]
    scanner = env["scanner"]
    db = env["db"]

    files = []
    for idx in range(4):
        p = ws / f"item_{idx}.txt"
        p.write_text(f"initial {idx}", encoding="utf-8")
        files.append(p)

    initial_stats = scanner.scan_paths()
    assert initial_stats.indexed == 4

    time.sleep(0.02)
    for idx, p in enumerate(files):
        p.write_text(f"updated content {idx}", encoding="utf-8")

    real_parse = scanner_module.parse_file
    parse_calls = 0

    def cancelling_parse(path, *args, **kwargs):
        nonlocal parse_calls
        parse_calls += 1
        res = real_parse(path, *args, **kwargs)
        if parse_calls == 1:
            snap = scanner.cancel_scan()
            assert snap.cancel_requested is True
        return res

    monkeypatch.setattr(scanner_module, "parse_file", cancelling_parse)
    stats = scanner.scan_paths()

    assert stats.cancelled is True
    assert stats.scanned == 1
    assert stats.indexed == 1
    assert stats.removed == 0

    progress = scanner.get_progress()
    assert progress.is_scanning is False
    assert progress.phase == "cancelled"
    assert progress.cancel_requested is True

    # Unvisited files from the previous index must NOT be purged on cancel.
    assert len(db.get_files_under_dir()) == 4


def test_start_background_scan_is_atomic_and_rejects_overlap(env, monkeypatch):
    from core import scanner as scanner_module

    ws: Path = env["workspace"]
    scanner = env["scanner"]
    (ws / "slow.txt").write_text("background scan test", encoding="utf-8")

    entered = threading.Event()
    release = threading.Event()
    real_parse = scanner_module.parse_file

    def blocking_parse(path, *args, **kwargs):
        entered.set()
        assert release.wait(timeout=5.0)
        return real_parse(path, *args, **kwargs)

    monkeypatch.setattr(scanner_module, "parse_file", blocking_parse)

    started, scan_id = scanner.start_background_scan(source="manual")
    assert started is True
    assert scan_id >= 1
    assert scanner.is_scanning is True

    started_again, same_id = scanner.start_background_scan(source="manual")
    assert started_again is False
    assert same_id == scan_id

    assert entered.wait(timeout=3.0)
    mid = scanner.get_progress()
    assert mid.is_scanning is True
    assert mid.scan_id == scan_id
    assert mid.phase == "indexing"

    release.set()
    scanner.wait_for_scan(timeout=3.0)

    done = scanner.get_progress()
    assert done.is_scanning is False
    assert done.phase == "completed"
    assert done.indexed == 1
