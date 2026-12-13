"""Exercise offline sync with deterministic USN buffers and isolated roots."""
import json
import os
import struct
from contextlib import contextmanager

import pytest

from conftest import local_client
from core import usn
from main import create_app


def record(name, parent, usn_id, *, reason=0x100, attrs=0, ref=9):
    raw = name.encode("utf-16-le")
    length = (60 + len(raw) + 7) & ~7
    data = bytearray(length)
    struct.pack_into("<IHHQQq", data, 0, length, 2, 0, ref, parent, usn_id)
    struct.pack_into("<I8xIHH", data, 40, reason, attrs, len(raw), 60)
    data[60:60 + len(raw)] = raw
    return data


@pytest.fixture
def journal(monkeypatch):
    fake = dict(first=1, end=100, journal=7, rows=[])

    @contextmanager
    def volume(root):
        def read(code, data=None):
            if code == usn.QUERY_JOURNAL:
                return struct.pack("<Qqqq24x", fake["journal"], fake["first"], fake["end"], 0)
            assert code == usn.READ_JOURNAL
            return struct.pack("<q", fake["end"]) + b"".join(fake["rows"])
        yield read

    monkeypatch.setattr(usn, "volume", volume)
    return fake


def state(env):
    with env["db"].read_conn() as c:
        row = c.execute("SELECT state FROM usn_roots").fetchone()
        return json.loads(row[0]) if row else None


def test_offline_changes_are_scoped_and_manual_scan_still_enumerates(env, journal):
    root, scan, db = env["workspace"], env["scanner"].scan_paths, env["db"]
    sub = root / "sub"
    sub.mkdir()
    old = sub / "旧名.txt"
    old.write_text("before")
    (root / "stable.txt").write_text("keep")
    assert scan(source="startup").full_roots == 1
    assert scan(source="startup").scanned == 0
    old.rename(root / "新名.txt")
    (sub / "added.json").write_text("orchard")
    journal.update(end=500, rows=[
        record("旧名.txt", sub.stat().st_ino, 100, reason=0x1000),
        record("新名.txt", root.stat().st_ino, 200, reason=0x2000),
        record("added.json", sub.stat().st_ino, 300),
        record("added.json", sub.stat().st_ino, 350),
        record("foreign", 0, 400),
    ])
    result = scan(source="startup")
    assert result.journal_roots == 1 and result.scanned == 3
    assert result.removed == 1 and db.get_file_by_path(str(old)) is None
    assert db.search_files(q="orchard")[1] == 1
    assert db.get_file_by_path(str(root / "stable.txt"))
    assert state(env)["cursor"] == 500
    assert scan().scanned == 3


@pytest.mark.parametrize("reason", ["expired", "reset", "malformed", "directory", "config", "access", "invalid"])
def test_fallback_enumerates_without_blind_deletion(env, journal, reason, monkeypatch):
    root, scan = env["workspace"], env["scanner"].scan_paths
    scan()
    (root / "unreported.txt").write_text("test")
    journal.update(end=300)
    if reason == "expired":
        journal.update(first=150)
    elif reason == "reset":
        journal.update(journal=8)
    elif reason == "malformed":
        journal.update(rows=[bytes(64)])
    elif reason == "directory":
        journal.update(rows=[record("added", root.stat().st_ino, 100, attrs=16)])
    elif reason == "config":
        env["config"].max_extracted_chars += 10
    elif reason == "invalid":
        journal.update(rows=[record("../outside", root.stat().st_ino, 100)])
    elif reason == "access":
        def denied(root):
            raise PermissionError()
        monkeypatch.setattr(usn, "volume", denied)
    result = scan(source="startup")
    assert result.full_roots == 1 and result.indexed == 1
    if reason == "access":
        assert state(env) is None


def test_cancel_replays_and_transient_failure_is_retried(env, journal, monkeypatch):
    scanner, root = env["scanner"], env["workspace"]
    scanner.scan_paths()
    (root / "late.txt").write_text("late")
    journal.update(end=200, rows=[record("late.txt", root.stat().st_ino, 100)])
    original = scanner._scan_single_file

    def stop(path):
        scanner.cancel_scan()
        return "changed"

    monkeypatch.setattr(scanner, "_scan_single_file", stop)
    assert scanner.scan_paths(source="startup").cancelled
    assert state(env)["cursor"] == 100
    monkeypatch.setattr(scanner, "_scan_single_file", lambda _: "locked")
    assert scanner.scan_paths(source="startup").locked == 1
    assert state(env)["retry"]
    monkeypatch.setattr(scanner, "_scan_single_file", original)
    assert scanner.scan_paths(source="startup").indexed == 1
    assert not state(env)["retry"]


def test_desktop_startup_with_watchdog(env, journal):
    cfg = env["config"]
    cfg.enable_watchdog = True
    (env["workspace"] / "file.txt").write_text("test")
    for mode in ("full_roots", "journal_roots"):
        app = create_app(cfg, start_scheduler=False, sync_on_startup=True)
        with local_client(app) as client:
            app.state.scanner.wait_for_scan(timeout=5)
            data = client.get("/api/status").json()["scanner"]
            assert data["last_scan_stats"][mode] == 1
            assert data["progress"]["source"] == "startup"


@pytest.mark.skipif(os.name != "nt", reason="Windows NTFS only")
def test_live_journal(env):
    root, scan = env["workspace"], env["scanner"].scan_paths
    try:
        with usn.volume(str(root)) as read:
            usn.position(read)
    except (OSError, usn.Rescan):
        pytest.skip("No readable NTFS journal")
    (root / "unchanged.txt").write_text("keep")
    scan()
    (root / "新增.txt").write_text("offline")
    stats = scan(source="startup")
    assert stats.journal_roots == 1 and stats.scanned == 1 and stats.indexed == 1
    sub = root / "offline"
    sub.mkdir()
    (sub / "new.txt").write_text("new")
    stats = scan(source="startup")
    assert stats.journal_roots == 1 and stats.scanned == 1 and stats.indexed == 1


def test_directory_delta_rebuilds_only_changed_subtrees(env, journal):
    root, scan, db = env["workspace"], env["scanner"].scan_paths, env["db"]
    stable = root / "stable"
    stable.mkdir()
    (stable / "keep.txt").write_text("keep")
    scan()
    parent = root.stat().st_ino
    folder = root / "incoming"
    child = folder / "child"
    child.mkdir(parents=True)
    (child / "one.txt").write_text("first")
    ref = folder.stat().st_ino
    nested = child.stat().st_ino
    journal.update(end=200, rows=[record("incoming", parent, 100, attrs=16, ref=ref),
                                  record("child", ref, 150, attrs=16, ref=nested)])
    result = scan(source="startup")
    assert result.journal_roots == result.scanned == result.indexed == 1
    assert state(env)["dirs"][str(nested)] == str(child)
    renamed = root / "renamed"
    folder.rename(renamed)
    journal.update(end=400, rows=[record("incoming", parent, 200, attrs=16, ref=ref, reason=0x1000),
                                  record("renamed", parent, 300, attrs=16, ref=ref, reason=0x2000)])
    result = scan(source="startup")
    assert result.journal_roots == result.scanned == result.removed == 1
    assert not db.get_file_by_path(str(child / "one.txt"))
    child = renamed / "child"
    assert state(env)["dirs"][str(nested)] == str(child)
    (child / "one.txt").unlink()
    child.rmdir()
    renamed.rmdir()
    journal.update(end=500, rows=[record("renamed", parent, 400, attrs=16, ref=ref, reason=0x200)])
    result = scan(source="startup")
    assert result.journal_roots == result.removed == 1 and result.scanned == 0
    assert str(nested) not in state(env)["dirs"]
    assert db.get_file_by_path(str(stable / "keep.txt"))
