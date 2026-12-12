from __future__ import annotations

from pathlib import Path
import os


def test_two_stage_dedup_distinguishes_head_tail_collisions_and_caches_hashes(env):
    ws: Path = env["workspace"]
    scanner = env["scanner"]
    dedup = env["dedup"]

    head = b"A" * (64 * 1024)
    tail = b"Z" * (64 * 1024)
    mid_same = b"M" * 4096
    mid_diff = b"X" * 4096

    # Files 1 & 2 are true duplicates (> 128KB)
    (ws / "dup_1.bin").write_bytes(head + mid_same + tail)
    (ws / "sub").mkdir()
    (ws / "sub" / "dup_2.bin").write_bytes(head + mid_same + tail)

    # File 3 has identical size, identical first 64KB, identical last 64KB, different middle!
    # Stage 2 quick_hash MUST collide with dup_1/dup_2, and Stage 3 full_hash MUST separate it.
    (ws / "almost_same.bin").write_bytes(head + mid_diff + tail)

    # Unique file of a different size
    (ws / "unique.bin").write_bytes(b"unique-bytes-123")

    scanner.scan_paths()

    report1 = dedup.find_duplicates()
    assert report1.stage1_candidates == 3
    assert report1.stage2_quick_hash_computed == 3
    assert report1.stage3_full_hash_computed == 3
    assert report1.total_groups == 1
    assert report1.total_duplicate_files == 2

    expected_size = len(head) + len(mid_same) + len(tail)
    assert report1.groups[0].size == expected_size
    assert report1.wasted_bytes == expected_size
    paths = {Path(f.path).name for f in report1.groups[0].files}
    assert paths == {"dup_1.bin", "dup_2.bin"}

    # Second run reuses persisted quick_hash and full_hash from SQLite
    report2 = dedup.find_duplicates()
    assert report2.total_groups == 1
    assert report2.stage2_quick_hash_computed == 0
    assert report2.stage3_full_hash_computed == 0


def test_dedup_empty_files_flag(env):
    ws: Path = env["workspace"]
    scanner = env["scanner"]
    dedup = env["dedup"]

    (ws / "empty1.txt").write_bytes(b"")
    (ws / "empty2.txt").write_bytes(b"")
    scanner.scan_paths()

    report_default = dedup.find_duplicates(include_empty=False)
    assert report_default.total_groups == 0

    report_empty = dedup.find_duplicates(include_empty=True)
    assert report_empty.total_groups == 1
    assert report_empty.total_duplicate_files == 2
    assert report_empty.wasted_bytes == 0


def test_same_size_replacement_with_preserved_mtime_invalidates_cached_hashes(env):
    ws = env["workspace"]
    target = ws / "copy.bin"
    target.write_bytes(b"aaaa")
    (ws / "original.bin").write_bytes(b"aaaa")
    env["scanner"].scan_paths()
    assert env["dedup"].find_duplicates().total_groups == 1

    replacement = ws / "replacement.bin"
    replacement.write_bytes(b"bbbb")
    mtime = target.stat().st_mtime_ns
    os.utime(replacement, ns=(mtime, mtime))
    replacement.replace(target)
    assert env["dedup"].find_duplicates().total_groups == 0
    env["scanner"].scan_paths()
    assert env["dedup"].find_duplicates().total_groups == 0


def test_hard_links_and_minimum_size_with_empty_files(env):
    ws = env["workspace"]
    for name, data in [("a", b""), ("b", b""), ("c", b"1"), ("d", b"1"), ("e", b"1234")]:
        (ws / name).write_bytes(data)
    (ws / "f").hardlink_to(ws / "e")
    env["scanner"].scan_paths()
    report = env["dedup"].find_duplicates(min_size=4, include_empty=True)
    assert [group.size for group in report.groups] == [0]
    (ws / "g").write_bytes(b"1234")
    env["scanner"].scan_paths()
    report = env["dedup"].find_duplicates(min_size=4)
    assert report.total_duplicate_files == 2
    assert report.wasted_bytes == 4


def test_background_dedup_progress_and_cancel(env, monkeypatch):
    import threading
    import time
    from core import dedup as dedup_module

    ws = env["workspace"]
    dedup = env["dedup"]
    payload = b"ABCD" * 512
    (ws / "dup1.bin").write_bytes(payload)
    (ws / "dup2.bin").write_bytes(payload)
    (ws / "uniq.bin").write_bytes(b"unique")
    env["scanner"].scan_paths()

    entered = threading.Event()
    release = threading.Event()
    real_full_hash = dedup_module.compute_full_hash

    def spying_full_hash(path, *, on_chunk=None, cancel_event=None):
        entered.set()
        assert release.wait(timeout=5.0)
        return real_full_hash(path, on_chunk=on_chunk, cancel_event=cancel_event)

    monkeypatch.setattr(dedup_module, "compute_full_hash", spying_full_hash)
    started, job_id = dedup.start_background_dedup()
    assert started is True
    assert job_id >= 1
    assert entered.wait(timeout=3.0)

    mid = dedup.get_progress()
    assert mid.is_running is True
    assert mid.phase == "full_hash"
    assert mid.stage1_candidates == 2

    release.set()
    dedup.wait_for_dedup(timeout=3.0)
    done = dedup.get_progress()
    assert done.is_running is False
    assert done.phase == "completed"
    assert done.percent == 100.0
    assert done.groups_found == 1
    assert done.bytes_hashed == len(payload) * 2
    assert dedup.get_last_report() is not None

    # Test cancelling mid-run
    (ws / "dup3.bin").write_bytes(b"EFGH" * 512)
    (ws / "dup4.bin").write_bytes(b"EFGH" * 512)
    env["scanner"].scan_paths()

    entered2 = threading.Event()
    release2 = threading.Event()

    def slow_full_hash(path, *, on_chunk=None, cancel_event=None):
        entered2.set()
        assert release2.wait(timeout=5.0)
        return real_full_hash(path, on_chunk=on_chunk, cancel_event=cancel_event)

    monkeypatch.setattr(dedup_module, "compute_full_hash", slow_full_hash)
    started2, job_id2 = dedup.start_background_dedup()
    assert started2 is True and job_id2 > job_id
    assert entered2.wait(timeout=3.0)

    cancel_snap = dedup.cancel_dedup()
    assert cancel_snap.cancel_requested is True
    release2.set()
    dedup.wait_for_dedup(timeout=3.0)

    cancelled = dedup.get_progress()
    assert cancelled.is_running is False
    assert cancelled.phase == "cancelled"
    assert dedup.get_last_report() is None
