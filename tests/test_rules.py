from __future__ import annotations

import os
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from core.rules import Rule, RuleAction, RuleCondition
from tests.conftest import create_jpeg_with_exif


def test_rules_dry_run_archive_exif_regex_age_and_size(env):
    ws: Path = env["workspace"]
    scanner = env["scanner"]
    rules_engine = env["rules"]

    # Photo with EXIF 2024-08-15 Sony A7C2
    photo = create_jpeg_with_exif(
        ws / "IMG_001.jpg",
        taken_at="2024:08:15 14:30:00",
        make="Sony",
        model="A7C2",
    )

    # Old log file > 30 days & matches regex
    old_log = ws / "app_2025_debug.log"
    old_log.write_text("A" * 200, encoding="utf-8")
    old_ts = (datetime.now() - timedelta(days=45)).timestamp()
    os.utime(old_log, (old_ts, old_ts))

    # Recent log file should NOT match older_than_days=30
    new_log = ws / "app_2026_debug.log"
    new_log.write_text("B" * 200, encoding="utf-8")

    scanner.scan_paths()

    archive_dir = ws / "ArchivedPhotos"
    logs_dir = ws / "OldLogs"

    rules = [
        Rule(
            id="r1",
            name="Archive Photos by EXIF",
            condition=RuleCondition(extensions=[".jpg"], has_exif_date=True),
            action=RuleAction(
                type="archive",
                target_dir=str(archive_dir / "{year}" / "{month}"),
                filename_template="{camera}_{stem}{ext_dot}",
                date_source="exif_or_mtime",
            ),
        ),
        Rule(
            id="r2",
            name="Move Old Debug Logs",
            condition=RuleCondition(
                extensions=["log"],
                min_size_bytes=100,
                older_than_days=30,
                filename_regex=r"^app_.*_debug\.log$",
            ),
            action=RuleAction(type="move", target_dir=str(logs_dir)),
        ),
    ]

    plan = rules_engine.build_plan(rules)
    assert plan.total_matched == 2
    assert plan.executable_count == 2
    assert plan.skipped_count == 0

    by_src = {Path(item.src_path).name: item for item in plan.items}
    assert by_src["IMG_001.jpg"].resolved_dst_path == str(
        (archive_dir / "2024" / "08" / "A7C2_IMG_001.jpg").resolve()
    )
    assert by_src["app_2025_debug.log"].resolved_dst_path == str(
        (logs_dir / "app_2025_debug.log").resolve()
    )

    # Dry-Run MUST NOT alter the filesystem
    assert photo.exists()
    assert old_log.exists()
    assert not archive_dir.exists()
    assert not logs_dir.exists()


def test_rules_detect_disk_and_intra_batch_conflicts(env):
    ws: Path = env["workspace"]
    scanner = env["scanner"]
    rules_engine = env["rules"]

    # Two files in different subdirectories with the same filename -> intra-batch collision
    dir_a = ws / "dir_a"
    dir_b = ws / "dir_b"
    dest = ws / "dest"
    dir_a.mkdir()
    dir_b.mkdir()
    dest.mkdir()

    (dir_a / "same.txt").write_text("from a", encoding="utf-8")
    (dir_b / "same.txt").write_text("from b", encoding="utf-8")
    # Also pre-existing target file on disk
    (dest / "existing.txt").write_text("already here", encoding="utf-8")
    (dir_a / "existing.txt").write_text("new existing", encoding="utf-8")

    scanner.scan_paths()

    # Policy = skip
    plan_skip = rules_engine.build_plan(
        [
            Rule(
                name="Move txt",
                condition=RuleCondition(extensions=[".txt"], path_prefix=str(dir_a)),
                action=RuleAction(type="move", target_dir=str(dest), conflict_policy="skip"),
            ),
            Rule(
                name="Move txt b",
                condition=RuleCondition(extensions=[".txt"], path_prefix=str(dir_b)),
                action=RuleAction(type="move", target_dir=str(dest), conflict_policy="skip"),
            ),
        ],
        persist=False,
    )
    skip_map = {item.src_path: item for item in plan_skip.items}
    assert skip_map[str((dir_a / "existing.txt").resolve())].conflict == "disk_exists"
    assert skip_map[str((dir_a / "existing.txt").resolve())].will_execute is False
    assert skip_map[str((dir_b / "same.txt").resolve())].conflict == "batch_collision"
    assert skip_map[str((dir_b / "same.txt").resolve())].will_execute is False

    # Policy = rename resolves both disk_exists and batch_collision cleanly
    plan_rename = rules_engine.build_plan(
        [
            Rule(
                name="Move all to dest with rename",
                condition=RuleCondition(extensions=[".txt"]),
                action=RuleAction(type="move", target_dir=str(dest), conflict_policy="rename"),
            )
        ],
        persist=False,
    )
    # Only files not already inside dest should move; existing.txt inside dest is a no_op
    rename_map = {item.src_path: item for item in plan_rename.items}
    assert rename_map[str((dir_a / "existing.txt").resolve())].resolved_dst_path == str(
        (dest / "existing_1.txt").resolve()
    )
    resolved_same = {
        rename_map[str((dir_a / "same.txt").resolve())].resolved_dst_path,
        rename_map[str((dir_b / "same.txt").resolve())].resolved_dst_path,
    }
    assert resolved_same == {
        str((dest / "same.txt").resolve()),
        str((dest / "same_1.txt").resolve()),
    }


def test_invalid_regex_raises_value_error(env):
    with pytest.raises(ValueError, match="Invalid filename_regex"):
        env["rules"].build_plan(
            [
                Rule(
                    name="Bad Regex",
                    condition=RuleCondition(filename_regex="[unclosed"),
                    action=RuleAction(type="trash"),
                )
            ],
            persist=False,
        )


def test_rule_plan_progress_updates_during_build_plan(env, monkeypatch):
    ws: Path = env["workspace"]
    rules_engine = env["rules"]
    for idx in range(3):
        (ws / f"note_{idx}.txt").write_text(f"rule test {idx}", encoding="utf-8")
    env["scanner"].scan_paths()

    observed = []
    real_matches = rules_engine._matches_rule

    def spying_matches(*args, **kwargs):
        observed.append(rules_engine.get_progress())
        return real_matches(*args, **kwargs)

    monkeypatch.setattr(rules_engine, "_matches_rule", spying_matches)
    plan = rules_engine.build_plan(
        [
            Rule(
                name="Quarantine txt",
                condition=RuleCondition(extensions=[".txt"]),
                action=RuleAction(type="quarantine"),
            )
        ],
        persist=False,
    )
    assert plan.total_matched == 3
    assert len(observed) == 3
    assert observed[0].is_running is True
    assert observed[0].phase == "evaluating"
    assert observed[0].total_files == 3

    done = rules_engine.get_progress()
    assert done.is_running is False
    assert done.phase == "completed"
    assert done.percent == 100.0
    assert done.processed_files == 3
    assert done.matched_files == 3
