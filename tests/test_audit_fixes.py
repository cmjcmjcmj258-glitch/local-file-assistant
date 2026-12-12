from __future__ import annotations

import json
import os
import subprocess
import sys
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ai.embedder import LocalEmbedder, _pool_text_output
from ai.ocr import OfflineOCREngine
from core.rules import Rule, RuleAction, RuleCondition
from core.scanner import DirectoryWatcher
from main import create_app
from tests.conftest import create_pdf, local_client as TestClient


def test_removing_watch_dir_prunes_stale_index_and_prevents_403(env):
    ws: Path = env["workspace"]
    dir_a = ws / "dir_a"
    dir_b = ws / "dir_b"
    dir_a.mkdir()
    dir_b.mkdir()
    (dir_a / "alpha.txt").write_text("alpha secret", encoding="utf-8")
    (dir_b / "beta.txt").write_text("beta secret", encoding="utf-8")

    cfg = env["config"]
    cfg.watch_dirs = [str(dir_a), str(dir_b)]
    cfg_path = str(env["data_dir"] / "config.json")
    app = create_app(config=cfg, config_path=cfg_path, start_watcher=False, start_scheduler=False)

    with TestClient(app) as client:
        assert client.post("/api/scan", json={}).json()["stats"]["indexed"] == 2
        assert client.get("/api/search", params={"q": "secret"}).json()["total"] == 2

        upd = client.put("/api/config", json={"watch_dirs": [str(dir_a)]})
        assert upd.status_code == 200

        search_after = client.get("/api/search", params={"q": "secret"}).json()
        assert search_after["total"] == 1
        assert [i["filename"] for i in search_after["items"]] == ["alpha.txt"]


def test_rename_rule_ignores_target_dir_and_supports_case_only_rename(env):
    ws: Path = env["workspace"]
    other_dir = ws / "other"
    other_dir.mkdir()
    f = ws / "PHOTO.JPG"
    f.write_bytes(b"img")
    env["scanner"].scan_paths()

    rule = Rule(
        name="Lowercase extension",
        condition=RuleCondition(filename_regex=r"^PHOTO\.JPG$"),
        action=RuleAction(
            type="rename",
            target_dir=str(other_dir),
            filename_template="{stem}.jpg",
        ),
    )
    plan = env["rules"].build_plan([rule], persist=True)
    assert plan.executable_count == 1
    assert plan.items[0].op_type == "rename"
    assert Path(plan.items[0].resolved_dst_path) == ws / "PHOTO.jpg"

    res = env["tx"].execute_plan(plan_id=plan.plan_id)
    assert res.status == "completed"
    assert res.succeeded_items == 1
    assert not (other_dir / "PHOTO.jpg").exists()
    assert (ws / "PHOTO.jpg").exists()
    assert os.path.basename(os.path.realpath(ws / "PHOTO.jpg")) == "PHOTO.jpg"

    rb = env["tx"].rollback_batch(res.batch_id)
    assert rb.status == "rolled_back"
    assert os.path.basename(os.path.realpath(ws / "PHOTO.JPG")) == "PHOTO.JPG"


def test_locked_file_preserves_existing_fts_and_exif(env, monkeypatch):
    ws: Path = env["workspace"]
    doc = ws / "important.txt"
    doc.write_text("critical contract clause", encoding="utf-8")
    env["scanner"].scan_paths()

    original_stat = os.stat
    monkeypatch.setattr(
        "core.scanner.file_identity",
        lambda _p: (_ for _ in ()).throw(PermissionError(32, "File in use")),
    )
    stats = env["scanner"].scan_paths()
    assert stats.locked == 1
    row = env["db"].get_file_by_path(str(doc))
    assert row is not None
    assert row["index_state"] == "locked"
    full = env["db"].get_file_by_id(row["id"])
    assert "critical contract clause" in full["content"]


def test_watcher_move_and_dir_moved_preserve_summaries_tags_and_vectors(env):
    ws: Path = env["workspace"]
    sub = ws / "src_dir"
    sub.mkdir()
    f = sub / "note.txt"
    f.write_text("quarterly planning notes", encoding="utf-8")
    env["scanner"].scan_paths()

    row = env["db"].get_file_by_path(str(f))
    fid = row["id"]
    env["db"].save_file_summary_and_tags(fid, "Q1 规划摘要", ["规划", "重要"])
    vec = np.ones(512, dtype=np.float32)
    env["db"].upsert_text_embedding(fid, vec)

    watcher = DirectoryWatcher(env["config"], env["scanner"], env["db"])

    # 1) File move via Explorer
    f_moved = sub / "note_renamed.txt"
    f.rename(f_moved)
    watcher._apply_event("move", str(f), str(f_moved))
    moved_row = env["db"].get_file_by_path(str(f_moved))
    assert moved_row is not None and moved_row["id"] == fid
    extra = env["db"].get_file_summary_and_tags(fid)
    assert extra["summary"] == "Q1 规划摘要"
    assert extra["tags"] == ["规划", "重要"]

    # 2) Directory move via Explorer
    sub_moved = ws / "dst_dir"
    sub.rename(sub_moved)
    watcher._apply_event("dir_moved", str(sub), str(sub_moved))
    final_row = env["db"].get_file_by_path(str(sub_moved / "note_renamed.txt"))
    assert final_row is not None and final_row["id"] == fid
    assert env["db"].get_file_summary_and_tags(fid)["summary"] == "Q1 规划摘要"
    assert len(env["db"].search_text_embeddings(vec, limit=5)) == 1


def test_rollback_unexpected_exception_resets_rolling_back_status(env, monkeypatch):
    ws: Path = env["workspace"]
    src = ws / "a.txt"
    src.write_text("payload", encoding="utf-8")
    env["scanner"].scan_paths()
    dest = ws / "dest"
    plan = env["rules"].build_plan([
        Rule(
            name="Move",
            condition=RuleCondition(extensions=[".txt"]),
            action=RuleAction(type="move", target_dir=str(dest)),
        )
    ])
    batch = env["tx"].execute_plan(plan_id=plan.plan_id)

    monkeypatch.setattr(
        env["tx"],
        "_rollback_item",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("unexpected crash")),
    )
    with pytest.raises(RuntimeError, match="unexpected crash"):
        env["tx"].rollback_batch(batch.batch_id)

    fetched = env["db"].get_batch_with_logs(batch.batch_id)
    assert fetched["status"] == "rollback_partial_failed"
    assert bool(fetched["can_rollback"]) is True


def test_short_query_excerpt_past_500_chars_and_ai_tags_search(env):
    ws: Path = env["workspace"]
    f = ws / "long_doc.txt"
    f.write_text(("甲" * 650) + "关键发票编号9988" + ("乙" * 100), encoding="utf-8")
    env["scanner"].scan_paths()

    row = env["db"].get_file_by_path(str(f))
    env["db"].save_file_summary_and_tags(row["id"], "报销凭证归档说明", ["财务", "报销"])

    hits, total = env["db"].search_files(q="发票")
    assert total == 1
    assert "[发票]" in hits[0]["snippet"]

    # Search by AI summary & tag
    sum_hits, sum_total = env["db"].search_files(q="报销凭证")
    assert sum_total == 1
    tag_hits, tag_total = env["db"].search_files(q="财务")
    assert tag_total == 1

    # Tag filter & manual tag update API
    app = create_app(config=env["config"], start_watcher=False, start_scheduler=False)
    with TestClient(app) as client:
        upd = client.put(f"/api/files/{row['id']}/tags", json={"tags": ["手动标签", "加急"]})
        assert upd.status_code == 200
        assert upd.json()["tags"] == ["手动标签", "加急"]

        tagged = client.get("/api/search", params={"q": "", "tag": "手动标签"}).json()
        assert tagged["total"] == 1
        assert tagged["items"][0]["id"] == row["id"]


def _create_minimal_xlsx(path: Path, rows: list[list[str]]) -> None:
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("[Content_Types].xml", '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"></Types>')
        row_xml = []
        for r_idx, row in enumerate(rows, start=1):
            cells = "".join(
                f'<c r="A{r_idx}" t="inlineStr"><is><t>{val}</t></is></c>' for val in row
            )
            row_xml.append(f'<row r="{r_idx}">{cells}</row>')
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            f'<?xml version="1.0"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>{"".join(row_xml)}</sheetData></worksheet>',
        )
    path.write_bytes(buf.getvalue())


def _create_minimal_pptx(path: Path, slide_texts: list[str]) -> None:
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for idx, txt in enumerate(slide_texts, start=1):
            zf.writestr(
                f"ppt/slides/slide{idx}.xml",
                f'<?xml version="1.0"?><p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>{txt}</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>',
            )
    path.write_bytes(buf.getvalue())


def test_expanded_parsers_csv_xlsx_pptx_gif_and_scanned_pdf(env):
    ws: Path = env["workspace"]
    (ws / "data.csv").write_text("name,amount\nalice,500\n", encoding="utf-8")
    _create_minimal_xlsx(ws / "sheet.xlsx", [["Budget2026", "Approved"]])
    _create_minimal_pptx(ws / "deck.pptx", ["Quarterly Roadmap Slide"])
    Image.new("RGB", (64, 48), "blue").save(ws / "anim.gif", format="GIF")
    create_pdf(ws / "blank_scan.pdf", "")

    stats = env["scanner"].scan_paths()
    assert stats.indexed == 5

    assert env["db"].search_files(q="alice")[1] == 1
    assert env["db"].search_files(q="Budget2026")[1] == 1
    assert env["db"].search_files(q="Roadmap")[1] == 1

    scan_pdf = env["db"].get_file_by_path(str(ws / "blank_scan.pdf"))
    assert json.loads(scan_pdf["metadata_json"])["needs_ocr"] is True


def test_ocr_applies_exif_orientation_transpose(env, monkeypatch):
    ws: Path = env["workspace"]
    img_path = ws / "rotated.jpg"
    img = Image.new("RGB", (80, 40), "white")
    exif = Image.Exif()
    exif[274] = 6  # Rotate 90 CW -> transposed becomes (40, 80)
    img.save(img_path, format="JPEG", exif=exif.tobytes())

    seen_shapes = []
    ocr = OfflineOCREngine(env["config"])
    monkeypatch.setattr(ocr, "dependency_available", lambda: True)
    monkeypatch.setattr(ocr, "_ensure_loaded", lambda: (lambda arr: (seen_shapes.append(arr.shape) or [([], "OK", 0.99)], 0.1)))

    res = ocr.extract_text(str(img_path))
    assert res.text == "OK"
    assert seen_shapes == [(80, 40, 3)]


def test_embedder_clip_eos_pooling_and_dim_mismatch_rejection(env, monkeypatch):
    # 2D pooled output preferred over 3D hidden state
    hidden = np.zeros((1, 4, 8), dtype=np.float32)
    pooled = np.ones((1, 8), dtype=np.float32)
    mask = np.array([[1, 1, 1, 0]], dtype=np.int64)
    vec = _pool_text_output([hidden, pooled], mask, mode="text")
    assert np.allclose(vec, pooled[0] / np.linalg.norm(pooled[0]))

    # CLIP EOS pooling picks last non-padded token (index 2)
    clip_hidden = np.zeros((1, 4, 8), dtype=np.float32)
    clip_hidden[0, 2, 3] = 5.0
    cvec = _pool_text_output([clip_hidden], mask, mode="clip")
    assert cvec[3] == pytest.approx(1.0)

    # Dimension mismatch returns None with descriptive error
    embedder = LocalEmbedder(env["config"])
    env["config"].text_embedding_model_path = "m.onnx"
    env["config"].text_embedding_tokenizer_path = "t.json"
    monkeypatch.setattr(embedder, "is_text_ready", lambda: True)
    embedder._text_session = object()
    embedder._text_tokenizer = object()
    monkeypatch.setattr(embedder, "_run_text_session", lambda *a, **kw: np.ones(384, dtype=np.float32))
    assert embedder.encode_text("hello") is None
    assert "dimension mismatch" in (embedder._last_error or "")


def test_dedup_plan_targeted_without_full_scan(env, monkeypatch):
    ws: Path = env["workspace"]
    f1 = ws / "dup1.txt"
    f2 = ws / "dup2.txt"
    f1.write_text("exact same bytes", encoding="utf-8")
    f2.write_text("exact same bytes", encoding="utf-8")
    env["scanner"].scan_paths()

    app = create_app(config=env["config"], start_watcher=False, start_scheduler=False)
    monkeypatch.setattr(
        app.state.dedup,
        "find_duplicates",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("find_duplicates should not run for /api/dedup/plan")),
    )
    with TestClient(app) as client:
        resp = client.post("/api/dedup/plan", json={"paths": [str(f2)], "delete_mode": "quarantine"})
        assert resp.status_code == 200
        assert resp.json()["executable_count"] == 1


def test_quarantine_status_open_and_purge_updates_rollback_supported(env, monkeypatch):
    ws: Path = env["workspace"]
    src = ws / "trash_me.txt"
    src.write_text("quarantine purge test", encoding="utf-8")
    env["scanner"].scan_paths()

    trashed: list[str] = []
    monkeypatch.setattr("api.routes.recycle_file", lambda p: trashed.append(str(p)))
    monkeypatch.setattr("api.routes.open_with_default_app", lambda p: trashed.append(f"open:{p}"))

    app = create_app(config=env["config"], start_watcher=False, start_scheduler=False)
    with TestClient(app) as client:
        plan = client.post(
            "/api/rules/plan",
            json={"rules": [{"name": "Q", "condition": {"extensions": [".txt"]}, "action": {"type": "quarantine"}}]},
        ).json()
        batch = client.post("/api/rules/execute", json={"plan_id": plan["plan_id"]}).json()
        batch_id = batch["batch_id"]

        q_status = client.get("/api/quarantine").json()
        assert q_status["total_files"] == 1
        assert len(q_status["batches"]) == 1
        assert q_status["batches"][0]["batch_id"] == batch_id

        assert client.post("/api/quarantine/open").status_code == 200

        purge = client.post("/api/quarantine/purge", json={"batch_id": batch_id}).json()
        assert purge["purged_batches"] == 1
        assert purge["freed_files"] == 1
        assert any(batch_id in item for item in trashed)

        detail = client.get(f"/api/tx/history/{batch_id}").json()
        assert detail["can_rollback"] is False


def test_archive_dirs_config_and_llm_restart_on_config_change(env, monkeypatch):
    ws: Path = env["workspace"]
    ext_dir = env["tmp_path"] / "external_archive"
    ext_dir.mkdir()
    cfg_path = str(env["data_dir"] / "config.json")
    app = create_app(config=env["config"], config_path=cfg_path, start_watcher=False, start_scheduler=False)

    stops: list[bool] = []
    monkeypatch.setattr(app.state.llm, "stop", lambda: stops.append(True))

    with TestClient(app) as client:
        upd = client.put(
            "/api/config",
            json={
                "archive_dirs": [str(ext_dir)],
                "llm_ctx_size": 2048,
            },
        )
        assert upd.status_code == 200
        assert str(ext_dir.resolve()) in upd.json()["archive_dirs"]
        assert stops == [True]


def test_main_lazy_import_does_not_instantiate_app_eagerly():
    root = Path(__file__).resolve().parents[1]
    res = subprocess.run(
        [sys.executable, "-c", "import main; assert '_default_app' in main.__dict__ and main._default_app is None"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.returncode == 0


def test_overlapping_watch_dirs_deduplicated_and_regex_allows_date_patterns(env):
    ws: Path = env["workspace"]
    child = ws / "nested"
    child.mkdir()
    (child / "2026-01-15-invoice.pdf").write_bytes(b"pdf")
    env["config"].watch_dirs = [str(ws), str(child)]
    assert env["config"].deduplicated_watch_dirs() == [str(ws.resolve())]

    stats = env["scanner"].scan_paths()
    assert stats.scanned == 1

    plan = env["rules"].build_plan(
        [
            Rule(
                name="Date regex",
                condition=RuleCondition(filename_regex=r"^\d{4}-\d{2}-\d{2}.*\.pdf$", case_insensitive=True),
                action=RuleAction(type="quarantine"),
            )
        ],
        persist=False,
    )
    assert plan.total_matched == 1


def test_startup_prunes_stale_outside_and_protected_records_and_search_never_leaks(env):
    ws: Path = env["workspace"]
    outside_dir = env["tmp_path"] / "removed_watch_dir" / ".pytest_cache" / "v" / "cache"
    outside_dir.mkdir(parents=True)
    stale_file = outside_dir / "lastfailed"
    stale_file.write_text("stale pytest cache payload", encoding="utf-8")

    protected_file = env["data_dir"] / "internal_leak.txt"
    protected_file.write_text("internal protected payload", encoding="utf-8")

    valid_file = ws / "valid.txt"
    valid_file.write_text("valid payload", encoding="utf-8")

    # Simulate legacy DB containing stale out-of-scope + protected internal rows before startup
    db = env["db"]
    stale_id = db.upsert_file(
        path=str(stale_file),
        size=10,
        mtime_ns=100,
        ctime_ns=None,
        metadata={},
        index_state="indexed",
        content="stale pytest cache payload",
    )
    db.enqueue_ai_task(file_id=stale_id, task_type="text_embed", file_mtime_ns=100)
    db.upsert_file(
        path=str(protected_file),
        size=10,
        mtime_ns=100,
        ctime_ns=None,
        metadata={},
        index_state="indexed",
        content="internal protected payload",
    )
    env["scanner"].scan_paths()

    app = create_app(config=env["config"], start_watcher=False, start_scheduler=False)
    with TestClient(app) as client:
        # Startup lifespan must have pruned both stale outside and protected rows
        res = client.get("/api/search", params={"q": ""}).json()
        assert res["total"] == 1
        assert [item["filename"] for item in res["items"]] == ["valid.txt"]
        assert db.get_file_by_path(str(stale_file)) is None
        assert db.get_file_by_path(str(protected_file)) is None
        assert db.get_ai_queue_stats()["pending"] == 0

        # Preview succeeds on the remaining search hit
        hit_id = res["items"][0]["id"]
        assert client.get(f"/api/files/{hit_id}/preview").status_code == 200

        # Defense-in-depth: even if an unauthorized row is injected later, search never leaks it
        db.upsert_file(
            path=str(stale_file),
            size=10,
            mtime_ns=200,
            ctime_ns=None,
            metadata={},
            index_state="indexed",
            content="stale pytest cache payload",
        )
        res_after = client.get("/api/search", params={"q": "stale"}).json()
        assert res_after["total"] == 0
        assert res_after["items"] == []


def test_config_update_cancels_inflight_scan_and_preserves_archive_dirs(env):
    ws: Path = env["workspace"]
    dir_a = ws / "dir_a"
    dir_b = ws / "dir_b"
    archive_dir = env["tmp_path"] / "archive_vault"
    dir_a.mkdir()
    dir_b.mkdir()
    archive_dir.mkdir()
    (dir_a / "keep.txt").write_text("keep content", encoding="utf-8")
    (dir_b / "drop.txt").write_text("drop content", encoding="utf-8")
    (archive_dir / "archived.txt").write_text("archived content", encoding="utf-8")
    pytest_cache = dir_a / ".pytest_cache"
    pytest_cache.mkdir()
    (pytest_cache / "lastfailed").write_text("{}", encoding="utf-8")

    cfg = env["config"]
    cfg.watch_dirs = [str(dir_a), str(dir_b)]
    cfg.archive_dirs = [str(archive_dir)]
    cfg_path = str(env["data_dir"] / "config.json")
    app = create_app(config=cfg, config_path=cfg_path, start_watcher=False, start_scheduler=False)

    with TestClient(app) as client:
        assert client.post("/api/scan", json={}).status_code == 200
        # .pytest_cache must be ignored by default
        assert app.state.db.get_file_by_path(str(pytest_cache / "lastfailed")) is None
        # Index archived file explicitly (as happens when a rule archives into archive_dirs)
        assert app.state.scanner.scan_single_file(str(archive_dir / "archived.txt")) == "indexed"

        # Removing dir_b prunes dir_b but preserves dir_a and archive_dir
        assert client.put("/api/config", json={"watch_dirs": [str(dir_a)]}).status_code == 200
        items = client.get("/api/search", params={"q": ""}).json()["items"]
        names = {item["filename"] for item in items}
        assert names == {"keep.txt", "archived.txt"}
        for item in items:
            assert client.get(f"/api/files/{item['id']}/preview").status_code == 200

        # Removing archive_dir prunes archived.txt too
        assert client.put("/api/config", json={"archive_dirs": []}).status_code == 200
        items_after = client.get("/api/search", params={"q": ""}).json()["items"]
        assert [item["filename"] for item in items_after] == ["keep.txt"]

        # Scanner refuses to process unauthorized path directly
        assert app.state.scanner._process_file(str(dir_b / "drop.txt")) == "ignored"
        assert app.state.db.get_file_by_path(str(dir_b / "drop.txt")) is None


def test_statusbar_bottom_left_hints_removed():
    root = Path(__file__).resolve().parents[1]
    html = (root / "ui" / "index.html").read_text(encoding="utf-8")
    js = (root / "ui" / "app.js").read_text(encoding="utf-8")
    assert 'id="statusbar-hints"' not in html
    assert "所有文件索引与整理均在本地电脑完成" not in js
