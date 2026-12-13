import sqlite3

import numpy as np
import pytest

from conftest import local_client
from main import create_app


def direction(cosine):
    return np.array([cosine, np.sqrt(1 - cosine**2)] + [0] * 510, dtype=np.float32)


def add_file(env, name):
    return env["db"].upsert_file(path=str(env["workspace"] / name), size=10, mtime_ns=1,
                                 ctime_ns=None, metadata={}, index_state="indexed", content="")


def test_semantic_api_tracks_empty_paused_partial_and_ready_indexes(env, monkeypatch):
    app = create_app(env["config"], start_scheduler=False, start_watcher=False)
    with local_client(app) as client:
        first = add_file(env, "budget.txt")
        other = add_file(env, "other.txt")
        emb = app.state.embedder
        monkeypatch.setattr(emb, "is_text_ready", lambda: True)
        monkeypatch.setattr(emb, "encode_text", lambda _: pytest.fail("Empty indexes should skip inference"))

        def search(q):
            result = client.get("/api/search", params={"mode": "semantic", "q": q})
            assert result.status_code == 200
            return result.json()

        assert "尚未建立" in search("")["degraded_reason"]
        assert search("budget")["items"][0]["match_sources"] == ["filename", "fts"]
        db = env["db"]
        db.enqueue_ai_task(file_id=other, task_type="text_embed", file_mtime_ns=1)
        app.state.scheduler.set_dnd(True)
        paused = search("budget")
        assert "勿扰" in paused["degraded_reason"] and "仅使用关键词" in paused["degraded_reason"]
        assert client.get("/api/ai/status").json()["semantic"]["notice"] == paused["degraded_reason"]
        db.upsert_text_embedding(first, direction(1))
        monkeypatch.setattr(emb, "encode_text", lambda _: direction(1))
        partial = search("finance")
        assert "不完整" in partial["degraded_reason"]
        assert partial["items"][0]["match_sources"] == ["vector"]
        app.state.scheduler.set_dnd(False)
        assert "正在建立" in search("budget")["degraded_reason"]
        task, = db.claim_pending_ai_tasks()
        assert "正在建立" in search("budget")["degraded_reason"]
        db.finish_ai_claim(task, apply=lambda conn: db.upsert_text_embedding(other, direction(0), connection=conn))
        assert search("finance")["degraded_reason"] is None
        assert client.get("/api/status").json()["ai"]["semantic"]["text_embeddings"] == 2


def test_similarity_floors_preserve_keyword_hits_and_healthy_channels(env, monkeypatch):
    app = create_app(env["config"], start_scheduler=False, start_watcher=False)
    db = app.state.db
    db.init_schema()
    emb = app.state.embedder
    for method in ("is_text_ready", "is_clip_text_ready"):
        monkeypatch.setattr(emb, method, lambda: True)
    for method in ("encode_text", "encode_clip_text"):
        monkeypatch.setattr(emb, method, lambda _: direction(1))
    db.upsert_text_embedding(add_file(env, "keyword.txt"), direction(0))
    db.upsert_text_embedding(add_file(env, "a.txt"), direction(.36))
    db.upsert_image_embedding(add_file(env, "b.png"), direction(.36))
    db.upsert_image_embedding(add_file(env, "c.png"), direction(.4))
    search = app.state.search_engine.search
    output = search(q="keyword", mode="semantic")
    assert {r["filename"]: r["match_sources"] for r in output.items} == {
        "keyword.txt": ["filename", "fts"], "a.txt": ["vector"], "c.png": ["vector"],
    }
    assert output.degraded_reason is None
    with monkeypatch.context() as settings:
        settings.setattr(env["config"], "clip_min_similarity", .3)
        settings.setattr(env["config"], "text_min_similarity", .5)
        changed = search(q="unrelated", mode="semantic")
        assert {r["filename"] for r in changed.items} == {"b.png", "c.png"}
    unmatched = search(q="nothing", mode="semantic", ext=".pdf")
    assert unmatched.total == 0 and unmatched.degraded_reason is None
    monkeypatch.setattr(emb, "encode_text", lambda _: None)
    partial = search(q="none", mode="semantic")
    assert "推理失败" in partial.degraded_reason and partial.items[0]["filename"] == "c.png"

    def fail(*args, **kwargs):
        raise sqlite3.OperationalError("dimension mismatch")

    monkeypatch.setattr(db, "search_image_embeddings", fail)
    fallback = search(q="keyword", mode="semantic")
    assert "查询失败" in fallback.degraded_reason and fallback.total == 1


def test_scheduler_rotates_across_batches_and_skips_empty_families(env, monkeypatch):
    env["config"].scheduler_batch_size = 1
    scheduler = create_app(env["config"], start_scheduler=False).state.scheduler
    monkeypatch.setattr(scheduler, "_sample_cpu_percent", lambda: 0)
    seen = []

    def complete(task):
        seen.append((task["task_type"], task["filename"]))
        scheduler.db.finish_ai_claim(task)

    monkeypatch.setattr(scheduler, "_execute_task", complete)
    for i, (kind, priority) in enumerate([
        ("ocr", 5), ("ocr", 5), ("ocr", 5), ("text_embed", 9), ("text_embed", 8), ("image_embed", 10),
    ]):
        scheduler.db.enqueue_ai_task(file_id=add_file(env, str(i)), task_type=kind,
                                     file_mtime_ns=1, priority=priority)
    for _ in range(6):
        assert scheduler.process_one_batch()["processed"] == 1
    assert seen == [("text_embed", "4"), ("image_embed", "5"), ("ocr", "0"),
                    ("text_embed", "3"), ("ocr", "1"), ("ocr", "2")]
    assert scheduler.process_one_batch()["processed"] == 0
