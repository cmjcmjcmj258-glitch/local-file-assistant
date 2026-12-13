from types import SimpleNamespace

import numpy as np
import pytest

from ai.embedder import LocalEmbedder
from core.scheduler import BackgroundAIScheduler
from core.search import HybridSearchEngine


def direction(deep):
    return np.array([int(deep), int(not deep)] + [0] * 510, dtype=np.float32)


@pytest.fixture
def worker(env, monkeypatch):
    config, db = env["config"], env["db"]
    emb = LocalEmbedder(config)
    monkeypatch.setattr(emb, "is_text_ready", lambda: True)
    monkeypatch.setattr(emb, "_ensure_text_session", lambda: None)
    emb._text_tokenizer = SimpleNamespace(encode=lambda s: SimpleNamespace(
        offsets=[(i, i+1) for i in range(min(len(s), 512))], overflowing=len(s) > 512))
    calls = []

    def encode(text):
        calls.append(text)
        return direction("深处" in text)

    monkeypatch.setattr(emb, "encode_text", encode)
    monkeypatch.setattr(emb, "encode_query", lambda *a, **kw: direction(True))
    return BackgroundAIScheduler(config, db, None, emb), calls


def add(env, name, body, *, legacy=False):
    path = env["workspace"] / name
    path.parent.mkdir(exist_ok=True)
    path.write_text(body, encoding="utf8")
    db = env["db"]
    fid = db.upsert_file(path=str(path), size=len(body), mtime_ns=1, ctime_ns=None,
                         metadata={}, index_state="indexed", content=body)
    if legacy:
        db.upsert_text_embedding(fid, direction(False))
    else:
        db.enqueue_ai_task(file_id=fid, task_type="text_embed", file_mtime_ns=1)
    return fid


def drain(scheduler):
    for _ in range(150):
        tasks = scheduler.db.claim_pending_ai_tasks(limit=1)
        if not tasks:
            with scheduler.db.read_conn() as c:
                assert not c.execute("SELECT error_message FROM ai_tasks WHERE status!='completed'").fetchall()
            return
        scheduler._execute_task(tasks[0])
    pytest.fail("queue did not drain")


def test_late_hit_reuse_filter_resume_and_gc(env, worker):
    scheduler, calls = worker
    db = env["db"]
    body = "前" * 8500 + "深处的条款"
    first = add(env, "a/合同.txt", body, legacy=True)
    assert scheduler.enqueue_passages() == 1
    assert scheduler.enqueue_passages() == 0
    scheduler._execute_task(db.claim_pending_ai_tasks(1)[0])
    assert db.claim_pending_ai_tasks(1)[0]["ordinal"] == 2
    db.reset_interrupted_ai_tasks()
    drain(scheduler)
    count = len(calls)
    second = add(env, "b/副本.md", body)
    drain(scheduler)
    assert len(calls) == count + 1
    search = HybridSearchEngine(env["config"], db, scheduler.embedder).search
    assert search(q="违约责任", mode="fast").total == 0
    hits = search(q="违约责任", mode="semantic")
    assert hits.total == 2
    assert {r["id"] for r in hits.items} == {first, second}
    for r in hits.items:
        assert r["passage_number"] > 20
        assert r["passage_text"].endswith("深处的条款")
    assert search(q="违约责任", mode="semantic", ext=".md").total == 1
    db.delete_file_by_path(str(env["workspace"] / "a/合同.txt"))
    assert search(q="违约责任", mode="semantic").total == 1
    db.update_file_ocr_content(second, "新增内容")
    with db.read_conn() as c:
        assert c.execute("SELECT count(*) FROM passage_vectors").fetchone()[0] == 0
        assert not c.execute("PRAGMA foreign_key_check").fetchall()


def test_identical_file_inputs_reuse_and_invalidation(env, worker):
    scheduler, calls = worker
    for name in ("a/短文.txt", "b/短文.txt", "另一个标题.txt"):
        add(env, name, "内容")
    drain(scheduler)
    assert len(calls) == 2
    db = env["db"]
    assert db.get_vector_stats()["text_embeddings"] == 3
    assert scheduler.enqueue_passages() == 0
    db.sync_vector_models(env["config"])
    with db.read_conn() as c:
        assert c.execute("SELECT count(*) FROM text_embedding_inputs").fetchone()[0] == 0


def test_changed_document_rejects_old_passage_claim(env, worker):
    scheduler, _ = worker
    fid = add(env, "a.txt", "段" * 990, legacy=True)
    scheduler.enqueue_passages()
    db = env["db"]
    task = db.claim_pending_ai_tasks(1)[0]
    db.update_file_ocr_content(fid, "新版本")
    scheduler._execute_task(task)
    assert db.get_vector_stats()["text_passages"] == 0


def test_phase5_native_migration_and_shared_gc(env, worker):
    scheduler, _ = worker
    db = env["db"]
    for name in ("x.txt", "y.md"):
        add(env, name, "a" * 800)
    drain(scheduler)
    with db.write_tx() as conn:
        conn.execute("DROP TRIGGER passage_index_add")
        conn.execute("DROP TRIGGER passage_index_remove")
        conn.execute("DROP TABLE vec_passages")
    db.init_schema()
    hits = db.search_passages(direction(False), filters={"ext": ".md"}, limit=1)
    assert len(hits) == 1 and hits[0]["ordinal"] == 1
    assert hits[0]["found"] > 0
    for name, remaining in [("x.txt", True), ("y.md", False)]:
        db.delete_file_by_path(str(env["workspace"] / name))
        with db.read_conn() as conn:
            count = conn.execute("SELECT count(*) FROM vec_passages").fetchone()[0]
            assert bool(count) == remaining
            assert count == conn.execute("SELECT count(*) FROM passage_vectors").fetchone()[0]


def test_phase5_batch_dedup_and_pressure(env, worker, monkeypatch):
    scheduler, calls = worker
    batches = []
    def encode(texts):
        batches.append(texts)
        return [direction(False) for _ in texts]

    monkeypatch.setattr(scheduler.embedder, "encode_text_batch", encode)
    monkeypatch.setattr(scheduler, "_sample_cpu_percent", lambda: 0)
    for name in ("a/x.txt", "b/x.txt", "c.txt", "d.txt"):
        add(env, name, "body")
    assert scheduler.process_one_batch()["processed"] == 4
    assert len(batches) == 1 and len(batches[0]) == 3
    assert env["db"].get_vector_stats()["text_embeddings"] == 4
    for name in ("e.txt", "f.txt"):
        add(env, name, "body")
    monkeypatch.setattr(scheduler, "_sample_cpu_percent", lambda: 55)
    assert scheduler.process_one_batch()["processed"] == 2
    assert len(calls) == 2 and len(batches) == 1


def test_phase5_mask_and_batch_order(env, monkeypatch):
    emb = LocalEmbedder(env["config"])
    monkeypatch.setattr(emb, "is_text_ready", lambda: True)
    monkeypatch.setattr(emb, "_ensure_text_session", lambda: None)
    calls = []
    def run(_, feed):
        ids = feed["input_ids"]
        calls.append(ids.shape)
        out = np.zeros((*ids.shape, 512), dtype=np.float32)
        out[:, :, 0] = ids
        out[:, :, 1] = 1
        return [out]
    emb._text_session = SimpleNamespace(run=run, get_inputs=lambda: [
        SimpleNamespace(name=name, shape=[None, None]) for name in ("input_ids", "attention_mask")])
    emb._text_tokenizer = SimpleNamespace(token_to_id=lambda _: 99, encode_batch=lambda strings: [
        SimpleNamespace(ids=[int(s[0])] * len(s), attention_mask=[1] * len(s), type_ids=[0] * len(s))
        for s in strings])
    vectors = emb.encode_text_batch(["1", "2" * 40, "333"])
    assert calls == [(2, 3), (1, 40)]
    for n, vec in enumerate(vectors, 1):
        assert np.linalg.norm(vec) == pytest.approx(1)
        assert vec[0] / vec[1] == pytest.approx(n)
