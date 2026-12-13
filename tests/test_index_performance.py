import os

import numpy as np
import pytest

from ai.embedder import LocalEmbedder
from core.parsers import IMAGE_EXTENSIONS
from core.search import HybridSearchEngine
from scripts.benchmark_index import _mixed


def test_dense_page_matches_sql_with_secondary_hits(env):
    db, root = env["db"], env["workspace"]
    with db.write_tx() as c:
        _mixed(c, 1, 3600, root)
        c.execute("UPDATE files SET mtime_ns=id%11")
    fid = add_file(env, "additional.txt", content="else")
    db.save_file_summary_and_tags(fid, "report", ["report"])
    db.set_file_tags(8, ["report"])
    opts = dict(q="report", rrf_k=60., allowed_roots=[str(root)], limit=80)
    for offset in [0, 80, 160]:
        assert db.search_files(**opts, offset=offset) == db.search_files(
            **opts, offset=offset, vector_ids=[-1])


def test_han_membership_legacy_and_updates(env):
    db = env["db"]
    first = add_file(env, "a.py", content="预 算")
    second = add_file(env, "b.txt", content="预算预算")
    third = add_file(env, "预算.pdf", content="")
    db.set_file_tags(first, ["预算表"])
    def ids(term):
        return {r["id"] for r in db.search_files(q=term, rrf_k=60.)[0]}
    assert ids("预") == ids("预算") == {first, second, third}
    db.set_file_tags(first, [])
    assert ids("预算") == {second, third}
    with db.write_tx() as c:
        c.execute("DELETE FROM han_fts")
        c.execute("DROP TRIGGER han_pending_insert")
    db.init_schema()
    assert ids("预算") == {second, third}
    assert db.index_pending_han(2) == 2
    db.init_schema()
    assert ids("预") == {first, second, third}
    assert db.index_pending_han() == 1
    add_file(env, "b.txt", content="新内容", size=110)
    db.delete_file_by_path(str(env["workspace"] / "预算.pdf"))
    assert ids("预算") == set()
    assert ids("新内") == {second}


def test_preview_cache_isolation_and_external_commit(env, monkeypatch):
    db = env["db"]
    engine = HybridSearchEngine(env["config"], db, None)
    for i in range(6):
        add_file(env, f"report{i}.txt")
    try:
        for query in ("", "re"):
            first = engine.search(q=query, limit=2, defer_total=True)
            assert not first.total_exact and first.total == 2
            exact = engine.search(q=query, limit=2)
            assert exact.total_exact and exact.total == 6 and first.items == exact.items
        original = engine.search(q="report", limit=2)
        original.items[0]["tags"].append("bad")
        with monkeypatch.context() as m:
            m.setattr(db, "search_files", lambda **kw: pytest.fail("missed cache"))
            assert engine.search(q="report", limit=2).items[0]["tags"] == []
            assert len(engine.search(q="report", limit=2, offset=2).items) == 2
        with db.write_tx() as c:
            c.execute("INSERT INTO file_tags(file_id,tag,created_at) VALUES(1,'changed','')")
        assert engine.search(q="report", limit=2).items[0]["tags"] == ["changed"]
        assert engine.search(q="report", ext=".pdf").total == 0
        env["config"].watch_dirs = [str(env["workspace"] / "different")]
        assert engine.search(q="report", limit=2).total == 0
    finally:
        db.close()


def add_file(env, name, *, content="", size=100):
    return env["db"].upsert_file(path=str(env["workspace"] / name), size=size, mtime_ns=1,
                                 ctime_ns=None, metadata={}, index_state="indexed", content=content)


@pytest.mark.parametrize("family", ["text", "image"])
def test_filtered_knn_matches_exact_with_ties_and_exclusions(env, family):
    db, root = env["db"], env["workspace"]
    store = getattr(db, f"upsert_{family}_embedding")
    find = getattr(db, f"search_{family}_embeddings")
    query = np.eye(1, 512, dtype=np.float32)[0]
    for i, name in enumerate(["secret/a.txt", "b.txt", "c.txt", "d.md", "e.txt", "f.txt", "g.txt"]):
        fid = add_file(env, name, size=100 + i)
        if i != 1:
            db.set_file_tags(fid, ["red"])
        vec = query.copy()
        vec[1] = 0 if i <= 1 else (0.6 if i in (3, 4, 5) else 0.3)
        store(fid, vec)
    scoped = dict(allowed_roots=[str(root)], excluded_roots=[str(root / "secret")],
                  ext=".txt,.md", tag="RED", min_size=100, max_size=105, dir_prefix=str(root))
    exact = find(query, filters=scoped, limit=None)
    assert len(exact) == 4
    assert [fid for fid, _ in exact] == sorted(fid for fid, _ in exact)
    for limit in (0, 1, 2, 4, 10, 4096):
        assert find(query, filters=scoped, limit=limit) == exact[:limit]
    assert find(query, filters={"allowed_roots": []}) == []
    assert find(query, filters={**scoped, "tag": "missing"}) == []


def test_query_cache_is_bounded_separate_and_released(env, monkeypatch):
    emb = LocalEmbedder(env["config"])
    calls = []

    def encode(q):
        calls.append(q)
        return None if q == "error" else np.ones(512, dtype=np.float32)

    monkeypatch.setattr(emb, "encode_text", encode)
    monkeypatch.setattr(emb, "encode_clip_text", encode)
    for clip in (True, False):
        for _ in range(2):
            emb.encode_query("query", clip=clip)
    assert calls == ["query", "query"]
    emb.unload_all()
    emb.encode_query("query", clip=False)
    assert len(calls) == 3
    for i in range(70):
        emb.encode_query(str(i), clip=False)
    assert len(emb._query_cache) == 64
    for _ in range(2):
        assert emb.encode_query("error", clip=False) is None
    assert calls.count("error") == 2


def test_paged_fts_snippets_match_full_results(env):
    db = env["db"]
    for i in range(12):
        add_file(env, f"note{i}.txt", content=("header " * 100) + f"orchard 树 {i}", size=100 + i)
    for order in ("relevance", "size"):
        opts = dict(q="orchard 树", sort_by=order, rrf_k=60.0)
        all_hits, total = db.search_files(**opts)
        page, count = db.search_files(**opts, limit=3, offset=6)
        assert total == count == 12 and page == all_hits[6:9]
        assert all("[orchard]" in row["snippet"] for row in page)
        assert db.search_files(**opts, limit=3, offset=15) == ([], 12)


def test_scan_prefetch_rechecks_stamp_profile_and_access(env, monkeypatch):
    scanner, db = env["scanner"], env["db"]
    doc = env["workspace"] / "doc.txt"
    doc.write_text("original", encoding="utf-8")
    scanner.scan_paths()
    with monkeypatch.context() as m:
        m.setattr(db, "get_file_by_path", lambda _: pytest.fail("unexpected per-file lookup"))
        assert scanner.scan_paths().skipped_unchanged == 1
    st = doc.stat()
    doc.write_text("modified", encoding="utf-8")
    os.utime(doc, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert scanner.scan_paths().indexed == 1
    assert db.search_files(q="modified")[1] == 1
    env["config"].max_extracted_chars = 3
    assert scanner.scan_paths().indexed == 1
    assert db.search_files(q="modified")[1] == 0
    env["config"].ignore_file_patterns.append("doc.txt")
    assert scanner.scan_paths().removed == 1


def test_ai_queue_only_fetches_text_for_encoding_and_reuses_ocr(env):
    db = env["db"]
    doc = add_file(env, "abc.txt", content="text")
    image = add_file(env, "picture.png")
    db.update_file_ocr_content(image, "hello")
    rows = {r["id"]: r for r in db.get_files_for_ai_enqueue(content_exts=IMAGE_EXTENSIONS)}
    assert rows[image]["has_content"] and not rows[doc]["has_content"]
    db.upsert_text_embedding(image, np.ones(512, dtype=np.float32))
    db.update_file_ocr_content(image, "hello")
    assert db.get_vector_stats()["text_embeddings"] == 1
    for kind in ("ocr", "image_embed", "text_embed"):
        db.enqueue_ai_task(file_id=image, task_type=kind, file_mtime_ns=1)
    tasks = {r["task_type"]: r for r in db.claim_pending_ai_tasks()}
    assert tasks["text_embed"]["fts_content"].endswith("hello")
    assert tasks["ocr"]["fts_content"] is None and tasks["image_embed"]["fts_content"] is None

@pytest.mark.parametrize("word", ["树", "ab", "%", "_", "orchard"])
def test_single_term_sources_and_pagination(env, word):
    db, root = env["db"], env["workspace"]
    name = add_file(env, f"{word}.py", content=word)
    body = add_file(env, "body.py", content=word)
    full = add_file(env, "full.txt", content=word)
    ai = add_file(env, "summary.txt")
    vector = add_file(env, "vector.txt")
    hidden = add_file(env, "private/hidden.txt", content=word)
    for fid in (name, ai):
        db.save_file_summary_and_tags(fid, word, [word, word + "tag"])
    opts = dict(q=word, vector_ids=[hidden, vector, name], rrf_k=60,
                allowed_roots=[str(root)], excluded_roots=[str(root / "private")])
    rows, total = db.search_files(**opts)
    by_id = {r["id"]: r for r in rows}
    assert len(rows) == total == 5
    assert {i for i, r in by_id.items() if r["fts_matched"]} == {name, body, full}
    assert {i for i, r in by_id.items() if r["name_match"]} == {name}
    for flag in ("summary_matched", "tag_matched"):
        assert {i for i, r in by_id.items() if r[flag]} == {name, ai}
    assert by_id[vector]["vector_rank"] == 2 and by_id[name]["vector_rank"] == 3
    assert db.search_files(**opts, offset=1, limit=2) == (rows[1:3], 5)
    assert db.search_files(**opts, offset=6) == ([], 5)
    assert db.search_files(**opts, limit=0) == ([], 5)
    assert db.search_files(**opts, tag=word, sort_by="filename")[1] == 2

@pytest.mark.parametrize("query", ["re", "report", "report re"])
def test_rrf_recent_prefix_matches_complete_ranking(env, query):
    db = env["db"]
    # Equal timestamps exercise id tie-breaking. Longer bodies change BM25
    # within the recent prefix and require counting older, better hits.
    for i in range(90):
        name = f"report{i:03d}.txt" if i % 5 else f"sample{i:03d}.txt"
        body = "report" if i % 5 == 0 else ("longer text" if i % 7 == 1 else "x")
        add_file(env, name, content=body)
    opts = dict(q=query, rrf_k=60.0)
    # An absent vector id forces full ranking without changing any score.
    full, total = db.search_files(**opts, vector_ids=[-1], limit=100)
    assert total == 90
    for offset, limit in [(0, 12), (7, 9), (30, 10), (85, 10), (100, 5)]:
        expected = full[offset:offset + limit]
        assert db.search_files(**opts, offset=offset, limit=limit) == (expected, total)
        assert db.search_files(**opts, offset=offset, limit=limit, include_total=False) == (expected, len(expected))


def test_rrf_weaker_group_and_full_ranking_fallback(env):
    db = env["db"]
    for i in range(80):
        add_file(env, f"report{i:03d}.txt", content="longer text" if i % 8 == 0 else "x")
    opts = dict(q="report", rrf_k=60.0)
    for extra in ("", "report report report"):
        if extra:
            # A stronger, older match outside the prefix must still win.
            add_file(env, "report999.txt", content=extra)
        full, total = db.search_files(**opts, vector_ids=[-1], limit=100)
        assert db.search_files(**opts, limit=10) == (full[:10], total)
        assert db.search_files(**opts, offset=5, limit=15) == (full[5:20], total)


@pytest.mark.parametrize("word", ["图", "ab", "_", "report"])
def test_rrf_filtered_leading_names_and_secondary_counts(env, word):
    db, root = env["db"], env["workspace"]
    # Equal timestamps put the first three ids ahead of all other hits.
    first = [add_file(env, f"{word}{i}.txt") for i in range(3)]
    db.save_file_summary_and_tags(first[0], word, [word, word + "tag"])
    add_file(env, "compact.py", content=word)
    add_file(env, "body.txt", content=word)
    ai = add_file(env, "notes.txt")
    db.save_file_summary_and_tags(ai, word, [word])
    add_file(env, "hidden/private.txt", content=word)
    add_file(env, "unrelated.txt")
    opts = dict(q=word, rrf_k=60.0, allowed_roots=[str(root)],
                excluded_roots=[str(root / "hidden")])
    full, total = db.search_files(**opts, vector_ids=[-1])
    assert total == 6
    assert db.search_files(**opts, limit=2) == (full[:2], total)
    assert db.search_files(**opts, offset=1, limit=2) == (full[1:3], total)
    assert db.search_files(**opts, limit=2, include_total=False) == (full[:2], 2)
    assert db.search_files(**opts, limit=5) == (full[:5], total)
    for extra in (dict(tag=word), dict(ext=".py"), dict(min_size=101)):
        expected = db.search_files(**opts, **extra, vector_ids=[-1], limit=2)
        assert db.search_files(**opts, **extra, limit=2) == expected
    assert db.search_files(**{**opts, "allowed_roots": []}, limit=1) == ([], 0)


def test_leading_fts_exact_ranks_and_scope_fallbacks(env, monkeypatch):
    db, root = env["db"], env["workspace"]
    for i in range(36):
        add_file(env, f"docs/report{i:02d}.txt", content="longer text" if i % 7 == 0 else "x")
    opts = dict(q="report", rrf_k=60.0, allowed_roots=[str(root / "docs")],
                excluded_roots=[str(root / "docs" / "hidden")], limit=6, offset=2)
    probe = db._leading_fts_scores
    attempts = []

    def observed(*args, **kwargs):
        result = probe(*args, **kwargs)
        attempts.append(result is not None)
        return result

    monkeypatch.setattr(db, "_leading_fts_scores", observed)

    def compare(fast, **overrides):
        query = {**opts, **overrides}
        expected = db.search_files(**query, vector_ids=[-1])
        assert db.search_files(**query) == expected
        assert attempts.pop() == fast

    compare(True)
    compare(True, include_total=False, include_content=False)
    compare(False, allowed_roots=[])
    compare(False, allowed_roots=[str(root / "doc")])
    # Orphans outside and inside the actual file-id interval cannot affect
    # totals or displace visible rows with a stronger BM25 score.
    with db.write_tx() as c:
        c.execute("INSERT INTO files_fts(rowid,filename) VALUES(999,'report report')")
    compare(True)
    with db.write_tx() as c:
        c.execute("DELETE FROM files WHERE id=25")
    compare(True)
    add_file(env, "docs/hidden/report37.txt", content="x")
    compare(False)
    add_file(env, "docs2/report38.txt", content="x")
    compare(False, excluded_roots=[])
    compare(True, allowed_roots=[str(root)], excluded_roots=[])
    add_file(env, "docs/report99.txt", content="report report report")
    compare(False, allowed_roots=[str(root)], excluded_roots=[])


@pytest.mark.parametrize("source", ["compact", "summary", "tag"])
def test_leading_fts_keeps_secondary_sources(env, source):
    db = env["db"]
    for i in range(10):
        add_file(env, f"report{i}.txt")
    fid = add_file(env, "other.py", content="report" if source == "compact" else "")
    if source == "summary":
        db.save_file_summary_and_tags(fid, "report", [])
    if source == "tag":
        db.set_file_tags(fid, ["report"])
    opts = dict(q="report", limit=4, rrf_k=60)
    rows, total = db.search_files(**opts)
    assert total == 11
    assert (rows, total) == db.search_files(**opts, vector_ids=[-1])
