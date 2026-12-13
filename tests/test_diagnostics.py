import sqlite3

import pytest

from conftest import local_client
from main import create_app


def add(env, name):
    return env["db"].upsert_file(path=str(env["workspace"] / name), size=7, mtime_ns=1,
        ctime_ns=None, metadata={}, index_state="indexed", content="orchard")


def test_restore_indexes(env):
    db = env["db"]
    first = add(env, "test.js")
    second = add(env, "more.txt")
    with db.write_tx() as c:
        c.execute("DELETE FROM files_fts WHERE rowid=?", (first,))
        c.execute("UPDATE compact_fts SET filename='wrong'")
        c.execute("UPDATE files_fts SET path='wrong'")
        c.execute("INSERT INTO compact_fts(rowid,filename,content) VALUES(999,'gone','gone')")
        c.execute("INSERT INTO passage_vectors(digest,embedding) VALUES(x'01',zeroblob(2048))")
        c.execute("DELETE FROM vec_passages WHERE rowid=1")
    assert db.diagnose()["issues"]["passages"] == 1
    assert db.diagnose()["issues"]["missing"] == 1
    result = db.diagnose(repair=True)
    assert result["healthy"] and not result["rescan"]
    assert db.search_files(q="orchard")[1] == 2
    assert db.diagnose(repair=True).get("repaired") is None
    with db.write_tx() as c:
        c.execute("DELETE FROM indexed_files WHERE rowid=?", (second,))
    assert db.diagnose(repair=True)["rescan"] == 1
    assert db.get_file_by_id(second)["index_state"] == "pending"


def test_rollback(env):
    db = env["db"]
    add(env, "a.txt")
    with db.write_tx() as c:
        c.execute("DELETE FROM files_fts")
        c.execute("INSERT INTO files_fts(rowid,filename) VALUES(99,'orphan')")
        c.execute("""CREATE TRIGGER fail BEFORE UPDATE ON files
            BEGIN SELECT RAISE(ABORT,'injected'); END""")
    with pytest.raises(sqlite3.IntegrityError):
        db.diagnose(repair=True)
    assert db.diagnose()["issues"]["files_fts"] == 1


def test_diagnostics_api(env):
    app = create_app(env["config"], start_watcher=False, start_scheduler=False)
    with local_client(app) as client:
        assert client.post("/api/diagnostics/check").json()["healthy"]
        with app.state.db._maintenance_lock:
            assert client.post("/api/diagnostics/repair").status_code == 409
        assert client.get("/api/search?q=private").status_code == 200
        stats = client.get("/api/diagnostics").json()
        assert "private" not in str(stats)
        assert stats["search"]["fast"]["count"] == 1
        engine = app.state.search_engine
        for i in range(101):
            engine.record_search("fast", i, False)
        assert engine.performance()["fast"]["p95_ms"] == 95


def test_rebuild_fts(env):
    db = env["db"]
    add(env, "a.txt")
    with db.write_tx() as c:
        c.execute("UPDATE files_fts_content SET c1='replacement'")
    assert db.diagnose()["issues"]["fts"] == 1
    assert db.diagnose(repair=True)["healthy"]
    assert db.search_files(q="replacement")[1] == 1


def test_rescan_restores_text(env):
    db = env["db"]
    (env["workspace"] / "a.txt").write_text("orchard", encoding="utf8")
    env["scanner"].scan_paths()
    with db.write_tx() as c:
        c.execute("DELETE FROM files_fts")
    assert db.diagnose(repair=True)["rescan"] == 1
    assert db.diagnose()["rescan"] == 1
    env["scanner"].scan_paths()
    assert db.diagnose()["rescan"] == 0
    assert db.search_files(q="orchard")[1] == 1


def test_bad_foreign_key_blocks_repair(env):
    db = env["db"]
    with db.read_conn() as c:
        c.execute("PRAGMA foreign_keys=OFF")
        c.execute("CREATE TABLE bad_ref (ref INTEGER REFERENCES files(id))")
        c.execute("INSERT INTO bad_ref VALUES(999)")
        c.execute("INSERT INTO files_fts(rowid,filename) VALUES(999,'orphan')")
        c.commit()
    assert "外键" in db.diagnose(repair=True)["blocked"]
    with db.read_conn() as c:
        assert c.execute("SELECT count(*) FROM files_fts").fetchone()[0] == 1
