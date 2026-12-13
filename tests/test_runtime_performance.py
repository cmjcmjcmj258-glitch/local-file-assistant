import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from conftest import local_client
from core.db import SearchCancelled, search_cancelled
from core.diagnostics import begin_session
from main import create_app


def test_disconnect_stops_sql(env, monkeypatch):
    app = create_app(env["config"], start_scheduler=False, start_watcher=False)
    running = threading.Event()
    interrupted = threading.Event()

    def slow(**kwargs):
        try:
            with app.state.db.read_conn() as conn:
                conn.create_function("started", 0, lambda: running.set())
                conn.execute("""WITH RECURSIVE seq(x) AS (
                    SELECT coalesce(started(),0) UNION ALL SELECT x+1 FROM seq WHERE x<10000000)
                    SELECT sum(x) FROM seq""").fetchone()
        except SearchCancelled:
            interrupted.set()
            raise
        pytest.fail("query ran to completion")

    async def request():
        sent = False

        async def receive():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": b""}
            assert await asyncio.to_thread(running.wait, 2)
            return {"type": "http.disconnect"}

        async def send(message):
            pass

        await app(dict(type="http", method="GET", scheme="http", path="/api/search",
                       query_string=b"q=test", headers=[(b"host", b"127.0.0.1:8765"),
                       (b"x-lfa-session", app.state.session_token.encode())]), receive, send)

    monkeypatch.setattr(app.state.search_engine, "search", slow)
    asyncio.run(request())
    assert interrupted.is_set()
    assert app.state.scheduler._searches == 0
    assert search_cancelled.get() is None
    assert app.state.search_engine.performance()["fast"]["count"] == 0
    assert app.state.db.search_files()[1] == 0


def test_memory_recovery(env, monkeypatch):
    scheduler = create_app(env["config"]).state.scheduler
    memory = SimpleNamespace(total=12*2**30, available=800*2**20)
    monkeypatch.setattr("core.scheduler.psutil.virtual_memory", lambda: memory)
    monkeypatch.setattr(scheduler, "_sample_cpu_percent", lambda: 0)
    scheduler.ocr.unload = Mock()
    scheduler.embedder.unload_all = Mock()
    assert scheduler.process_one_batch()["status"] == "paused_memory"
    scheduler.reap_models()
    scheduler.ocr.unload.assert_called_once_with(wait=False)
    scheduler.embedder.unload_all.assert_called_once_with(wait=False)
    memory.available = 1200*2**20
    assert scheduler.process_one_batch()["status"] == "paused_memory"
    memory.available = 1600*2**20
    assert scheduler.process_one_batch()["status"] == "idle"


def test_session_recovery_and_history(env):
    db = env["db"]
    assert not begin_session(db)[0]
    with db.write_tx() as c:
        c.execute("INSERT INTO files_fts(rowid,filename) VALUES(999,'orphan')")
    app = create_app(env["config"], start_watcher=False, start_scheduler=False)
    with local_client(app) as client:
        assert client.get("/api/diagnostics").json()["recovery"]
        for i in range(10):
            app.state.search_engine.record_search("fast", 500+i, False)
        slow = client.get("/api/diagnostics").json()["slow"]
        assert len(slow) == 5 and slow[0]["ms"] == 509
    assert db.diagnose()["healthy"]
    app = create_app(env["config"], start_watcher=False, start_scheduler=False)
    with local_client(app) as client:
        stats = client.get("/api/diagnostics").json()
        assert not stats["recovery"] and not stats["slow"]
        assert stats["history"][0]["fast_ms"] == 509


def test_ignore_cache_keeps_per_file_checks(env):
    db, config = env["db"], env["config"]
    config.ignore_dirs = ["hidden"]
    config.ignore_file_patterns = ["*.tmp"]
    for name in ("ok.txt", "skip.tmp", "hidden/a.txt", "hidden/b.txt"):
        db.upsert_file(path=str(env["workspace"] / name), size=1, mtime_ns=1, ctime_ns=None,
                       metadata={}, index_state="indexed", content="x")
    assert db.delete_files_matching_ignore(config) == 3
    rows, total = db.search_files()
    assert total == 1 and rows[0]["filename"] == "ok.txt"
