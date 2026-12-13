import sqlite3

import numpy as np
import pytest

from conftest import local_client
from core import storage
from main import create_app


def add(env, name, content, legacy=False):
    db = env["db"]
    path = str(env["workspace"] / name)
    fid = db.upsert_file(path=path, size=len(content), mtime_ns=1, ctime_ns=None,
                         metadata={}, index_state="indexed", content=content)
    if legacy:
        with db.write_tx() as conn:
            conn.execute("DELETE FROM indexed_files WHERE rowid=?", (fid,))
            conn.execute("INSERT INTO files_fts(rowid,filename,content,path) VALUES(?,?,?,?)",
                         (fid, name, content, path))
    return fid


def test_compact_exact_match_pagination_and_changes(env):
    db = env["db"]
    first = add(env, "budget.json", '文档 "A_B%测试" ÉCOLE orchard')
    second = add(env, "budget.md", "orchard")
    add(env, "third.js", "orc rch cha har ard")
    assert db.storage_stats()["compact_files"] == 2
    for q in ["orchard", "budget orchard", "ORCHARD", "budget or"]:
        rows, total = db.search_files(q=q, limit=1, offset=1)
        assert total == 2 and len(rows) == 1
    for q in ['"A_B%测试"', "文档", "école", "测试 orchard"]:
        rows, total = db.search_files(q=q)
        assert total == 1 and rows[0]["id"] == first and rows[0]["snippet"]
    assert db.search_files(q="orchard", ext="json")[1] == 1
    assert db.get_files_by_ids([first])[first]["content"].endswith("orchard")
    src = str(env["workspace"] / "budget.json")
    dst = str(env["workspace"] / "renamed.txt")
    assert db.move_file_record(src, dst)
    assert db.get_file_by_id(first)["content"].endswith("orchard")
    assert db.storage_stats()["compact_files"] == 1
    db.delete_file_by_path(dst)
    assert db.search_files(q="orchard")[0][0]["id"] == second


def test_convert_vacuum_preserves_text_vectors_and_tags(env):
    db = env["db"]
    fid = add(env, "old.cfg", "配置 " * 3000 + "orchard", legacy=True)
    add(env, "new.ts", "函数 orchard")
    add(env, "report.txt", "长文档 orchard")
    db.set_file_tags(fid, ["标记"])
    vector = np.ones(512, dtype=np.float32)
    db.upsert_text_embedding(fid, vector)
    db.init_schema()
    original = db.get_file_by_id(fid)["content"]
    assert db.search_files(q="orchard")[1] == 3
    result = db.maintain_storage("convert")
    assert result["converted"] == 1
    assert result["after"]["legacy_files"] == 0
    assert result["after"]["compact_files"] == 2
    assert db.maintain_storage("convert")["converted"] == 0
    with db.write_tx() as c:
        c.execute("CREATE TABLE scratch AS SELECT zeroblob(2000000) AS a")
        c.execute("DROP TABLE scratch")
    result = db.maintain_storage("vacuum")
    assert result["after"]["database_bytes"] < result["before"]["database_bytes"]
    assert db.search_files(q="orchard")[1] == 3
    assert db.search_files(q="orchard", tag="标记")[1] == 1
    assert db.get_file_by_id(fid)["content"] == original
    assert db.search_text_embeddings(vector, limit=1, filters={})[0][0] == fid
    with db.read_conn() as c:
        assert c.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_conversion_failure_rolls_back(env, monkeypatch):
    db = env["db"]
    fid = add(env, "old.js", "original", legacy=True)
    with db.write_tx() as c:
        c.execute("""CREATE TRIGGER interrupted INSTEAD OF INSERT ON indexed_files
                     BEGIN SELECT RAISE(ABORT, 'injected'); END""")
    with pytest.raises(sqlite3.Error):
        db.maintain_storage("convert")
    assert db.get_file_by_id(fid)["content"] == "original"
    assert db.search_files(q="original")[1] == 1
    monkeypatch.setattr(storage.shutil, "disk_usage", lambda _: type("Disk", (), {"free": 0}))
    with pytest.raises(storage.MaintenanceBusy):
        db.maintain_storage("vacuum")


def test_storage_api(env):
    app = create_app(env["config"], start_watcher=False, start_scheduler=False)
    with local_client(app) as client:
        assert client.get("/api/storage").json()["database_bytes"] > 0
        assert client.post("/api/storage/drop").status_code == 422
        with app.state.db._maintenance_lock:
            assert client.post("/api/storage/vacuum").status_code == 409
        assert client.post("/api/storage/convert").json()["converted"] == 0
        assert client.post("/api/storage/vacuum").status_code == 200
