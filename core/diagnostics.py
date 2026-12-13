"""On-demand checks of derived indexes, under the database maintenance lock."""
import logging
import sqlite3

from core import storage


def begin_session(db):
    with db.write_tx() as conn:
        interrupted = conn.execute(
            "INSERT OR IGNORE INTO app_meta VALUES('session_active','1')"
        ).rowcount == 0
        conn.execute("""CREATE TABLE IF NOT EXISTS search_history(
            id INTEGER PRIMARY KEY, ended TEXT, fast_ms REAL, semantic_ms REAL)""")
        history = [dict(row) for row in conn.execute(
            "SELECT ended,fast_ms,semantic_ms FROM search_history ORDER BY id DESC LIMIT 7"
        )]
    return interrupted, history


def finish_session(db, stats):
    with db.write_tx() as conn:
        if any(s["count"] for s in stats.values()):
            conn.execute("""INSERT INTO search_history(ended,fast_ms,semantic_ms)
                VALUES(datetime('now','localtime'),?,?)""",
                (stats["fast"]["p95_ms"], stats["semantic"]["p95_ms"]))
            conn.execute("DELETE FROM search_history WHERE id NOT IN "
                         "(SELECT id FROM search_history ORDER BY id DESC LIMIT 7)")
        conn.execute("DELETE FROM app_meta WHERE key='session_active'")


def recover_indexes(db):
    try:
        result = db.diagnose(repair=True)
    except Exception:
        logging.exception("Index recovery failed")
        return "异常退出后自动检查失败，请手动检测索引。"
    if result.get("blocked"):
        logging.warning("Index recovery blocked: %s", result["blocked"])
        return result["blocked"]
    action = "已修复派生索引" if result.get("repaired") else "索引检查通过"
    pending = f"，{result['rescan']} 个文件需重新扫描" if result["rescan"] else ""
    return f"上次异常退出，{action}{pending}。"


def _inspect(conn, vectors):
    def count(sql):
        return conn.execute(sql).fetchone()[0]

    # Recent SQLite versions also report virtual table checksums in quick_check.
    checks = [row[0] for row in conn.execute("PRAGMA quick_check")]
    tables = ("files_fts", "compact_fts")
    known = {msg: table for table in tables for msg in (
        f'fts5: checksum mismatch for table "{table}"',
        f"malformed inverted index for FTS5 table main.{table}",
    )}
    if checks != ["ok"] and (not checks or len(checks) >= 100 or set(checks) - known.keys()):
        return {"blocked": "数据库页检查失败，请保留数据库并检查磁盘和备份。"}
    if conn.execute("PRAGMA foreign_key_check").fetchone():
        return {"blocked": "存在外键异常，请检查数据库关联记录。"}

    broken = sorted({known[msg] for msg in checks if msg in known})
    for table in tables:
        if table in broken:
            continue
        try:
            conn.execute(f"INSERT INTO {table}({table}) VALUES('integrity-check')")
        except sqlite3.DatabaseError as exc:
            if getattr(exc, "sqlite_errorcode", None) != sqlite3.SQLITE_CORRUPT_VTAB or not conn.in_transaction:
                raise
            broken.append(table)

    issues = {
        "fts": len(broken),
        "missing": count("""SELECT count(*) FROM files f
            LEFT JOIN files_fts a ON a.rowid=f.id WHERE a.rowid IS NULL"""),
        "metadata": count("""SELECT count(*) FROM files_fts a JOIN files f ON f.id=a.rowid
            WHERE a.filename IS NOT f.filename OR a.path IS NOT f.path"""),
        "compact": count("""SELECT count(*) FROM compact_fts a JOIN files f ON f.id=a.rowid
            WHERE a.filename IS NOT f.filename"""),
    }
    for table in ("files_fts", "compact_fts"):
        issues[table] = count(f"""SELECT count(*) FROM {table} a
            LEFT JOIN files f ON f.id=a.rowid WHERE f.id IS NULL""")
    if vectors:
        issues["passages"] = count("""SELECT count(*) FROM passage_vectors p
            LEFT JOIN vec_passages v ON v.rowid=p.id WHERE v.embedding IS NOT p.embedding""") + count("""
            SELECT count(*) FROM vec_passages v LEFT JOIN passage_vectors p ON p.id=v.rowid
            WHERE p.id IS NULL""")
    rescan = count("SELECT count(*) FROM files WHERE index_state='pending' AND parse_profile='repair'")
    return dict(issues=issues, broken=broken, healthy=not any(issues.values()), rescan=rescan)


def diagnose(db, repair):
    with db.write_tx() as conn:
        before = _inspect(conn, db.vec_available)
        if not repair or before.get("blocked") or before["healthy"]:
            return before
        issues = before["issues"]
        if issues["fts"] or issues.get("passages"):
            storage.check_space(db.db_path, storage.page_stats(conn))
        for table in before["broken"]:
            conn.execute(f"INSERT INTO {table}({table}) VALUES('rebuild')")
        for table in ("files_fts", "compact_fts"):
            if issues[table]:
                conn.execute(f"DELETE FROM {table} WHERE rowid NOT IN (SELECT id FROM files)")
        if issues["metadata"] or issues["missing"] or before["broken"]:
            conn.execute("DELETE FROM han_fts")
            conn.execute("INSERT OR IGNORE INTO han_pending SELECT id FROM files")
        if issues["metadata"]:
            conn.execute("""UPDATE files_fts SET filename=f.filename,path=f.path
                FROM files f WHERE files_fts.rowid=f.id AND
                (files_fts.filename IS NOT f.filename OR files_fts.path IS NOT f.path)""")
        if issues["compact"]:
            conn.execute("""UPDATE compact_fts SET filename=f.filename FROM files f
                WHERE compact_fts.rowid=f.id AND compact_fts.filename IS NOT f.filename""")
        if issues["missing"]:
            # Compact text survives if only the ordinary FTS row disappeared.
            rescan = conn.execute("""UPDATE files SET index_state='pending',parse_profile='repair'
                WHERE NOT EXISTS (SELECT 1 FROM files_fts WHERE rowid=files.id)
                AND NOT EXISTS (SELECT 1 FROM compact_fts WHERE rowid=files.id)""").rowcount
            if rescan:
                conn.execute("DELETE FROM usn_roots")
            conn.execute("""INSERT INTO files_fts(rowid,filename,content,path)
                SELECT id,filename,'',path FROM files
                WHERE NOT EXISTS (SELECT 1 FROM files_fts WHERE rowid=files.id)""")
        if issues.get("passages"):
            dim = conn.execute("SELECT length(embedding)/4 FROM passage_vectors LIMIT 1").fetchone()
            if dim:
                db._rebuild_passage_index(conn, dim[0])
            else:
                conn.execute("DELETE FROM vec_passages")
        after = _inspect(conn, db.vec_available)
        if not after.get("healthy"):
            raise sqlite3.IntegrityError("Index repair verification failed")
        return dict(after, repaired=issues)
