"""SQLite storage measurements and transactional conversion of legacy indexes."""
from __future__ import annotations

import os
import shutil
import sqlite3

from core.path_utils import to_os_path


class MaintenanceBusy(RuntimeError):
    pass


def page_stats(conn: sqlite3.Connection) -> dict[str, int]:
    size = conn.execute("PRAGMA page_size").fetchone()[0]
    pages = conn.execute("PRAGMA page_count").fetchone()[0]
    free = conn.execute("PRAGMA freelist_count").fetchone()[0]
    return {"database_bytes": pages * size, "free_bytes": free * size}


def storage_stats(conn, path, extensions):
    """On-demand blob payload sizes. These exclude SQLite page and tree overhead."""
    def scalar(sql):
        return conn.execute(sql).fetchone()[0] or 0

    result = page_stats(conn)
    try:
        result["wal_bytes"] = os.path.getsize(to_os_path(path + "-wal"))
    except FileNotFoundError:
        result["wal_bytes"] = 0
    for table in ("files_fts", "compact_fts"):
        result[table + "_bytes"] = scalar(f"SELECT sum(length(block)) FROM {table}_data")
    result["compact_files"] = scalar("SELECT count(*) FROM compact_fts_content")
    result["legacy_files"] = scalar(f"""
        SELECT count(*) FROM files f JOIN files_fts a ON a.rowid=f.id
        WHERE f.ext IN ({extensions}) AND length(a.content)>0
    """)
    result["passage_bytes"] = scalar("SELECT sum(length(embedding)) FROM passage_vectors")
    for kind in ("text", "image"):
        table = f"vec_{kind}_embeddings_vector_chunks00"
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name=?", (table,)).fetchone():
            result[kind + "_bytes"] = scalar(f"SELECT sum(length(vectors)) FROM {table}")
    return result


def check_space(path, stats):
    free = shutil.disk_usage(to_os_path(os.path.dirname(path))).free
    required = stats["database_bytes"] * 2
    if free < required:
        raise MaintenanceBusy(f"数据库所在磁盘空间不足，请预留至少 {required / 1048576:.0f} MiB。")


def convert_legacy(conn, full_sql, extensions):
    """Run inside BEGIN IMMEDIATE. Preserve all source text and file IDs."""
    count = conn.execute(f"""
        SELECT count(*) FROM files_fts a JOIN files f ON f.id=a.rowid
        WHERE f.ext IN ({extensions}) AND length(a.content)>0
    """).fetchone()[0]
    if not count:
        return 0
    conn.execute("""CREATE TEMP TABLE previous_text AS
        SELECT rowid AS id,filename,content,path FROM indexed_files""")
    conn.execute("DROP TABLE files_fts")
    conn.execute(full_sql)
    conn.execute("DELETE FROM compact_fts")
    conn.execute("""INSERT INTO indexed_files(rowid,filename,content,path)
        SELECT id,filename,content,path FROM previous_text ORDER BY id""")
    for table in ("files_fts", "compact_fts"):
        conn.execute(f"INSERT INTO {table}({table}) VALUES('optimize')")
        conn.execute(f"INSERT INTO {table}({table}) VALUES('integrity-check')")
    if conn.execute("""
        SELECT 1 FROM previous_text p
        WHERE NOT EXISTS (
            SELECT 1 FROM indexed_files n WHERE n.rowid=p.id AND n.filename IS p.filename
              AND n.content IS p.content AND n.path IS p.path
        ) LIMIT 1
    """).fetchone():
        raise sqlite3.IntegrityError("Converted full-text records do not match")
    conn.execute("DROP TABLE previous_text")
    return count
