from __future__ import annotations

import json
import os
import re
import sqlite3
import struct
import threading
import time
import uuid
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from typing import Any, Iterator, Literal

import numpy as np

from core.path_utils import is_subpath, normalize_path, path_key, to_os_path

try:
    import sqlite_vec  # type: ignore[import-untyped]
except ImportError:
    sqlite_vec = None  # type: ignore[assignment]


def parse_ext_filter(ext: str | None) -> list[str]:
    """Parse a single or comma-separated extension filter into normalized extensions."""
    if not ext:
        return []
    seen: set[str] = set()
    result: list[str] = []
    for raw in ext.split(","):
        cleaned = raw.strip().lower()
        if not cleaned:
            continue
        norm = cleaned if cleaned.startswith(".") else "." + cleaned
        if norm not in seen:
            seen.add(norm)
            result.append(norm)
    return result

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS files (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    path            TEXT NOT NULL,
    path_norm       TEXT NOT NULL UNIQUE,
    dir_path        TEXT NOT NULL,
    filename        TEXT NOT NULL,
    stem            TEXT NOT NULL,
    ext             TEXT NOT NULL,
    size            INTEGER NOT NULL,
    mtime_ns        INTEGER NOT NULL,
    revision        INTEGER NOT NULL DEFAULT 1,
    disk_identity   TEXT,
    parse_profile   TEXT,
    ctime_ns        INTEGER,
    quick_hash      TEXT,
    full_hash       TEXT,
    metadata_json   TEXT NOT NULL DEFAULT '{}',
    index_state     TEXT NOT NULL DEFAULT 'pending',
    index_error     TEXT,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_files_dir_path   ON files(dir_path);
CREATE INDEX IF NOT EXISTS idx_files_ext        ON files(ext);
CREATE INDEX IF NOT EXISTS idx_files_size       ON files(size);
CREATE INDEX IF NOT EXISTS idx_files_size_qhash ON files(size, quick_hash);
CREATE INDEX IF NOT EXISTS idx_files_full_hash  ON files(full_hash);
CREATE INDEX IF NOT EXISTS idx_files_state      ON files(index_state);
CREATE INDEX IF NOT EXISTS idx_files_mtime_ns   ON files(mtime_ns);

CREATE VIRTUAL TABLE IF NOT EXISTS files_fts USING fts5(
    filename,
    content,
    path UNINDEXED,
    tokenize = 'trigram'
);

CREATE TABLE IF NOT EXISTS tx_plans (
    plan_id           TEXT PRIMARY KEY,
    source            TEXT NOT NULL,
    request_json      TEXT NOT NULL,
    plan_json         TEXT NOT NULL,
    status            TEXT NOT NULL DEFAULT 'draft',
    batch_id          TEXT,
    created_at        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tx_batches (
    batch_id          TEXT PRIMARY KEY,
    plan_id           TEXT,
    summary           TEXT NOT NULL,
    status            TEXT NOT NULL,
    total_items       INTEGER NOT NULL DEFAULT 0,
    succeeded_items   INTEGER NOT NULL DEFAULT 0,
    skipped_items     INTEGER NOT NULL DEFAULT 0,
    failed_items      INTEGER NOT NULL DEFAULT 0,
    created_dirs_json TEXT NOT NULL DEFAULT '[]',
    created_at        TEXT NOT NULL,
    finished_at       TEXT,
    rolled_back_at    TEXT
);

CREATE TABLE IF NOT EXISTS tx_logs (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_id           TEXT NOT NULL REFERENCES tx_batches(batch_id) ON DELETE CASCADE,
    seq                INTEGER NOT NULL,
    op_type            TEXT NOT NULL,
    src_path           TEXT NOT NULL,
    dst_path           TEXT,
    conflict_strategy  TEXT NOT NULL DEFAULT 'skip',
    backup_path        TEXT,
    file_size          INTEGER,
    file_mtime_ns      INTEGER,
    status             TEXT NOT NULL,
    rollback_supported INTEGER NOT NULL DEFAULT 1,
    error_message      TEXT,
    executed_at        TEXT,
    rolled_back_at     TEXT
);

CREATE INDEX IF NOT EXISTS idx_tx_logs_batch_seq ON tx_logs(batch_id, seq);

CREATE TABLE IF NOT EXISTS tx_file_steps (
    log_id          INTEGER NOT NULL REFERENCES tx_logs(id) ON DELETE CASCADE,
    step            TEXT NOT NULL,
    src_path        TEXT NOT NULL,
    dst_path        TEXT NOT NULL,
    source_identity TEXT NOT NULL,
    result_identity TEXT,
    PRIMARY KEY (log_id, step)
);

CREATE TABLE IF NOT EXISTS tx_created_dirs (
    batch_id TEXT NOT NULL REFERENCES tx_batches(batch_id) ON DELETE CASCADE,
    path TEXT NOT NULL,
    device TEXT NOT NULL,
    inode TEXT NOT NULL,
    PRIMARY KEY (batch_id, path)
);

CREATE TABLE IF NOT EXISTS tx_snapshots (
    log_id INTEGER NOT NULL REFERENCES tx_logs(id) ON DELETE CASCADE,
    step TEXT NOT NULL,
    digest TEXT NOT NULL,
    metadata TEXT NOT NULL,
    PRIMARY KEY(log_id, step)
);

CREATE TABLE IF NOT EXISTS app_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS file_summaries (
    file_id     INTEGER PRIMARY KEY REFERENCES files(id) ON DELETE CASCADE,
    summary     TEXT NOT NULL,
    model_name  TEXT,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS file_tags (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    file_id     INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    tag         TEXT NOT NULL,
    source      TEXT NOT NULL DEFAULT 'llm',
    created_at  TEXT NOT NULL,
    UNIQUE(file_id, tag)
);

CREATE INDEX IF NOT EXISTS idx_file_tags_file_id ON file_tags(file_id);
CREATE INDEX IF NOT EXISTS idx_file_tags_tag     ON file_tags(tag);

CREATE TABLE IF NOT EXISTS ai_tasks (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    file_id       INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    task_type     TEXT NOT NULL,
    file_mtime_ns INTEGER NOT NULL,
    file_revision INTEGER NOT NULL DEFAULT 1,
    claim_id      TEXT,
    priority      INTEGER NOT NULL DEFAULT 10,
    status        TEXT NOT NULL DEFAULT 'pending',
    attempts      INTEGER NOT NULL DEFAULT 0,
    error_message TEXT,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL,
    UNIQUE(file_id, task_type)
);

CREATE INDEX IF NOT EXISTS idx_ai_tasks_status_prio ON ai_tasks(status, priority, id);
"""


_BATCH_CAN_ROLLBACK = """
    b.status NOT IN ('running', 'rolling_back', 'rolled_back') AND EXISTS (
        SELECT 1 FROM tx_logs AS l WHERE l.batch_id = b.batch_id AND l.rollback_supported = 1 AND (
            l.status IN ('applied', 'rollback_failed', 'backup_pending', 'pending') OR (
                l.status = 'failed' AND EXISTS (
                    SELECT 1 FROM tx_file_steps AS s WHERE s.log_id = l.id
                    AND s.step IN ('apply', 'backup')
                )
            )
        )
    )
"""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _fts_phrase(term: str) -> str:
    return '"' + term.replace('"', '""') + '"'


def _build_excerpt(text: str, terms: list[str], max_len: int = 160) -> str:
    if not text:
        return ""
    lower_text = text.lower()
    hit_pos = -1
    hit_term = ""
    for term in terms:
        pos = lower_text.find(term.lower())
        if pos != -1:
            hit_pos = pos
            hit_term = term
            break
    if hit_pos == -1:
        snippet = text[:max_len].strip()
        return snippet + ("..." if len(text) > max_len else "")
    start = max(0, hit_pos - 40)
    end = min(len(text), hit_pos + len(hit_term) + 80)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(text) else ""
    excerpt = text[start:end].replace("\r", " ").replace("\n", " ")
    cleaned_terms = sorted({t for t in terms if t}, key=len, reverse=True)
    if cleaned_terms:
        pattern = re.compile("|".join(re.escape(t) for t in cleaned_terms), re.IGNORECASE)
        excerpt = pattern.sub(lambda m: f"[{m.group(0)}]", excerpt)
    return f"{prefix}{excerpt}{suffix}"


def _is_locked_sqlite_error(exc: BaseException) -> bool:
    if not isinstance(exc, sqlite3.OperationalError):
        return False
    msg = str(exc).lower()
    return "locked" in msg or "busy" in msg


def _retry_on_locked(fn, *, max_attempts: int = 6, base_delay: float = 0.02):
    attempt = 0
    while True:
        try:
            return fn()
        except sqlite3.OperationalError as exc:
            attempt += 1
            if not _is_locked_sqlite_error(exc) or attempt >= max_attempts:
                raise
            time.sleep(base_delay * (2 ** (attempt - 1)))


class Database:
    """Single-file SQLite manager with WAL mode, busy_timeout, and FTS5 trigram search."""

    def __init__(self, db_path: str, busy_timeout_ms: int = 10_000, ensure_parent: bool = True) -> None:
        self.db_path = normalize_path(db_path)
        self.busy_timeout_ms = busy_timeout_ms
        self._write_lock = threading.RLock()
        self._local = threading.local()
        self.vec_available = False
        if ensure_parent:
            parent = os.path.dirname(self.db_path)
            if parent:
                os.makedirs(to_os_path(parent), exist_ok=True)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            to_os_path(self.db_path),
            timeout=max(1.0, self.busy_timeout_ms / 1000.0),
            isolation_level=None,
        )
        try:
            conn.row_factory = sqlite3.Row
            conn.execute(f"PRAGMA busy_timeout = {int(self.busy_timeout_ms)};")
            conn.execute("PRAGMA synchronous = NORMAL;")
            conn.execute("PRAGMA foreign_keys = ON;")
            if sqlite_vec is not None and hasattr(conn, "enable_load_extension"):
                conn.enable_load_extension(True)
                try:
                    sqlite_vec.load(conn)
                except Exception:
                    if self.vec_available:
                        raise
                else:
                    self.vec_available = True
                finally:
                    conn.enable_load_extension(False)
        except Exception:
            conn.close()
            raise
        return conn

    def _active_batch_conn(self) -> sqlite3.Connection | None:
        if "_connect" in self.__dict__:
            return None
        return getattr(self._local, "batch_conn", None)

    @contextmanager
    def batch_session(self) -> Iterator[None]:
        """Reuse a single SQLite connection on the current thread during bulk operations."""
        if "_connect" in self.__dict__ or getattr(self._local, "batch_conn", None) is not None:
            yield
            return
        conn = _retry_on_locked(self._connect)
        self._local.batch_conn = conn
        self._local.sp_depth = 0
        try:
            yield
        finally:
            self._local.batch_conn = None
            self._local.sp_depth = 0
            try:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            conn.close()

    def close(self) -> None:
        conn = getattr(self._local, "batch_conn", None)
        if conn is not None:
            self._local.batch_conn = None
            self._local.sp_depth = 0
            try:
                conn.close()
            except sqlite3.Error:
                pass

    @contextmanager
    def read_conn(self) -> Iterator[sqlite3.Connection]:
        batch_conn = self._active_batch_conn()
        if batch_conn is not None:
            yield batch_conn
            return
        conn = _retry_on_locked(self._connect)
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def write_tx(self) -> Iterator[sqlite3.Connection]:
        with self._write_lock:
            batch_conn = self._active_batch_conn()
            if batch_conn is not None:
                nested = batch_conn.in_transaction
                if nested:
                    depth = int(getattr(self._local, "sp_depth", 0)) + 1
                    self._local.sp_depth = depth
                    sp_name = f"lfa_sp_{depth}"
                    batch_conn.execute(f"SAVEPOINT {sp_name};")
                    try:
                        yield batch_conn
                        batch_conn.execute(f"RELEASE SAVEPOINT {sp_name};")
                    except Exception:
                        try:
                            batch_conn.execute(f"ROLLBACK TO SAVEPOINT {sp_name};")
                            batch_conn.execute(f"RELEASE SAVEPOINT {sp_name};")
                        except sqlite3.Error:
                            pass
                        raise
                    finally:
                        self._local.sp_depth = depth - 1
                else:
                    _retry_on_locked(lambda: batch_conn.execute("BEGIN IMMEDIATE;"))
                    try:
                        yield batch_conn
                        if batch_conn.in_transaction:
                            batch_conn.execute("COMMIT;")
                    except Exception:
                        try:
                            if batch_conn.in_transaction:
                                batch_conn.execute("ROLLBACK;")
                        except sqlite3.Error:
                            pass
                        raise
                return

            conn = _retry_on_locked(self._connect)
            try:
                _retry_on_locked(lambda: conn.execute("BEGIN IMMEDIATE;"))
                yield conn
                if conn.in_transaction:
                    conn.execute("COMMIT;")
            except Exception:
                try:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()

    def init_schema(self, *, text_dim: int = 512, clip_dim: int = 512) -> None:
        parent = os.path.dirname(self.db_path)
        if parent:
            os.makedirs(to_os_path(parent), exist_ok=True)
        with self._write_lock:
            conn = _retry_on_locked(self._connect)
            try:
                mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
                if mode != "wal":
                    _retry_on_locked(lambda: conn.execute("PRAGMA journal_mode = WAL;"))
                conn.executescript(SCHEMA_SQL)
                for table, column, definition in (
                    ("files", "revision", "INTEGER NOT NULL DEFAULT 1"),
                    ("files", "disk_identity", "TEXT"),
                    ("files", "parse_profile", "TEXT"),
                    ("files", "change_stamp", "TEXT"),
                    ("ai_tasks", "file_revision", "INTEGER NOT NULL DEFAULT 1"),
                    ("ai_tasks", "claim_id", "TEXT"),
                ):
                    if column not in {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}:
                        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
                if self.vec_available:
                    conn.execute(
                        f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_text_embeddings USING vec0("
                        f"file_id INTEGER PRIMARY KEY, embedding float[{int(text_dim)}] distance_metric=cosine);"
                    )
                    conn.execute(
                        f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_image_embeddings USING vec0("
                        f"file_id INTEGER PRIMARY KEY, embedding float[{int(clip_dim)}] distance_metric=cosine);"
                    )
            finally:
                conn.close()
        with self.write_tx() as conn:
            if self.vec_available:
                for table in ("vec_text_embeddings", "vec_image_embeddings"):
                    orphans = conn.execute(
                        f"SELECT v.file_id FROM {table} v LEFT JOIN files f ON f.id = v.file_id WHERE f.id IS NULL",
                    ).fetchall()
                    conn.executemany(f"DELETE FROM {table} WHERE file_id = ?", orphans)
            now = utc_now_iso()
            conn.execute(
                """
                INSERT INTO app_meta(key, value) VALUES('schema_version', '2')
                ON CONFLICT(key) DO UPDATE SET value = '2';
                """
            )
            conn.execute(
                """
                INSERT INTO app_meta(key, value) VALUES('initialized_at', ?)
                ON CONFLICT(key) DO NOTHING;
                """,
                (now,),
            )

    def sync_vector_models(self, config) -> bool:
        """A model change invalidates only its vectors and outstanding claims."""
        if not self.vec_available:
            return False
        from core.path_utils import file_identity, change_stamp

        def version(field):
            path = config.model_path(field)
            if not path:
                return None
            try:
                return path, file_identity(path), change_stamp(path, os.stat(to_os_path(path)))
            except (ValueError, OSError):
                return path, None

        changed = False
        profiles = (
            ("text", config.text_embedding_dim, ("text_embedding_model_path", "text_embedding_tokenizer_path")),
            ("image", config.clip_embedding_dim, ("clip_image_model_path", "clip_text_model_path", "clip_tokenizer_path")),
        )
        with self.write_tx() as conn:
            for kind, dim, fields in profiles:
                key = f"vector_profile_{kind}"
                signature = json.dumps([1, dim, *map(version, fields)])
                row = conn.execute("SELECT value FROM app_meta WHERE key=?", (key,)).fetchone()
                if row and row[0] == signature:
                    continue
                table = f"vec_{kind}_embeddings"
                conn.execute(f"DROP TABLE IF EXISTS {table}")
                conn.execute(f"CREATE VIRTUAL TABLE {table} USING vec0("
                             f"file_id INTEGER PRIMARY KEY, embedding float[{int(dim)}] distance_metric=cosine)")
                conn.execute("DELETE FROM ai_tasks WHERE task_type=?", (f"{kind}_embed",))
                conn.execute("INSERT OR REPLACE INTO app_meta VALUES (?, ?)", (key, signature))
                changed = True
        return changed

    def get_pragmas_info(self) -> dict[str, Any]:
        with self.read_conn() as conn:
            journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            busy_timeout = conn.execute("PRAGMA busy_timeout;").fetchone()[0]
            synchronous = conn.execute("PRAGMA synchronous;").fetchone()[0]
            return {
                "journal_mode": str(journal_mode),
                "busy_timeout": int(busy_timeout),
                "synchronous": int(synchronous),
            }

    # ------------------------------------------------------------------
    # Files & FTS5 operations
    # ------------------------------------------------------------------

    def get_file_by_path(self, path: str) -> dict[str, Any] | None:
        key = path_key(path)
        with self.read_conn() as conn:
            row = conn.execute(
                "SELECT * FROM files WHERE path_norm = ?",
                (key,),
            ).fetchone()
            return dict(row) if row else None

    def get_file_by_id(self, file_id: int) -> dict[str, Any] | None:
        with self.read_conn() as conn:
            row = conn.execute(
                """
                SELECT f.*, files_fts.content AS fts_content
                FROM files AS f
                LEFT JOIN files_fts ON files_fts.rowid = f.id
                WHERE f.id = ?
                """,
                (int(file_id),),
            ).fetchone()
            if row is None:
                return None
            item = dict(row)
            try:
                item["metadata"] = json.loads(item.get("metadata_json") or "{}")
            except json.JSONDecodeError:
                item["metadata"] = {}
            item["content"] = item.pop("fts_content", "") or ""
            return item

    def get_files_under_dir(self, dir_prefix: str | None = None) -> list[dict[str, Any]]:
        with self.read_conn() as conn:
            if not dir_prefix:
                rows = conn.execute("SELECT * FROM files ORDER BY path ASC").fetchall()
            else:
                key = path_key(dir_prefix)
                prefix = key if key.endswith(os.sep) else key + os.sep
                rows = conn.execute(
                    "SELECT * FROM files WHERE path_norm = ? OR substr(path_norm, 1, ?) = ? ORDER BY path ASC",
                    (key, len(prefix), prefix),
                ).fetchall()
        return [dict(r) for r in rows]

    def get_files_by_sizes(self, sizes: list[int]) -> list[dict[str, Any]]:
        if not sizes:
            return []
        unique_sizes = sorted({int(s) for s in sizes})
        results: list[dict[str, Any]] = []
        with self.read_conn() as conn:
            for offset in range(0, len(unique_sizes), 500):
                chunk = unique_sizes[offset : offset + 500]
                placeholders = ", ".join("?" for _ in chunk)
                rows = conn.execute(
                    f"SELECT * FROM files WHERE size IN ({placeholders}) ORDER BY size DESC, path ASC",
                    chunk,
                ).fetchall()
                results.extend(dict(r) for r in rows)
        return results

    def get_files_for_ai_enqueue(self) -> list[dict[str, Any]]:
        with self.read_conn() as conn:
            rows = conn.execute(
                """
                SELECT f.id, f.path, f.ext, f.mtime_ns, f.index_state, f.metadata_json,
                       CASE WHEN length(trim(COALESCE(files_fts.content, ''))) > 0 THEN 1 ELSE 0 END AS has_content
                FROM files AS f
                LEFT JOIN files_fts ON files_fts.rowid = f.id
                WHERE f.index_state = 'indexed'
                """
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            try:
                item["metadata"] = json.loads(item.get("metadata_json") or "{}")
            except json.JSONDecodeError:
                item["metadata"] = {}
            item["has_content"] = bool(item["has_content"])
            out.append(item)
        return out

    def upsert_file(
        self,
        *,
        path: str,
        size: int,
        mtime_ns: int,
        ctime_ns: int | None,
        metadata: dict[str, Any] | None,
        index_state: str,
        index_error: str | None = None,
        content: str | None = None,
        clear_hashes_if_changed: bool = True,
        disk_identity: str | None = None,
        parse_profile: str | None = None,
        change_stamp: str | None = None,
    ) -> int:
        norm = normalize_path(path)
        key = path_key(norm)
        dir_path = os.path.dirname(norm)
        filename = os.path.basename(norm)
        stem, ext = os.path.splitext(filename)
        ext = ext.lower()
        now = utc_now_iso()
        meta_json = json.dumps(metadata or {}, ensure_ascii=False)

        with self.write_tx() as conn:
            existing = conn.execute(
                "SELECT id, size, mtime_ns, quick_hash, full_hash, disk_identity, parse_profile, change_stamp, index_state FROM files WHERE path_norm = ?",
                (key,),
            ).fetchone()

            if existing is None:
                cur = conn.execute(
                    """
                    INSERT INTO files(
                        path, path_norm, dir_path, filename, stem, ext,
                        size, mtime_ns, ctime_ns, quick_hash, full_hash,
                        metadata_json, index_state, index_error, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?, ?, ?, ?)
                    """,
                    (
                        norm,
                        key,
                        dir_path,
                        filename,
                        stem,
                        ext,
                        size,
                        mtime_ns,
                        ctime_ns,
                        meta_json,
                        index_state,
                        index_error,
                        now,
                        now,
                    ),
                )
                file_id = int(cur.lastrowid)
                conn.execute("UPDATE files SET disk_identity = ?, parse_profile = ?, change_stamp = ? WHERE id = ?",
                             (disk_identity, parse_profile, change_stamp, file_id))
                conn.execute(
                    "INSERT INTO files_fts(rowid, filename, content, path) VALUES (?, ?, ?, ?)",
                    (file_id, filename, content or "", norm),
                )
                return file_id

            file_id = int(existing["id"])
            changed = (existing["size"] != size or existing["mtime_ns"] != mtime_ns
                       or (disk_identity is not None and disk_identity != existing["disk_identity"]))
            if change_stamp is not None:
                changed |= existing["change_stamp"] is not None and existing["change_stamp"] != change_stamp
                conn.execute("UPDATE files SET change_stamp = ? WHERE id = ?", (change_stamp, file_id))
            quick_hash = None if (changed and clear_hashes_if_changed) else existing["quick_hash"]
            full_hash = None if (changed and clear_hashes_if_changed) else existing["full_hash"]
            derived_changed = changed
            if not changed and disk_identity is not None and existing["parse_profile"] != parse_profile:
                derived_changed = existing["index_state"] != index_state or conn.execute(
                    "SELECT 1 FROM files_fts WHERE rowid = ? AND content = ?", (file_id, content),
                ).fetchone() is None
            if derived_changed:
                self._delete_vec_rows(conn, file_id)
                conn.execute("DELETE FROM file_summaries WHERE file_id = ?", (file_id,))
                conn.execute("DELETE FROM file_tags WHERE file_id = ? AND source = 'llm'", (file_id,))
                conn.execute("DELETE FROM ai_tasks WHERE file_id = ?", (file_id,))
            conn.execute("UPDATE files SET revision = revision + ?, disk_identity = COALESCE(?, disk_identity), parse_profile = ? WHERE id = ?",
                         (int(derived_changed), disk_identity, parse_profile, file_id))

            conn.execute(
                """
                UPDATE files
                SET path = ?, dir_path = ?, filename = ?, stem = ?, ext = ?,
                    size = ?, mtime_ns = ?, ctime_ns = ?,
                    quick_hash = ?, full_hash = ?,
                    metadata_json = ?, index_state = ?, index_error = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    norm,
                    dir_path,
                    filename,
                    stem,
                    ext,
                    size,
                    mtime_ns,
                    ctime_ns,
                    quick_hash,
                    full_hash,
                    meta_json,
                    index_state,
                    index_error,
                    now,
                    file_id,
                ),
            )

            if content is not None:
                conn.execute("DELETE FROM files_fts WHERE rowid = ?", (file_id,))
                conn.execute(
                    "INSERT INTO files_fts(rowid, filename, content, path) VALUES (?, ?, ?, ?)",
                    (file_id, filename, content, norm),
                )
            else:
                fts_row = conn.execute(
                    "SELECT content FROM files_fts WHERE rowid = ?",
                    (file_id,),
                ).fetchone()
                old_content = fts_row["content"] if fts_row else ""
                conn.execute("DELETE FROM files_fts WHERE rowid = ?", (file_id,))
                conn.execute(
                    "INSERT INTO files_fts(rowid, filename, content, path) VALUES (?, ?, ?, ?)",
                    (file_id, filename, old_content, norm),
                )
            return file_id

    def _delete_vec_rows(self, conn: sqlite3.Connection, file_id: int) -> None:
        if not self.vec_available:
            return
        for tbl in ("vec_text_embeddings", "vec_image_embeddings"):
            try:
                conn.execute(f"DELETE FROM {tbl} WHERE file_id = ?", (file_id,))
            except sqlite3.OperationalError as exc:
                if 'no such table' not in str(exc).lower():
                    raise

    def delete_file_by_path(self, path: str) -> bool:
        key = path_key(path)
        with self.write_tx() as conn:
            row = conn.execute("SELECT id FROM files WHERE path_norm = ?", (key,)).fetchone()
            if row is None:
                return False
            file_id = int(row["id"])
            self._delete_vec_rows(conn, file_id)
            conn.execute("DELETE FROM files_fts WHERE rowid = ?", (file_id,))
            conn.execute("DELETE FROM files WHERE id = ?", (file_id,))
            return True

    def delete_files_not_in(self, root_dir: str, seen_path_keys: set[str]) -> int:
        key = path_key(root_dir)
        prefix = key if key.endswith(os.sep) else key + os.sep
        removed = 0
        with self.write_tx() as conn:
            rows = conn.execute("SELECT id, path_norm FROM files WHERE path_norm = ? OR substr(path_norm, 1, ?) = ?",
                                (key, len(prefix), prefix)).fetchall()
            to_delete = [int(r["id"]) for r in rows if r["path_norm"] not in seen_path_keys]
            for file_id in to_delete:
                self._delete_vec_rows(conn, file_id)
                conn.execute("DELETE FROM files_fts WHERE rowid = ?", (file_id,))
                conn.execute("DELETE FROM files WHERE id = ?", (file_id,))
                removed += 1
        return removed

    @staticmethod
    def _build_path_scope_clauses(
        allowed_roots: list[str] | None = None,
        excluded_roots: list[str] | None = None,
        *,
        col: str = "f.path_norm",
    ) -> tuple[list[str], list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if allowed_roots is not None:
            if not allowed_roots:
                clauses.append("0")
            else:
                parts: list[str] = []
                for root in allowed_roots:
                    key = path_key(root)
                    prefix = key if key.endswith(os.sep) else key + os.sep
                    parts.append(f"({col} = ? OR substr({col}, 1, ?) = ?)")
                    params.extend((key, len(prefix), prefix))
                clauses.append("(" + " OR ".join(parts) + ")")
        if excluded_roots:
            ex_parts: list[str] = []
            for root in excluded_roots:
                key = path_key(root)
                prefix = key if key.endswith(os.sep) else key + os.sep
                ex_parts.append(f"({col} = ? OR substr({col}, 1, ?) = ?)")
                params.extend((key, len(prefix), prefix))
            clauses.append("NOT (" + " OR ".join(ex_parts) + ")")
        return clauses, params

    def _delete_vec_rows_bulk(self, conn: sqlite3.Connection, file_ids: list[int]) -> None:
        if not self.vec_available or not file_ids:
            return
        for tbl in ("vec_text_embeddings", "vec_image_embeddings"):
            try:
                has_rows = conn.execute(f"SELECT 1 FROM {tbl} LIMIT 1").fetchone()
                if has_rows is None:
                    continue
                conn.executemany(
                    f"DELETE FROM {tbl} WHERE file_id = ?",
                    [(fid,) for fid in file_ids],
                )
            except sqlite3.OperationalError as exc:
                if "no such table" not in str(exc).lower():
                    raise

    def delete_files_outside_roots(
        self,
        valid_roots: list[str],
        *,
        excluded_roots: list[str] | None = None,
    ) -> int:
        """Delete indexed file records outside active roots or inside protected/system directories."""
        outside_parts: list[str] = []
        params: list[Any] = []
        if not valid_roots:
            outside_parts.append("1")
        else:
            root_clauses: list[str] = []
            for root in valid_roots:
                key = path_key(root)
                prefix = key if key.endswith(os.sep) else key + os.sep
                root_clauses.append("(path_norm = ? OR substr(path_norm, 1, ?) = ?)")
                params.extend((key, len(prefix), prefix))
            outside_parts.append("NOT (" + " OR ".join(root_clauses) + ")")

        if excluded_roots:
            ex_clauses: list[str] = []
            for root in excluded_roots:
                key = path_key(root)
                prefix = key if key.endswith(os.sep) else key + os.sep
                ex_clauses.append("(path_norm = ? OR substr(path_norm, 1, ?) = ?)")
                params.extend((key, len(prefix), prefix))
            outside_parts.append("(" + " OR ".join(ex_clauses) + ")")

        where_sql = " OR ".join(outside_parts)
        with self.write_tx() as conn:
            rows = conn.execute(f"SELECT id FROM files WHERE {where_sql}", params).fetchall()
            to_delete = [int(r["id"]) for r in rows]
            if not to_delete:
                return 0
            self._delete_vec_rows_bulk(conn, to_delete)
            chunk_size = 500
            for start in range(0, len(to_delete), chunk_size):
                chunk = to_delete[start : start + chunk_size]
                placeholders = ", ".join("?" for _ in chunk)
                conn.execute(f"DELETE FROM files_fts WHERE rowid IN ({placeholders})", chunk)
                conn.execute(f"DELETE FROM files WHERE id IN ({placeholders})", chunk)
        return len(to_delete)

    def delete_files_matching_ignore(self, config: Any) -> int:
        """Delete indexed file records whose ancestor directories match ignore_dirs."""
        with self.write_tx() as conn:
            rows = conn.execute("SELECT id, path, dir_path FROM files").fetchall()
            to_delete: list[int] = []
            roots = config.authorized_roots(archive=True)
            protected = config.excluded_roots()
            for r in rows:
                file_path = str(r["path"])
                if (config.has_ignored_ancestor(file_path, roots)
                        or config.should_ignore_file(os.path.basename(file_path))
                        or any(is_subpath(file_path, root) for root in protected)):
                    to_delete.append(int(r["id"]))
            if not to_delete:
                return 0
            self._delete_vec_rows_bulk(conn, to_delete)
            chunk_size = 500
            for start in range(0, len(to_delete), chunk_size):
                chunk = to_delete[start : start + chunk_size]
                placeholders = ", ".join("?" for _ in chunk)
                conn.execute(f"DELETE FROM files_fts WHERE rowid IN ({placeholders})", chunk)
                conn.execute(f"DELETE FROM files WHERE id IN ({placeholders})", chunk)
        return len(to_delete)

    def move_dir_records(self, src_dir: str, dst_dir: str) -> int:
        """Rewrite indexed paths for a moved/renamed directory while preserving IDs and AI metadata."""
        src_norm = normalize_path(src_dir)
        dst_norm = normalize_path(dst_dir)
        src_key = path_key(src_norm)
        if src_key == path_key(dst_norm) and src_norm == dst_norm:
            return 0
        src_prefix = src_key if src_key.endswith(os.sep) else src_key + os.sep
        now = utc_now_iso()
        moved = 0
        with self.write_tx() as conn:
            rows = conn.execute(
                "SELECT id, path, path_norm FROM files WHERE path_norm = ? OR substr(path_norm, 1, ?) = ?",
                (src_key, len(src_prefix), src_prefix),
            ).fetchall()
            for row in rows:
                file_id = int(row["id"])
                old_path = str(row["path"])
                try:
                    rel = os.path.relpath(old_path, src_norm)
                except ValueError:
                    continue
                new_path = normalize_path(dst_norm if rel == "." else os.path.join(dst_norm, rel))
                new_key = path_key(new_path)
                new_dir = os.path.dirname(new_path)
                new_filename = os.path.basename(new_path)
                new_stem, new_ext = os.path.splitext(new_filename)
                new_ext = new_ext.lower()

                conflict_row = conn.execute(
                    "SELECT id FROM files WHERE path_norm = ? AND id != ?",
                    (new_key, file_id),
                ).fetchone()
                if conflict_row is not None:
                    cid = int(conflict_row["id"])
                    self._delete_vec_rows(conn, cid)
                    conn.execute("DELETE FROM files_fts WHERE rowid = ?", (cid,))
                    conn.execute("DELETE FROM files WHERE id = ?", (cid,))

                conn.execute(
                    """
                    UPDATE files
                    SET path = ?, path_norm = ?, dir_path = ?, filename = ?, stem = ?, ext = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (new_path, new_key, new_dir, new_filename, new_stem, new_ext, now, file_id),
                )
                fts_row = conn.execute("SELECT content FROM files_fts WHERE rowid = ?", (file_id,)).fetchone()
                old_content = fts_row["content"] if fts_row else ""
                conn.execute("DELETE FROM files_fts WHERE rowid = ?", (file_id,))
                conn.execute(
                    "INSERT INTO files_fts(rowid, filename, content, path) VALUES (?, ?, ?, ?)",
                    (file_id, new_filename, old_content, new_path),
                )
                moved += 1
        return moved

    def move_file_record(
        self,
        src_path: str,
        dst_path: str,
        *,
        size: int | None = None,
        mtime_ns: int | None = None,
        stamp: str | None = None,
    ) -> bool:
        src_key = path_key(src_path)
        dst_norm = normalize_path(dst_path)
        dst_key = path_key(dst_norm)
        dst_dir = os.path.dirname(dst_norm)
        dst_filename = os.path.basename(dst_norm)
        dst_stem, dst_ext = os.path.splitext(dst_filename)
        dst_ext = dst_ext.lower()
        now = utc_now_iso()

        with self.write_tx() as conn:
            src_row = conn.execute("SELECT * FROM files WHERE path_norm = ?", (src_key,)).fetchone()
            if src_row is None:
                return False
            file_id = int(src_row["id"])

            # Scheduler-generated embeddings include the filename. Unmanaged vectors may not.
            if src_row["filename"] != dst_filename and conn.execute(
                "SELECT 1 FROM ai_tasks WHERE file_id=? AND task_type='text_embed' "
                "UNION ALL SELECT 1 FROM app_meta WHERE key='vector_profile_text'", (file_id,),
            ).fetchone():
                if self.vec_available:
                    conn.execute("DELETE FROM vec_text_embeddings WHERE file_id = ?", (file_id,))
                conn.execute("DELETE FROM ai_tasks WHERE file_id = ? AND task_type = 'text_embed'", (file_id,))
            conn.execute("UPDATE files SET change_stamp = ? WHERE id = ?", (stamp, file_id))
            # Remove any stale conflicting record at dst_key if distinct
            conflict_row = conn.execute(
                "SELECT id FROM files WHERE path_norm = ? AND id != ?",
                (dst_key, file_id),
            ).fetchone()
            if conflict_row is not None:
                cid = int(conflict_row["id"])
                self._delete_vec_rows(conn, cid)
                conn.execute("DELETE FROM files_fts WHERE rowid = ?", (cid,))
                conn.execute("DELETE FROM files WHERE id = ?", (cid,))

            new_size = size if size is not None else src_row["size"]
            new_mtime = mtime_ns if mtime_ns is not None else src_row["mtime_ns"]

            conn.execute(
                """
                UPDATE files
                SET path = ?, path_norm = ?, dir_path = ?, filename = ?, stem = ?, ext = ?,
                    size = ?, mtime_ns = ?, updated_at = ?,
                    disk_identity = CASE WHEN ext = ? THEN disk_identity ELSE NULL END
                WHERE id = ?
                """,
                (
                    dst_norm,
                    dst_key,
                    dst_dir,
                    dst_filename,
                    dst_stem,
                    dst_ext,
                    new_size,
                    new_mtime,
                    now,
                    dst_ext,
                    file_id,
                ),
            )

            fts_row = conn.execute(
                "SELECT content FROM files_fts WHERE rowid = ?",
                (file_id,),
            ).fetchone()
            old_content = fts_row["content"] if fts_row else ""
            conn.execute("DELETE FROM files_fts WHERE rowid = ?", (file_id,))
            conn.execute(
                "INSERT INTO files_fts(rowid, filename, content, path) VALUES (?, ?, ?, ?)",
                (file_id, dst_filename, old_content, dst_norm),
            )
            return True

    def update_hashes(
        self,
        file_id: int,
        *,
        quick_hash: str | None = None,
        full_hash: str | None = None,
        expected: tuple[int, int] | None = None,
        expected_identity: tuple[int, int, int, int] | None = None,
    ) -> None:
        now = utc_now_iso()
        with self.write_tx() as conn:
            if expected_identity is not None:
                row = conn.execute("SELECT disk_identity FROM files WHERE id = ?", (file_id,)).fetchone()
                if row is None or row["disk_identity"] != json.dumps(expected_identity):
                    return
            if expected is not None:
                row = conn.execute("SELECT size, mtime_ns FROM files WHERE id = ?", (file_id,)).fetchone()
                if row is None or tuple(row) != expected:
                    return
            if quick_hash is not None and full_hash is not None:
                conn.execute(
                    "UPDATE files SET quick_hash = ?, full_hash = ?, updated_at = ? WHERE id = ?",
                    (quick_hash, full_hash, now, file_id),
                )
            elif quick_hash is not None:
                conn.execute(
                    "UPDATE files SET quick_hash = ?, updated_at = ? WHERE id = ?",
                    (quick_hash, now, file_id),
                )
            elif full_hash is not None:
                conn.execute(
                    "UPDATE files SET full_hash = ?, updated_at = ? WHERE id = ?",
                    (full_hash, now, file_id),
                )

    def search_files(
        self,
        *,
        q: str = "",
        ext: str | None = None,
        dir_prefix: str | None = None,
        min_size: int | None = None,
        max_size: int | None = None,
        tag: str | None = None,
        sort_by: Literal["relevance", "mtime", "size", "filename"] = "relevance",
        sort_order: Literal["asc", "desc"] = "desc",
        limit: int = 50,
        offset: int = 0,
        rrf_k: float | None = None,
        vector_ids: list[int] | None = None,
        include_total: bool = True,
        include_content: bool = True,
        allowed_roots: list[str] | None = None,
        excluded_roots: list[str] | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        terms = [t.strip() for t in q.split() if t.strip()]
        trigram_terms = [t for t in terms if len(t) >= 3]
        short_terms = [t for t in terms if len(t) < 3]

        meta_clauses: list[str] = []
        meta_params: list[Any] = []

        exts = parse_ext_filter(ext)
        if len(exts) == 1:
            meta_clauses.append("f.ext = ?")
            meta_params.append(exts[0])
        elif len(exts) > 1:
            placeholders = ", ".join("?" for _ in exts)
            meta_clauses.append(f"f.ext IN ({placeholders})")
            meta_params.extend(exts)

        if min_size is not None:
            meta_clauses.append("f.size >= ?")
            meta_params.append(int(min_size))

        if max_size is not None:
            meta_clauses.append("f.size <= ?")
            meta_params.append(int(max_size))

        if dir_prefix:
            key = path_key(dir_prefix)
            prefix = key if key.endswith(os.sep) else key + os.sep
            meta_clauses.append("(f.path_norm = ? OR substr(f.path_norm, 1, ?) = ?)")
            meta_params.extend((key, len(prefix), prefix))

        if tag and tag.strip():
            meta_clauses.append(
                "EXISTS (SELECT 1 FROM file_tags AS ft_f WHERE ft_f.file_id = f.id AND lower(ft_f.tag) = lower(?))"
            )
            meta_params.append(tag.strip())

        scope_clauses, scope_params = self._build_path_scope_clauses(
            allowed_roots=allowed_roots,
            excluded_roots=excluded_roots,
            col="f.path_norm",
        )
        meta_clauses.extend(scope_clauses)
        meta_params.extend(scope_params)

        order_dir = "ASC" if sort_order == "asc" else "DESC"
        if sort_by == "size":
            custom_order = f"f.size {order_dir}, f.mtime_ns DESC, f.id"
        elif sort_by == "filename":
            custom_order = f"f.filename COLLATE NOCASE {order_dir}, f.id"
        elif sort_by == "mtime":
            custom_order = f"f.mtime_ns {order_dir}, f.id"
        else:
            custom_order = None

        if not terms:
            where_sql = ("WHERE " + " AND ".join(meta_clauses)) if meta_clauses else ""
            order_sql = f"ORDER BY {custom_order}" if custom_order else "ORDER BY f.mtime_ns DESC, f.id"
            sql = f"""
                SELECT f.*, substr(files_fts.content, 1, 500) AS fts_content,
                       0.0 AS rank_score, 0 AS name_match, 0 AS fts_matched,
                       0 AS summary_matched, 0 AS tag_matched
                FROM files AS f
                JOIN files_fts ON files_fts.rowid = f.id
                {where_sql}
                {order_sql}
                LIMIT ? OFFSET ?
            """
            with self.read_conn() as conn:
                total = (
                    int(conn.execute(f"SELECT COUNT(*) FROM files AS f {where_sql}", meta_params).fetchone()[0])
                    if include_total
                    else 0
                )
                rows = conn.execute(sql, [*meta_params, int(limit), int(offset)]).fetchall()
            matched = self._hydrate_search_rows(rows, terms=[], trigram_terms=[])
            return matched, (total if include_total else len(matched))

        # Query has terms: combine FTS5/LIKE content+filename match with summary/tag matches in one scan.
        meta_prefix = (" AND ".join(meta_clauses) + " AND ") if meta_clauses else ""
        short_fts_clauses: list[str] = []
        short_fts_params: list[Any] = []
        for term in short_terms:
            escaped = f"%{_escape_like(term)}%"
            short_fts_clauses.append(
                "(files_fts.filename LIKE ? ESCAPE '\\' OR files_fts.content LIKE ? ESCAPE '\\')"
            )
            short_fts_params.extend([escaped, escaped])

        name_match_sql = " OR ".join("f.filename LIKE ? ESCAPE '\\'" for _ in terms)
        name_match_params = [f"%{_escape_like(term)}%" for term in terms]

        summary_cond_parts: list[str] = []
        summary_cond_params: list[Any] = []
        tag_cond_parts: list[str] = []
        tag_cond_params: list[Any] = []
        combined_ai_parts: list[str] = []
        combined_ai_params: list[Any] = []
        for term in terms:
            escaped = f"%{_escape_like(term)}%"
            summary_cond_parts.append(
                "EXISTS (SELECT 1 FROM file_summaries AS fs WHERE fs.file_id = f.id AND fs.summary LIKE ? ESCAPE '\\')"
            )
            summary_cond_params.append(escaped)
            tag_cond_parts.append(
                "EXISTS (SELECT 1 FROM file_tags AS ft_t WHERE ft_t.file_id = f.id AND ft_t.tag LIKE ? ESCAPE '\\')"
            )
            tag_cond_params.append(escaped)
            alternatives = ["f.filename LIKE ? ESCAPE '\\'", summary_cond_parts[-1], tag_cond_parts[-1]]
            if len(terms) > 1:
                alternatives.append("files_fts.content LIKE ? ESCAPE '\\'")
            combined_ai_parts.append("(" + " OR ".join(alternatives) + ")")
            combined_ai_params.extend([escaped] * len(alternatives))

        summary_matched_sql = "(" + " OR ".join(summary_cond_parts) + ")"
        tag_matched_sql = "(" + " OR ".join(tag_cond_parts) + ")"
        ai_text_sql = " AND ".join(combined_ai_parts)

        cte_parts: list[str] = []
        cte_params: list[Any] = []

        if trigram_terms:
            match_expr = " AND ".join(_fts_phrase(t) for t in trigram_terms)
            cte_parts.append(
                """
                fts_trigram AS MATERIALIZED (
                    SELECT rowid AS id,
                           bm25(files_fts) AS rank_score,
                           snippet(files_fts, 1, '[', ']', '...', 24) AS snippet_text
                    FROM files_fts
                    WHERE files_fts MATCH ?
                )
                """
            )
            cte_params.append(match_expr)
            short_join_cond = (" AND " + " AND ".join(short_fts_clauses)) if short_fts_clauses else ""
            fts_predicate = f"(ft.id IS NOT NULL{short_join_cond})"
            fts_join_sql = "LEFT JOIN fts_trigram AS ft ON ft.id = f.id"
            rank_expr = "COALESCE(ft.rank_score, 0.0)"
            snippet_expr = "ft.snippet_text"
            fts_params = [*short_fts_params]
        else:
            fts_predicate = "(" + " AND ".join(short_fts_clauses) + ")"
            fts_join_sql = ""
            rank_expr = "0.0"
            snippet_expr = "NULL"
            fts_params = [*short_fts_params]

        # Keep keyword hits in SQLite. Only the bounded nearest-neighbour ranks cross the boundary.
        vector_join = ""
        vector_expr = "NULL"
        vector_filter = ""
        if vector_ids:
            cte_parts.append("vectors AS MATERIALIZED (SELECT value AS id, key+1 AS pos FROM json_each(?))")
            cte_params.append(json.dumps(vector_ids))
            vector_join = "LEFT JOIN vectors AS v ON v.id = f.id"
            vector_expr = "v.pos"
            vector_filter = " OR v.pos IS NOT NULL"
        matches_cte = f"""
            matches AS MATERIALIZED (
                SELECT f.id, f.mtime_ns, f.size, f.filename,
                       {rank_expr} AS rank_score, {vector_expr} AS vector_rank,
                       {snippet_expr} AS snippet_text,
                       ({name_match_sql}) AS name_match,
                       ({fts_predicate}) AS fts_matched,
                       {summary_matched_sql} AS summary_matched,
                       {tag_matched_sql} AS tag_matched
                FROM files AS f
                JOIN files_fts ON files_fts.rowid = f.id
                {fts_join_sql}
                {vector_join}
                WHERE {meta_prefix}({fts_predicate} OR ({ai_text_sql}){vector_filter})
            )
        """
        cte_parts.append(matches_cte)
        cte_params.extend(name_match_params)
        cte_params.extend(fts_params)
        cte_params.extend(summary_cond_params)
        cte_params.extend(tag_cond_params)
        cte_params.extend(meta_params)
        cte_params.extend(fts_params)
        cte_params.extend(combined_ai_params)

        if include_total:
            cte_parts.append("total_cte AS (SELECT COUNT(*) AS total_count FROM matches)")
            total_cross = "CROSS JOIN total_cte"
            total_col = "total_cte.total_count"
        else:
            total_cross = ""
            total_col = "0 AS total_count"

        if custom_order:
            page_order = custom_order.replace("f.", "m.")
            page_cte = f"""
                page AS MATERIALIZED (
                    SELECT m.id, m.vector_rank, m.name_match, m.fts_matched, m.summary_matched, m.tag_matched,
                           m.snippet_text, m.rank_score, 0.0 AS rrf_score, {total_col}
                    FROM matches AS m
                    {total_cross}
                    ORDER BY {page_order}
                    LIMIT ? OFFSET ?
                )
            """
            page_params = [int(limit), int(offset)]
            outer_order = "ORDER BY " + custom_order
        elif rrf_k is not None:
            page_cte = f"""
                ranks AS (
                    SELECT m.*,
                           row_number() OVER (ORDER BY CASE WHEN m.fts_matched THEN 0 ELSE 1 END, m.rank_score ASC, m.mtime_ns DESC, m.id) AS fts_rank,
                           row_number() OVER (PARTITION BY m.name_match ORDER BY m.mtime_ns DESC, m.id) AS name_rank
                    FROM matches AS m
                ),
                page AS MATERIALIZED (
                    SELECT r.id, r.vector_rank, r.name_match, r.fts_matched, r.summary_matched, r.tag_matched,
                           r.snippet_text, r.rank_score,
                           CASE WHEN r.fts_matched THEN 1.0 / (? + r.fts_rank)
                                WHEN r.tag_matched OR r.summary_matched THEN 0.25 / (? + r.fts_rank) ELSE 0 END
                           + COALESCE(1.1 / (? + r.vector_rank), 0.0)
                           + CASE WHEN r.name_match THEN 1.2 / (? + r.name_rank) ELSE 0.0 END AS rrf_score,
                           {total_col}
                    FROM ranks AS r
                    {total_cross}
                    ORDER BY rrf_score DESC, r.mtime_ns DESC, r.id
                    LIMIT ? OFFSET ?
                )
            """
            page_params = [rrf_k, rrf_k, rrf_k, rrf_k, int(limit), int(offset)]
            outer_order = "ORDER BY page.rrf_score DESC, f.mtime_ns DESC, f.id"
        else:
            page_cte = f"""
                page AS MATERIALIZED (
                    SELECT m.id, m.vector_rank, m.name_match, m.fts_matched, m.summary_matched, m.tag_matched,
                           m.snippet_text, m.rank_score, 0.0 AS rrf_score, {total_col}
                    FROM matches AS m
                    {total_cross}
                    ORDER BY CASE WHEN m.fts_matched THEN 0 ELSE 1 END, m.rank_score ASC, m.mtime_ns DESC, m.id
                    LIMIT ? OFFSET ?
                )
            """
            page_params = [int(limit), int(offset)]
            outer_order = "ORDER BY CASE WHEN page.fts_matched THEN 0 ELSE 1 END, page.rank_score ASC, f.mtime_ns DESC, f.id"

        cte_parts.append(page_cte)
        cte_params.extend(page_params)

        content_expr = "files_fts.content" if include_content else "''"
        sql = f"""
            WITH {", ".join(cte_parts)}
            SELECT f.*,
                   page.vector_rank, page.name_match, page.fts_matched, page.summary_matched, page.tag_matched,
                   page.rrf_score, page.snippet_text, page.rank_score,
                   page.total_count,
                   {content_expr} AS fts_content
            FROM page
            JOIN files AS f ON f.id = page.id
            JOIN files_fts ON files_fts.rowid = f.id
            {outer_order}
        """

        with self.read_conn() as conn:
            rows = conn.execute(sql, cte_params).fetchall()
            if include_total:
                if rows:
                    total = int(rows[0]["total_count"])
                else:
                    # Page offset beyond end or no matches: compute exact total with same filters
                    count_sql = f"WITH {', '.join(cte_parts[:-1])} SELECT total_count FROM total_cte"
                    count_params = cte_params[: len(cte_params) - len(page_params)]
                    total = int(conn.execute(count_sql, count_params).fetchone()[0])
            else:
                total = len(rows)

        matched = self._hydrate_search_rows(rows, terms=terms, trigram_terms=trigram_terms)
        return matched, total

    @staticmethod
    def _hydrate_search_rows(
        rows: list[sqlite3.Row],
        *,
        terms: list[str],
        trigram_terms: list[str],
    ) -> list[dict[str, Any]]:
        matched: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            try:
                item["metadata"] = json.loads(item.get("metadata_json") or "{}")
            except json.JSONDecodeError:
                item["metadata"] = {}

            raw_content = item.get("fts_content") or ""
            if trigram_terms:
                snippet = item.get("snippet_text") or ""
                if not snippet and raw_content:
                    snippet = _build_excerpt(raw_content, terms)
            else:
                snippet = _build_excerpt(raw_content, terms)

            item["snippet"] = snippet
            item.pop("fts_content", None)
            item.pop("snippet_text", None)
            item.pop("content_preview", None)
            item.pop("total_count", None)
            matched.append(item)
        return matched

    # ------------------------------------------------------------------
    # Plan & Transaction logging
    # ------------------------------------------------------------------

    def save_plan(
        self,
        *,
        plan_id: str,
        source: str,
        request_json: str,
        plan_json: str,
    ) -> None:
        now = utc_now_iso()
        with self.write_tx() as conn:
            conn.execute(
                """
                DELETE FROM tx_plans WHERE status='draft' AND batch_id IS NULL
                AND julianday(created_at) < julianday('now', '-30 days')
                AND NOT EXISTS (SELECT 1 FROM tx_batches b WHERE b.plan_id=tx_plans.plan_id)
                """
            )
            conn.execute(
                """
                INSERT INTO tx_plans(plan_id, source, request_json, plan_json, status, batch_id, created_at)
                VALUES (?, ?, ?, ?, 'draft', NULL, ?)
                """,
                (plan_id, source, request_json, plan_json, now),
            )

    def get_plan(self, plan_id: str) -> dict[str, Any] | None:
        with self.read_conn() as conn:
            row = conn.execute("SELECT * FROM tx_plans WHERE plan_id = ?", (plan_id,)).fetchone()
            return dict(row) if row else None

    def mark_plan_executed(self, plan_id: str, batch_id: str) -> None:
        with self.write_tx() as conn:
            conn.execute(
                "UPDATE tx_plans SET status = 'executed', batch_id = ? WHERE plan_id = ?",
                (batch_id, plan_id),
            )

    def create_batch(
        self,
        *,
        batch_id: str,
        plan_id: str | None,
        summary: str,
        total_items: int,
        claim_plan: bool = False,
    ) -> None:
        now = utc_now_iso()
        with self.write_tx() as conn:
            if claim_plan:
                claimed = conn.execute(
                    "UPDATE tx_plans SET status = 'claimed', batch_id = ? WHERE plan_id = ? AND status = 'draft'",
                    (batch_id, plan_id),
                )
                if claimed.rowcount != 1:
                    raise ValueError(f"Plan {plan_id} has already been claimed")
            conn.execute(
                """
                INSERT INTO tx_batches(
                    batch_id, plan_id, summary, status, total_items,
                    succeeded_items, skipped_items, failed_items,
                    created_dirs_json, created_at
                ) VALUES (?, ?, ?, 'running', ?, 0, 0, 0, '[]', ?)
                """,
                (batch_id, plan_id, summary, total_items, now),
            )

    def insert_tx_log(
        self,
        *,
        batch_id: str,
        seq: int,
        op_type: str,
        src_path: str,
        dst_path: str | None,
        conflict_strategy: str,
        backup_path: str | None,
        file_size: int | None,
        file_mtime_ns: int | None,
        status: str,
        rollback_supported: bool,
        error_message: str | None = None,
        executed_at: str | None = None,
    ) -> int:
        with self.write_tx() as conn:
            cur = conn.execute(
                """
                INSERT INTO tx_logs(
                    batch_id, seq, op_type, src_path, dst_path,
                    conflict_strategy, backup_path, file_size, file_mtime_ns,
                    status, rollback_supported, error_message, executed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    batch_id,
                    seq,
                    op_type,
                    src_path,
                    dst_path,
                    conflict_strategy,
                    backup_path,
                    file_size,
                    file_mtime_ns,
                    status,
                    1 if rollback_supported else 0,
                    error_message,
                    executed_at,
                ),
            )
            return int(cur.lastrowid)

    def update_tx_log(
        self,
        log_id: int,
        *,
        dst_path: str | None = None,
        backup_path: str | None = None,
        status: str | None = None,
        rollback_supported: bool | None = None,
        error_message: str | None = None,
        executed_at: str | None = None,
        rolled_back_at: str | None = None,
    ) -> None:
        fields: list[str] = []
        params: list[Any] = []
        if dst_path is not None:
            fields.append("dst_path = ?")
            params.append(dst_path)
        if backup_path is not None or status == "compensated":
            fields.append("backup_path = ?")
            params.append(backup_path)
        if status is not None:
            fields.append("status = ?")
            params.append(status)
        if rollback_supported is not None:
            fields.append("rollback_supported = ?")
            params.append(1 if rollback_supported else 0)
        if error_message is not None:
            fields.append("error_message = ?")
            params.append(error_message)
        if executed_at is not None:
            fields.append("executed_at = ?")
            params.append(executed_at)
        if rolled_back_at is not None:
            fields.append("rolled_back_at = ?")
            params.append(rolled_back_at)
        if not fields:
            return
        params.append(log_id)
        with self.write_tx() as conn:
            conn.execute(f"UPDATE tx_logs SET {', '.join(fields)} WHERE id = ?", params)

    def update_batch_created_dirs(self, batch_id: str, created_dirs: list[str]) -> None:
        with self.write_tx() as conn:
            conn.execute(
                "UPDATE tx_batches SET created_dirs_json = ? WHERE batch_id = ?",
                (json.dumps(created_dirs, ensure_ascii=False), batch_id),
            )

    def record_created_directory(self, batch_id: str, path: str, device: int, inode: int) -> None:
        with self.write_tx() as conn:
            conn.execute("INSERT OR IGNORE INTO tx_created_dirs VALUES (?, ?, ?, ?)",
                         (batch_id, path, str(device), str(inode)))

    def get_created_directories(self, batch_id: str) -> dict[str, tuple[int, int]]:
        with self.read_conn() as conn:
            rows = conn.execute("SELECT path, device, inode FROM tx_created_dirs WHERE batch_id = ?", (batch_id,))
            return {row['path']: (int(row['device']), int(row['inode'])) for row in rows}

    def snapshot_file(self, log_id: int, step: str, path: str, digest: str) -> None:
        with self.write_tx() as conn:
            row = conn.execute("SELECT id FROM files WHERE path_norm=?", (path_key(path),)).fetchone()
            metadata = {}
            if row:
                summary = conn.execute("SELECT summary, model_name, updated_at FROM file_summaries WHERE file_id=?", row).fetchone()
                metadata = {
                    "summary": list(summary) if summary else None,
                    "tags": [list(t) for t in conn.execute(
                        "SELECT tag, source, created_at FROM file_tags WHERE file_id=? ORDER BY id", row)],
                }
            conn.execute("INSERT INTO tx_snapshots VALUES (?, ?, ?, ?)",
                         (log_id, step, digest, json.dumps(metadata, ensure_ascii=False)))

    def file_snapshot(self, log_id: int, step: str) -> dict:
        with self.read_conn() as conn:
            row = conn.execute("SELECT * FROM tx_snapshots WHERE log_id=? AND step=?", (log_id, step)).fetchone()
            return dict(row) if row else {}

    def restore_metadata(self, path: str, snapshot: dict, identity: tuple) -> None:
        metadata = json.loads(snapshot.get("metadata", "{}"))
        if not metadata:
            return
        with self.write_tx() as conn:
            row = conn.execute("SELECT id FROM files WHERE path_norm=? AND disk_identity=?",
                               (path_key(path), json.dumps(identity))).fetchone()
            if not row:
                return
            if metadata["summary"]:
                conn.execute("INSERT OR IGNORE INTO file_summaries VALUES (?, ?, ?, ?)", (row[0], *metadata["summary"]))
            conn.executemany("INSERT OR IGNORE INTO file_tags(file_id,tag,source,created_at) VALUES (?, ?, ?, ?)",
                             [(row[0], *tag) for tag in metadata["tags"]])

    def record_file_step(self, log_id: int, step: str, src: str, dst: str, identity: tuple) -> None:
        with self.write_tx() as conn:
            conn.execute(
                "INSERT INTO tx_file_steps VALUES (?, ?, ?, ?, ?, NULL) "
                "ON CONFLICT(log_id, step) DO UPDATE SET src_path=excluded.src_path, "
                "dst_path=excluded.dst_path, source_identity=excluded.source_identity, result_identity=NULL",
                (log_id, step, src, dst, json.dumps(identity)),
            )

    def finish_file_step(self, log_id: int, step: str, identity: tuple) -> None:
        with self.write_tx() as conn:
            conn.execute("UPDATE tx_file_steps SET result_identity = ? WHERE log_id = ? AND step = ?",
                         (json.dumps(identity), log_id, step))

    def get_file_steps(self, log_id: int) -> dict[str, dict[str, Any]]:
        with self.read_conn() as conn:
            return {row["step"]: dict(row) for row in conn.execute(
                "SELECT * FROM tx_file_steps WHERE log_id = ?", (log_id,),
            )}

    def interrupted_batch_ids(self) -> list[str]:
        with self.read_conn() as conn:
            return [row[0] for row in conn.execute(
                "SELECT DISTINCT b.batch_id FROM tx_batches b LEFT JOIN tx_logs l ON b.batch_id = l.batch_id "
                "WHERE b.status IN ('running', 'rolling_back') OR l.status = 'pending'",
            )]

    def update_batch_status(self, batch_id: str, status: str) -> None:
        with self.write_tx() as conn:
            conn.execute(
                "UPDATE tx_batches SET status = ? WHERE batch_id = ?",
                (status, batch_id),
            )

    def finish_batch(
        self,
        *,
        batch_id: str,
        status: str,
        succeeded_items: int,
        skipped_items: int,
        failed_items: int,
        created_dirs: list[str],
    ) -> None:
        now = utc_now_iso()
        with self.write_tx() as conn:
            conn.execute(
                """
                UPDATE tx_batches
                SET status = ?, succeeded_items = ?, skipped_items = ?, failed_items = ?,
                    created_dirs_json = ?, finished_at = ?
                WHERE batch_id = ?
                """,
                (
                    status,
                    succeeded_items,
                    skipped_items,
                    failed_items,
                    json.dumps(created_dirs, ensure_ascii=False),
                    now,
                    batch_id,
                ),
            )

    def update_batch_rollback(self, *, batch_id: str, status: str) -> None:
        now = utc_now_iso()
        with self.write_tx() as conn:
            conn.execute(
                "UPDATE tx_batches SET status = ?, rolled_back_at = ? WHERE batch_id = ?",
                (status, now, batch_id),
            )

    def mark_batch_quarantine_purged(self, batch_id: str) -> int:
        """Mark quarantine logs for a batch as purged to OS Recycle Bin (no longer app-reversible)."""
        with self.write_tx() as conn:
            cur = conn.execute(
                """
                UPDATE tx_logs
                SET rollback_supported = 0,
                    error_message = CASE
                        WHEN error_message IS NULL OR error_message = '' THEN 'Quarantine files moved to OS Recycle Bin'
                        ELSE error_message || '; Quarantine files moved to OS Recycle Bin'
                    END
                WHERE batch_id = ?
                  AND rollback_supported = 1
                  AND (op_type = 'quarantine' OR backup_path IS NOT NULL)
                """,
                (batch_id,),
            )
            return int(cur.rowcount)

    def list_batches(self, limit: int = 50, offset: int = 0) -> tuple[list[dict[str, Any]], int]:
        with self.read_conn() as conn:
            total = int(conn.execute("SELECT COUNT(*) FROM tx_batches").fetchone()[0])
            rows = conn.execute(
                f"SELECT b.*, ({_BATCH_CAN_ROLLBACK}) AS can_rollback "
                "FROM tx_batches AS b ORDER BY b.created_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        items = []
        for r in rows:
            item = dict(r)
            item["created_dirs"] = json.loads(item.pop("created_dirs_json", "[]") or "[]")
            items.append(item)
        return items, total

    def get_batch_with_logs(self, batch_id: str) -> dict[str, Any] | None:
        with self.read_conn() as conn:
            batch_row = conn.execute(
                f"SELECT b.*, ({_BATCH_CAN_ROLLBACK}) AS can_rollback FROM tx_batches AS b WHERE b.batch_id = ?",
                (batch_id,),
            ).fetchone()
            if batch_row is None:
                return None
            log_rows = conn.execute(
                """SELECT l.*, r.dst_path AS restored_path, b.dst_path AS restored_backup_path
                   FROM tx_logs l
                   LEFT JOIN tx_file_steps r ON r.log_id=l.id AND r.step='restore' AND r.result_identity IS NOT NULL
                   LEFT JOIN tx_file_steps b ON b.log_id=l.id AND b.step='restore_backup' AND b.result_identity IS NOT NULL
                   WHERE l.batch_id = ? ORDER BY l.seq ASC""",
                (batch_id,),
            ).fetchall()
        batch = dict(batch_row)
        batch["created_dirs"] = json.loads(batch.pop("created_dirs_json", "[]") or "[]")
        batch["logs"] = [dict(r) for r in log_rows]
        return batch

    def get_status_stats(self) -> dict[str, Any]:
        with self.read_conn() as conn:
            total_files = int(conn.execute("SELECT COUNT(*) FROM files").fetchone()[0])
            total_bytes = int(
                conn.execute("SELECT COALESCE(SUM(size), 0) FROM files").fetchone()[0]
            )
            state_rows = conn.execute(
                "SELECT index_state, COUNT(*) AS cnt FROM files GROUP BY index_state"
            ).fetchall()
            total_batches = int(conn.execute("SELECT COUNT(*) FROM tx_batches").fetchone()[0])
            total_plans = int(conn.execute("SELECT COUNT(*) FROM tx_plans").fetchone()[0])
            total_tags = int(conn.execute("SELECT COUNT(*) FROM file_tags").fetchone()[0])
            total_summaries = int(conn.execute("SELECT COUNT(*) FROM file_summaries").fetchone()[0])
            text_vec_count = 0
            image_vec_count = 0
            if self.vec_available:
                try:
                    text_vec_count = int(
                        conn.execute("SELECT COUNT(*) FROM vec_text_embeddings").fetchone()[0]
                    )
                    image_vec_count = int(
                        conn.execute("SELECT COUNT(*) FROM vec_image_embeddings").fetchone()[0]
                    )
                except sqlite3.OperationalError:
                    pass
        return {
            "total_files": total_files,
            "total_bytes": total_bytes,
            "index_states": {r["index_state"]: int(r["cnt"]) for r in state_rows},
            "total_batches": total_batches,
            "total_plans": total_plans,
            "total_tags": total_tags,
            "total_summaries": total_summaries,
            "text_embeddings": text_vec_count,
            "image_embeddings": image_vec_count,
            "vec_available": self.vec_available,
        }

    # ------------------------------------------------------------------
    # Phase 3: Vectors, OCR, Summaries, Tags, and AI Task Queue
    # ------------------------------------------------------------------

    @staticmethod
    def _serialize_vec(vec: Any) -> bytes:
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(arr))
        if norm > 0.0:
            arr = arr / norm
        return struct.pack(f"{arr.shape[0]}f", *arr.tolist())

    def upsert_text_embedding(self, file_id: int, vec: Any, *, connection=None) -> None:
        if not self.vec_available:
            return
        blob = self._serialize_vec(vec)
        with (nullcontext(connection) if connection is not None else self.write_tx()) as conn:
            if conn.execute("SELECT 1 FROM files WHERE id = ?", (int(file_id),)).fetchone() is None:
                return
            conn.execute("DELETE FROM vec_text_embeddings WHERE file_id = ?", (int(file_id),))
            conn.execute(
                "INSERT INTO vec_text_embeddings(file_id, embedding) VALUES (?, ?)",
                (int(file_id), blob),
            )

    def upsert_image_embedding(self, file_id: int, vec: Any, *, connection=None) -> None:
        if not self.vec_available:
            return
        blob = self._serialize_vec(vec)
        with (nullcontext(connection) if connection is not None else self.write_tx()) as conn:
            if conn.execute("SELECT 1 FROM files WHERE id = ?", (int(file_id),)).fetchone() is None:
                return
            conn.execute("DELETE FROM vec_image_embeddings WHERE file_id = ?", (int(file_id),))
            conn.execute(
                "INSERT INTO vec_image_embeddings(file_id, embedding) VALUES (?, ?)",
                (int(file_id), blob),
            )

    def _search_embeddings(
        self,
        table: str,
        query_vec: Any,
        *,
        limit: int | None,
        filters: dict[str, Any] | None,
    ) -> list[tuple[int, float]]:
        if not self.vec_available or table not in ("vec_text_embeddings", "vec_image_embeddings"):
            return []
        blob = self._serialize_vec(query_vec)
        if filters is None:
            if limit is None:
                filters = {}
            else:
                with self.read_conn() as conn:
                    try:
                        rows = conn.execute(
                            f"""
                            SELECT file_id, distance
                            FROM {table}
                            WHERE embedding MATCH ? AND k = ?
                            ORDER BY distance ASC
                            """,
                            (blob, int(limit)),
                        ).fetchall()
                    except sqlite3.OperationalError:
                        return []
                return [(int(r["file_id"]), float(r["distance"])) for r in rows]

        clauses: list[str] = []
        params: list[Any] = []
        exts = parse_ext_filter(filters.get("ext"))
        if len(exts) == 1:
            clauses.append("f.ext = ?")
            params.append(exts[0])
        elif len(exts) > 1:
            placeholders = ", ".join("?" for _ in exts)
            clauses.append(f"f.ext IN ({placeholders})")
            params.extend(exts)
        if filters.get("min_size") is not None:
            clauses.append("f.size >= ?")
            params.append(int(filters["min_size"]))
        if filters.get("max_size") is not None:
            clauses.append("f.size <= ?")
            params.append(int(filters["max_size"]))
        if filters.get("dir_prefix"):
            key = path_key(filters["dir_prefix"])
            prefix = key if key.endswith(os.sep) else key + os.sep
            clauses.append("(f.path_norm = ? OR substr(f.path_norm, 1, ?) = ?)")
            params.extend((key, len(prefix), prefix))
        if filters.get("tag") and str(filters["tag"]).strip():
            clauses.append(
                "EXISTS (SELECT 1 FROM file_tags AS ft_v WHERE ft_v.file_id = f.id AND lower(ft_v.tag) = lower(?))"
            )
            params.append(str(filters["tag"]).strip())
        scope_clauses, scope_params = self._build_path_scope_clauses(
            allowed_roots=filters.get("allowed_roots"),
            excluded_roots=filters.get("excluded_roots"),
            col="f.path_norm",
        )
        clauses.extend(scope_clauses)
        params.extend(scope_params)
        where_sql = "WHERE " + " AND ".join(clauses) if clauses else ""
        limit_sql = "LIMIT ?" if limit is not None else ""
        if limit is not None:
            params.append(int(limit))
        with self.read_conn() as conn:
            try:
                rows = conn.execute(
                    f"""
                    SELECT v.file_id, vec_distance_cosine(v.embedding, ?) AS distance
                    FROM {table} AS v
                    JOIN files AS f ON f.id = v.file_id
                    {where_sql}
                    ORDER BY distance IS NULL ASC, distance ASC
                    {limit_sql}
                    """,
                    [blob, *params],
                ).fetchall()
            except sqlite3.OperationalError:
                return []
        return [
            (int(r["file_id"]), float(r["distance"]) if r["distance"] is not None else float("inf"))
            for r in rows
        ]

    def search_text_embeddings(
        self,
        query_vec: Any,
        *,
        limit: int | None = 50,
        filters: dict[str, Any] | None = None,
    ) -> list[tuple[int, float]]:
        return self._search_embeddings(
            "vec_text_embeddings", query_vec, limit=limit, filters=filters,
        )

    def search_image_embeddings(
        self,
        query_vec: Any,
        *,
        limit: int | None = 50,
        filters: dict[str, Any] | None = None,
    ) -> list[tuple[int, float]]:
        return self._search_embeddings(
            "vec_image_embeddings", query_vec, limit=limit, filters=filters,
        )

    def update_file_ocr_content(
        self,
        file_id: int,
        ocr_text: str,
        ocr_meta: dict[str, Any] | None = None,
        *, connection=None,
    ) -> bool:
        now = utc_now_iso()
        with (nullcontext(connection) if connection is not None else self.write_tx()) as conn:
            row = conn.execute(
                "SELECT id, path, filename, metadata_json FROM files WHERE id = ?",
                (int(file_id),),
            ).fetchone()
            if row is None:
                return False

            try:
                meta = json.loads(row["metadata_json"] or "{}")
            except json.JSONDecodeError:
                meta = {}
            if ocr_meta:
                meta.update(ocr_meta)
            meta["ocr_done"] = True

            conn.execute(
                "UPDATE files SET metadata_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(meta, ensure_ascii=False), now, int(file_id)),
            )

            fts_row = conn.execute(
                "SELECT content FROM files_fts WHERE rowid = ?",
                (int(file_id),),
            ).fetchone()
            existing_content = (fts_row["content"] if fts_row else "") or ""
            # Replace prior OCR block if re-indexed
            marker = "\n[OCR]\n"
            base_content = existing_content.split(marker, 1)[0].strip()
            cleaned_ocr = ocr_text.strip()
            if cleaned_ocr:
                combined = f"{base_content}{marker}{cleaned_ocr}"
            else:
                combined = base_content

            if combined != existing_content:
                if self.vec_available:
                    conn.execute("DELETE FROM vec_text_embeddings WHERE file_id = ?", (file_id,))
                conn.execute("DELETE FROM ai_tasks WHERE file_id=? AND task_type='text_embed'", (file_id,))
            conn.execute("DELETE FROM files_fts WHERE rowid = ?", (int(file_id),))
            conn.execute(
                "INSERT INTO files_fts(rowid, filename, content, path) VALUES (?, ?, ?, ?)",
                (int(file_id), row["filename"], combined, row["path"]),
            )
            return True

    def save_file_summary_and_tags(
        self,
        file_id: int,
        summary: str,
        tags: list[str],
        *,
        model_name: str | None = None,
        source: str = "llm",
        expected_revision: int | None = None,
    ) -> bool:
        now = utc_now_iso()
        clean_tags: list[str] = []
        seen: set[str] = set()
        for t in tags:
            cleaned = str(t).strip()
            if cleaned and cleaned.lower() not in seen:
                seen.add(cleaned.lower())
                clean_tags.append(cleaned)

        with self.write_tx() as conn:
            if expected_revision is not None and conn.execute(
                "SELECT 1 FROM files WHERE id = ? AND revision = ?", (int(file_id), expected_revision),
            ).fetchone() is None:
                return False
            conn.execute(
                """
                INSERT INTO file_summaries(file_id, summary, model_name, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(file_id) DO UPDATE SET
                    summary = excluded.summary,
                    model_name = excluded.model_name,
                    updated_at = excluded.updated_at
                """,
                (int(file_id), summary.strip(), model_name, now),
            )
            conn.execute("DELETE FROM file_tags WHERE file_id = ? AND source = ?", (int(file_id), source))
            for tag in clean_tags:
                conn.execute(
                    """
                    INSERT INTO file_tags(file_id, tag, source, created_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(file_id, tag) DO NOTHING
                    """,
                    (int(file_id), tag, source, now),
                )
        return True

    def set_file_tags(self, file_id: int, tags: list[str], *, replace_all: bool = True) -> list[str]:
        now = utc_now_iso()
        clean_tags: list[str] = []
        seen: set[str] = set()
        for t in tags:
            cleaned = str(t).strip()[:40]
            if cleaned and cleaned.lower() not in seen:
                seen.add(cleaned.lower())
                clean_tags.append(cleaned)
        with self.write_tx() as conn:
            if conn.execute("SELECT 1 FROM files WHERE id = ?", (int(file_id),)).fetchone() is None:
                raise KeyError(f"File not found: {file_id}")
            existing_sources = {
                str(row["tag"]).lower(): str(row["source"])
                for row in conn.execute("SELECT tag, source FROM file_tags WHERE file_id = ?", (int(file_id),))
            }
            if replace_all:
                conn.execute("DELETE FROM file_tags WHERE file_id = ?", (int(file_id),))
            else:
                conn.execute("DELETE FROM file_tags WHERE file_id = ? AND source = 'user'", (int(file_id),))
            for tag in clean_tags:
                source = existing_sources.get(tag.lower(), "user")
                conn.execute(
                    """
                    INSERT INTO file_tags(file_id, tag, source, created_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(file_id, tag) DO NOTHING
                    """,
                    (int(file_id), tag, source, now),
                )
            rows = conn.execute(
                "SELECT tag FROM file_tags WHERE file_id = ? ORDER BY id ASC",
                (int(file_id),),
            ).fetchall()
        return [str(r["tag"]) for r in rows]

    def get_file_summary_and_tags(self, file_id: int) -> dict[str, Any]:
        with self.read_conn() as conn:
            srow = conn.execute(
                "SELECT summary, model_name, updated_at FROM file_summaries WHERE file_id = ?",
                (int(file_id),),
            ).fetchone()
            trows = conn.execute(
                "SELECT tag FROM file_tags WHERE file_id = ? ORDER BY id ASC",
                (int(file_id),),
            ).fetchall()
        return {
            "summary": srow["summary"] if srow else None,
            "model_name": srow["model_name"] if srow else None,
            "summary_updated_at": srow["updated_at"] if srow else None,
            "tags": [r["tag"] for r in trows],
        }

    def get_summaries_and_tags_bulk(self, file_ids: list[int]) -> dict[int, dict[str, Any]]:
        if not file_ids:
            return {}
        placeholders = "SELECT value FROM json_each(?)"
        ids = [int(i) for i in file_ids]
        result: dict[int, dict[str, Any]] = {
            fid: {"summary": None, "tags": []} for fid in ids
        }
        with self.read_conn() as conn:
            srows = conn.execute(
                f"SELECT file_id, summary FROM file_summaries WHERE file_id IN ({placeholders})",
                (json.dumps(ids),),
            ).fetchall()
            for r in srows:
                result[int(r["file_id"])]["summary"] = r["summary"]
            trows = conn.execute(
                f"SELECT file_id, tag FROM file_tags WHERE file_id IN ({placeholders}) ORDER BY id ASC",
                (json.dumps(ids),),
            ).fetchall()
            for r in trows:
                result[int(r["file_id"])]["tags"].append(r["tag"])
        return result

    def enqueue_ai_task(
        self,
        *,
        file_id: int,
        task_type: str,
        file_mtime_ns: int,
        priority: int = 10,
        force: bool = False,
        connection=None,
    ) -> bool:
        now = utc_now_iso()
        with (nullcontext(connection) if connection is not None else self.write_tx()) as conn:
            file = conn.execute("SELECT revision, mtime_ns FROM files WHERE id = ?", (int(file_id),)).fetchone()
            if file is None or file["mtime_ns"] != file_mtime_ns:
                return False
            revision = file["revision"]
            existing = conn.execute(
                "SELECT id, file_revision, status FROM ai_tasks WHERE file_id = ? AND task_type = ?",
                (int(file_id), task_type),
            ).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO ai_tasks(
                        file_id, task_type, file_mtime_ns, file_revision, priority, status,
                        attempts, error_message, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, 'pending', 0, NULL, ?, ?)
                    """,
                    (int(file_id), task_type, int(file_mtime_ns), revision, int(priority), now, now),
                )
            elif (
                existing["file_revision"] != revision
                or existing["status"] in ("failed", "skipped")
                or (force and existing["status"] != "running")
            ):
                conn.execute(
                    """
                    UPDATE ai_tasks
                    SET file_mtime_ns = ?, file_revision = ?, priority = ?, status = 'pending', claim_id = NULL,
                        error_message = NULL, updated_at = ?
                    WHERE id = ?
                    """,
                    (int(file_mtime_ns), revision, int(priority), now, int(existing["id"])),
                )
            else:
                return False
            return True

    def reset_interrupted_ai_tasks(self) -> int:
        now = utc_now_iso()
        with self.write_tx() as conn:
            cur = conn.execute(
                "UPDATE ai_tasks SET status = 'pending', claim_id = NULL, updated_at = ? WHERE status = 'running'",
                (now,),
            )
            return int(cur.rowcount)

    def claim_pending_ai_tasks(self, limit: int = 4) -> list[dict[str, Any]]:
        now = utc_now_iso()
        claim_id = uuid.uuid4().hex
        with self.write_tx() as conn:
            rows = conn.execute(
                """
                SELECT t.id, t.file_id, t.task_type, t.file_mtime_ns, t.file_revision, t.attempts,
                       f.path, f.filename, f.ext, f.size, f.mtime_ns AS current_mtime_ns,
                       f.disk_identity,
                       files_fts.content AS fts_content
                FROM ai_tasks AS t
                JOIN files AS f ON f.id = t.file_id
                LEFT JOIN files_fts ON files_fts.rowid = f.id
                WHERE t.status = 'pending' AND t.file_revision = f.revision AND t.file_mtime_ns = f.mtime_ns
                ORDER BY t.priority ASC, t.id ASC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            if not rows:
                return []
            ids = [int(r["id"]) for r in rows]
            placeholders = ",".join("?" for _ in ids)
            conn.execute(
                f"""
                UPDATE ai_tasks
                SET status = 'running', claim_id = ?, attempts = attempts + 1, updated_at = ?
                WHERE id IN ({placeholders})
                """,
                [claim_id, now, *ids],
            )
            return [{**dict(r), "claim_id": claim_id} for r in rows]

    def finish_ai_claim(self, task: dict[str, Any], *, status: str = "completed",
                        error_message: str | None = None, apply=None) -> bool:
        with self.write_tx() as conn:
            current = conn.execute(
                """SELECT 1 FROM ai_tasks t JOIN files f ON f.id = t.file_id
                   WHERE t.id = ? AND t.claim_id = ? AND t.status = 'running'
                     AND t.file_revision = f.revision AND f.path = ? AND f.mtime_ns = ?""",
                (task["id"], task["claim_id"], task["path"], task["current_mtime_ns"]),
            ).fetchone()
            if not current:
                conn.execute("UPDATE ai_tasks SET status = 'pending', claim_id = NULL WHERE id = ? AND claim_id = ?",
                             (task["id"], task["claim_id"]))
                return False
            if apply is not None:
                apply(conn)
            conn.execute("UPDATE ai_tasks SET status = ?, claim_id = NULL, error_message = ?, updated_at = ? WHERE id = ?",
                         (status, error_message, utc_now_iso(), task["id"]))
            return True

    def complete_ai_task(
        self,
        task_id: int,
        *,
        status: str,
        error_message: str | None = None,
    ) -> None:
        now = utc_now_iso()
        with self.write_tx() as conn:
            conn.execute(
                """
                UPDATE ai_tasks
                SET status = ?, error_message = ?, updated_at = ?
                WHERE id = ?
                """,
                (status, error_message, now, int(task_id)),
            )

    def get_ai_queue_stats(self) -> dict[str, int]:
        counts = {"pending": 0, "running": 0, "completed": 0, "skipped": 0, "failed": 0}
        with self.read_conn() as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM ai_tasks GROUP BY status"
            ).fetchall()
        for r in rows:
            counts[str(r["status"])] = int(r["cnt"])
        return counts

    def search_filename_candidates(
        self,
        *,
        q: str = "",
        ext: str | None = None,
        dir_prefix: str | None = None,
        min_size: int | None = None,
        max_size: int | None = None,
        tag: str | None = None,
        limit: int | None = 80,
        allowed_roots: list[str] | None = None,
        excluded_roots: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        terms = [t.strip() for t in q.split() if t.strip()]
        where_clauses: list[str] = []
        params: list[Any] = []
        for term in terms:
            escaped = f"%{_escape_like(term)}%"
            where_clauses.append("f.filename LIKE ? ESCAPE '\\'")
            params.append(escaped)

        exts = parse_ext_filter(ext)
        if len(exts) == 1:
            where_clauses.append("f.ext = ?")
            params.append(exts[0])
        elif len(exts) > 1:
            placeholders = ", ".join("?" for _ in exts)
            where_clauses.append(f"f.ext IN ({placeholders})")
            params.extend(exts)
        if min_size is not None:
            where_clauses.append("f.size >= ?")
            params.append(int(min_size))
        if max_size is not None:
            where_clauses.append("f.size <= ?")
            params.append(int(max_size))
        if tag and tag.strip():
            where_clauses.append(
                "EXISTS (SELECT 1 FROM file_tags AS ft_f WHERE ft_f.file_id = f.id AND lower(ft_f.tag) = lower(?))"
            )
            params.append(tag.strip())
        if dir_prefix:
            key = path_key(dir_prefix)
            prefix = key if key.endswith(os.sep) else key + os.sep
            where_clauses.append("(f.path_norm = ? OR substr(f.path_norm, 1, ?) = ?)")
            params.extend((key, len(prefix), prefix))

        scope_clauses, scope_params = self._build_path_scope_clauses(
            allowed_roots=allowed_roots,
            excluded_roots=excluded_roots,
            col="f.path_norm",
        )
        where_clauses.extend(scope_clauses)
        params.extend(scope_params)
        where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
        limit_sql = "LIMIT ?" if limit is not None else ""
        params_for_query = [*params, int(limit)] if limit is not None else params
        sql = f"SELECT f.* FROM files AS f {where_sql} ORDER BY f.mtime_ns DESC {limit_sql}"
        with self.read_conn() as conn:
            return [dict(row) for row in conn.execute(sql, params_for_query)]

    def get_files_by_ids(
        self, file_ids: list[int], *, include_content: bool = True,
    ) -> dict[int, dict[str, Any]]:
        if not file_ids:
            return {}
        ids = [int(i) for i in file_ids]
        placeholders = "SELECT value FROM json_each(?)"
        content_expr = "files_fts.content" if include_content else "''"
        with self.read_conn() as conn:
            rows = conn.execute(
                f"""
                SELECT f.*, {content_expr} AS fts_content
                FROM files AS f
                LEFT JOIN files_fts ON files_fts.rowid = f.id
                WHERE f.id IN ({placeholders})
                """,
                (json.dumps(ids),),
            ).fetchall()
        extra = self.get_summaries_and_tags_bulk(ids)
        out: dict[int, dict[str, Any]] = {}
        for r in rows:
            item = dict(r)
            fid = int(item["id"])
            try:
                item["metadata"] = json.loads(item.get("metadata_json") or "{}")
            except json.JSONDecodeError:
                item["metadata"] = {}
            item["content"] = item.pop("fts_content", "") or ""
            item["summary"] = extra[fid]["summary"]
            item["tags"] = extra[fid]["tags"]
            out[fid] = item
        return out
