from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
import uuid
from contextvars import ContextVar
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from typing import Any, Iterator, Literal

import numpy as np

from core import storage
from core.path_utils import is_subpath, normalize_path, path_key, to_os_path

try:
    import sqlite_vec  # type: ignore[import-untyped]
except ImportError:
    sqlite_vec = None  # type: ignore[assignment]


search_cancelled: ContextVar[threading.Event | None] = ContextVar("search_cancelled", default=None)

_HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U000323af]+")


def _han_tokens(name, body):
    # Store membership only. Never form a pair across punctuation or fields.
    tokens = set()
    for text in (name, body):
        for match in _HAN.finditer(text or ""):
            run = match[0]
            tokens.update(run)
            tokens.update(a + b for a, b in zip(run, run[1:]))
    return " ".join(tokens) or None


class SearchCancelled(Exception):
    pass


def check_search_cancelled():
    event = search_cancelled.get()
    if event and event.is_set():
        raise SearchCancelled()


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

FULL_FTS_SQL = """CREATE VIRTUAL TABLE IF NOT EXISTS files_fts USING fts5(
    filename,
    content,
    path UNINDEXED,
    tokenize = 'trigram'
)"""
COMPACT_EXT_SQL = """'.json','.js','.ts','.jsx','.tsx','.cfg','.ini','.conf','.toml',
    '.csv','.log','.xml','.yaml','.yml','.css','.html','.htm','.py','.sql','.sh','.bat',
    '.ps1','.c','.cpp','.h','.hpp','.java','.go','.rs'"""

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

{FULL_FTS_SQL};
CREATE VIRTUAL TABLE IF NOT EXISTS compact_fts USING fts5(
    filename, content, tokenize='trigram', detail=none, columnsize=0
);
CREATE VIEW IF NOT EXISTS indexed_files AS
    SELECT a.rowid AS rowid, a.filename, coalesce(b.content,a.content) AS content, a.path
    FROM files_fts a LEFT JOIN compact_fts b ON b.rowid=a.rowid;
CREATE TRIGGER IF NOT EXISTS indexed_files_insert INSTEAD OF INSERT ON indexed_files
BEGIN
    INSERT INTO compact_fts(rowid,filename,content)
        SELECT new.rowid,new.filename,new.content
        WHERE length(new.content)>0 AND (SELECT ext FROM files WHERE id=new.rowid) IN ({COMPACT_EXT_SQL});
    INSERT INTO files_fts(rowid,filename,content,path)
        VALUES(new.rowid,new.filename,CASE WHEN EXISTS(SELECT 1 FROM compact_fts WHERE rowid=new.rowid)
            THEN '' ELSE new.content END,new.path);
END;
CREATE TRIGGER IF NOT EXISTS indexed_files_delete INSTEAD OF DELETE ON indexed_files
BEGIN
    DELETE FROM compact_fts WHERE rowid=old.rowid;
    DELETE FROM files_fts WHERE rowid=old.rowid;
END;

CREATE VIRTUAL TABLE IF NOT EXISTS han_fts USING fts5(
    tokens, tokenize='ascii', detail=none, columnsize=0
);
CREATE TABLE IF NOT EXISTS han_pending(id INTEGER PRIMARY KEY REFERENCES files(id) ON DELETE CASCADE);
CREATE TRIGGER IF NOT EXISTS han_insert INSTEAD OF INSERT ON indexed_files BEGIN
    INSERT OR REPLACE INTO han_fts(rowid,tokens)
        SELECT new.rowid, tokens FROM (SELECT han_tokens(new.filename,new.content) AS tokens LIMIT -1)
        WHERE tokens IS NOT NULL;
    DELETE FROM han_pending WHERE id=new.rowid;
END;
CREATE TRIGGER IF NOT EXISTS han_delete INSTEAD OF DELETE ON indexed_files BEGIN
    DELETE FROM han_fts WHERE rowid=old.rowid;
END;
CREATE TRIGGER IF NOT EXISTS han_file_delete AFTER DELETE ON files BEGIN
    DELETE FROM han_fts WHERE rowid=old.id;
END;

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

CREATE TABLE IF NOT EXISTS usn_roots (
    root TEXT PRIMARY KEY,
    state TEXT NOT NULL
) WITHOUT ROWID;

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
CREATE INDEX IF NOT EXISTS idx_ai_tasks_type_status_prio ON ai_tasks(task_type, status, priority, id);

CREATE TABLE IF NOT EXISTS text_embedding_inputs (
    task_id INTEGER PRIMARY KEY REFERENCES ai_tasks(id) ON DELETE CASCADE,
    digest BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_text_input_digest ON text_embedding_inputs(digest);

CREATE TABLE IF NOT EXISTS media_inputs (
    task_id INTEGER PRIMARY KEY REFERENCES ai_tasks(id) ON DELETE CASCADE,
    digest TEXT NOT NULL,
    profile TEXT NOT NULL,
    ocr_result TEXT
);
CREATE INDEX IF NOT EXISTS idx_media_digest ON media_inputs(digest, profile);

CREATE TABLE IF NOT EXISTS passage_vectors (
    id INTEGER PRIMARY KEY,
    digest BLOB NOT NULL UNIQUE,
    embedding BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS text_passages (
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    task_id INTEGER NOT NULL REFERENCES ai_tasks(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    start_char INTEGER NOT NULL,
    end_char INTEGER NOT NULL,
    resume_at INTEGER,
    digest BLOB NOT NULL REFERENCES passage_vectors(digest),
    PRIMARY KEY(file_id, ordinal)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_passage_digest ON text_passages(digest);
CREATE INDEX IF NOT EXISTS idx_passage_task ON text_passages(task_id);
CREATE TRIGGER IF NOT EXISTS gc_passage_vector AFTER DELETE ON text_passages
WHEN NOT EXISTS(SELECT 1 FROM text_passages WHERE digest = OLD.digest)
BEGIN
    DELETE FROM passage_vectors WHERE digest = OLD.digest;
END;
""".replace("{FULL_FTS_SQL}", FULL_FTS_SQL).replace("{COMPACT_EXT_SQL}", COMPACT_EXT_SQL)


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


def _exact_terms(filename: str, content: str, encoded_terms: str) -> bool:
    name, body = filename.casefold(), content.casefold()
    return all(t.casefold() in name or t.casefold() in body for t in json.loads(encoded_terms))


def _compact_verification(terms: list[str]) -> tuple[str, list[str]]:
    # A single trigram already proves a match. SQLite LIKE handles ASCII case
    # and uncased scripts natively. Use Unicode folding for other alphabets.
    if len(terms) == 1 and len(terms[0]) == 3:
        return "1", []
    if len(terms) > 64 or any(not ch.isascii() and ch.lower() != ch.upper()
                              for t in terms for ch in t):
        return "exact_terms(filename, content, ?)", [json.dumps(terms)]
    clauses, params = [], []
    for term in terms:
        pattern = f"%{_escape_like(term)}%"
        clauses.append("(filename LIKE ? ESCAPE '\\' OR content LIKE ? ESCAPE '\\')")
        params.extend((pattern, pattern))
    return " AND ".join(clauses), params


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
        self._maintenance_lock = threading.Lock()
        self._version_lock = threading.Lock()
        self._observer = None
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
            conn.create_function("exact_terms", 3, _exact_terms, deterministic=True)
            conn.create_function("han_tokens", 2, _han_tokens, deterministic=True)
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

    def search_version(self):
        # data_version is comparable only on the same connection. The observer
        # never writes and never keeps a read transaction open between calls.
        if self._active_batch_conn() is not None:
            return None
        with self._version_lock:
            if self._observer is None:
                self._observer = sqlite3.connect(to_os_path(self.db_path), check_same_thread=False,
                                                 isolation_level=None)
                self._observer_id = uuid.uuid4()
            return self._observer_id, self._observer.execute("PRAGMA data_version").fetchone()[0]

    def close(self) -> None:
        with self._version_lock:
            if self._observer is not None:
                self._observer.close()
                self._observer = None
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
        check_search_cancelled()
        conn = _retry_on_locked(self._connect)
        try:
            event = search_cancelled.get()
            if event:
                conn.set_progress_handler(event.is_set, 4000)
            yield conn
        except sqlite3.OperationalError:
            check_search_cancelled()
            raise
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

    @staticmethod
    def _rebuild_passage_index(conn, dim):
        # The source blobs allow migration without running the model again.
        conn.execute("DROP TRIGGER IF EXISTS passage_index_add")
        conn.execute("DROP TRIGGER IF EXISTS passage_index_remove")
        conn.execute("DROP TABLE IF EXISTS vec_passages")
        conn.execute(f"CREATE VIRTUAL TABLE vec_passages USING vec0("
                     f"embedding float[{int(dim)}] distance_metric=cosine)")
        conn.execute("INSERT INTO vec_passages(rowid, embedding) SELECT id, embedding FROM passage_vectors")
        conn.execute("""CREATE TRIGGER passage_index_add AFTER INSERT ON passage_vectors BEGIN
            INSERT INTO vec_passages(rowid, embedding) VALUES (NEW.id, NEW.embedding);
        END""")
        conn.execute("""CREATE TRIGGER passage_index_remove AFTER DELETE ON passage_vectors BEGIN
            DELETE FROM vec_passages WHERE rowid=OLD.id;
        END""")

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
                # The trigger and the legacy queue are installed atomically.
                if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='han_pending_insert'").fetchone():
                    conn.executescript("""
                        BEGIN IMMEDIATE;
                        INSERT OR IGNORE INTO han_pending SELECT id FROM files;
                        CREATE TRIGGER IF NOT EXISTS han_pending_insert AFTER INSERT ON files BEGIN
                            INSERT OR IGNORE INTO han_pending VALUES(new.id);
                        END;
                        COMMIT;
                    """)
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
            if not self.vec_available:
                conn.execute("DROP TRIGGER IF EXISTS passage_index_add")
                conn.execute("DROP TRIGGER IF EXISTS passage_index_remove")
            if self.vec_available:
                if conn.execute("""SELECT count(*) FROM sqlite_master WHERE name IN
                        ('vec_passages','passage_index_add','passage_index_remove')""").fetchone()[0] != 3:
                    old = conn.execute("SELECT length(embedding)/4 FROM passage_vectors LIMIT 1").fetchone()
                    self._rebuild_passage_index(conn, old[0] if old else text_dim)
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
                if kind == "text":
                    conn.execute("DELETE FROM ai_tasks WHERE task_type='text_passage'")
                    self._rebuild_passage_index(conn, dim)
                conn.execute("INSERT OR REPLACE INTO app_meta VALUES (?, ?)", (key, signature))
                changed = True
        return changed

    def diagnose(self, *, repair: bool = False) -> dict:
        from core.diagnostics import diagnose

        if not self._maintenance_lock.acquire(blocking=False):
            raise storage.MaintenanceBusy("数据库维护正在进行。")
        try:
            return diagnose(self, repair)
        finally:
            self._maintenance_lock.release()

    def storage_stats(self) -> dict[str, int]:
        with self.read_conn() as conn:
            return storage.storage_stats(conn, self.db_path, COMPACT_EXT_SQL)

    def maintain_storage(self, action: Literal["convert", "vacuum"]):
        if action not in ("convert", "vacuum"):
            raise ValueError(action)
        if not self._maintenance_lock.acquire(blocking=False):
            raise storage.MaintenanceBusy("数据库维护正在进行。")
        try:
            with self._write_lock:
                before = self.storage_stats()
                storage.check_space(self.db_path, before)
                converted = 0
                if action == "convert":
                    with self.write_tx() as conn:
                        converted = storage.convert_legacy(conn, FULL_FTS_SQL, COMPACT_EXT_SQL)
                else:
                    # VACUUM manages its own transaction. Exclude all local writers.
                    with self.read_conn() as conn:
                        conn.execute("VACUUM")
                with self.read_conn() as conn:
                    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                return dict(before=before, after=self.storage_stats(), converted=converted)
        finally:
            self._maintenance_lock.release()

    def get_pragmas_info(self) -> dict[str, Any]:
        with self.read_conn() as conn:
            journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            busy_timeout = conn.execute("PRAGMA busy_timeout;").fetchone()[0]
            synchronous = conn.execute("PRAGMA synchronous;").fetchone()[0]
            return {
                "journal_mode": str(journal_mode),
                "busy_timeout": int(busy_timeout),
                "synchronous": int(synchronous),
                **storage.page_stats(conn),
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

    def scan_metadata(self, paths: list[str]) -> dict[str, dict[str, Any]]:
        """Read only the fields used to skip unchanged files, keyed by exact spelling."""
        with self.read_conn() as conn:
            rows = conn.execute("""
                SELECT path, size, mtime_ns, disk_identity, parse_profile, change_stamp, index_state
                FROM files WHERE path_norm IN (SELECT value FROM json_each(?))
            """, (json.dumps([path_key(p) for p in paths]),))
            return {r["path"]: dict(r) for r in rows}

    def get_file_by_id(self, file_id: int) -> dict[str, Any] | None:
        with self.read_conn() as conn:
            row = conn.execute(
                """
                SELECT f.*, (SELECT content FROM indexed_files WHERE rowid=f.id) AS fts_content
                FROM files AS f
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

    def get_files_for_ai_enqueue(self, *, content_exts: set[str] | None = None) -> list[dict[str, Any]]:
        # Only images need a content check to decide whether to enqueue OCR text.
        check = "1" if content_exts is None else "f.ext IN (SELECT value FROM json_each(?))"
        params = () if content_exts is None else (json.dumps(sorted(content_exts)),)
        with self.read_conn() as conn:
            rows = conn.execute(
                f"""
                SELECT f.id, f.path, f.ext, f.mtime_ns, f.index_state, f.metadata_json,
                       CASE WHEN {check} THEN EXISTS (
                           SELECT 1 FROM indexed_files WHERE rowid = f.id AND length(trim(content)) > 0
                       ) ELSE 0 END AS has_content
                FROM files AS f
                WHERE f.index_state = 'indexed'
                """, params,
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
                    "INSERT INTO indexed_files(rowid, filename, content, path) VALUES (?, ?, ?, ?)",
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
                    "SELECT 1 FROM indexed_files WHERE rowid = ? AND content = ?", (file_id, content),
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
                conn.execute("DELETE FROM indexed_files WHERE rowid = ?", (file_id,))
                conn.execute(
                    "INSERT INTO indexed_files(rowid, filename, content, path) VALUES (?, ?, ?, ?)",
                    (file_id, filename, content, norm),
                )
            else:
                fts_row = conn.execute(
                    "SELECT content FROM indexed_files WHERE rowid = ?",
                    (file_id,),
                ).fetchone()
                old_content = fts_row["content"] if fts_row else ""
                conn.execute("DELETE FROM indexed_files WHERE rowid = ?", (file_id,))
                conn.execute(
                    "INSERT INTO indexed_files(rowid, filename, content, path) VALUES (?, ?, ?, ?)",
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
            conn.execute("DELETE FROM indexed_files WHERE rowid = ?", (file_id,))
            conn.execute("DELETE FROM files WHERE id = ?", (file_id,))
            return True

    def delete_files_not_in(self, root_dir: str, seen_path_keys: set[str]) -> int:
        key = path_key(root_dir)
        prefix = key if key.endswith(os.sep) else key + os.sep
        removed = 0
        with self.write_tx() as conn:
            # A bounded range on the path index avoids reading unrelated roots.
            upper = prefix[:-1] + chr(ord(os.sep) + 1)
            rows = conn.execute("""SELECT id, path_norm FROM files
                                   WHERE path_norm = ? OR (path_norm >= ? AND path_norm < ?)""",
                                (key, prefix, upper)).fetchall()
            to_delete = [int(r["id"]) for r in rows if r["path_norm"] not in seen_path_keys]
            for file_id in to_delete:
                self._delete_vec_rows(conn, file_id)
                conn.execute("DELETE FROM indexed_files WHERE rowid = ?", (file_id,))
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
            conn.execute("DELETE FROM usn_roots WHERE root NOT IN (SELECT value FROM json_each(?))",
                         (json.dumps([path_key(root) for root in valid_roots]),))
            rows = conn.execute(f"SELECT id FROM files WHERE {where_sql}", params).fetchall()
            to_delete = [int(r["id"]) for r in rows]
            if not to_delete:
                return 0
            conn.execute("DELETE FROM usn_roots")
            self._delete_vec_rows_bulk(conn, to_delete)
            chunk_size = 500
            for start in range(0, len(to_delete), chunk_size):
                chunk = to_delete[start : start + chunk_size]
                placeholders = ", ".join("?" for _ in chunk)
                conn.execute(f"DELETE FROM indexed_files WHERE rowid IN ({placeholders})", chunk)
                conn.execute(f"DELETE FROM files WHERE id IN ({placeholders})", chunk)
        return len(to_delete)

    def delete_files_matching_ignore(self, config: Any) -> int:
        """Delete indexed file records whose ancestor directories match ignore_dirs."""
        with self.write_tx() as conn:
            to_delete: list[int] = []
            roots = config.authorized_roots(archive=True)
            protected = {path_key(root) for root in config.excluded_roots()}
            # Only ancestor checks are shared. File patterns still apply to each row.
            ignored_dirs: dict[str, bool] = {}
            for row in conn.execute("SELECT id, path, path_norm FROM files"):
                directory, filename = os.path.split(row["path"])
                if directory not in ignored_dirs:
                    if len(ignored_dirs) >= 4096:
                        ignored_dirs.clear()
                    ignored_dirs[directory] = (
                        config.has_ignored_ancestor(row["path"], roots)
                        or any(is_subpath(directory, root) for root in protected)
                    )
                if (ignored_dirs[directory] or row["path_norm"] in protected
                        or config.should_ignore_file(filename)):
                    to_delete.append(int(row["id"]))
            if not to_delete:
                return 0
            conn.execute("DELETE FROM usn_roots")
            self._delete_vec_rows_bulk(conn, to_delete)
            chunk_size = 500
            for start in range(0, len(to_delete), chunk_size):
                chunk = to_delete[start : start + chunk_size]
                placeholders = ", ".join("?" for _ in chunk)
                conn.execute(f"DELETE FROM indexed_files WHERE rowid IN ({placeholders})", chunk)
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
                    conn.execute("DELETE FROM indexed_files WHERE rowid = ?", (cid,))
                    conn.execute("DELETE FROM files WHERE id = ?", (cid,))

                conn.execute(
                    """
                    UPDATE files
                    SET path = ?, path_norm = ?, dir_path = ?, filename = ?, stem = ?, ext = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (new_path, new_key, new_dir, new_filename, new_stem, new_ext, now, file_id),
                )
                fts_row = conn.execute("SELECT content FROM indexed_files WHERE rowid = ?", (file_id,)).fetchone()
                old_content = fts_row["content"] if fts_row else ""
                conn.execute("DELETE FROM indexed_files WHERE rowid = ?", (file_id,))
                conn.execute(
                    "INSERT INTO indexed_files(rowid, filename, content, path) VALUES (?, ?, ?, ?)",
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

            if src_row["ext"] != dst_ext:
                conn.execute("DELETE FROM ai_tasks WHERE file_id=? AND task_type='text_passage'", (file_id,))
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
                conn.execute("DELETE FROM indexed_files WHERE rowid = ?", (cid,))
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
                "SELECT content FROM indexed_files WHERE rowid = ?",
                (file_id,),
            ).fetchone()
            old_content = fts_row["content"] if fts_row else ""
            conn.execute("DELETE FROM indexed_files WHERE rowid = ?", (file_id,))
            conn.execute(
                "INSERT INTO indexed_files(rowid, filename, content, path) VALUES (?, ?, ?, ?)",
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

    @staticmethod
    def _leading_fts_scores(conn, *, end, name_pattern, match_expr, compact_sql,
                            compact_params, allowed_roots, excluded_roots):
        """Return exact rank inputs for a recent run of matching filenames.

        The caller holds one read snapshot through page hydration. Decline
        whenever another source or a scope boundary could affect the count.
        """
        newest = conn.execute("""
            SELECT id, filename LIKE ? ESCAPE '\\' AS hit FROM files
            ORDER BY mtime_ns DESC, id LIMIT ?
        """, (name_pattern, 2 * end)).fetchall()
        if len(newest) < end or not all(row["hit"] for row in newest):
            return None
        ids = [row["id"] for row in newest]
        lo, hi = min(ids), max(ids)
        if hi - lo > 8 * len(ids):
            return None

        if not Database._whole_scope(conn, allowed_roots, excluded_roots):
            return None

        if conn.execute(f"""
            SELECT EXISTS({compact_sql})
                OR EXISTS(SELECT 1 FROM file_summaries WHERE summary LIKE ? ESCAPE '\\')
                OR EXISTS(SELECT 1 FROM file_tags WHERE tag LIKE ? ESCAPE '\\')
        """, [*compact_params, name_pattern, name_pattern]).fetchone()[0]:
            return None

        # One range query shares FTS5 phrase statistics across the prefix.
        scores = dict(conn.execute("""
            SELECT rowid, bm25(files_fts) FROM files_fts
            WHERE files_fts MATCH ? AND rowid BETWEEN ? AND ?
        """, (match_expr, lo, hi)))
        if not all(i in scores for i in ids):
            return None
        values = [scores[i] for i in ids]
        best, worst = min(values), max(values)
        if len(set(values)) > 2 or values.count(best) < end:
            return None

        # Count only real files, even if the FTS table contains orphan ids.
        # For a gap-free id range, two bounds replace a lookup per match.
        low, high, count = conn.execute("""
            SELECT (SELECT MIN(id) FROM files), (SELECT MAX(id) FROM files),
                   (SELECT COUNT(*) FROM files)
        """).fetchone()
        present = "" if high - low + 1 == count else "AND EXISTS (SELECT 1 FROM files f WHERE f.id=files_fts.rowid)"
        # SQLite aggregates normally consume the entire posting list. Stop on
        # the first stronger hit: the normal ranking query must handle it.
        # CASE is lazy, so successful probes never call back into Python.
        stronger_hit = False

        def stop_probe():
            nonlocal stronger_hit
            stronger_hit = True
            raise ValueError("full ranking required")

        conn.create_function("stop_fts_probe", 0, stop_probe)
        try:
            total, preceding = conn.execute(f"""
                SELECT COUNT(*), SUM(CASE WHEN score < ? THEN stop_fts_probe()
                                          ELSE score < ? END) FROM (
                    SELECT bm25(files_fts) AS score FROM files_fts
                    WHERE files_fts MATCH ? AND rowid BETWEEN ? AND ? {present}
                    LIMIT -1
                )
            """, (best, worst, match_expr, low, high)).fetchone()
        except sqlite3.OperationalError:
            if not stronger_hit:
                raise
            check_search_cancelled()
            return None
        finally:
            conn.create_function("stop_fts_probe", 0, None)
        # At least end recent rows lead both rankings. Older rows cannot
        # enter this page, but better scores anywhere precede the weaker tier.
        return total, [(i, scores[i], 0 if scores[i] == best else preceding) for i in ids]

    @staticmethod
    def _whole_scope(conn, allowed_roots, excluded_roots):
        # Both endpoints of the BINARY path index must share one allowed prefix.
        if allowed_roots is not None:
            first, last = conn.execute("""
                SELECT (SELECT MIN(path_norm) FROM files), (SELECT MAX(path_norm) FROM files)
            """).fetchone()
            for root in allowed_roots:
                key = path_key(root)
                prefix = key if key.endswith(os.sep) else key + os.sep
                if first and first.startswith(prefix) and last.startswith(prefix):
                    break
            else:
                return False
        for root in excluded_roots or ():
            key = path_key(root)
            prefix = key if key.endswith(os.sep) else key + os.sep
            upper = prefix[:-1] + chr(ord(os.sep) + 1)
            if conn.execute("""SELECT 1 FROM files WHERE path_norm = ? OR
                               (path_norm >= ? AND path_norm < ?) LIMIT 1""",
                            (key, prefix, upper)).fetchone():
                return False
        return True

    @staticmethod
    def _dense_page(conn, match_expr, pattern, compact_sql, compact_params, k, offset, end):
        """Rank dense posting lists with numeric arrays, keeping text in SQLite."""
        if not conn.execute("""SELECT 1 FROM files_fts WHERE files_fts MATCH ?
                               LIMIT 1 OFFSET 2047""", (match_expr,)).fetchone():
            return None
        # Bound peak scratch space. Deeper/larger searches use SQLite's spillable sort.
        if conn.execute("SELECT 1 FROM files LIMIT 1 OFFSET 1250000").fetchone():
            return None
        cursor = conn.cursor()
        cursor.row_factory = None
        cursor.execute(r"""SELECT f.id, f.mtime_ns, bm25(files_fts), f.filename LIKE ? ESCAPE '\'
            FROM files_fts CROSS JOIN files f ON f.id=files_fts.rowid
            WHERE files_fts MATCH ? ORDER BY files_fts.rowid""", (pattern, match_expr))
        dtype = np.dtype([("id", "i8"), ("time", "i8"), ("score", "f8"), ("name", "?")])
        hits = np.fromiter(cursor, dtype=dtype)
        # Keep source priority by taking the first occurrence of each extra id.
        # Only the much smaller AI lists require a SQL deduplication step.
        cursor.execute(fr"""WITH ai AS (
                SELECT file_id AS id FROM file_summaries WHERE summary LIKE ? ESCAPE '\'
                UNION SELECT file_id FROM file_tags WHERE tag LIKE ? ESCAPE '\'
            )
            SELECT f.id,f.mtime_ns,1,f.filename LIKE ? ESCAPE '\'
            FROM ({compact_sql}) s CROSS JOIN files f ON f.id=s.id
            UNION ALL
            SELECT f.id,f.mtime_ns,0,f.filename LIKE ? ESCAPE '\'
            FROM ai CROSS JOIN files f ON f.id=ai.id""",
            [pattern, pattern, pattern, *compact_params, pattern])
        extra = np.fromiter(cursor, dtype=dtype)
        check_search_cancelled()
        n = len(hits)
        if n and len(extra):
            pos = np.minimum(np.searchsorted(hits["id"], extra["id"]), n - 1)
            extra = extra[hits["id"][pos] != extra["id"]]
        if len(extra) and not extra["score"].all():
            extra = extra[np.unique(extra["id"], return_index=True)[1]]
        weight = np.ones(n + len(extra))
        if len(extra):
            weight[n:] = np.where(extra["score"], 1., .25)
            extra["score"] = 0
            hits = np.concatenate((hits, extra))
        # Stable tie order in both lists is descending time then ascending id.
        recent = np.lexsort((hits["id"], ~hits["time"]))
        by_score = hits["score"][recent]
        by_score[weight[recent] < 1] = np.inf
        ranked = recent[np.argsort(by_score, kind="stable")]
        check_search_cancelled()
        scores = np.empty(len(hits))
        scores[ranked] = weight[ranked] / (k + np.arange(1, len(hits)+1))
        names = recent[hits["name"][recent]]
        scores[names] += 1.2 / (k + np.arange(1, len(names)+1))
        if len(hits) > end:
            cutoff = np.partition(scores, len(hits)-end)[-end]
            recent = recent[scores[recent] >= cutoff]
        page = recent[np.argsort(-scores[recent], kind="stable")[offset:end]]
        return len(hits), [(int(hits["id"][i]), float(hits["score"][i]), int(hits["name"][i]),
                           int(weight[i] == 1), float(scores[i])) for i in page]

    def index_pending_han(self, limit=256):
        """Backfill legacy rows in bounded transactions while the worker is idle."""
        with self.read_conn() as c:
            if not c.execute("SELECT 1 FROM han_pending LIMIT 1").fetchone():
                return 0
        with self.write_tx() as c:
            rows = c.execute("""SELECT p.id,han_tokens(t.filename,t.content)
                FROM han_pending p CROSS JOIN indexed_files t ON t.rowid=p.id
                ORDER BY p.id LIMIT ?""", (limit,)).fetchall()
            c.executemany("INSERT OR REPLACE INTO han_fts(rowid,tokens) VALUES(?,?)",
                          ((i, tokens) for i, tokens in rows if tokens))
            c.executemany("DELETE FROM han_pending WHERE id=?", ((i,) for i, _ in rows))
            return len(rows)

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
        defer_total: bool = False,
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
                SELECT f.*, (SELECT substr(content, 1, 500) FROM indexed_files
                              WHERE rowid=f.id) AS fts_content,
                       0.0 AS rank_score, 0 AS name_match, 0 AS fts_matched,
                       0 AS summary_matched, 0 AS tag_matched
                FROM files AS f
                {where_sql}
                {order_sql}
                LIMIT ? OFFSET ?
            """
            with self.read_conn() as conn:
                total = (
                    int(conn.execute(f"SELECT COUNT(*) FROM files AS f {where_sql}", meta_params).fetchone()[0])
                    if include_total and not defer_total
                    else -1
                )
                rows = conn.execute(sql, [*meta_params, int(limit), int(offset)]).fetchall()
            matched = self._hydrate_search_rows(rows, terms=[], trigram_terms=[])
            if defer_total and len(matched) < limit and not offset:
                total = len(matched)
            return matched, (total if include_total else len(matched))

        # Query has terms: combine FTS5/LIKE content+filename match with summary/tag matches in one scan.
        meta_prefix = (" AND ".join(meta_clauses) + " AND ") if meta_clauses else ""
        short_fts_clauses: list[str] = []
        short_fts_params: list[Any] = []
        for term in short_terms:
            escaped = f"%{_escape_like(term)}%"
            short_fts_clauses.append(
                "(indexed_files.filename LIKE ? ESCAPE '\\' OR indexed_files.content LIKE ? ESCAPE '\\')"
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
                alternatives.append("indexed_files.content LIKE ? ESCAPE '\\'")
            combined_ai_parts.append("(" + " OR ".join(alternatives) + ")")
            combined_ai_params.extend([escaped] * len(alternatives))

        summary_matched_sql = "(" + " OR ".join(summary_cond_parts) + ")"
        tag_matched_sql = "(" + " OR ".join(tag_cond_parts) + ")"
        ai_text_sql = " AND ".join(combined_ai_parts)

        cte_parts: list[str] = []
        cte_params: list[Any] = []

        if trigram_terms:
            match_expr = " AND ".join(_fts_phrase(t) for t in trigram_terms)
            verification, verify_params = _compact_verification(trigram_terms)
            full_sql = "SELECT rowid AS id, bm25(files_fts) AS rank_score FROM files_fts WHERE files_fts MATCH ?"
            compact_sql = f"SELECT rowid AS id FROM compact_fts WHERE compact_fts MATCH ? AND {verification}"
            # detail=none keeps document membership only. Verify the complete
            # phrases on candidates, including terms split across name and body.
            grams = dict.fromkeys(t[i:i+3] for t in trigram_terms for i in range(min(32, len(t)-2)))
            compact_expr = " AND ".join(map(_fts_phrase, list(grams)[:64]))
            cte_params.extend([match_expr, compact_expr, *verify_params])
            short_join_cond = (" AND " + " AND ".join(short_fts_clauses)) if short_fts_clauses else ""
            fts_predicate = f"(ft.id IS NOT NULL{short_join_cond})"
            fts_join_sql = "LEFT JOIN fts_trigram AS ft ON ft.id = f.id"
            rank_expr = "COALESCE(ft.rank_score, 0.0)"
            # Evaluate the expensive FTS highlighter only for this page, after ranking.
            snippet_expr = """(SELECT snippet(files_fts, 1, '[', ']', '...', 24)
                               FROM files_fts WHERE rowid = page.id AND files_fts MATCH ?)"""
            fts_params = [*short_fts_params]
        else:
            fts_predicate = "(" + " AND ".join(short_fts_clauses) + ")"
            fts_join_sql = ""
            rank_expr = "0.0"
            snippet_expr = "NULL"
            fts_params = [*short_fts_params]

        # Vector candidates are bounded independently of keyword matches.
        vector_join = ""
        vector_expr = "NULL"
        vector_filter = ""
        if vector_ids:
            cte_parts.append("vectors AS MATERIALIZED (SELECT value AS id, key+1 AS pos FROM json_each(?))")
            cte_params.insert(0, json.dumps(vector_ids))
            vector_join = "LEFT JOIN vectors AS v ON v.id = f.id"
            vector_expr = "v.pos"
            vector_filter = " OR v.pos IS NOT NULL"
        sort_columns = {"size": ", f.size", "filename": ", f.filename"}.get(sort_by, "")
        end = int(offset) + int(limit)
        bounded_rrf = (not custom_order and not vector_ids and rrf_k is not None and rrf_k > 0
                       and offset >= 0 and limit > 0 and end <= 4096)
        defer_flags = bounded_rrf and len(terms) == 1
        probe_recent = defer_flags and bool(short_terms)
        total_expr = "SELECT COUNT(*) FROM matches"
        if len(terms) == 1:
            # Every indexed file has its filename in files_fts. Compact files
            # keep an empty body there, so scan the two stores independently.
            if short_terms and _HAN.fullmatch(terms[0]):
                full_sql = """SELECT rowid AS id, 0.0 AS rank_score FROM han_fts WHERE han_fts MATCH ?
                    UNION ALL SELECT p.id, 0.0 FROM han_pending p
                    CROSS JOIN indexed_files t ON t.rowid=p.id
                    WHERE (t.filename LIKE ? OR t.content LIKE ?)"""
                compact_sql = "SELECT NULL AS id WHERE 0"
                cte_params.extend([terms[0], *name_match_params, *name_match_params])
            elif short_terms:
                full_sql = """SELECT rowid AS id, 0.0 AS rank_score FROM files_fts
                              WHERE filename LIKE ? ESCAPE '\\' OR content LIKE ? ESCAPE '\\'"""
                compact_sql = "SELECT rowid AS id FROM compact_fts WHERE content LIKE ? ESCAPE '\\'"
                cte_params.extend(name_match_params * 3)

            # Merge secondary sources before joining metadata. A full hit
            # always wins over a compact hit, preserving its BM25 score.
            # A repeated short-term scan would read every document again.
            # Probe only the secondary ids by rowid in that case. Long terms
            # can use the unranked posting list instead.
            if short_terms:
                missing_full = "NOT EXISTS (SELECT 1 FROM full_hits WHERE full_hits.id = secondary.id)"
            else:
                missing_full = "id NOT IN (SELECT id FROM full_hits)"
            flags = f""", {vector_expr} AS vector_rank,
                           ({name_match_sql}) AS name_match,
                           f.id IN (SELECT id FROM summary_hits) AS summary_matched,
                           f.id IN (SELECT id FROM tag_hits) AS tag_matched"""
            vector_union = "UNION ALL SELECT id, 0 FROM vectors" if vector_ids else ""
            cte_parts.append(f"""
                full_hits AS NOT MATERIALIZED ({full_sql}),
                compact_hits AS ({compact_sql}),
                summary_hits AS MATERIALIZED (
                    SELECT file_id AS id FROM file_summaries WHERE summary LIKE ? ESCAPE '\\'
                ),
                tag_hits AS MATERIALIZED (
                    SELECT file_id AS id FROM file_tags WHERE tag LIKE ? ESCAPE '\\'
                ),
                secondary AS (
                    SELECT id, 1 AS body_hit FROM compact_hits
                    UNION ALL SELECT id, 0 FROM summary_hits
                    UNION ALL SELECT id, 0 FROM tag_hits
                    {vector_union}
                ),
                hits AS (
                    SELECT id, rank_score, 1 AS fts_matched FROM full_hits
                    UNION ALL
                    SELECT id, 0.0, MAX(body_hit) FROM secondary
                    WHERE {missing_full} GROUP BY id
                ),
                {"candidates AS NOT MATERIALIZED" if probe_recent else "matches AS MATERIALIZED"} (
                    SELECT f.id, f.mtime_ns{sort_columns},
                           h.rank_score, h.fts_matched {"" if defer_flags else flags}
                    FROM hits AS h CROSS JOIN files AS f
                    {vector_join}
                    WHERE {meta_prefix}f.id = h.id
                )
            """)
            cte_params.extend(name_match_params * (2 if defer_flags else 3))
            cte_params.extend(meta_params)
            if probe_recent:
                # Short terms have equal FTS scores. If the newest files all
                # match by name in both stores and pass every filter, they
                # already lead both ranking lists. Stream only the count.
                # Apply filters after LIMIT to bound even a failed probe.
                cte_parts.append(f"""
                    newest AS MATERIALIZED (
                        SELECT id, mtime_ns FROM files ORDER BY mtime_ns DESC, id LIMIT {end}
                    ),
                    leading AS MATERIALIZED (
                        SELECT f.id, n.mtime_ns, 0.0 AS rank_score, 1 AS fts_matched
                        FROM newest n CROSS JOIN files f ON f.id=n.id
                        CROSS JOIN files_fts t ON t.rowid=n.id
                        WHERE {meta_prefix}{name_match_sql} AND t.filename LIKE ? ESCAPE '\\'
                    ),
                    proven AS MATERIALIZED (SELECT COUNT(*) = {end} AS ok FROM leading),
                    matches AS MATERIALIZED (
                        SELECT * FROM leading WHERE (SELECT ok FROM proven)
                        UNION ALL
                        SELECT * FROM (SELECT * FROM candidates
                            LIMIT (SELECT CASE WHEN ok THEN 0 ELSE -1 END FROM proven))
                    )
                """)
                cte_params.extend(meta_params)
                cte_params.extend(name_match_params * 2)
                total_expr = """SELECT CASE WHEN (SELECT ok FROM proven)
                                THEN (SELECT COUNT(*) FROM candidates)
                                ELSE (SELECT COUNT(*) FROM matches) END"""
                if defer_total:
                    total_expr = """SELECT CASE WHEN (SELECT ok FROM proven) THEN -1
                                    ELSE (SELECT COUNT(*) FROM matches) END"""
        else:
            if trigram_terms:
                cte_parts.append(f"""
                    full_hits AS MATERIALIZED ({full_sql}),
                    fts_trigram AS MATERIALIZED (
                        SELECT * FROM full_hits
                        UNION ALL
                        SELECT id, 0.0 FROM ({compact_sql}) WHERE id NOT IN (SELECT id FROM full_hits)
                    )
                """)
            matches_cte = f"""
                matches AS MATERIALIZED (
                    SELECT f.id, f.mtime_ns{sort_columns},
                           {rank_expr} AS rank_score, {vector_expr} AS vector_rank,
                           ({name_match_sql}) AS name_match,
                           ({fts_predicate}) AS fts_matched,
                           {summary_matched_sql} AS summary_matched,
                           {tag_matched_sql} AS tag_matched
                    FROM files AS f
                    JOIN indexed_files ON indexed_files.rowid = f.id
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
            cte_parts.append(f"total_cte(total_count) AS ({total_expr})")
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
                           m.rank_score, 0.0 AS rrf_score, {total_col}
                    FROM matches AS m
                    {total_cross}
                    ORDER BY {page_order}
                    LIMIT ? OFFSET ?
                )
            """
            page_params = [int(limit), int(offset)]
            outer_order = "ORDER BY " + custom_order
        elif rrf_k is not None:
            rank_source = "matches"
            rank_order = "CASE WHEN m.fts_matched THEN 0 ELSE 1 END, m.rank_score,"
            rank_prefix = ""
            if bounded_rrf:
                # Only the recent prefix needs source flags unless we fall back
                # to full ranking. Keep the exact count on the narrow rows.
                recent_sql = f"SELECT * FROM matches ORDER BY mtime_ns DESC, id LIMIT {2 * end}"
                fallback_sql = "SELECT *, 0 AS preceding FROM matches"
                if defer_flags:
                    recent_sql = f"SELECT x.* {flags} FROM ({recent_sql}) x CROSS JOIN files f ON f.id=x.id"
                    fallback_sql = f"SELECT x.* {flags}, 0 AS preceding FROM matches x CROSS JOIN files f ON f.id=x.id"
                    cte_params.extend(name_match_params * 2)

                # A recent filename hit with the best FTS score outranks every
                # older row in both lists. Only prune if enough such hits exist
                # to fill the requested prefix. Ties use the same id order.
                # At most one weaker FTS group needs a global rank correction.
                cte_parts.append(f"""
                    recent AS MATERIALIZED (
                        {recent_sql}
                    ),
                    best AS (SELECT MIN(rank_score) AS score FROM matches WHERE fts_matched),
                    eligible AS MATERIALIZED (
                        SELECT COUNT(DISTINCT rank_score) <= 2 AND MIN(fts_matched)
                               AND SUM(name_match AND rank_score = (SELECT score FROM best)) >= {end}
                               AS ok FROM recent
                    ),
                    rank_input AS (
                        {fallback_sql}
                        WHERE NOT (SELECT ok FROM eligible)
                        UNION ALL
                        SELECT *, CASE WHEN rank_score = (SELECT score FROM best) THEN 0
                            ELSE (SELECT COUNT(*) FROM matches WHERE fts_matched
                                  AND rank_score < (SELECT MAX(rank_score) FROM recent))
                            END AS preceding
                        FROM recent WHERE (SELECT ok FROM eligible)
                    )
                """)
                rank_source = "rank_input"
                rank_prefix = "m.preceding + "
                rank_order = "PARTITION BY m.preceding ORDER BY " + rank_order
            else:
                rank_order = "ORDER BY " + rank_order
            page_cte = f"""
                ranks AS (
                    SELECT m.*,
                           {rank_prefix}row_number() OVER ({rank_order} m.mtime_ns DESC, m.id) AS fts_rank,
                           row_number() OVER (PARTITION BY m.name_match ORDER BY m.mtime_ns DESC, m.id) AS name_rank
                    FROM {rank_source} AS m
                ),
                page AS MATERIALIZED (
                    SELECT r.id, r.vector_rank, r.name_match, r.fts_matched, r.summary_matched, r.tag_matched,
                           r.rank_score,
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
                           m.rank_score, 0.0 AS rrf_score, {total_col}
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

        content_expr = "indexed_files.content" if include_content else "''"
        result_sql = f"""
            SELECT f.*,
                   page.vector_rank, page.name_match, page.fts_matched, page.summary_matched, page.tag_matched,
                   page.rrf_score, {snippet_expr} AS snippet_text, page.rank_score,
                   page.total_count,
                   {content_expr} AS fts_content
            FROM page
            JOIN files AS f ON f.id = page.id
            JOIN indexed_files ON indexed_files.rowid = f.id
            {outer_order}
        """

        with self.read_conn() as conn:
            leading = None
            dense = None
            if (defer_flags and trigram_terms and end <= 256 and not exts and not dir_prefix
                    and min_size is None and max_size is None and not tag and not conn.in_transaction):
                # Read-only, short-lived connection. Map file pages on demand
                # to avoid copying the same metadata pages for both FTS lists.
                if np.intp().itemsize == 8:
                    conn.execute("PRAGMA mmap_size=2147418112")
                conn.execute("BEGIN")
                leading = self._leading_fts_scores(
                    conn, end=end, name_pattern=name_match_params[0], match_expr=match_expr,
                    compact_sql=compact_sql, compact_params=[compact_expr, *verify_params],
                    allowed_roots=allowed_roots, excluded_roots=excluded_roots,
                )
                if leading is None and self._whole_scope(conn, allowed_roots, excluded_roots):
                    dense = self._dense_page(conn, match_expr, name_match_params[0], compact_sql,
                                             [compact_expr, *verify_params], rrf_k, offset, end)
            if dense is not None and dense[1]:
                count, selected = dense
                sql = f"""
                    WITH chosen(id,rank_score,name_match,fts_matched,rrf_score) AS (
                        VALUES {",".join(["(?,?,?,?,?)"] * len(selected))}
                    ), page AS (
                        SELECT c.*, NULL AS vector_rank, {summary_matched_sql} AS summary_matched,
                               {tag_matched_sql} AS tag_matched, ? AS total_count
                        FROM chosen c JOIN files f ON f.id=c.id
                    ) {result_sql}
                """
                params = [*(v for row in selected for v in row), *summary_cond_params, *tag_cond_params, count]
            elif leading is not None:
                count, prefix_rows = leading
                placeholders = ", ".join(["(?, ?, ?)"] * len(prefix_rows))
                sql = f"""
                    WITH prefix(id, rank_score, preceding) AS (VALUES {placeholders}),
                    total_cte(total_count) AS (VALUES (?)),
                    rank_input AS (
                        SELECT p.*, f.mtime_ns, NULL AS vector_rank, 1 AS name_match,
                               1 AS fts_matched, 0 AS summary_matched, 0 AS tag_matched
                        FROM prefix p JOIN files f ON f.id=p.id
                    ), {page_cte}
                    {result_sql}
                """
                params = [value for row in prefix_rows for value in row]
                params.extend([count, *page_params])
            else:
                sql = f"WITH {', '.join(cte_parts)} {result_sql}"
                params = cte_params
            rows = conn.execute(sql, [*params, *([match_expr] if trigram_terms else [])]).fetchall()
            if include_total:
                if rows:
                    total = int(rows[0]["total_count"])
                elif offset == 0 and limit > 0:
                    total = 0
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

    def get_vector_stats(self) -> dict[str, Any]:
        stats = dict(vec_available=self.vec_available, text_embeddings=0, image_embeddings=0, text_passages=0,
                     text_pending=False, image_pending=False)
        if self.vec_available:
            with self.read_conn() as conn:
                try:
                    row = conn.execute("""
                        SELECT (SELECT count(*) FROM vec_text_embeddings) AS text_embeddings,
                               (SELECT count(*) FROM vec_image_embeddings) AS image_embeddings,
                               (SELECT count(*) FROM text_passages) AS text_passages,
                               EXISTS(SELECT 1 FROM ai_tasks WHERE task_type IN ('text_embed','text_passage')
                                      AND status IN ('pending','running')) AS text_pending,
                               EXISTS(SELECT 1 FROM ai_tasks WHERE task_type='image_embed'
                                      AND status IN ('pending','running')) AS image_pending
                    """).fetchone()
                    stats.update(dict(row))
                except sqlite3.OperationalError:
                    stats["vec_available"] = False
        return stats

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
        return {
            "total_files": total_files,
            "total_bytes": total_bytes,
            "index_states": {r["index_state"]: int(r["cnt"]) for r in state_rows},
            "total_batches": total_batches,
            "total_plans": total_plans,
            "total_tags": total_tags,
            "total_summaries": total_summaries,
            **self.get_vector_stats(),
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
        return arr.tobytes()

    def reusable_text_embedding(self, digest: bytes) -> bytes | None:
        # Store only an input fingerprint. The canonical vector stays in vec0.
        with self.read_conn() as conn:
            row = conn.execute("""
                SELECT embedding FROM vec_text_embeddings WHERE file_id = (
                    SELECT t.file_id FROM text_embedding_inputs i
                    JOIN ai_tasks t ON t.id=i.task_id
                    WHERE i.digest=? AND t.status='completed' LIMIT 1
                )
            """, (digest,)).fetchone()
            return row[0] if row else None

    def upsert_text_embedding(self, file_id: int, vec: Any, *, connection=None) -> None:
        if not self.vec_available:
            return
        blob = vec if isinstance(vec, bytes) else self._serialize_vec(vec)
        with (nullcontext(connection) if connection is not None else self.write_tx()) as conn:
            if conn.execute("SELECT 1 FROM files WHERE id = ?", (int(file_id),)).fetchone() is None:
                return
            conn.execute("""DELETE FROM text_embedding_inputs WHERE task_id IN
                            (SELECT id FROM ai_tasks WHERE file_id=? AND task_type='text_embed')""", (file_id,))
            conn.execute("DELETE FROM vec_text_embeddings WHERE file_id = ?", (int(file_id),))
            conn.execute(
                "INSERT INTO vec_text_embeddings(file_id, embedding) VALUES (?, ?)",
                (int(file_id), blob),
            )

    def media_digest(self, file_id: int, revision: int) -> str | None:
        """Share the hash across OCR and CLIP for the same verified file revision."""
        with self.read_conn() as conn:
            row = conn.execute("""
                SELECT i.digest FROM ai_tasks t JOIN media_inputs i ON i.task_id=t.id
                WHERE t.file_id=? AND t.file_revision=? AND t.status='completed' LIMIT 1
            """, (file_id, revision)).fetchone()
            return row[0] if row else None

    def reusable_media(self, digest: str, profile: str, kind: str) -> str | bytes | None:
        with self.read_conn() as conn:
            row = conn.execute("""
                SELECT t.file_id, i.ocr_result FROM media_inputs i
                JOIN ai_tasks t ON t.id=i.task_id
                JOIN files f ON f.id=t.file_id AND f.revision=t.file_revision
                WHERE i.digest=? AND i.profile=? AND t.task_type=? AND t.status='completed'
                LIMIT 1
            """, (digest, profile, kind)).fetchone()
            if not row or kind == "ocr":
                return row[1] if row else None
            vec = conn.execute("SELECT embedding FROM vec_image_embeddings WHERE file_id=?",
                               (row[0],)).fetchone()
            return vec[0] if vec else None

    def upsert_image_embedding(self, file_id: int, vec: Any, *, connection=None) -> None:
        if not self.vec_available:
            return
        blob = vec if isinstance(vec, bytes) else self._serialize_vec(vec)
        with (nullcontext(connection) if connection is not None else self.write_tx()) as conn:
            if conn.execute("SELECT 1 FROM files WHERE id = ?", (int(file_id),)).fetchone() is None:
                return
            conn.execute("""DELETE FROM media_inputs WHERE task_id IN
                            (SELECT id FROM ai_tasks WHERE file_id=? AND task_type='image_embed')""", (file_id,))
            conn.execute("DELETE FROM vec_image_embeddings WHERE file_id = ?", (int(file_id),))
            conn.execute(
                "INSERT INTO vec_image_embeddings(file_id, embedding) VALUES (?, ?)",
                (int(file_id), blob),
            )

    def _embedding_scope(self, filters: dict[str, Any]) -> tuple[str, list[Any]]:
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
        return where_sql, params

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

        where_sql, params = self._embedding_scope(filters)
        limit_sql = "LIMIT ?" if limit is not None else ""
        with self.read_conn() as conn:
            if limit is not None and 0 < limit < 4096:
                # Restrict KNN itself. Post-filtering top-k can lose in-scope matches.
                # One extra hit detects ties split by k, where vec0 can choose arbitrary IDs.
                try:
                    nearest = conn.execute(
                        f"""
                        SELECT file_id, distance FROM {table}
                        WHERE embedding MATCH ? AND k = ?
                          AND file_id IN (SELECT f.id FROM files AS f {where_sql})
                        ORDER BY distance
                        """,
                        [blob, limit + 1, *params],
                    ).fetchall()
                except sqlite3.OperationalError:
                    # Older sqlite-vec builds may not support a filtered KNN query.
                    nearest = None
                if nearest is not None and all(r["distance"] is not None for r in nearest):
                    hits = sorted(((int(r["file_id"]), float(r["distance"])) for r in nearest),
                                  key=lambda hit: (hit[1], hit[0]))
                    if len(hits) <= limit or hits[limit - 1][1] != hits[limit][1]:
                        return hits[:limit]

            if limit is not None:
                params.append(int(limit))
            rows = conn.execute(
                f"""
                SELECT v.file_id, vec_distance_cosine(v.embedding, ?) AS distance
                FROM {table} AS v
                JOIN files AS f ON f.id = v.file_id
                {where_sql}
                ORDER BY distance IS NULL ASC, distance ASC, v.file_id ASC
                {limit_sql}
                """,
                [blob, *params],
            ).fetchall()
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

    def enqueue_missing_passages(self, extensions: set[str], *, retry: bool = False) -> int:
        """Upgrade completed documents without re-embedding their existing file vectors."""
        with self.write_tx() as conn:
            rows = conn.execute("""
                SELECT f.id, f.mtime_ns FROM files f
                LEFT JOIN ai_tasks t ON t.file_id=f.id AND t.task_type='text_passage'
                WHERE f.index_state='indexed' AND f.ext IN (SELECT value FROM json_each(?))
                  AND (t.id IS NULL OR (? AND t.status IN ('failed','skipped')))
                  AND f.id IN (SELECT file_id FROM vec_text_embeddings)
                  AND (SELECT length(content) FROM indexed_files WHERE rowid=f.id) > 384
            """, (json.dumps(sorted(extensions)), retry)).fetchall()
            return sum(self.enqueue_ai_task(file_id=r["id"], task_type="text_passage",
                                            file_mtime_ns=r["mtime_ns"], connection=conn) for r in rows)

    def passage_embedding(self, digest: bytes) -> bytes | None:
        with self.read_conn() as conn:
            row = conn.execute("SELECT embedding FROM passage_vectors WHERE digest=?", (digest,)).fetchone()
            return row[0] if row else None

    def save_passage(self, conn, task, window, digest: bytes, vector) -> None:
        start, end, resume = window
        embedding = vector if isinstance(vector, bytes) else self._serialize_vec(vector)
        conn.execute("INSERT OR IGNORE INTO passage_vectors(digest, embedding) VALUES (?,?)",
                     (digest, embedding))
        conn.execute("""
            INSERT INTO text_passages(file_id, task_id, ordinal, start_char, end_char, resume_at, digest)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (task["file_id"], task["id"], task["ordinal"], start, end, resume, digest))
        if resume is not None:
            # Rotate across documents so a large book cannot monopolize the passage queue.
            conn.execute("UPDATE ai_tasks SET priority=priority+1 WHERE id=?", (task["id"],))

    def search_passages(self, query_vec, *, filters: dict[str, Any], limit: int) -> list[sqlite3.Row]:
        where, params = self._embedding_scope(filters)
        # Score each eligible distinct passage once. Collapse to one hit per document
        # before limiting, so duplicate passages cannot crowd out other files.
        with self.read_conn() as conn:
            blob = self._serialize_vec(query_vec)
            k = max(32, limit * 2)
            while 0 < limit and k <= 4096:
                # Expand until enough distinct in-scope files survive. A tie at
                # the frontier can change both file order and passage ordinal.
                try:
                    rows = conn.execute(f"""
                        WITH nearest AS MATERIALIZED (
                            SELECT rowid AS vid, distance FROM vec_passages
                            WHERE embedding MATCH ? AND k=? ORDER BY distance
                        ), ranked AS (
                            SELECT p.file_id, p.task_id, p.ordinal, n.distance,
                                   row_number() OVER (PARTITION BY p.file_id ORDER BY n.distance, p.ordinal) pos
                            FROM nearest n CROSS JOIN passage_vectors v ON v.id=n.vid
                            JOIN text_passages p ON p.digest=v.digest
                            JOIN files f ON f.id=p.file_id {where}
                        ), frontier AS (
                            SELECT count(*) AS found, max(distance) AS edge FROM nearest
                        )
                        SELECT file_id, task_id, ordinal, distance, found, edge
                        FROM frontier LEFT JOIN ranked ON pos=1 ORDER BY distance, file_id LIMIT ?
                    """, [blob, k, *params, limit]).fetchall()
                except sqlite3.OperationalError:
                    break
                if rows[0]["file_id"] is None:
                    rows_found = rows[0]["found"]
                    if rows_found < k:
                        return []
                elif rows[0]["distance"] is None:
                    break
                elif rows[0]["found"] < k or (len(rows) == limit and rows[-1]["distance"] < rows[0]["edge"]):
                    return rows
                k *= 2

            return conn.execute(f"""
                WITH eligible AS MATERIALIZED (
                    SELECT file_id, task_id, ordinal, digest FROM text_passages
                    WHERE file_id IN (SELECT f.id FROM files f {where})
                ), scores AS MATERIALIZED (
                    SELECT digest, vec_distance_cosine(embedding, ?) AS distance
                    FROM passage_vectors WHERE id IN (
                        SELECT id FROM passage_vectors WHERE digest IN (SELECT digest FROM eligible)
                    )
                ), ranked AS (
                    SELECT file_id, task_id, ordinal, distance,
                           row_number() OVER (PARTITION BY file_id ORDER BY distance, ordinal) AS pos
                    FROM eligible JOIN scores USING(digest) WHERE distance IS NOT NULL
                )
                SELECT file_id, task_id, ordinal, distance FROM ranked
                WHERE pos=1 ORDER BY distance, file_id LIMIT ?
            """, [*params, self._serialize_vec(query_vec), limit]).fetchall()

    def passage_excerpts(self, hits: list[tuple[int, int, int]]) -> dict[int, str]:
        if not hits:
            return {}
        with self.read_conn() as conn:
            rows = conn.execute("""
                SELECT p.file_id, substr(indexed_files.content, p.start_char+1, p.end_char-p.start_char)
                FROM json_each(?) j
                JOIN text_passages p ON p.file_id=json_extract(j.value,'$[0]')
                  AND p.task_id=json_extract(j.value,'$[1]') AND p.ordinal=json_extract(j.value,'$[2]')
                JOIN indexed_files ON indexed_files.rowid=p.file_id
            """, (json.dumps(hits),))
            return {r[0]: r[1] for r in rows}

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
                "SELECT content FROM indexed_files WHERE rowid = ?",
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

            if combined == existing_content:
                return True
            if self.vec_available:
                conn.execute("DELETE FROM vec_text_embeddings WHERE file_id = ?", (file_id,))
            conn.execute("DELETE FROM ai_tasks WHERE file_id=? AND task_type IN ('text_embed','text_passage')", (file_id,))
            conn.execute("DELETE FROM indexed_files WHERE rowid = ?", (int(file_id),))
            conn.execute(
                "INSERT INTO indexed_files(rowid, filename, content, path) VALUES (?, ?, ?, ?)",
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

    def claim_pending_ai_tasks(self, limit: int = 4, *, task_order: tuple[str, ...] = ()) -> list[dict[str, Any]]:
        now = utc_now_iso()
        claim_id = uuid.uuid4().hex
        with self.write_tx() as conn:
            # The single worker rotates families. Keep priority/FIFO within each family
            # and avoid sorting the full pending queue for each claim.
            sql = """
                SELECT t.id, t.file_id, t.task_type, t.file_mtime_ns, t.file_revision, t.attempts,
                       f.path, f.filename, f.ext, f.size, f.mtime_ns AS current_mtime_ns,
                       f.disk_identity, f.change_stamp,
                       CASE WHEN t.task_type = 'text_embed' THEN
                           (SELECT content FROM indexed_files WHERE rowid = f.id)
                       END AS fts_content
                FROM ai_tasks AS t
                JOIN files AS f ON f.id = t.file_id
                WHERE t.status = 'pending' AND t.file_revision = f.revision AND t.file_mtime_ns = f.mtime_ns
                {family}
                ORDER BY t.priority ASC, t.id ASC
                LIMIT ?
                """
            for family in task_order or (None,):
                clause = "AND t.task_type = ?" if family else ""
                params = (family, int(limit) if family in ("text_embed", "text_passage") else 1) if family else (int(limit),)
                rows = conn.execute(sql.format(family=clause), params).fetchall()
                if rows:
                    break
            else:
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
            tasks = [{**dict(r), "claim_id": claim_id} for r in rows]
            for task in tasks:
                if task["task_type"] == "text_passage":
                    last = conn.execute("""
                        SELECT ordinal, resume_at FROM text_passages
                        WHERE file_id=? AND task_id=? ORDER BY ordinal DESC LIMIT 1
                    """, (task["file_id"], task["id"])).fetchone()
                    task["ordinal"] = last[0] + 1 if last else 1
                    task["resume_at"] = last[1] if last else 0
                    if task["resume_at"] is not None:
                        # One lookahead character distinguishes a full window from EOF.
                        task["fts_content"] = conn.execute(
                            "SELECT substr(content, ?, 4001) FROM indexed_files WHERE rowid=?",
                            (task["resume_at"] + 1, task["file_id"]),
                        ).fetchone()[0]
                        if len(task["fts_content"]) == 4001 and task["fts_content"][0].isspace():
                            # A long whitespace run can hide the next token beyond the lookahead.
                            task["fts_content"] = conn.execute(
                                "SELECT substr(content, ?) FROM indexed_files WHERE rowid=?",
                                (task["resume_at"] + 1, task["file_id"]),
                            ).fetchone()[0]
            return tasks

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
        content_expr = "(SELECT content FROM indexed_files WHERE rowid=f.id)" if include_content else "''"
        with self.read_conn() as conn:
            rows = conn.execute(
                f"""
                SELECT f.*, {content_expr} AS fts_content
                FROM files AS f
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
