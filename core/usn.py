"""Read an existing local NTFS journal. Never enable, resize or reset it."""
from __future__ import annotations

import ctypes
import json
import os
import struct
import stat
from contextlib import contextmanager
from dataclasses import dataclass

from core.path_utils import checked_path, is_subpath, path_key, to_os_path

QUERY_JOURNAL = 0x000900F4
READ_JOURNAL = 0x000900BB
DIRECTORY = 0x10
# Creation, deletion, either side of a rename, security or reparse changes.
DATA_OR_LINK = 0x7 | 0x10000 | 0x80000000
TOPOLOGY = 0x100 | 0x200 | 0x1000 | 0x2000 | 0x800 | 0x100000


class Rescan(ValueError):
    """Continuity or the mapping from journal IDs to authorized paths was lost."""


@dataclass(frozen=True)
class Position:
    journal: int
    first: int
    end: int


@contextmanager
def volume(root):
    from ctypes import wintypes as w

    drive = os.path.splitdrive(root)[0]
    if (os.name != "nt" or len(drive) != 2 or drive[1] != ":"
            or not drive[0].isascii() or not drive[0].isalpha()):
        raise Rescan("unsupported_volume")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    fs = ctypes.create_unicode_buffer(32)
    if not kernel.GetVolumeInformationW(drive + "\\", None, 0, None, None, None, fs, len(fs)):
        raise ctypes.WinError(ctypes.get_last_error())
    if fs.value != "NTFS":
        raise Rescan("unsupported_volume")
    create = kernel.CreateFileW
    create.argtypes = [w.LPCWSTR, w.DWORD, w.DWORD, w.LPVOID, w.DWORD, w.DWORD, w.HANDLE]
    create.restype = w.HANDLE
    handle = create("\\\\.\\" + drive, 0x80000000, 7, None, 3, 0, None)
    if handle == w.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    kernel.CloseHandle.argtypes = [w.HANDLE]
    control = kernel.DeviceIoControl
    control.argtypes = [w.HANDLE, w.DWORD, w.LPVOID, w.DWORD, w.LPVOID, w.DWORD,
                        ctypes.POINTER(w.DWORD), w.LPVOID]
    buf = ctypes.create_string_buffer(256 * 1024)

    def read(code, data=b""):
        size = w.DWORD()
        if not control(handle, code, data or None, len(data), buf, len(buf), ctypes.byref(size), None):
            raise ctypes.WinError(ctypes.get_last_error())
        return buf.raw[:size.value]

    try:
        yield read
    finally:
        kernel.CloseHandle(handle)


def position(read):
    raw = read(QUERY_JOURNAL)
    if len(raw) < 56:
        raise Rescan("short_header")
    journal, first, end, lowest = struct.unpack_from("<Qqqq", raw)
    return Position(journal, max(first, lowest), end)


def records(read, start, limit, cancelled):
    """Read USN_RECORD_V2 up to the pre-scan boundary, even on a busy volume."""
    if type(start) is not int or not limit.first <= start <= limit.end:
        raise Rescan("expired")
    cursor = start
    while cursor < limit.end:
        if cancelled():
            raise Rescan("cancelled")
        data = read(READ_JOURNAL, struct.pack("<qIIQQQ", cursor, 0xffffffff, 0, 0, 0, limit.journal))
        if len(data) < 8:
            raise Rescan("short_read")
        following, = struct.unpack_from("<q", data)
        if following <= cursor:
            raise Rescan("stalled")
        offset = 8
        while offset < len(data):
            if len(data) - offset < 60:
                raise Rescan("short_record")
            length, major, _, ref, parent, usn = struct.unpack_from("<IHHQQq", data, offset)
            if major != 2 or length < 60 or length % 8 or offset + length > len(data):
                raise Rescan("record_format")
            if not cursor <= usn < following:
                raise Rescan("record_order")
            if usn >= limit.end:
                return
            reason, attrs, size, begin = struct.unpack_from("<I8xIHH", data, offset + 40)
            if not size or size % 2 or begin < 60 or begin + size > length:
                raise Rescan("invalid_name")
            yield ref, parent, reason, attrs, data[offset + begin:offset + begin + size]
            offset += length
        cursor = following


def profile(config, root):
    st = os.stat(to_os_path(checked_path(root)))
    return [1, st.st_dev, st.st_ino, config.max_parse_size_bytes, config.max_extracted_chars,
            sorted(config.ignore_dirs), sorted(config.ignore_file_patterns), sorted(config.excluded_roots())]


def changes(read, checkpoint, boundary, root, config, cancelled, db):
    if checkpoint["journal"] != boundary.journal:
        raise Rescan("journal_reset")
    directories = checkpoint["dirs"]
    paths = {}
    changed_ids = set()
    scopes = {}
    for ref, parent, reason, attrs, raw_name in records(read, checkpoint["cursor"], boundary, cancelled):
        parent_path = directories.get(str(parent))
        if parent_path and attrs & 0x400:  # FILE_ATTRIBUTE_REPARSE_POINT
            raise Rescan("reparse_change")
        if attrs & DIRECTORY or str(ref) in directories:
            if not reason & TOPOLOGY or not (parent_path or str(ref) in directories):
                continue
            if reason & (0x800 | 0x100000) or directories.get(str(ref)) == root:
                raise Rescan("directory_security_or_root")
            old = directories.get(str(ref))
            if old:
                if not is_subpath(old, root):
                    raise Rescan("invalid_directory")
                scopes[path_key(old)] = old
            if parent_path:
                name = raw_name.decode("utf-16-le")
                if name in (".", "..") or any(c in name for c in "/\\:\0"):
                    raise Rescan("invalid_name")
                path = os.path.join(parent_path, name)
                if not is_subpath(path, root):
                    raise Rescan("invalid_parent")
                if not config.should_ignore_dir(path):
                    scopes[path_key(path)] = path
            continue
        # Hard links can be written through a name outside this root.
        if reason & DATA_OR_LINK:
            changed_ids.add(ref)
            if len(changed_ids) > 100_000:
                raise Rescan("large_backlog")
        if not parent_path:
            continue
        name = raw_name.decode("utf-16-le")
        if name in (".", "..") or any(c in name for c in "/\\:\0"):
            raise Rescan("invalid_name")
        if config.should_ignore_file(name):
            continue
        path = os.path.join(parent_path, name)
        if not is_subpath(path, root):
            raise Rescan("invalid_parent")
        paths[path_key(path)] = path
    if cancelled():
        raise Rescan("cancelled")
    if changed_ids:
        with db.read_conn() as conn:
            rows = conn.execute("""
                SELECT path FROM files WHERE json_valid(disk_identity) AND
                  json_extract(disk_identity,'$[1]') IN (SELECT value FROM json_each(?))
            """, (json.dumps(list(changed_ids)),))
            for row in rows:
                if is_subpath(row[0], root):
                    paths.setdefault(path_key(row[0]), row[0])
    for path in checkpoint.get("retry", []):
        if not is_subpath(path, root):
            raise Rescan("invalid_retry")
        paths.setdefault(path_key(path), path)
    # Collapse nested changes. Rebuild the affected directory ID mappings
    # from disk, including children moved in from outside the watch root.
    def covered(path):
        while is_subpath(path, root):
            if path_key(path) in scopes:
                return True
            parent = os.path.dirname(path)
            if parent == path:
                break
            path = parent
        return False

    subtrees = {}
    if scopes:
        known = {path_key(path) for path in directories.values()}
        for key, path in scopes.items():
            if key == path_key(root):
                raise Rescan("root_changed")
            if covered(os.path.dirname(path)):
                continue
            parent = os.path.dirname(path)
            info = os.stat(to_os_path(checked_path(parent)))
            if directories.get(str(info.st_ino)) != parent:
                raise Rescan("parent_changed")
            target = config.authorize_path(path)
            try:
                info = os.lstat(to_os_path(target))
            except FileNotFoundError:
                if key not in known:
                    raise Rescan("unverified_deletion")
                subtrees[target] = False
            else:
                if not stat.S_ISDIR(info.st_mode):
                    raise Rescan("directory_replaced")
                subtrees[target] = True
        paths = {key: path for key, path in paths.items() if not covered(path)}
        checkpoint["dirs"] = {ref: path for ref, path in directories.items() if not covered(path)}
    # Check the parent again before allowing a missing file to remove an index row.
    for parent in set(map(os.path.dirname, paths.values())):
        if cancelled():
            raise Rescan("cancelled")
        st = os.stat(to_os_path(checked_path(parent)))
        if directories.get(str(st.st_ino)) != parent:
            raise Rescan("parent_changed")
    return list(paths.values()), subtrees


def prepare(db, config, root, incremental, cancelled):
    """Capture the high watermark BEFORE enumeration so concurrent writes replay."""
    try:
        signature = profile(config, root)
        with volume(root) as read:
            boundary = position(read)
            state = dict(profile=signature, journal=boundary.journal, cursor=boundary.end, dirs={})
            if not incremental:
                return state, None, "manual"
            with db.read_conn() as conn:
                row = conn.execute("SELECT state FROM usn_roots WHERE root=?", (path_key(root),)).fetchone()
            if not row:
                return state, None, "baseline"
            try:
                old = json.loads(row[0])
                if old["profile"] != signature or old["dirs"].get(str(signature[2])) != root:
                    return state, None, "scope_changed"
                paths, subtrees = changes(read, old, boundary, root, config, cancelled, db)
                state["dirs"] = old["dirs"]
                state["subtrees"] = subtrees
                return state, paths, "journal"
            except Rescan as exc:
                return state, None, str(exc)
            except (OSError, ValueError, KeyError, AttributeError, TypeError):
                return state, None, "unreadable"
    except (OSError, ValueError):
        return None, None, "unavailable"


def commit(db, config, root, state):
    try:
        if state and (state["profile"] != profile(config, root)
                      or state["dirs"].get(str(state["profile"][2])) != root):
            state = None
    except (OSError, ValueError):
        state = None
    with db.write_tx() as conn:
        if state:
            conn.execute("INSERT OR REPLACE INTO usn_roots(root,state) VALUES(?,?)",
                         (path_key(root), json.dumps(state, ensure_ascii=False)))
        else:
            conn.execute("DELETE FROM usn_roots WHERE root=?", (path_key(root),))
