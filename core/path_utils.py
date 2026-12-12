from __future__ import annotations

import errno
import hashlib
import os
import re
import shutil
import stat
import subprocess
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable

_INVALID_FILENAME_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        "CONIN$", "CONOUT$",
        *(f"{prefix}{digit}" for prefix in ("COM", "LPT") for digit in "123456789¹²³"),
    }
)


def assert_no_nul_bytes(path: str | Path) -> str:
    raw = str(path)
    if "\x00" in raw:
        raise ValueError("Path contains NUL byte")
    return raw


def normalize_path(path: str | Path) -> str:
    """Return an absolute path without changing on-disk Unicode spelling."""
    raw = assert_no_nul_bytes(path)
    if os.name == "nt":
        raw = raw.replace("/", "\\")
        if raw.upper().startswith("\\\\?\\UNC\\"):
            raw = "\\\\" + raw[8:]
        elif raw.startswith("\\\\?\\"):
            raw = raw[4:]
    return os.path.abspath(os.path.normpath(raw))


def path_key(path: str | Path) -> str:
    """Return a canonical comparison key (case-folded on Windows)."""
    return os.path.normcase(normalize_path(path))


def to_os_path(path: str | Path) -> str:
    """Convert path to a Windows extended-length path when approaching MAX_PATH."""
    norm = normalize_path(path)
    if os.name != "nt":
        return norm
    if len(norm) >= 240 and not norm.startswith("\\\\?\\"):
        if norm.startswith("\\\\"):
            return "\\\\?\\UNC\\" + norm[2:]
        return "\\\\?\\" + norm
    return norm


def has_traversal_segment(raw_path: str | Path) -> bool:
    """Return True if raw_path contains '..' traversal segments."""
    raw = assert_no_nul_bytes(raw_path)
    parts = re.split(r"[\\/]+", raw)
    return ".." in parts


def validate_safe_target_path(raw_path: str | Path) -> str:
    return validate_local_path(raw_path)


def validate_local_path(raw_path: str | Path) -> str:
    """Validate the Windows namespace before touching any filesystem path."""
    raw = assert_no_nul_bytes(raw_path)
    if has_traversal_segment(raw_path):
        raise ValueError(f"Path traversal ('..') is not allowed in target path: {raw_path}")
    if os.name != "nt":
        return normalize_path(raw)

    raw = raw.replace("/", "\\")
    if raw.startswith("\\\\?\\") and re.match(r"^[A-Za-z]:\\", raw[4:]):
        raw = raw[4:]
    if raw.startswith("\\\\"):
        raise ValueError("Network and device paths are not allowed")
    drive, tail = os.path.splitdrive(raw)
    if drive and (not re.fullmatch(r"[A-Za-z]:", drive) or not tail.startswith("\\")):
        raise ValueError("Drive-relative paths are not allowed")
    for component in tail.split("\\"):
        if component in ("", "."):
            continue
        if (component.endswith((" ", ".")) or _INVALID_FILENAME_CHARS_RE.search(component)
                or component.split(".", 1)[0].rstrip().upper() in _WINDOWS_RESERVED_NAMES):
            raise ValueError(f"Invalid Windows path component: {component}")
    norm = normalize_path(raw)
    import ctypes

    root = os.path.splitdrive(norm)[0] + "\\"
    if ctypes.windll.kernel32.GetDriveTypeW(ctypes.c_wchar_p(root)) == 4:
        raise ValueError("Network drives are not allowed")
    return norm


def checked_path(path: str | Path) -> str:
    """Accept ordinary paths only, including when the final component does not exist yet."""
    norm = validate_local_path(path)
    for parent in reversed(Path(norm).parents):
        _reject_link(parent)
    _reject_link(norm)
    if os.name == "nt":
        parent = os.path.dirname(norm)
        base = os.path.basename(norm)
        if parent and base:
            real_parent = validate_local_path(os.path.realpath(to_os_path(parent)))
            norm = normalize_path(os.path.join(real_parent, base))
        else:
            norm = validate_local_path(os.path.realpath(to_os_path(norm)))
    return norm


def _reject_link(path: str | Path) -> None:
    try:
        info = os.lstat(to_os_path(path))
    except FileNotFoundError:
        return
    if (stat.S_ISLNK(info.st_mode) or
            getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError(f"Links and reparse points are not allowed: {path}")


def file_identity(path: str | Path) -> tuple[int, int, int, int]:
    info = os.lstat(to_os_path(checked_path(path)))
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Expected an ordinary file: {path}")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def is_local_file(path: str | None) -> bool:
    if not path:
        return False
    try:
        file_identity(path)
        return True
    except (OSError, ValueError):
        return False


def is_subpath(child: str | Path, parent: str | Path) -> bool:
    """Return True if child equals parent or is strictly inside parent."""
    c_key = path_key(child)
    p_key = path_key(parent)
    if c_key == p_key:
        return True
    p_prefix = p_key if p_key.endswith(os.sep) else p_key + os.sep
    return c_key.startswith(p_prefix)


def ensure_parent_dir(dst_path: str | Path) -> list[str]:
    """Ensure parent directory of dst_path exists; return newly created dirs shallow-to-deep."""
    norm_dst = normalize_path(dst_path)
    parent = os.path.dirname(norm_dst)
    if not parent:
        return []

    missing_dirs: list[str] = []
    curr = parent
    while curr:
        if os.path.exists(to_os_path(curr)):
            break
        missing_dirs.append(curr)
        next_parent = os.path.dirname(curr)
        if next_parent == curr:
            break
        curr = next_parent

    missing_dirs.reverse()
    created = []
    for directory in missing_dirs:
        try:
            os.mkdir(to_os_path(checked_path(directory)))
            created.append(directory)
        except FileExistsError:
            if not os.path.isdir(to_os_path(checked_path(directory))):
                raise
    return created


def unique_candidate_path(
    dst_path: str | Path,
    reserved_keys: Iterable[str] | None = None,
) -> str:
    """Generate a non-conflicting path by appending _1, _2, ... before the extension."""
    norm = normalize_path(dst_path)
    reserved = set(reserved_keys) if reserved_keys is not None else set()

    if not os.path.lexists(to_os_path(norm)) and path_key(norm) not in reserved:
        return norm

    parent = os.path.dirname(norm)
    filename = os.path.basename(norm)
    stem, ext = os.path.splitext(filename)

    idx = 1
    while True:
        candidate = os.path.join(parent, f"{stem}_{idx}{ext}")
        if not os.path.lexists(to_os_path(candidate)) and path_key(candidate) not in reserved:
            return candidate
        idx += 1


def sanitize_filename_part(value: str, fallback: str = "unknown") -> str:
    """Sanitize a string so it is safe to embed inside a Windows filename or folder segment."""
    cleaned = _INVALID_FILENAME_CHARS_RE.sub("_", value).strip(" .")
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned or cleaned in (".", ".."):
        return fallback
    base_name = cleaned.split(".", 1)[0].rstrip().upper()
    if base_name in _WINDOWS_RESERVED_NAMES:
        cleaned = f"_{cleaned}"
    return cleaned


def change_stamp(path: str, st) -> str:
    """NTFS ChangeTime tracks writes even when LastWriteTime is restored."""
    if os.name != "nt":
        return str(st.st_ctime_ns)
    import ctypes
    import msvcrt
    from ctypes import wintypes

    with open(to_os_path(path), "rb") as stream:
        handle = wintypes.HANDLE(msvcrt.get_osfhandle(stream.fileno()))
        basic = (ctypes.c_longlong * 5)()
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        if not kernel.GetFileInformationByHandleEx(handle, 0, basic, ctypes.sizeof(basic)):
            raise ctypes.WinError(ctypes.get_last_error())
        return str(basic[3])


def file_digest(path: str | Path, expected: tuple) -> str:
    with open(to_os_path(checked_path(path)), "rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if file_identity(path) != expected:
        raise OSError(f"File changed while hashing: {path}")
    return digest


def _rename_windows_handle(source, destination: str) -> None:
    import ctypes
    import msvcrt
    from ctypes import wintypes

    class RenameInfo(ctypes.Structure):
        _fields_ = [("flags", wintypes.DWORD), ("root", wintypes.HANDLE),
                    ("length", wintypes.DWORD), ("name", wintypes.WCHAR)]

    name = destination.encode("utf-16-le")
    buffer = ctypes.create_string_buffer(ctypes.sizeof(RenameInfo) + len(name))
    info = RenameInfo.from_buffer(buffer)
    info.length = len(name)
    ctypes.memmove(ctypes.addressof(buffer) + RenameInfo.name.offset, name, len(name))
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = wintypes.HANDLE(msvcrt.get_osfhandle(source.fileno()))
    if not kernel.SetFileInformationByHandle(handle, 3, buffer, len(buffer)):
        raise ctypes.WinError(ctypes.get_last_error())


def _verify_open_source(source, initial: tuple, digest: str | None) -> None:
    st = os.fstat(source.fileno())
    if (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns) != initial:
        raise OSError("Move source identity changed")
    if digest and hashlib.file_digest(source, "sha256").hexdigest() != digest:
        raise OSError("Move source contents changed since preview")


@contextmanager
def retained_copy(retained: tuple[str, tuple] | None, digest: str | None):
    """Hold a read-only, non-write-sharing Windows handle through duplicate removal."""
    if not retained:
        yield
        return
    path, expected = retained
    with _move_source(to_os_path(checked_path(path)), read_only=True) as (stream, _):
        _verify_open_source(stream, expected, digest)
        yield


def safe_move_file(
    src_path: str | Path, dst_path: str | Path, *, on_staged=None,
    expected: tuple | None = None, digest: str | None = None, before_publish=None,
) -> tuple:
    """Move a file safely across same-volume or cross-volume boundaries without partial duplicates."""
    src_norm = checked_path(src_path)
    dst_norm = checked_path(dst_path)
    src_os = to_os_path(src_norm)
    dst_os = to_os_path(dst_norm)

    initial = file_identity(src_norm)
    if expected is not None and initial != expected:
        raise OSError(f"Source changed before move: {src_norm}")
    is_case_rename = path_key(src_norm) == path_key(dst_norm) and src_norm != dst_norm
    if not is_case_rename and os.path.lexists(dst_os):
        raise FileExistsError(f"Destination already exists: {dst_norm}")

    try:
        if os.name == "nt" and expected is not None:
            with _move_source(src_os) as (source, _):
                _verify_open_source(source, initial, digest)
                if before_publish:
                    before_publish()
                _rename_windows_handle(source, dst_os)
        else:
            if digest and file_digest(src_norm, initial) != digest:
                raise OSError("Move source contents changed")
            if before_publish:
                before_publish()
            _publish_file(src_os, dst_os)
        if file_identity(dst_norm) != initial:
            raise OSError("Unexpected identity after move")
        return initial
    except OSError as exc:
        if exc.errno != errno.EXDEV and getattr(exc, "winerror", None) != 17:
            raise

    # Stage data on the destination volume and verify it against the pinned source.
    dst_parent = os.path.dirname(dst_norm)
    staging_norm = os.path.join(dst_parent, f".lfa_tmp_{uuid.uuid4().hex}")
    staging_os = to_os_path(staging_norm)

    published = None
    fd = os.open(staging_os, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    try:
        shutil.copy2(src_os, staging_os)
        with _move_source(src_os) as (source, delete_source):
            source_stat = os.fstat(source.fileno())
            current = (source_stat.st_dev, source_stat.st_ino, source_stat.st_size, source_stat.st_mtime_ns)
            if current != initial or file_identity(src_norm) != initial:
                raise OSError(f"Source changed during cross-volume move: {src_norm}")
            with open(staging_os, "rb+") as staged:
                actual = hashlib.file_digest(source, "sha256").hexdigest()
                if (digest and actual != digest) or hashlib.file_digest(staged, "sha256").hexdigest() != actual:
                    raise OSError(f"Cross-volume copy integrity check failed: {src_norm}")
                os.fsync(staged.fileno())
            checked_path(dst_norm)
            published = file_identity(staging_norm)
            if on_staged is not None:
                on_staged(staging_norm, published)
            if before_publish:
                before_publish()
            if os.name == "nt":
                with _move_source(staging_os) as (stage, _):
                    _verify_open_source(stage, published, actual)
                    _rename_windows_handle(stage, dst_os)
            else:
                _publish_file(staging_os, dst_os)
            if file_identity(dst_norm) != published:
                raise OSError("Unexpected identity after cross-volume publish")
            try:
                if file_identity(src_norm) != initial:
                    raise OSError(f"Source changed before removal: {src_norm}")
                delete_source()
            except OSError:
                if file_identity(dst_norm) == published:
                    Path(dst_os).unlink()
                raise
            return published
    finally:
        if published is None or (os.path.lexists(staging_os) and file_identity(staging_norm) == published):
            Path(staging_os).unlink(missing_ok=True)


def _publish_file(src: str, dst: str) -> None:
    if os.name == "nt":
        os.rename(src, dst)
        return
    os.link(src, dst, follow_symlinks=False)
    try:
        os.unlink(src)
    except OSError:
        if os.path.samestat(os.lstat(src), os.lstat(dst)):
            os.unlink(dst)
        raise


@contextmanager
def _move_source(path: str, *, read_only: bool = False):
    if os.name != "nt":
        with open(path, "rb") as source:
            yield source, lambda: Path(path).unlink()
        return

    import ctypes
    import msvcrt
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    create.restype = wintypes.HANDLE
    # GENERIC_READ | DELETE, share read only, OPEN_EXISTING, OPEN_REPARSE_POINT.
    handle = create(path, 0x80000000 if read_only else 0x80010000, 1, None, 3, 0x00200000, None)
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except OSError:
        kernel.CloseHandle(wintypes.HANDLE(handle))
        raise

    with os.fdopen(fd, "rb") as source:
        yield source, lambda: _delete_windows_move_source(kernel, handle)


def _delete_windows_move_source(kernel, handle: int) -> None:
    import ctypes
    from ctypes import wintypes

    # FILE_DISPOSITION_INFO contains a single BOOLEAN. The open handle owns deletion.
    delete = ctypes.c_ubyte(1)
    if not kernel.SetFileInformationByHandle(wintypes.HANDLE(handle), 4, ctypes.byref(delete), ctypes.sizeof(delete)):
        raise ctypes.WinError(ctypes.get_last_error())


def open_with_default_app(path: str | Path) -> None:
    """Open a local file or directory using the OS default application."""
    os_path = to_os_path(path)
    if os.name == "nt":
        os.startfile(os_path)  # type: ignore[attr-defined]
    else:
        subprocess.Popen(["xdg-open", os_path])


def reveal_in_explorer(path: str | Path) -> None:
    """Open Windows Explorer and select the specified file."""
    norm = normalize_path(path)
    if os.name == "nt":
        subprocess.Popen(["explorer", "/select,", norm])
    else:
        subprocess.Popen(["xdg-open", os.path.dirname(norm)])
