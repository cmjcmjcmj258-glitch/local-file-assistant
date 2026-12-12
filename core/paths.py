"""Locate bundled assets and portable runtime state independently of cwd."""

import hashlib
import os
import sys
import threading
from contextlib import contextmanager
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DLL_LOCK = threading.Lock()


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def resource_path(*parts: str) -> Path:
    base = Path(sys._MEIPASS) if is_frozen() else PROJECT_ROOT
    return base.joinpath(*parts)


def runtime_root() -> Path:
    return Path(sys.executable).resolve().parent if is_frozen() else PROJECT_ROOT


def runtime_path(area: str, value: str | Path | None = None, *, portable_root: Path | None = None) -> Path:
    """Resolve a runtime path and confine frozen state to its portable subdirectory."""
    if area not in {"data", "logs", "models", "bin"}:
        raise ValueError(f"Unknown runtime directory: {area}")
    from core.path_utils import checked_path

    portable = is_frozen() or portable_root is not None
    root = portable_root or runtime_root()
    base = root / area
    if value is None:
        candidate = base
    else:
        raw = Path(value)
        if not portable or raw.is_absolute() or raw.anchor:
            candidate = root / raw
        elif raw.parts and raw.parts[0].casefold() == area:
            candidate = root / raw
        else:
            candidate = base / raw
    safe_base = Path(checked_path(base)) if portable else base
    resolved = Path(checked_path(candidate))
    if portable and not resolved.is_relative_to(safe_base):
        raise ValueError(f"Frozen runtime paths for {area} must be inside {safe_base}: {value}")
    return resolved


@contextmanager
def single_instance():
    """Use a kernel-owned mutex for a single Windows instance per installation."""
    if os.name != "nt":
        yield True
        return
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateMutexW
    create.argtypes = (wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR)
    create.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    identity = hashlib.sha256(os.path.normcase(str(runtime_root())).encode("utf-8")).hexdigest()
    handle = create(None, False, f"Local\\LocalFileAssistant-{identity}")
    error = ctypes.get_last_error()
    if not handle:
        raise ctypes.WinError(error)
    try:
        yield error != 183  # ERROR_ALREADY_EXISTS
    finally:
        kernel.CloseHandle(handle)


@contextmanager
def external_process_environment():
    """Keep bundled DLLs out of a separately installed executable's search path."""
    if os.name != "nt" or not is_frozen():
        yield None
        return
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.SetDllDirectoryW.argtypes = (wintypes.LPCWSTR,)
    bundle = resource_path().resolve()
    env = {key: value for key, value in os.environ.items() if not key.startswith("_PYI_")}
    env["PATH"] = os.pathsep.join(
        part for part in env.get("PATH", "").split(os.pathsep)
        if part and not Path(part.strip('"')).resolve().is_relative_to(bundle)
    )
    with _DLL_LOCK:
        previous = ctypes.create_unicode_buffer(32768)
        kernel.GetDllDirectoryW(len(previous), previous)
        if not kernel.SetDllDirectoryW(None):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            yield env
        finally:
            if not kernel.SetDllDirectoryW(previous.value or None):
                raise ctypes.WinError(ctypes.get_last_error())
