from __future__ import annotations

import fnmatch
import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from core.path_utils import checked_path, is_local_file, is_subpath, normalize_path, path_key, to_os_path
from core.paths import is_frozen, runtime_path, runtime_root

CONFIG_LOCK = threading.RLock()

DEFAULT_IGNORE_DIRS: list[str] = [
    ".git",
    "node_modules",
    "AppData",
    "$RECYCLE.BIN",
    "System Volume Information",
    "__pycache__",
    ".pytest_cache",
    ".venv",
    ".idea",
    ".vscode",
]

DEFAULT_IGNORE_FILE_PATTERNS: list[str] = [
    "~$*",
    "*.tmp",
    "*.part",
    "*.crdownload",
    "desktop.ini",
    "Thumbs.db",
]


class AppConfig(BaseModel):
    """Runtime configuration for the offline local file assistant."""

    data_dir: str = "./data"
    db_path: str | None = None
    quarantine_dir: str | None = None
    watch_dirs: list[str] = Field(default_factory=list)
    archive_dirs: list[str] = Field(default_factory=list)
    ignore_dirs: list[str] = Field(default_factory=lambda: list(DEFAULT_IGNORE_DIRS))
    ignore_file_patterns: list[str] = Field(
        default_factory=lambda: list(DEFAULT_IGNORE_FILE_PATTERNS)
    )
    max_parse_size_bytes: int = 20 * 1024 * 1024
    max_extracted_chars: int = 200_000
    sqlite_busy_timeout_ms: int = 10_000
    watchdog_debounce_seconds: float = 0.25
    enable_watchdog: bool = True
    hotkey: str = "Alt+Space"
    theme: Literal["light", "dark"] = "light"
    saved_rules: list[dict[str, Any]] = Field(default_factory=list)

    # Phase 3: Idle Scheduler & Resource Control
    scheduler_enabled: bool = True
    scheduler_mode: Literal["eco", "balanced", "fast"] = "balanced"
    scheduler_cpu_threshold_percent: float = 60.0
    scheduler_batch_size: int = 4
    scheduler_idle_sleep_seconds: float = 2.0
    do_not_disturb: bool = False

    # Phase 3: Offline OCR & ONNX Embeddings (no PyTorch, local paths only)
    models_dir: str = "./models"
    ocr_enabled: bool = True
    ocr_det_model_path: str | None = None
    ocr_rec_model_path: str | None = None
    ocr_cls_model_path: str | None = None
    text_embedding_model_path: str | None = None
    text_embedding_tokenizer_path: str | None = None
    text_embedding_dim: int = 512
    clip_text_model_path: str | None = None
    clip_image_model_path: str | None = None
    clip_tokenizer_path: str | None = None
    clip_embedding_dim: int = 512
    # Minimum cosine similarity for vector-only candidates, tuned separately per encoder.
    text_min_similarity: float = Field(default=0.35, ge=-1, le=1)
    clip_min_similarity: float = Field(default=0.40, ge=-1, le=1)
    embedder_idle_unload_seconds: int = 180

    # Phase 3: On-Demand Local LLM (llama-server subprocess)
    llama_server_bin: str | None = None
    llm_model_path: str | None = None
    llm_port: int = 18766
    llm_ctx_size: int = 4096
    llm_gpu_layers: int = 99
    llm_idle_timeout_seconds: int = 180
    llm_startup_timeout_seconds: int = 45

    @property
    def resolved_data_dir(self) -> str:
        return str(runtime_path("data", self.data_dir))

    @property
    def resolved_db_path(self) -> str:
        if self.db_path:
            return str(runtime_path("data", self.db_path))
        return normalize_path(os.path.join(self.resolved_data_dir, "assistant.db"))

    @property
    def resolved_quarantine_dir(self) -> str:
        if self.quarantine_dir:
            return str(runtime_path("data", self.quarantine_dir))
        return normalize_path(os.path.join(self.resolved_data_dir, "quarantine"))

    @property
    def resolved_models_dir(self) -> str:
        return str(runtime_path("models", self.models_dir))

    def model_path(self, field: str, *, portable_root: Path | None = None) -> str | None:
        value = getattr(self, field)
        if not value:
            return None
        if field == "llama_server_bin":
            return str(runtime_path("bin", value, portable_root=portable_root))
        raw = Path(value)
        if not raw.is_absolute() and not raw.anchor and (not raw.parts or raw.parts[0].casefold() != "models"):
            candidate = runtime_path("models", self.models_dir, portable_root=portable_root) / raw
            return str(runtime_path("models", candidate, portable_root=portable_root))
        return str(runtime_path("models", value, portable_root=portable_root))

    def local_model_file(self, field: str) -> str | None:
        try:
            path = self.model_path(field)
            return path if is_local_file(path) else None
        except (ValueError, OSError):
            return None

    @property
    def resolved_watch_dirs(self) -> list[str]:
        seen: set[str] = set()
        result: list[str] = []
        for raw in self.watch_dirs:
            norm = checked_path(raw)
            key = path_key(norm)
            if key not in seen:
                seen.add(key)
                result.append(norm)
        return result

    @property
    def resolved_archive_dirs(self) -> list[str]:
        seen: set[str] = set()
        result: list[str] = []
        for raw in self.archive_dirs:
            norm = checked_path(raw)
            key = path_key(norm)
            if key not in seen:
                seen.add(key)
                result.append(norm)
        return result

    def authorized_roots(self, *, archive: bool = True) -> list[str]:
        seen: set[str] = set()
        result: list[str] = []
        candidates = list(self.resolved_watch_dirs)
        if archive:
            candidates.extend(self.resolved_archive_dirs)
        for norm in candidates:
            key = path_key(norm)
            if key not in seen:
                seen.add(key)
                result.append(norm)
        return result

    def excluded_roots(self) -> list[str]:
        seen: set[str] = set()
        result: list[str] = []
        candidates = list(self._internal_protected_dirs())
        if os.name == "nt":
            for key in ("SystemRoot", "ProgramFiles", "ProgramFiles(x86)", "ProgramData"):
                val = os.environ.get(key)
                if val:
                    candidates.append(normalize_path(val))
        for raw in candidates:
            norm = normalize_path(raw)
            pk = path_key(norm)
            if pk not in seen:
                seen.add(pk)
                result.append(norm)
        return result

    def deduplicated_watch_dirs(self) -> list[str]:
        """Return resolved watch directories with nested child directories pruned."""
        roots = self.resolved_watch_dirs
        ordered = sorted(roots, key=lambda p: len(path_key(p)))
        kept: list[str] = []
        for root in ordered:
            if any(is_subpath(root, parent) for parent in kept):
                continue
            kept.append(root)
        return kept

    def _authorized_path_and_roots(self, path: str | Path, archive: bool) -> tuple[str, list[str]]:
        norm = checked_path(path)
        roots = self.authorized_roots(archive=archive)
        if (self.is_protected_internal_path(norm) or self.is_system_path(norm)
                or not any(is_subpath(norm, root) for root in roots)):
            raise ValueError(f"Path is outside authorized directories or in a protected internal directory: {norm}")
        return norm, roots

    def authorize_path(self, path: str | Path, *, archive: bool = False) -> str:
        return self._authorized_path_and_roots(path, archive)[0]

    def authorize_file(self, path: str | Path, *, archive: bool = False) -> str:
        norm, roots = self._authorized_path_and_roots(path, archive)
        if (self.has_ignored_ancestor(norm, roots)
                or self.should_ignore_file(os.path.basename(norm))):
            raise ValueError(f"File excluded by current settings: {norm}")
        return norm

    def is_authorized_path(self, path: str | Path, *, archive: bool = False) -> bool:
        try:
            self.authorize_path(path, archive=archive)
            return True
        except (ValueError, OSError):
            return False

    @staticmethod
    def is_system_path(path: str) -> bool:
        return os.name == "nt" and any(
            is_subpath(path, os.environ[key])
            for key in ("SystemRoot", "ProgramFiles", "ProgramFiles(x86)", "ProgramData")
            if os.environ.get(key)
        )

    def _internal_protected_dirs(self) -> list[str]:
        data_dir = self.resolved_data_dir
        return [
            data_dir,
            self.resolved_models_dir,
            *([self.resolved_quarantine_dir] if self.quarantine_dir else []),
            *([os.path.dirname(self.resolved_db_path)] if self.db_path else []),
            *([str(runtime_root())] if is_frozen() else []),
        ]

    def should_ignore_dir(self, dir_path: str | Path, dir_name: str | None = None) -> bool:
        """Check whether a directory should be excluded from scanning and watching."""
        norm_dir = normalize_path(dir_path)
        name = dir_name if dir_name is not None else os.path.basename(norm_dir)
        name_lower = name.lower()

        if self.is_system_path(norm_dir):
            return True

        for ignored in self.ignore_dirs:
            if name_lower == ignored.lower():
                return True

        for protected in self._internal_protected_dirs():
            if is_subpath(norm_dir, protected):
                return True

        return False

    def is_protected_internal_path(self, target_path: str | Path) -> bool:
        """Return True if target_path lies inside data_dir, quarantine_dir, or db directory."""
        norm = normalize_path(target_path)
        for protected in self._internal_protected_dirs():
            if is_subpath(norm, protected):
                return True
        return False

    def should_ignore_path_ancestors(
        self,
        target_path: str | Path,
        *,
        relative_to_roots: list[str] | None = None,
    ) -> bool:
        """Check whether target_path is protected or has ignored directory segments under watch roots."""
        norm = normalize_path(target_path)
        if self.is_protected_internal_path(norm):
            return True

        roots = relative_to_roots if relative_to_roots is not None else self.resolved_watch_dirs
        return self.has_ignored_ancestor(norm, roots)

    def has_ignored_ancestor(self, norm: str, roots: list[str]) -> bool:
        ignored_lower = {item.lower() for item in self.ignore_dirs}

        for root in sorted(roots, key=len):
            if is_subpath(norm, root):
                if os.path.basename(root).lower() in ignored_lower:
                    return True
                rel = os.path.relpath(norm, root)
                if rel == ".":
                    return False
                for segment in Path(rel).parts[:-1]:
                    if segment.lower() in ignored_lower:
                        return True
                # If target_path itself is a directory name in ignore_dirs, caller checks should_ignore_dir
                return False

        # Fallback when target_path is outside configured roots: check only basename's parent
        parent_name = os.path.basename(os.path.dirname(norm))
        return parent_name.lower() in ignored_lower

    def should_ignore_file(self, filename: str) -> bool:
        """Check whether a file name matches ignored temporary/system patterns."""
        lower_name = filename.lower()
        if lower_name.startswith(".lfa_tmp_"):
            return True
        for pattern in self.ignore_file_patterns:
            if fnmatch.fnmatch(lower_name, pattern.lower()):
                return True
        return False


def default_config_path(override: str | None = None) -> str:
    override = override or os.environ.get("LFA_CONFIG_PATH")
    if override:
        return str(runtime_path("data", override) if is_frozen() else checked_path(override))
    current = runtime_path("data") / "config.json"
    legacy = runtime_root() / "config.json"
    if not is_frozen() and legacy.is_file():
        if not current.exists():
            return str(legacy)
        old, new = load_config(legacy), load_config(current)
        if old.watch_dirs and not new.watch_dirs:
            return str(legacy)
        if old.watch_dirs and old.watch_dirs != new.watch_dirs:
            raise ValueError("Conflicting config.json and data/config.json. Set LFA_CONFIG_PATH to choose one.")
    return str(current)


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load AppConfig from a JSON file if provided and present; otherwise return defaults."""
    if path is None:
        return AppConfig()
    os_path = to_os_path(runtime_path("data", path) if is_frozen() else checked_path(path))
    if not os.path.exists(os_path):
        return AppConfig()
    with open(os_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return AppConfig.model_validate(data)


def save_config(config: AppConfig, path: str | Path) -> None:
    """Persist AppConfig to JSON."""
    with CONFIG_LOCK:
        os_path = to_os_path(runtime_path("data", path) if is_frozen() else checked_path(path))
        parent = os.path.dirname(os_path)
        os.makedirs(parent, exist_ok=True)
        fd, temp = tempfile.mkstemp(prefix=".lfa_tmp_config_", dir=parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(config.model_dump_json(indent=2))
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp, os_path)
        finally:
            Path(temp).unlink(missing_ok=True)
