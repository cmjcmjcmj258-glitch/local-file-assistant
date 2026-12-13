from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from core.dedup import DedupProgress, DedupReport
from core.rules import ExecutionPlan, Rule, RulePlanProgress
from core.scanner import ScanProgress, ScanStats
from core.transaction import TxProgress


class ScanRequest(BaseModel):
    paths: list[str] | None = None
    background: bool = False


class ScanResponse(BaseModel):
    status: Literal["completed", "started", "already_running"]
    stats: ScanStats | None = None
    scan_id: int | None = None
    progress: ScanProgress | None = None
    message: str


class SearchHit(BaseModel):
    id: int
    path: str
    relative_path: str | None = None
    dir_path: str
    filename: str
    ext: str
    size: int
    mtime_ns: int
    index_state: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    snippet: str = ""
    passage_number: int | None = None
    passage_text: str | None = None
    match_sources: list[str] = Field(default_factory=list)
    rrf_score: float = 0.0
    summary: str | None = None
    tags: list[str] = Field(default_factory=list)


class SearchResponse(BaseModel):
    total_exact: bool = True
    query: str
    mode: Literal["fast", "semantic"] = "fast"
    degraded_reason: str | None = None
    total: int
    limit: int
    offset: int
    items: list[SearchHit] = Field(default_factory=list)


class FilePreviewResponse(BaseModel):
    id: int
    path: str
    relative_path: str
    filename: str
    ext: str
    size: int
    mtime_ns: int
    index_state: str
    preview_type: Literal["image", "pdf", "docx", "markdown", "text", "binary"]
    metadata: dict[str, Any] = Field(default_factory=dict)
    content_excerpt: str = ""
    thumbnail_url: str | None = None
    exists: bool = True
    summary: str | None = None
    tags: list[str] = Field(default_factory=list)


class FilePathRequest(BaseModel):
    path: str


class FileActionResponse(BaseModel):
    status: Literal["ok"] = "ok"
    path: str


class DedupPlanRequest(BaseModel):
    report_id: str | None = None
    paths: list[str]
    delete_mode: Literal["quarantine", "trash"] = "quarantine"
    summary: str | None = None


class DedupStartRequest(BaseModel):
    min_size: int = Field(default=1, ge=0)
    dir_prefix: str | None = None
    include_empty: bool = False


class DedupStartResponse(BaseModel):
    status: Literal["started", "already_running"] = "started"
    job_id: int
    progress: DedupProgress
    message: str


class DedupProgressResponse(BaseModel):
    progress: DedupProgress
    report: DedupReport | None = None


class RulePlanRequest(BaseModel):
    rules: list[Rule]
    dir_prefix: str | None = None
    persist: bool = True


class RuleExecuteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    plan_id: str
    selected_seqs: list[int] | None = Field(default=None, min_length=1)
    continue_on_error: bool = True


class RollbackRequest(BaseModel):
    conflict_policy: Literal["skip", "rename_restored"] = "skip"


class TxBatchSummary(BaseModel):
    batch_id: str
    plan_id: str | None = None
    summary: str
    status: str
    total_items: int
    succeeded_items: int
    skipped_items: int
    failed_items: int
    can_rollback: bool = False
    created_dirs: list[str] = Field(default_factory=list)
    created_at: str
    finished_at: str | None = None
    rolled_back_at: str | None = None


class TxHistoryResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[TxBatchSummary] = Field(default_factory=list)


class TxBatchDetailResponse(TxBatchSummary):
    logs: list[dict[str, Any]] = Field(default_factory=list)


class ConfigResponse(BaseModel):
    recycle_available: bool = False
    excluded_install_dir: str | None = None
    config_path: str | None = None
    data_dir: str
    db_path: str
    quarantine_dir: str
    models_dir: str
    watch_dirs: list[str] = Field(default_factory=list)
    archive_dirs: list[str] = Field(default_factory=list)
    ignore_dirs: list[str] = Field(default_factory=list)
    max_parse_size_bytes: int
    enable_watchdog: bool
    hotkey: str
    theme: Literal["light", "dark"]
    saved_rules: list[dict[str, Any]] = Field(default_factory=list)
    scheduler_enabled: bool
    scheduler_mode: Literal["eco", "balanced", "fast"]
    scheduler_cpu_threshold_percent: float
    do_not_disturb: bool
    ocr_enabled: bool
    ocr_det_model_path: str | None = None
    ocr_rec_model_path: str | None = None
    ocr_cls_model_path: str | None = None
    text_embedding_model_path: str | None = None
    text_embedding_tokenizer_path: str | None = None
    text_embedding_dim: int
    clip_text_model_path: str | None = None
    clip_image_model_path: str | None = None
    clip_tokenizer_path: str | None = None
    clip_embedding_dim: int
    embedder_idle_unload_seconds: int
    llama_server_bin: str | None = None
    llm_model_path: str | None = None
    llm_port: int
    llm_ctx_size: int
    llm_gpu_layers: int
    llm_idle_timeout_seconds: int


class ConfigUpdateRequest(BaseModel):
    watch_dirs: list[str] | None = None
    archive_dirs: list[str] | None = None
    ignore_dirs: list[str] | None = None
    max_parse_size_bytes: int | None = Field(default=None, ge=1024)
    enable_watchdog: bool | None = None
    hotkey: str | None = None
    theme: Literal["light", "dark"] | None = None
    saved_rules: list[Rule] | None = None
    scheduler_enabled: bool | None = None
    scheduler_mode: Literal["eco", "balanced", "fast"] | None = None
    scheduler_cpu_threshold_percent: float | None = Field(default=None, ge=10.0, le=95.0)
    do_not_disturb: bool | None = None
    models_dir: str | None = None
    ocr_enabled: bool | None = None
    ocr_det_model_path: str | None = None
    ocr_rec_model_path: str | None = None
    ocr_cls_model_path: str | None = None
    text_embedding_model_path: str | None = None
    text_embedding_tokenizer_path: str | None = None
    text_embedding_dim: int | None = Field(default=None, ge=64, le=4096)
    clip_text_model_path: str | None = None
    clip_image_model_path: str | None = None
    clip_tokenizer_path: str | None = None
    clip_embedding_dim: int | None = Field(default=None, ge=64, le=4096)
    embedder_idle_unload_seconds: int | None = Field(default=None, ge=10, le=3600)
    llama_server_bin: str | None = None
    llm_model_path: str | None = None
    llm_port: int | None = Field(default=None, ge=1024, le=65535)
    llm_ctx_size: int | None = Field(default=None, ge=512, le=32768)
    llm_gpu_layers: int | None = Field(default=None, ge=0, le=999)
    llm_idle_timeout_seconds: int | None = Field(default=None, ge=10, le=3600)


class WatcherToggleRequest(BaseModel):
    action: Literal["pause", "resume", "toggle"] = "toggle"


class WatcherToggleResponse(BaseModel):
    running: bool
    enabled: bool
    watched_dirs: list[str] = Field(default_factory=list)


class DndRequest(BaseModel):
    enabled: bool


class GenerateRulesRequest(BaseModel):
    instruction: str
    auto_plan: bool = True
    dir_prefix: str | None = None


class GenerateRulesResponse(BaseModel):
    rules: list[Rule]
    plan: ExecutionPlan | None = None


class SummarizeFileResponse(BaseModel):
    file_id: int
    summary: str
    tags: list[str] = Field(default_factory=list)
    model_name: str | None = None


class FileTagsUpdateRequest(BaseModel):
    tags: list[str] = Field(default_factory=list, max_length=20)


class FileTagsResponse(BaseModel):
    file_id: int
    tags: list[str] = Field(default_factory=list)


class QuarantineBatchItem(BaseModel):
    batch_id: str
    summary: str | None = None
    status: str | None = None
    created_at: str | None = None
    file_count: int = 0
    total_bytes: int = 0


class QuarantineStatusResponse(BaseModel):
    quarantine_dir: str
    total_files: int = 0
    total_bytes: int = 0
    batches: list[QuarantineBatchItem] = Field(default_factory=list)


class QuarantinePurgeRequest(BaseModel):
    batch_id: str | None = None


class QuarantinePurgeResponse(BaseModel):
    purged_batches: int = 0
    freed_files: int = 0
    freed_bytes: int = 0


class CommonDirItem(BaseModel):
    label: str
    path: str
    already_watched: bool = False


class CommonDirsResponse(BaseModel):
    items: list[CommonDirItem] = Field(default_factory=list)


class StatusResponse(BaseModel):
    offline_only: bool = True
    db_path: str
    quarantine_dir: str
    sqlite: dict[str, Any]
    index: dict[str, Any]
    scanner: dict[str, Any]
    watcher: dict[str, Any]
    ai: dict[str, Any] | None = None
