from __future__ import annotations

import logging
import os
import sqlite3
import threading
import time
import uuid
from io import BytesIO
from pathlib import Path
from typing import Literal

import anyio
from starlette.concurrency import run_in_threadpool

from fastapi import APIRouter, HTTPException, Query, Request, Response
from PIL import Image, ImageOps

from core.storage import MaintenanceBusy
from api.schemas import (
    CommonDirItem,
    CommonDirsResponse,
    ConfigResponse,
    ConfigUpdateRequest,
    DedupPlanRequest,
    DedupProgressResponse,
    DedupStartRequest,
    DedupStartResponse,
    DndRequest,
    FileActionResponse,
    FilePathRequest,
    FilePreviewResponse,
    FileTagsResponse,
    FileTagsUpdateRequest,
    GenerateRulesRequest,
    GenerateRulesResponse,
    QuarantineBatchItem,
    QuarantinePurgeRequest,
    QuarantinePurgeResponse,
    QuarantineStatusResponse,
    RollbackRequest,
    RuleExecuteRequest,
    RulePlanRequest,
    ScanRequest,
    ScanResponse,
    SearchHit,
    SearchResponse,
    StatusResponse,
    SummarizeFileResponse,
    TxBatchDetailResponse,
    TxBatchSummary,
    TxHistoryResponse,
    WatcherToggleRequest,
    WatcherToggleResponse,
)
from core.config import CONFIG_LOCK, save_config
from core.db import SearchCancelled, search_cancelled, utc_now_iso
from core.dedup import DedupProgress, DedupReport, same_file_contents
from core.parsers import (
    DOCX_EXTENSIONS,
    IMAGE_EXTENSIONS,
    PDF_EXTENSIONS,
    PRESENTATION_EXTENSIONS,
    SPREADSHEET_EXTENSIONS,
    TEXT_EXTENSIONS,
)
from core.parsers import check_image_budget
from core.path_utils import (
    is_subpath,
    checked_path,
    file_identity,
    normalize_path,
    open_with_default_app,
    path_key,
    reveal_in_explorer,
    to_os_path,
)
from core.rules import ExecutionPlan, PlanItem, RulePlanProgress, prepare_rule
from core.scanner import ScanProgress
from core.paths import runtime_path, runtime_root, is_frozen
from core.transaction import BatchExecutionResult, RollbackResult, TxProgress, recycle_file, recycle_available
from desktop.hotkey import normalize_hotkey_to_pynput

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["file-assistant"])


def _compute_relative_path(file_path: str, watch_dirs: list[str]) -> str:
    norm_file = normalize_path(file_path)
    best_root: str | None = None
    for root in watch_dirs:
        if is_subpath(norm_file, root):
            if best_root is None or len(root) > len(best_root):
                best_root = root
    if best_root is not None:
        try:
            rel = os.path.relpath(norm_file, best_root)
            if rel != ".":
                return rel
        except ValueError:
            pass
    return norm_file


def _resolve_preview_type(ext: str) -> str:
    low = ext.lower()
    if low in IMAGE_EXTENSIONS:
        return "image"
    if low in PDF_EXTENSIONS:
        return "pdf"
    if low in DOCX_EXTENSIONS:
        return "docx"
    if low == ".md":
        return "markdown"
    if low in TEXT_EXTENSIONS or low in SPREADSHEET_EXTENSIONS or low in PRESENTATION_EXTENSIONS:
        return "text"
    return "binary"


def _build_ai_status(request: Request, index: dict | None = None) -> dict:
    return {
        "ocr": request.app.state.ocr.status(),
        "embedder": request.app.state.embedder.status(),
        "semantic": request.app.state.search_engine.semantic_status(index),
        "llm": request.app.state.llm.status(),
        "scheduler": request.app.state.scheduler.status(),
    }


@router.post("/scan", response_model=ScanResponse)
def trigger_scan(
    request: Request,
    body: ScanRequest | None = None,
) -> ScanResponse:
    scanner = request.app.state.scanner
    req = body or ScanRequest()
    if req.paths is not None:
        try:
            req.paths = [request.app.state.config.authorize_path(path) for path in req.paths]
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
    if req.background:
        started, scan_id = scanner.start_background_scan(req.paths, source="manual")
        return ScanResponse(
            status="started" if started else "already_running",
            stats=None,
            scan_id=scan_id,
            progress=scanner.get_progress(),
            message="Background scan scheduled" if started else "A scan is already running",
        )

    stats = scanner.scan_paths(req.paths, source="manual")
    return ScanResponse(
        status="completed",
        stats=stats,
        scan_id=scanner.scan_id,
        progress=scanner.get_progress(),
        message=f"Scanned {stats.scanned} files ({stats.indexed} indexed, {stats.skipped_unchanged} unchanged)",
    )


@router.get("/scan/progress", response_model=ScanProgress)
def get_scan_progress(request: Request) -> ScanProgress:
    return request.app.state.scanner.get_progress()


@router.post("/scan/cancel", response_model=ScanProgress)
def cancel_scan_endpoint(request: Request) -> ScanProgress:
    return request.app.state.scanner.cancel_scan()


@router.get("/search", response_model=SearchResponse)
async def search_files(
    request: Request,
    q: str = Query(default="", description="Keyword or semantic query (supports Chinese & English)"),
    mode: Literal["fast", "semantic"] = Query(default="fast"),
    ext: str | None = Query(default=None),
    dir_prefix: str | None = Query(default=None),
    min_size: int | None = Query(default=None, ge=0),
    max_size: int | None = Query(default=None, ge=0),
    tag: str | None = Query(default=None),
    sort_by: Literal["relevance", "mtime", "size", "filename"] = Query(default="relevance"),
    sort_order: Literal["asc", "desc"] = Query(default="desc"),
    limit: int = Query(default=50, ge=1, le=500),
    defer_total: bool = Query(default=False),
    offset: int = Query(default=0, ge=0),
) -> SearchResponse:
    search_engine = request.app.state.search_engine
    started = time.perf_counter()
    cancelled = threading.Event()

    async def watch_disconnect():
        while not cancelled.is_set():
            if (await request.receive())["type"] == "http.disconnect":
                cancelled.set()

    def run():
        with request.app.state.scheduler.foreground_search():
            return search_engine.search(
                q=q, mode=mode, ext=ext, dir_prefix=dir_prefix, min_size=min_size,
                max_size=max_size, tag=tag, sort_by=sort_by, sort_order=sort_order,
                limit=limit, offset=offset, defer_total=defer_total,
            )

    token = search_cancelled.set(cancelled)
    try:
        async with anyio.create_task_group() as group:
            group.start_soon(watch_disconnect)
            try:
                out = await run_in_threadpool(run)
            except SearchCancelled:
                out = None
            finally:
                group.cancel_scope.cancel()
    finally:
        cancelled.set()
        search_cancelled.reset(token)
    if out is None:
        raise HTTPException(status_code=499, detail="Search cancelled")
    search_engine.record_search(
        mode, (time.perf_counter() - started) * 1000, bool(out.degraded_reason),
        offset=offset, filtered=any(v is not None for v in (tag, ext, dir_prefix, min_size, max_size)),
        total=out.total,
    )
    hits = [
        SearchHit(
            id=int(r["id"]),
            path=r["path"],
            relative_path=r.get("relative_path"),
            dir_path=r["dir_path"],
            filename=r["filename"],
            ext=r["ext"],
            size=int(r["size"]),
            mtime_ns=int(r["mtime_ns"]),
            index_state=r["index_state"],
            metadata=r.get("metadata", {}),
            snippet=r.get("snippet", ""),
            passage_number=r.get("passage_number"),
            passage_text=r.get("passage_text"),
            match_sources=r.get("match_sources", []),
            rrf_score=float(r.get("rrf_score", 0.0)),
            summary=r.get("summary"),
            tags=r.get("tags", []),
        )
        for r in out.items
    ]
    return SearchResponse(
        query=q,
        mode=out.mode,
        total_exact=out.total_exact,
        degraded_reason=out.degraded_reason,
        total=out.total,
        limit=limit,
        offset=offset,
        items=hits,
    )


@router.get("/files/{file_id}/preview", response_model=FilePreviewResponse)
def get_file_preview(request: Request, file_id: int) -> FilePreviewResponse:
    db = request.app.state.db
    config = request.app.state.config
    row = db.get_file_by_id(file_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"File not found: {file_id}")

    _validate_user_file_access(request, row["path"], require_exists=False)
    extra = db.get_file_summary_and_tags(file_id)
    preview_type = _resolve_preview_type(row["ext"])
    content_excerpt = (row.get("content") or "")[:8000]
    exists = os.path.exists(to_os_path(row["path"]))
    thumb_url = f"/api/files/{file_id}/thumbnail" if (preview_type == "image" and exists) else None

    return FilePreviewResponse(
        id=int(row["id"]),
        path=row["path"],
        relative_path=_compute_relative_path(row["path"], config.resolved_watch_dirs),
        filename=row["filename"],
        ext=row["ext"],
        size=int(row["size"]),
        mtime_ns=int(row["mtime_ns"]),
        index_state=row["index_state"],
        preview_type=preview_type,  # type: ignore[arg-type]
        metadata=row.get("metadata", {}),
        content_excerpt=content_excerpt,
        thumbnail_url=thumb_url,
        exists=exists,
        summary=extra["summary"],
        tags=extra["tags"],
    )


@router.get("/files/{file_id}/thumbnail")
def get_file_thumbnail(request: Request, file_id: int) -> Response:
    db = request.app.state.db
    row = db.get_file_by_id(file_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"File not found: {file_id}")
    if row["ext"].lower() not in IMAGE_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Thumbnails are only supported for image files")

    os_path = to_os_path(_validate_user_file_access(request, row["path"]))
    if not os.path.exists(os_path):
        raise HTTPException(status_code=404, detail="Image file no longer exists on disk")

    try:
        with Image.open(os_path) as img:
            check_image_budget(img)
            transposed = ImageOps.exif_transpose(img)
            try:
                rgb = transposed.convert("RGB")
                try:
                    rgb.thumbnail((480, 480))
                    buf = BytesIO()
                    rgb.save(buf, format="JPEG", quality=84)
                    return Response(content=buf.getvalue(), media_type="image/jpeg")
                finally:
                    if rgb is not transposed and rgb is not img:
                        rgb.close()
            finally:
                if transposed is not img:
                    transposed.close()
    except (PermissionError, OSError) as exc:
        raise HTTPException(status_code=423, detail=f"Cannot read image: {exc}") from exc
    except (ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc


def _validate_user_file_access(request: Request, raw_path: str, *, require_exists: bool = True) -> str:
    try:
        norm = request.app.state.config.authorize_path(raw_path, archive=True)
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    if require_exists and not os.path.exists(to_os_path(norm)):
        raise HTTPException(status_code=404, detail=f"File not found: {norm}")
    return norm


@router.post("/files/open", response_model=FileActionResponse)
def open_file_endpoint(request: Request, body: FilePathRequest) -> FileActionResponse:
    norm = _validate_user_file_access(request, body.path)
    try:
        open_with_default_app(norm)
    except (PermissionError, OSError) as exc:
        raise HTTPException(status_code=423, detail=f"Failed opening file: {exc}") from exc
    return FileActionResponse(path=norm)


@router.post("/files/reveal", response_model=FileActionResponse)
def reveal_file_endpoint(request: Request, body: FilePathRequest) -> FileActionResponse:
    norm = _validate_user_file_access(request, body.path)
    try:
        reveal_in_explorer(norm)
    except (PermissionError, OSError) as exc:
        raise HTTPException(status_code=423, detail=f"Failed revealing file: {exc}") from exc
    return FileActionResponse(path=norm)


@router.get("/dedup", response_model=DedupReport)
def find_duplicates(
    request: Request,
    min_size: int = Query(default=1, ge=0),
    dir_prefix: str | None = Query(default=None),
    include_empty: bool = Query(default=False),
) -> DedupReport:
    dedup = request.app.state.dedup
    return dedup.find_duplicates(
        min_size=min_size,
        dir_prefix=dir_prefix,
        include_empty=include_empty,
    )


@router.post("/dedup/start", response_model=DedupStartResponse)
def start_dedup_job(
    request: Request,
    body: DedupStartRequest | None = None,
) -> DedupStartResponse:
    dedup = request.app.state.dedup
    req = body or DedupStartRequest()
    started, job_id = dedup.start_background_dedup(
        min_size=req.min_size,
        dir_prefix=req.dir_prefix,
        include_empty=req.include_empty,
    )
    return DedupStartResponse(
        status="started" if started else "already_running",
        job_id=job_id,
        progress=dedup.get_progress(),
        message="Duplicate detection started" if started else "Duplicate detection is already running",
    )


@router.get("/dedup/progress", response_model=DedupProgressResponse)
def get_dedup_progress(request: Request) -> DedupProgressResponse:
    dedup = request.app.state.dedup
    prog = dedup.get_progress()
    report = dedup.get_last_report() if prog.phase == "completed" else None
    return DedupProgressResponse(progress=prog, report=report)


@router.post("/dedup/cancel", response_model=DedupProgress)
def cancel_dedup_job(request: Request) -> DedupProgress:
    return request.app.state.dedup.cancel_dedup()


@router.post("/dedup/plan", response_model=ExecutionPlan)
def create_dedup_plan(request: Request, body: DedupPlanRequest) -> ExecutionPlan:
    if not body.paths:
        raise HTTPException(status_code=400, detail="At least one file path must be selected")

    config = request.app.state.config
    db = request.app.state.db
    plan_id = str(uuid.uuid4())
    try:
        items = request.app.state.dedup.build_cleanup_plan_items(body.paths, body.delete_mode, body.report_id)
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    executable_count = sum(1 for item in items if item.will_execute)
    skipped_count = len(items) - executable_count
    plan = ExecutionPlan(
        plan_id=plan_id,
        source="dedup",
        summary=body.summary or f"Clean up {executable_count} duplicate file(s) via {body.delete_mode}",
        created_at=utc_now_iso(),
        total_matched=len(items),
        executable_count=executable_count,
        skipped_count=skipped_count,
        conflict_count=0,
        items=items,
    )
    db.save_plan(
        plan_id=plan.plan_id,
        source="dedup",
        request_json=body.model_dump_json(),
        plan_json=plan.model_dump_json(),
    )
    return plan


@router.post("/rules/plan", response_model=ExecutionPlan)
def create_rule_plan(
    request: Request,
    body: RulePlanRequest,
) -> ExecutionPlan:
    rule_engine = request.app.state.rules
    try:
        return rule_engine.build_plan(
            body.rules,
            dir_prefix=body.dir_prefix,
            persist=body.persist,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/rules/plan/progress", response_model=RulePlanProgress)
def get_rule_plan_progress(request: Request) -> RulePlanProgress:
    return request.app.state.rules.get_progress()


@router.get("/tx/progress", response_model=TxProgress)
def get_tx_progress(request: Request) -> TxProgress:
    return request.app.state.tx.get_progress()


@router.post("/rules/execute", response_model=BatchExecutionResult)
def execute_rule_plan(
    request: Request,
    body: RuleExecuteRequest,
) -> BatchExecutionResult:
    tx_engine = request.app.state.tx
    try:
        return tx_engine.execute_plan(
            plan_id=body.plan_id,
            selected_seqs=body.selected_seqs,
            continue_on_error=body.continue_on_error,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/tx/history", response_model=TxHistoryResponse)
def get_tx_history(
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> TxHistoryResponse:
    db = request.app.state.db
    items, total = db.list_batches(limit=limit, offset=offset)
    return TxHistoryResponse(
        total=total,
        limit=limit,
        offset=offset,
        items=[TxBatchSummary(**item) for item in items],
    )


@router.get("/tx/history/{batch_id}", response_model=TxBatchDetailResponse)
def get_tx_batch_detail(request: Request, batch_id: str) -> TxBatchDetailResponse:
    db = request.app.state.db
    batch = db.get_batch_with_logs(batch_id)
    if batch is None:
        raise HTTPException(status_code=404, detail=f"Batch not found: {batch_id}")
    return TxBatchDetailResponse(**batch)


@router.post("/tx/rollback/{batch_id}", response_model=RollbackResult)
def rollback_tx_batch(
    request: Request,
    batch_id: str,
    body: RollbackRequest | None = None,
) -> RollbackResult:
    tx_engine = request.app.state.tx
    req = body or RollbackRequest()
    try:
        return tx_engine.rollback_batch(batch_id, conflict_policy=req.conflict_policy)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/config", response_model=ConfigResponse)
def get_config_endpoint(request: Request) -> ConfigResponse:
    config = request.app.state.config
    config_path = getattr(request.app.state, "config_path", None)
    return ConfigResponse(
        config_path=config_path,
        recycle_available=recycle_available(),
        excluded_install_dir=str(runtime_root()) if is_frozen() else None,
        data_dir=config.resolved_data_dir,
        db_path=config.resolved_db_path,
        quarantine_dir=config.resolved_quarantine_dir,
        models_dir=config.resolved_models_dir,
        watch_dirs=config.resolved_watch_dirs,
        archive_dirs=list(config.archive_dirs),
        ignore_dirs=list(config.ignore_dirs),
        max_parse_size_bytes=config.max_parse_size_bytes,
        enable_watchdog=config.enable_watchdog,
        hotkey=config.hotkey,
        theme=config.theme,
        saved_rules=list(config.saved_rules),
        scheduler_enabled=config.scheduler_enabled,
        scheduler_mode=config.scheduler_mode,
        scheduler_cpu_threshold_percent=config.scheduler_cpu_threshold_percent,
        do_not_disturb=config.do_not_disturb,
        ocr_enabled=config.ocr_enabled,
        ocr_det_model_path=config.ocr_det_model_path,
        ocr_rec_model_path=config.ocr_rec_model_path,
        ocr_cls_model_path=config.ocr_cls_model_path,
        text_embedding_model_path=config.text_embedding_model_path,
        text_embedding_tokenizer_path=config.text_embedding_tokenizer_path,
        text_embedding_dim=config.text_embedding_dim,
        clip_text_model_path=config.clip_text_model_path,
        clip_image_model_path=config.clip_image_model_path,
        clip_tokenizer_path=config.clip_tokenizer_path,
        clip_embedding_dim=config.clip_embedding_dim,
        embedder_idle_unload_seconds=config.embedder_idle_unload_seconds,
        llama_server_bin=config.llama_server_bin,
        llm_model_path=config.llm_model_path,
        llm_port=config.llm_port,
        llm_ctx_size=config.llm_ctx_size,
        llm_gpu_layers=config.llm_gpu_layers,
        llm_idle_timeout_seconds=config.llm_idle_timeout_seconds,
    )


def _clean_opt_path(val: str | None) -> str | None:
    if val is None:
        return None
    stripped = val.strip()
    return stripped or None


@router.put("/config", response_model=ConfigResponse)
def update_config_endpoint(request: Request, body: ConfigUpdateRequest) -> ConfigResponse:
    with request.app.state.tx._tx_lock, CONFIG_LOCK:
        return _update_config(request, body)


def _update_config(request: Request, body: ConfigUpdateRequest) -> ConfigResponse:
    if body.saved_rules is not None:
        try:
            for index, rule in enumerate(body.saved_rules, start=1):
                prepare_rule(rule, index)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    live_config = request.app.state.config
    original_config = live_config.model_copy(deep=True)
    config = live_config.model_copy()
    watcher = request.app.state.watcher
    was_running = watcher.is_running
    was_paused = request.app.state.watcher_paused
    if body.llama_server_bin is not None and _clean_opt_path(body.llama_server_bin) != config.llama_server_bin:
        raise HTTPException(status_code=403, detail="Set llama_server_bin in the local config file and restart")
    model_fields = ("models_dir", "ocr_det_model_path", "ocr_rec_model_path", "ocr_cls_model_path",
                    "text_embedding_model_path", "text_embedding_tokenizer_path", "clip_text_model_path",
                    "clip_image_model_path", "clip_tokenizer_path", "llm_model_path")
    try:
        if body.models_dir is not None and body.models_dir.strip():
            runtime_path("models", body.models_dir.strip())
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if body.hotkey is not None:
        try:
            canonical_hotkey, _ = normalize_hotkey_to_pynput(body.hotkey)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        config.hotkey = canonical_hotkey

    if body.watch_dirs is not None:
        try:
            normalized_dirs = []
            for raw_dir in body.watch_dirs:
                if not str(raw_dir).strip():
                    continue
                norm_dir = checked_path(raw_dir)
                if config.is_system_path(norm_dir) or config.is_protected_internal_path(norm_dir):
                    raise ValueError(f"Watch directory cannot point to system or protected internal paths: {norm_dir}")
                if not os.path.isdir(to_os_path(norm_dir)):
                    raise ValueError(f"Watch directory does not exist or is not a directory: {norm_dir}")
                normalized_dirs.append(norm_dir)
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        config.watch_dirs = normalized_dirs

    if body.archive_dirs is not None:
        try:
            normalized_archive: list[str] = []
            seen_arch: set[str] = set()
            for d in body.archive_dirs:
                if not str(d).strip():
                    continue
                norm_a = checked_path(d)
                if config.is_system_path(norm_a) or config.is_protected_internal_path(norm_a):
                    raise ValueError(f"Archive directory cannot point to system or protected internal paths: {norm_a}")
                key_a = path_key(norm_a)
                if key_a not in seen_arch:
                    seen_arch.add(key_a)
                    normalized_archive.append(norm_a)
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        config.archive_dirs = normalized_archive

    if body.ignore_dirs is not None:
        config.ignore_dirs = [d.strip() for d in body.ignore_dirs if d.strip()]

    if body.max_parse_size_bytes is not None:
        config.max_parse_size_bytes = body.max_parse_size_bytes

    if body.enable_watchdog is not None and body.enable_watchdog != config.enable_watchdog:
        config.enable_watchdog = body.enable_watchdog

    if body.theme is not None:
        config.theme = body.theme

    if body.saved_rules is not None:
        config.saved_rules = [rule.model_dump() for rule in body.saved_rules]

    # Phase 3 settings
    if body.scheduler_enabled is not None:
        config.scheduler_enabled = body.scheduler_enabled
    if body.scheduler_mode is not None:
        config.scheduler_mode = body.scheduler_mode
    if body.scheduler_cpu_threshold_percent is not None:
        config.scheduler_cpu_threshold_percent = body.scheduler_cpu_threshold_percent
    if body.do_not_disturb is not None:
        config.do_not_disturb = body.do_not_disturb
    if body.models_dir is not None and body.models_dir.strip():
        config.models_dir = body.models_dir.strip()
    if body.ocr_enabled is not None:
        config.ocr_enabled = body.ocr_enabled

    for field_name in (
        "ocr_det_model_path",
        "ocr_rec_model_path",
        "ocr_cls_model_path",
        "text_embedding_model_path",
        "text_embedding_tokenizer_path",
        "clip_text_model_path",
        "clip_image_model_path",
        "clip_tokenizer_path",
        "llama_server_bin",
        "llm_model_path",
    ):
        val = getattr(body, field_name)
        if val is not None:
            setattr(config, field_name, _clean_opt_path(val))

    try:
        for field in model_fields[1:]:
            if getattr(config, field):
                config.model_path(field)
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    for int_field in (
        "text_embedding_dim",
        "clip_embedding_dim",
        "embedder_idle_unload_seconds",
        "llm_port",
        "llm_ctx_size",
        "llm_gpu_layers",
        "llm_idle_timeout_seconds",
    ):
        val = getattr(body, int_field)
        if val is not None:
            setattr(config, int_field, val)

    config_path = getattr(request.app.state, "config_path", None)
    if config_path is None:
        config_path = os.path.join(config.resolved_data_dir, "config.json")
    save_config(config, config_path)
    request.app.state.config_path = config_path
    changed = {field for field in type(config).model_fields if getattr(config, field) != getattr(live_config, field)}
    for field in changed:
        setattr(live_config, field, getattr(config, field))
    roots_changed = bool(changed.intersection({"watch_dirs", "archive_dirs"}))
    watcher_changed = bool(changed.intersection({"watch_dirs", "enable_watchdog"}))
    try:
        if "hotkey" in changed and request.app.state.on_hotkey_change is not None:
            request.app.state.on_hotkey_change(config.hotkey)
        if "do_not_disturb" in changed:
            request.app.state.scheduler.set_dnd(config.do_not_disturb)
        if watcher_changed and (was_running or config.enable_watchdog):
            watcher.stop()
        if watcher_changed and (was_running or config.enable_watchdog):
            if config.enable_watchdog and config.resolved_watch_dirs and not was_paused:
                watcher.start()
        if watcher_changed and getattr(request.app.state, "on_watcher_change", None) is not None:
            request.app.state.on_watcher_change(watcher.is_running)
        if roots_changed or changed.intersection((*model_fields[:-1], "text_embedding_dim", "clip_embedding_dim", "ocr_enabled")):
            request.app.state.embedder.unload_all()
            request.app.state.ocr.unload()
            if request.app.state.db.sync_vector_models(config):
                request.app.state.scheduler.enqueue_all_indexed()
        if changed.intersection({"llm_model_path", "llm_port", "llm_ctx_size", "llm_gpu_layers"}):
            request.app.state.llm.stop()
        if body.scheduler_enabled is not None:
            scheduler = request.app.state.scheduler
            if config.scheduler_enabled:
                scheduler.start()
            else:
                scheduler.stop()
        if roots_changed:
            scanner = request.app.state.scanner
            scanner.cancel_scan()
            request.app.state.db.delete_files_outside_roots(
                config.authorized_roots(archive=True),
                excluded_roots=config.excluded_roots(),
            )
        if "ignore_dirs" in changed:
            request.app.state.scanner.cancel_scan()
            request.app.state.db.delete_files_matching_ignore(config)
    except Exception:
        for field in changed:
            setattr(live_config, field, getattr(original_config, field))

        def restore_watcher():
            watcher.stop()
            if was_running:
                watcher.start()

        def restore_scheduler():
            scheduler = request.app.state.scheduler
            if original_config.scheduler_enabled:
                scheduler.start()
            else:
                scheduler.stop()

        rollback_steps = [lambda: save_config(original_config, config_path),
                          lambda: request.app.state.db.sync_vector_models(original_config)]
        if "hotkey" in changed and request.app.state.on_hotkey_change is not None:
            rollback_steps.append(lambda: request.app.state.on_hotkey_change(original_config.hotkey))
        if "do_not_disturb" in changed:
            rollback_steps.append(lambda: request.app.state.scheduler.set_dnd(original_config.do_not_disturb))
        if watcher_changed:
            rollback_steps.append(restore_watcher)
        if body.scheduler_enabled is not None:
            rollback_steps.append(restore_scheduler)
        for restore in rollback_steps:
            try:
                restore()
            except Exception as rollback_error:
                logger.error("Config rollback step failed: %s", rollback_error)
        request.app.state.watcher_paused = was_paused
        raise

    return get_config_endpoint(request)


@router.post("/watcher/toggle", response_model=WatcherToggleResponse)
def toggle_watcher_endpoint(
    request: Request,
    body: WatcherToggleRequest | None = None,
) -> WatcherToggleResponse:
    config = request.app.state.config
    watcher = request.app.state.watcher
    req = body or WatcherToggleRequest()

    if req.action == "pause":
        watcher.stop()
        request.app.state.watcher_paused = True
    elif req.action == "resume":
        if config.enable_watchdog:
            if not watcher.is_running and config.resolved_watch_dirs:
                watcher.start()
            request.app.state.watcher_paused = False
    else:
        if watcher.is_running:
            watcher.stop()
            request.app.state.watcher_paused = True
        elif config.enable_watchdog:
            if config.resolved_watch_dirs:
                watcher.start()
            request.app.state.watcher_paused = False

    on_watcher_change = getattr(request.app.state, "on_watcher_change", None)
    if on_watcher_change is not None:
        on_watcher_change(watcher.is_running)

    return WatcherToggleResponse(
        running=watcher.is_running,
        enabled=config.enable_watchdog,
        watched_dirs=watcher.watched_dirs,
    )


# ------------------------------------------------------------------
# Phase 3: Offline AI, Resource Control, Summarize & Rule Generation
# ------------------------------------------------------------------


@router.get("/ai/status")
def get_ai_status(request: Request) -> dict:
    return _build_ai_status(request)


@router.post("/ai/dnd")
def set_do_not_disturb(request: Request, body: DndRequest) -> dict:
    scheduler = request.app.state.scheduler
    config = request.app.state.config
    with CONFIG_LOCK:
        config_path = getattr(request.app.state, "config_path", None)
        if config_path:
            save_config(config.model_copy(update={"do_not_disturb": body.enabled}), config_path)
        scheduler.set_dnd(body.enabled)
    return {"do_not_disturb": config.do_not_disturb, "scheduler": scheduler.status()}


@router.post("/ai/unload")
def unload_ai_models(request: Request) -> dict:
    request.app.state.ocr.unload()
    request.app.state.embedder.unload_all()
    request.app.state.llm.stop()
    return {"status": "unloaded", "ai": _build_ai_status(request)}


@router.post("/ai/queue/enqueue")
def enqueue_ai_tasks(request: Request) -> dict:
    count = request.app.state.scheduler.enqueue_all_indexed()
    return {"enqueued": count, "scheduler": request.app.state.scheduler.status()}


@router.post("/ai/summarize/{file_id}", response_model=SummarizeFileResponse)
def summarize_and_tag_file(request: Request, file_id: int) -> SummarizeFileResponse:
    db = request.app.state.db
    llm = request.app.state.llm
    row = db.get_file_by_id(file_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"File not found: {file_id}")
    _validate_user_file_access(request, row["path"], require_exists=False)

    text = (row.get("content") or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="该文件暂无已提取的文本内容可供摘要")

    try:
        res = llm.summarize_and_tag(text=text, filename=row["filename"])
    except (RuntimeError, TimeoutError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"LLM 摘要失败: {exc}") from exc

    saved = db.save_file_summary_and_tags(
        file_id,
        res.summary,
        res.tags,
        model_name=res.model_name,
        expected_revision=row["revision"],
    )
    if not saved:
        raise HTTPException(status_code=409, detail="File changed during summarization")
    return SummarizeFileResponse(
        file_id=file_id,
        summary=res.summary,
        tags=res.tags,
        model_name=res.model_name,
    )


@router.post("/ai/rules/generate", response_model=GenerateRulesResponse)
def generate_rules_from_nl(request: Request, body: GenerateRulesRequest) -> GenerateRulesResponse:
    llm = request.app.state.llm
    config = request.app.state.config
    rule_engine = request.app.state.rules
    try:
        rules = llm.generate_rules(
            instruction=body.instruction,
            watch_dirs=config.resolved_watch_dirs,
        )
    except (RuntimeError, TimeoutError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"生成规则失败: {exc}") from exc

    plan: ExecutionPlan | None = None
    if body.auto_plan:
        try:
            plan = rule_engine.build_plan(
                rules,
                dir_prefix=body.dir_prefix,
                persist=True,
                source="llm_rules",
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return GenerateRulesResponse(rules=rules, plan=plan)


@router.put("/files/{file_id}/tags", response_model=FileTagsResponse)
def update_file_tags(request: Request, file_id: int, body: FileTagsUpdateRequest) -> FileTagsResponse:
    db = request.app.state.db
    row = db.get_file_by_id(file_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"File not found: {file_id}")
    _validate_user_file_access(request, row["path"], require_exists=False)
    try:
        updated_tags = db.set_file_tags(file_id, body.tags, replace_all=True)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"File not found: {file_id}") from exc
    return FileTagsResponse(file_id=file_id, tags=updated_tags)


def _dir_size_and_count(dir_path: str) -> tuple[int, int]:
    total_files = 0
    total_bytes = 0
    for root, _dirs, files in os.walk(to_os_path(dir_path), followlinks=False):
        for name in files:
            fp = os.path.join(root, name)
            try:
                st = os.lstat(fp)
                total_files += 1
                total_bytes += int(st.st_size)
            except OSError:
                continue
    return total_files, total_bytes


@router.get("/quarantine", response_model=QuarantineStatusResponse)
def get_quarantine_status(request: Request) -> QuarantineStatusResponse:
    config = request.app.state.config
    db = request.app.state.db
    q_root = normalize_path(config.resolved_quarantine_dir)
    q_os = to_os_path(q_root)
    batches: list[QuarantineBatchItem] = []
    total_files = 0
    total_bytes = 0
    if os.path.isdir(q_os):
        with os.scandir(q_os) as it:
            entries = list(it)
        for entry in entries:
            if entry.is_symlink():
                continue
            if entry.is_dir(follow_symlinks=False):
                fcount, fbytes = _dir_size_and_count(entry.path)
                if fcount == 0 and fbytes == 0:
                    continue
                batch_meta = db.get_batch_with_logs(entry.name)
                batches.append(
                    QuarantineBatchItem(
                        batch_id=entry.name,
                        summary=batch_meta["summary"] if batch_meta else None,
                        status=batch_meta["status"] if batch_meta else None,
                        created_at=batch_meta["created_at"] if batch_meta else None,
                        file_count=fcount,
                        total_bytes=fbytes,
                    )
                )
                total_files += fcount
                total_bytes += fbytes
            elif entry.is_file(follow_symlinks=False):
                try:
                    sz = int(entry.stat(follow_symlinks=False).st_size)
                except OSError:
                    sz = 0
                total_files += 1
                total_bytes += sz
    batches.sort(key=lambda b: b.created_at or b.batch_id, reverse=True)
    return QuarantineStatusResponse(
        quarantine_dir=q_root,
        total_files=total_files,
        total_bytes=total_bytes,
        batches=batches,
    )


@router.post("/quarantine/open", response_model=FileActionResponse)
def open_quarantine_folder(request: Request) -> FileActionResponse:
    q_root = normalize_path(request.app.state.config.resolved_quarantine_dir)
    os.makedirs(to_os_path(q_root), exist_ok=True)
    try:
        open_with_default_app(q_root)
    except (PermissionError, OSError) as exc:
        raise HTTPException(status_code=423, detail=f"Failed opening quarantine folder: {exc}") from exc
    return FileActionResponse(path=q_root)


@router.post("/quarantine/purge", response_model=QuarantinePurgeResponse)
def purge_quarantine(request: Request, body: QuarantinePurgeRequest | None = None) -> QuarantinePurgeResponse:
    lock = request.app.state.tx._tx_lock
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="正在执行或撤销文件操作")
    try:
        return _purge_quarantine(request, body)
    finally:
        lock.release()


def _purge_quarantine(request: Request, body: QuarantinePurgeRequest | None) -> QuarantinePurgeResponse:
    config = request.app.state.config
    db = request.app.state.db
    req = body or QuarantinePurgeRequest()
    q_root = checked_path(config.resolved_quarantine_dir)
    q_os = to_os_path(q_root)
    if not os.path.isdir(q_os):
        return QuarantinePurgeResponse()

    with db.read_conn() as conn:
        if conn.execute("SELECT 1 FROM tx_batches WHERE status IN ('running', 'rolling_back') LIMIT 1").fetchone():
            raise HTTPException(status_code=409, detail="请等待文件操作结束后再清空隔离区")
    purged_batches = 0
    freed_files = 0
    freed_bytes = 0

    if req.batch_id:
        if any(sep in req.batch_id for sep in ("/", "\\", "..")) or not req.batch_id.strip():
            raise HTTPException(status_code=400, detail="Invalid batch_id")
        target = checked_path(os.path.join(q_root, req.batch_id.strip()))
        if not is_subpath(target, q_root) or path_key(target) == path_key(q_root):
            raise HTTPException(status_code=403, detail="Invalid quarantine batch path")
        if not os.path.lexists(to_os_path(target)):
            raise HTTPException(status_code=404, detail=f"Quarantine batch not found: {req.batch_id}")
        fcount, fbytes = _dir_size_and_count(target) if os.path.isdir(to_os_path(target)) else (1, 0)
        try:
            recycle_file(target)
        except OSError as exc:
            raise HTTPException(status_code=423, detail=f"Failed moving quarantine batch to Recycle Bin: {exc}") from exc
        db.mark_batch_quarantine_purged(req.batch_id.strip())
        return QuarantinePurgeResponse(purged_batches=1, freed_files=fcount, freed_bytes=fbytes)

    with os.scandir(q_os) as it:
        entries = list(it)
    for entry in entries:
        if entry.is_symlink():
            continue
        try:
            target = checked_path(entry.path)
        except (ValueError, OSError):
            continue
        if not is_subpath(target, q_root) or path_key(target) == path_key(q_root):
            continue
        if entry.is_dir(follow_symlinks=False):
            fcount, fbytes = _dir_size_and_count(target)
            try:
                recycle_file(target)
            except OSError as exc:
                raise HTTPException(status_code=423, detail=f"Failed moving quarantine folder to Recycle Bin: {exc}") from exc
            db.mark_batch_quarantine_purged(entry.name)
            purged_batches += 1
            freed_files += fcount
            freed_bytes += fbytes
        elif entry.is_file(follow_symlinks=False):
            try:
                fbytes = int(entry.stat(follow_symlinks=False).st_size)
            except OSError:
                fbytes = 0
            try:
                recycle_file(target)
            except OSError as exc:
                raise HTTPException(status_code=423, detail=f"Failed moving quarantine file to Recycle Bin: {exc}") from exc
            freed_files += 1
            freed_bytes += fbytes

    return QuarantinePurgeResponse(
        purged_batches=purged_batches,
        freed_files=freed_files,
        freed_bytes=freed_bytes,
    )


@router.get("/diagnostics")
def performance(request: Request) -> dict:
    state = request.app.state
    scan = state.scanner.last_scan_stats
    return dict(search=state.search_engine.performance(), slow=state.search_engine.slow_queries(),
                history=state.history, recovery=state.recovery,
                scan=dict(scanned=scan.scanned, duration_ms=scan.duration_ms,
                          skipped=scan.skipped_unchanged) if scan else None,
                processed=state.scheduler.status()["processed_since_start"])


@router.post("/diagnostics/{action}")
def check_indexes(request: Request, action: Literal["check", "repair"]) -> dict:
    state = request.app.state
    if state.scanner.is_scanning or state.tx.get_progress().is_running:
        raise HTTPException(409, "请等待扫描或文件操作完成后再检测。")
    started = time.perf_counter()
    try:
        result = state.db.diagnose(repair=action == "repair")
    except MaintenanceBusy as exc:
        raise HTTPException(409, str(exc)) from exc
    except (sqlite3.Error, OSError) as exc:
        logging.exception("Database diagnostics failed")
        raise HTTPException(500, "检测或修复未完成，请查看日志并检查数据库和磁盘空间。") from exc
    return dict(result, duration_ms=round((time.perf_counter() - started) * 1000))


@router.get("/storage")
def get_storage(request: Request) -> dict:
    return request.app.state.db.storage_stats()


@router.post("/storage/{action}")
def maintain_storage(request: Request, action: Literal["convert", "vacuum"]) -> dict:
    state = request.app.state
    if state.scanner.is_scanning or state.tx.get_progress().is_running:
        raise HTTPException(409, "请等待扫描或文件操作完成后再维护数据库。")
    try:
        return state.db.maintain_storage(action)
    except MaintenanceBusy as exc:
        raise HTTPException(409, str(exc)) from exc
    except (sqlite3.Error, OSError) as exc:
        logging.exception("Database maintenance failed")
        raise HTTPException(500, "维护未完成，请检查磁盘空间和日志，并刷新空间统计。") from exc


@router.get("/status", response_model=StatusResponse)
def get_status(request: Request) -> StatusResponse:
    config = request.app.state.config
    db = request.app.state.db
    scanner = request.app.state.scanner
    watcher = request.app.state.watcher

    last_stats = scanner.last_scan_stats
    index = db.get_status_stats()
    return StatusResponse(
        offline_only=True,
        db_path=config.resolved_db_path,
        quarantine_dir=config.resolved_quarantine_dir,
        sqlite=db.get_pragmas_info(),
        index=index,
        scanner={
            "is_scanning": scanner.is_scanning,
            "last_scan_at": scanner.last_scan_at,
            "last_scan_stats": last_stats.model_dump() if last_stats else None,
            "progress": scanner.get_progress().model_dump(),
        },
        watcher={
            "enabled": config.enable_watchdog,
            "running": watcher.is_running,
            "watched_dirs": watcher.watched_dirs,
        },
        ai=_build_ai_status(request, index),
    )


@router.get("/system/common-dirs", response_model=CommonDirsResponse)
def get_common_dirs(request: Request) -> CommonDirsResponse:
    """Return existing common user directories (Desktop, Documents, Downloads, Pictures)."""
    config = request.app.state.config
    watched_keys = {path_key(d) for d in config.resolved_watch_dirs}
    home = Path.home()
    onedrive = os.environ.get("OneDrive")

    candidates: list[tuple[str, Path]] = [
        ("桌面", home / "Desktop"),
        ("文档", home / "Documents"),
        ("下载", home / "Downloads"),
        ("图片", home / "Pictures"),
    ]
    if onedrive:
        od_path = Path(onedrive)
        candidates.extend([
            ("桌面 (OneDrive)", od_path / "Desktop"),
            ("文档 (OneDrive)", od_path / "Documents"),
            ("图片 (OneDrive)", od_path / "Pictures"),
        ])

    items: list[CommonDirItem] = []
    seen_keys: set[str] = set()
    for label, raw_path in candidates:
        try:
            norm = checked_path(raw_path)
        except (ValueError, OSError):
            continue
        key = path_key(norm)
        if key in seen_keys:
            continue
        if config.is_system_path(norm) or config.is_protected_internal_path(norm):
            continue
        if not os.path.isdir(to_os_path(norm)):
            continue
        seen_keys.add(key)
        items.append(
            CommonDirItem(
                label=label,
                path=norm,
                already_watched=key in watched_keys,
            )
        )
    return CommonDirsResponse(items=items)
