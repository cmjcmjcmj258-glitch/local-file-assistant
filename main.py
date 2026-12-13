from __future__ import annotations

import asyncio
import os
import secrets
from contextlib import asynccontextmanager
from typing import Callable
from urllib.parse import urlsplit

from core.offline import configure_offline, restrict_python_network

configure_offline()
if __name__ == "__main__":
    restrict_python_network()

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from ai.embedder import LocalEmbedder
from ai.llm_manager import OnDemandLLMManager
from ai.ocr import OfflineOCREngine
from api.routes import router as api_router
from core.config import AppConfig, default_config_path, load_config
from core.db import Database
from core.diagnostics import begin_session, finish_session, recover_indexes
from core.dedup import DedupEngine
from core.rules import RuleEngine
from core.scanner import DirectoryWatcher, FileScanner
from core.scheduler import BackgroundAIScheduler
from core.search import HybridSearchEngine
from core.transaction import TransactionEngine
from core.paths import resource_path, runtime_path

UI_DIR = resource_path("ui")


def create_app(
    config: AppConfig | None = None,
    *,
    config_path: str | None = None,
    start_watcher: bool = True,
    start_scheduler: bool = True,
    sync_on_startup: bool = False,
    on_hotkey_change: Callable[[str], None] | None = None,
    on_watcher_change: Callable[[bool], None] | None = None,
    local_origin: str = "http://127.0.0.1:8765",
) -> FastAPI:
    """Build the 100% offline FastAPI application."""
    resolved_config_path = (
        default_config_path(config_path) if config is None or config_path or os.environ.get("LFA_CONFIG_PATH")
        else os.path.join(config.resolved_data_dir, "config.json")
    )
    if config is None:
        config = load_config(resolved_config_path)

    db = Database(
        config.resolved_db_path,
        busy_timeout_ms=config.sqlite_busy_timeout_ms,
        ensure_parent=False,
    )
    ocr = OfflineOCREngine(config)
    embedder = LocalEmbedder(config)
    llm = OnDemandLLMManager(config)
    scheduler = BackgroundAIScheduler(config, db, ocr, embedder)
    scanner = FileScanner(config, db, on_file_indexed=scheduler.enqueue_for_file)
    dedup = DedupEngine(db, config)
    rules = RuleEngine(config, db)
    tx = TransactionEngine(config, db, scanner)
    watcher = DirectoryWatcher(config, scanner, db)
    search_engine = HybridSearchEngine(config, db, embedder)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        db.init_schema(
            text_dim=config.text_embedding_dim,
            clip_dim=config.clip_embedding_dim,
        )
        interrupted, app.state.history = begin_session(db)
        app.state.recovery = "上次异常退出，正在检查索引…" if interrupted else None
        tx.recover_interrupted()
        # Missing settings must not erase an existing library. Explicit removals run in PUT /config.
        if config.authorized_roots(archive=True):
            db.delete_files_outside_roots(
                config.authorized_roots(archive=True), excluded_roots=config.excluded_roots(),
            )
            db.delete_files_matching_ignore(config)
            if db.sync_vector_models(config):
                scheduler.enqueue_all_indexed()
            else:
                scheduler.enqueue_passages()
        if start_watcher and config.enable_watchdog and config.resolved_watch_dirs:
            watcher.start()
            if sync_on_startup:
                scanner.start_background_scan(source="startup")
        if start_scheduler and config.scheduler_enabled:
            scheduler.start()

        async def reap_idle_models():
            while True:
                await asyncio.sleep(5)
                await asyncio.to_thread(scheduler.reap_models)

        async def recover():
            app.state.recovery = await asyncio.to_thread(recover_indexes, db)

        recovery = asyncio.create_task(recover()) if interrupted else None
        reaper = asyncio.create_task(reap_idle_models())
        try:
            yield
        finally:
            reaper.cancel()
            try:
                await reaper
            except asyncio.CancelledError:
                pass
            llm.shutdown()
            scanner.cancel_scan()
            dedup.cancel_dedup()
            watcher.stop()
            scheduler.stop()
            scanner.wait_for_scan(timeout=2.0)
            dedup.wait_for_dedup(timeout=2.0)
            ocr.unload(wait=False)
            embedder.unload_all(wait=False)
            if recovery:
                await recovery
            finish_session(db, search_engine.performance())
            db.close()

    # Disable Swagger UI / ReDoc so no external CDN resources are ever requested.
    app = FastAPI(
        title="Local File Assistant Core",
        version="0.3.0",
        docs_url=None,
        redoc_url=None,
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )
    app.state.config = config
    app.state.config_path = resolved_config_path
    app.state.db = db
    app.state.scanner = scanner
    app.state.dedup = dedup
    app.state.rules = rules
    app.state.tx = tx
    app.state.watcher = watcher
    app.state.watcher_paused = not start_watcher
    app.state.ocr = ocr
    app.state.embedder = embedder
    app.state.llm = llm
    app.state.scheduler = scheduler
    app.state.search_engine = search_engine
    app.state.on_hotkey_change = on_hotkey_change
    app.state.on_watcher_change = on_watcher_change
    app.state.session_token = secrets.token_urlsafe(32)
    allowed_host = urlsplit(local_origin).netloc

    @app.middleware("http")
    async def protect_local_session(request: Request, call_next):
        if request.headers.getlist("host") != [allowed_host]:
            return JSONResponse({"detail": "Unrecognized local Host"}, status_code=400)
        origins = request.headers.getlist("origin")
        if origins and origins != [local_origin]:
            return JSONResponse({"detail": "Unrecognized request Origin"}, status_code=403)
        if request.url.path.startswith("/api/"):
            credentials = request.headers.getlist("x-lfa-session")
            if len(credentials) != 1 or not secrets.compare_digest(
                credentials[0].encode("utf-8"), app.state.session_token.encode("ascii")
            ):
                return JSONResponse({"detail": "Local session required"}, status_code=401)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' blob:; connect-src 'self'; base-uri 'none'; "
            "form-action 'none'; frame-ancestors 'none'"
        )
        return response

    app.include_router(api_router)

    if os.path.isdir(UI_DIR):
        app.mount("/static", StaticFiles(directory=UI_DIR), name="ui-static")

    @app.get("/", include_in_schema=False)
    def serve_ui_index() -> FileResponse:
        index_path = os.path.join(UI_DIR, "index.html")
        if not os.path.isfile(index_path):
            raise HTTPException(status_code=404, detail="UI bundle not found")
        return FileResponse(index_path, media_type="text/html; charset=utf-8")

    return app


_default_app: FastAPI | None = None


def __getattr__(name: str) -> Any:
    global _default_app
    if name == "app":
        if _default_app is None:
            _default_app = create_app()
        return _default_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if __name__ == "__main__":
    import uvicorn

    app_instance = create_app()
    print(f"Open the local session in your browser: http://127.0.0.1:8765/#session={app_instance.state.session_token}")
    uvicorn.run(
        app_instance,
        host="127.0.0.1",
        port=8765,
        reload=False,
    )
