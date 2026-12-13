from __future__ import annotations

import atexit
import http.client
import importlib.util
import json
import logging
import os
import socket
import sys
import tempfile
import threading
import time
import weakref
from typing import Any
from urllib.parse import urlsplit
from logging.handlers import RotatingFileHandler
from pathlib import Path

from core.offline import configure_offline, restrict_python_network

configure_offline()
if __name__ == "__main__":
    restrict_python_network()

import uvicorn
import webview

from core.config import CONFIG_LOCK, AppConfig, default_config_path, load_config, save_config
from core.path_utils import normalize_path, open_with_default_app, reveal_in_explorer, to_os_path
from desktop.hotkey import GlobalHotkeyController
from desktop.tray import TrayController
from core.paths import is_frozen, resource_path, runtime_path, single_instance

logger = logging.getLogger(__name__)

def find_available_port(host: str = "127.0.0.1", preferred_port: int = 8765) -> int:
    """Return preferred_port if free on host, otherwise bind port 0 to get an ephemeral port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, preferred_port))
            return int(s.getsockname()[1])
        except OSError:
            pass
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


class _ThreadSafeUvicornServer(uvicorn.Server):
    """Uvicorn server subclass that skips signal handler registration outside the main thread."""

    def install_signal_handlers(self) -> None:
        return None


class UvicornServerThread:
    """Runs FastAPI via Uvicorn in a background thread bound strictly to 127.0.0.1."""

    def __init__(self, app: Any, *, host: str = "127.0.0.1", port: int = 8765) -> None:
        self.host = host
        self.port = port
        self._config = uvicorn.Config(
            app,
            host=host,
            port=port,
            log_level="warning",
            access_log=False,
            log_config=None,
        )
        self._server = _ThreadSafeUvicornServer(self._config)
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start_and_wait(self, timeout: float = 30.0) -> None:
        if self.is_alive:
            return
        self._error = None
        started_at = time.monotonic()

        def _run() -> None:
            try:
                self._server.run()
            except BaseException as exc:
                self._error = exc
                logger.exception("Uvicorn server thread crashed: %s", exc)

        self._thread = threading.Thread(
            target=_run,
            name="file-assistant-uvicorn",
            daemon=True,
        )
        self._thread.start()

        deadline = started_at + timeout
        while time.monotonic() < deadline:
            if self._error is not None:
                raise RuntimeError(f"Failed starting Uvicorn: {self._error}")
            if self._server.started:
                elapsed = time.monotonic() - started_at
                if elapsed >= 2.0:
                    logger.info("Uvicorn server started in %.2fs", elapsed)
                return
            if not self._thread.is_alive():
                raise RuntimeError("Uvicorn server thread exited before becoming ready")
            time.sleep(0.03)
        raise TimeoutError(f"Uvicorn server did not start within {timeout}s")

    def stop(self, timeout: float = 5.0) -> None:
        self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                self._server.force_exit = True
                self._thread.join(timeout=2.0)
            self._thread = None


class DesktopBridge:
    """Python bridge exposed to the offline frontend via window.pywebview.api."""

    def __init__(self, app_host: DesktopApplication) -> None:
        self._host = app_host

    def hide_window(self) -> dict[str, Any]:
        self._host.hide_window()
        return {"ok": True}

    def show_window(self) -> dict[str, Any]:
        self._host.show_window()
        return {"ok": True}

    def toggle_window(self) -> dict[str, Any]:
        self._host.toggle_window()
        return {"ok": True}

    def minimize_window(self) -> dict[str, Any]:
        self._host.minimize_window()
        return {"ok": True}

    def toggle_maximize(self) -> dict[str, Any]:
        maximized = self._host.toggle_maximize()
        return {"ok": True, "maximized": maximized}

    def pick_folder(self) -> str | None:
        return self._host.pick_folder()

    def open_file(self, path: str) -> dict[str, Any]:
        norm = self._host.config.authorize_path(path, archive=True)
        if not os.path.exists(to_os_path(norm)):
            raise FileNotFoundError(f"文件不存在或已被移动: {norm}")
        open_with_default_app(norm)
        return {"ok": True}

    def reveal_in_explorer(self, path: str) -> dict[str, Any]:
        norm = self._host.config.authorize_path(path, archive=True)
        if not os.path.exists(to_os_path(norm)):
            raise FileNotFoundError(f"文件不存在或已被移动: {norm}")
        reveal_in_explorer(norm)
        return {"ok": True}

    def update_hotkey(self, hotkey: str) -> dict[str, Any]:
        canonical = self._host.update_hotkey(hotkey)
        return {"ok": True, "hotkey": canonical}

    def toggle_watcher(self) -> dict[str, Any]:
        running = self._host.toggle_watcher()
        return {"ok": True, "running": running}

    def quit_app(self) -> dict[str, Any]:
        threading.Thread(target=self._host.quit_app, daemon=True).start()
        return {"ok": True}


class DesktopApplication:
    """Coordinates FastAPI backend, pywebview window, pystray tray, and pynput hotkey."""

    WIDTH = 980
    HEIGHT = 660

    def __init__(self, config_path: str | None = None) -> None:
        from main import create_app

        self.config_path = default_config_path(config_path)
        self.config: AppConfig = load_config(self.config_path)
        if not os.path.exists(self.config_path):
            save_config(self.config, self.config_path)

        self.port = find_available_port("127.0.0.1", 8765)
        self.api_app = create_app(
            config=self.config,
            config_path=self.config_path,
            start_watcher=True,
            sync_on_startup=True,
            on_hotkey_change=self._handle_api_hotkey_change,
            on_watcher_change=lambda _running: self.tray_ctrl.update_menu(),
            local_origin=f"http://127.0.0.1:{self.port}",
        )
        self.server = UvicornServerThread(self.api_app, host="127.0.0.1", port=self.port)
        self.hotkey_ctrl = GlobalHotkeyController(self.config.hotkey, self.toggle_window)
        self.tray_ctrl = TrayController(
            on_open=self.show_window,
            on_toggle_watcher=self.toggle_watcher,
            on_scan=self.trigger_background_scan,
            on_quit=self.quit_app,
            is_watcher_running=lambda: self.api_app.state.watcher.is_running,
            get_hotkey=lambda: self.hotkey_ctrl.current_hotkey,
        )
        self.window: webview.Window | None = None
        self._state_lock = threading.Lock()
        self._visible = True
        self._minimized = False
        self._maximized = False
        self._quitting = False
        self._cleaned_up = False
        self._atexit_ref = weakref.ref(self)
        atexit.register(_atexit_cleanup_desktop, self._atexit_ref)

    def _handle_api_hotkey_change(self, new_hotkey: str) -> None:
        canonical = self.hotkey_ctrl.update(new_hotkey)
        self.config.hotkey = canonical
        self.tray_ctrl.update_menu()

    def update_hotkey(self, new_hotkey: str) -> str:
        with CONFIG_LOCK:
            canonical = self.hotkey_ctrl.update(new_hotkey)
            self.config.hotkey = canonical
            save_config(self.config, self.config_path)
        self.tray_ctrl.update_menu()
        return canonical

    def toggle_watcher(self) -> bool:
        watcher = self.api_app.state.watcher
        if watcher.is_running:
            watcher.stop()
            self.api_app.state.watcher_paused = True
        elif self.config.enable_watchdog:
            if self.config.resolved_watch_dirs:
                watcher.start()
            self.api_app.state.watcher_paused = False
        self.tray_ctrl.update_menu()
        return watcher.is_running

    def trigger_background_scan(self) -> None:
        scanner = self.api_app.state.scanner
        started, _ = scanner.start_background_scan(source="tray")
        if started:
            with self._state_lock:
                win = self.window
                visible = self._visible and not self._quitting
            if win is not None and visible:
                try:
                    win.evaluate_js("window.__lfaOnScanStarted && window.__lfaOnScanStarted();")
                except Exception as exc:
                    logger.debug("trigger_background_scan notify warning: %s", exc)

    def pick_folder(self) -> str | None:
        win = self.window
        if win is None:
            return None
        try:
            result = win.create_file_dialog(webview.FileDialog.FOLDER)
            if result and len(result) > 0:
                return normalize_path(result[0])
        except Exception as exc:
            logger.warning("Folder dialog failed: %s", exc)
        return None

    def _is_native_minimized(self, win: Any) -> bool:
        if os.name != "nt" or win is None:
            return False
        try:
            native = getattr(win, "native", None)
            handle = getattr(native, "Handle", None)
            if handle is not None:
                hwnd = int(handle.ToInt64()) if hasattr(handle, "ToInt64") else int(handle)
                if hwnd:
                    import ctypes
                    return bool(ctypes.windll.user32.IsIconic(hwnd))
        except Exception:
            pass
        return False

    def show_window(self) -> None:
        with self._state_lock:
            win = self.window
            if win is None or self._quitting:
                return
            self._visible = True
            self._minimized = False
            should_maximize = self._maximized
        try:
            win.show()
            win.restore()
            if should_maximize:
                win.maximize()
            win.evaluate_js("window.__lfaOnShow && window.__lfaOnShow();")
        except Exception as exc:
            logger.debug("show_window warning: %s", exc)

    def hide_window(self) -> None:
        with self._state_lock:
            win = self.window
            if win is None:
                return
            self._visible = False
            self._minimized = False
        try:
            win.hide()
        except Exception as exc:
            logger.debug("hide_window warning: %s", exc)

    def toggle_window(self) -> None:
        with self._state_lock:
            win = self.window
            currently_visible = self._visible
            currently_minimized = self._minimized
        if currently_visible and not currently_minimized and not self._is_native_minimized(win):
            self.hide_window()
        else:
            self.show_window()

    def minimize_window(self) -> None:
        with self._state_lock:
            win = self.window
            if win is None or self._quitting:
                return
            self._minimized = True
        try:
            win.minimize()
        except Exception as exc:
            logger.debug("minimize_window warning: %s", exc)

    def toggle_maximize(self) -> bool:
        with self._state_lock:
            win = self.window
            if win is None or self._quitting:
                return self._maximized
            next_state = not self._maximized
            self._maximized = next_state
            self._minimized = False
        try:
            if next_state:
                win.maximize()
            else:
                win.restore()
        except Exception as exc:
            logger.debug("toggle_maximize warning: %s", exc)
        return next_state

    def _on_window_closing(self) -> bool:
        with self._state_lock:
            quitting = self._quitting
        if not quitting:
            self.hide_window()
            return False
        return True

    def _cleanup(self) -> None:
        with self._state_lock:
            if self._cleaned_up:
                return
            self._cleaned_up = True
            self._quitting = True

        cleanup_steps = [
            ("hotkey", self.hotkey_ctrl.stop),
            ("tray", self.tray_ctrl.stop),
            ("watcher", lambda: self.api_app.state.watcher.stop()),
            ("scheduler", lambda: self.api_app.state.scheduler.stop()),
            ("ocr", lambda: self.api_app.state.ocr.unload(wait=False)),
            ("embedder", lambda: self.api_app.state.embedder.unload_all(wait=False)),
            ("llm", lambda: self.api_app.state.llm.shutdown()),
            ("server", self.server.stop),
            ("database", lambda: self.api_app.state.db.close()),
        ]
        for name, fn in cleanup_steps:
            try:
                fn()
            except Exception as exc:
                logger.warning("Cleanup step '%s' raised: %s", name, exc)

        try:
            self.api_app.state.scanner.cancel_scan()
            self.api_app.state.dedup.cancel_dedup()
            self.api_app.state.scanner.wait_for_scan(timeout=2.0)
            self.api_app.state.dedup.wait_for_dedup(timeout=2.0)
        except Exception:
            pass

    def quit_app(self) -> None:
        with self._state_lock:
            self._quitting = True
            win = self.window
        self._cleanup()
        if win is not None:
            try:
                win.destroy()
            except Exception:
                pass

    def _compute_center_coords(self) -> tuple[int | None, int | None]:
        try:
            screens = webview.screens
            if screens:
                s = screens[0]
                x = max(0, int((s.width - self.WIDTH) / 2))
                y = max(0, int((s.height - self.HEIGHT) / 2.2))
                return x, y
        except Exception:
            pass
        return None, None

    def run(self) -> None:
        self.server.start_and_wait()
        x, y = self._compute_center_coords()
        bridge = DesktopBridge(self)

        self.window = webview.create_window(
            title="本地文件助手",
            url=f"{self.server.url}/#session={self.api_app.state.session_token}",
            js_api=bridge,
            width=self.WIDTH,
            height=self.HEIGHT,
            min_size=(780, 520),
            x=x,
            y=y,
            frameless=True,
            easy_drag=False,
            shadow=True,
            hidden=False,
        )
        self.window.events.closing += self._on_window_closing
        if os.name == "nt":
            webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = False
            self.window.events.before_show += self._restrict_webview

        def _on_loaded() -> None:
            try:
                self.hotkey_ctrl.start()
            except Exception as exc:
                logger.warning("Failed starting global hotkey %s: %s", self.config.hotkey, exc)
            self.tray_ctrl.start()

        try:
            webview.start(_on_loaded, gui="edgechromium")
        finally:
            self._cleanup()

    def _restrict_webview(self) -> None:
        control = self.window.native.webview
        expected = urlsplit(self.server.url)

        def local(uri) -> bool:
            try:
                candidate = urlsplit(str(uri))
                if candidate.scheme == "blob":
                    inner = urlsplit(candidate.path)
                    return (inner.scheme, inner.netloc) == (expected.scheme, expected.netloc)
                return (candidate.scheme, candidate.netloc) == (expected.scheme, expected.netloc)
            except ValueError:
                return False

        def install(core) -> None:
            def navigation(_sender, args):
                if not local(args.Uri):
                    args.Cancel = True

            def block_window(_sender, args):
                args.Handled = True

            def resource(_sender, args):
                if not local(args.Request.Uri):
                    args.Response = core.Environment.CreateWebResourceResponse(None, 403, "Forbidden", "")

            try:
                from Microsoft.Web.WebView2.Core import CoreWebView2WebResourceContext  # type: ignore[import-untyped]
                all_ctx = CoreWebView2WebResourceContext.All
            except Exception:
                all_ctx = 0
            try:
                core.AddWebResourceRequestedFilter("*", all_ctx)
            except Exception as exc:
                logger.debug("AddWebResourceRequestedFilter warning: %s", exc)
            core.NavigationStarting += navigation
            core.FrameNavigationStarting += navigation
            core.NewWindowRequested += block_window
            core.WebResourceRequested += resource

        if control.CoreWebView2 is not None:
            install(control.CoreWebView2)
        else:
            def initialized(sender, args):
                if args.IsSuccess:
                    install(sender.CoreWebView2)

            control.CoreWebView2InitializationCompleted += initialized


def _atexit_cleanup_desktop(app_ref: weakref.ref[DesktopApplication]) -> None:
    inst = app_ref()
    if inst is not None:
        inst._cleanup()


def configure_desktop_logging() -> None:
    log_dir = runtime_path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(runtime_path("logs", "file_assistant.log"),
                                  maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8")
    logging.basicConfig(handlers=[handler], level=logging.INFO, force=True,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")


def smoke_test() -> None:
    """Exercise real packaged assets and SQLite without opening the desktop window."""
    from PIL import Image
    from main import create_app

    with Image.open(resource_path("assets", "tray.ico")) as icon:
        icon.load()
    if os.name == "nt":
        import webview.platforms.edgechromium

        logger.info("SMOKE: WebView2 managed assemblies loaded")
    for module in ("onnxruntime", "rapidocr_onnxruntime", "tokenizers"):
        if importlib.util.find_spec(module):
            __import__(module)
            logger.info("SMOKE: optional inference module loaded: %s", module)
    data_dir = runtime_path("data")
    data_dir.mkdir(parents=True, exist_ok=True)
    with (tempfile.TemporaryDirectory(prefix="smoke-", dir=data_dir) as directory,
          tempfile.TemporaryDirectory(prefix="lfa-samples-") as samples):
        scratch = Path(directory)
        documents = Path(samples) / "documents"
        documents.mkdir()
        (documents / "离线验收.txt").write_text("packaged smoke sample", encoding="utf-8")
        cfg = AppConfig(data_dir=str(scratch / "state"), watch_dirs=[str(documents)])
        port = find_available_port(preferred_port=0)
        app = create_app(cfg, config_path=str(scratch / "config.json"), start_watcher=False,
                         start_scheduler=False, local_origin=f"http://127.0.0.1:{port}")
        server = UvicornServerThread(app, port=port)
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        headers = {"X-LFA-Session": app.state.session_token, "Content-Type": "application/json"}

        def request(method: str, path: str, body=None) -> bytes:
            conn.request(method, path, body, headers)
            response = conn.getresponse()
            content = response.read()
            if response.status != 200:
                raise RuntimeError(f"Smoke test failed at {path}: HTTP {response.status}")
            return content

        try:
            server.start_and_wait()
            if b"/static/app.js" not in request("GET", "/") or not request("GET", "/static/app.js"):
                raise RuntimeError("Packaged UI is incomplete")
            if os.name == "nt" and not json.loads(request("GET", "/api/config"))["recycle_available"]:
                raise RuntimeError("Modern Windows recycle provider unavailable")
            scan = json.loads(request("POST", "/api/scan", b"{}"))
            if scan["stats"]["indexed"] != 1:
                raise RuntimeError("Smoke test did not index its sample")
            results = json.loads(request("GET", "/api/search?q=smoke&mode=semantic"))
            if results["total"] != 1 or not results["degraded_reason"]:
                raise RuntimeError("Packaged zero-model search did not return its sample")
            if not json.loads(request("POST", "/api/diagnostics/check", b"{}")).get("healthy"):
                raise RuntimeError("Packaged index check failed")
            if json.loads(request("GET", "/api/diagnostics"))["search"]["semantic"]["count"] != 1:
                raise RuntimeError("Packaged search timing missing")
            with app.state.db.read_conn() as sqlite:
                version = sqlite.execute("SELECT vec_version()").fetchone()[0]
            from ai.ocr import OfflineOCREngine

            ocr = OfflineOCREngine(load_config(runtime_path("data", "config.json")))
            if ocr.is_ready():
                from PIL import ImageDraw

                sample = scratch / "ocr.png"
                with Image.new("RGB", (800, 200), "white") as image:
                    ImageDraw.Draw(image).text((50, 60), "LOCAL OCR TEST", fill="black", font_size=52)
                    image.save(sample)
                try:
                    result = ocr.extract_text(str(sample))
                    if result.skipped_reason or "OCR" not in result.text.upper():
                        raise RuntimeError(f"Configured external OCR failed: {result}")
                    logger.info("SMOKE: external OCR model inference recognized %d line(s)", result.line_count)
                finally:
                    ocr.unload()
        finally:
            conn.close()
            worker = server._thread
            server.stop()
            if worker is not None and worker.is_alive():
                raise RuntimeError("Smoke-test backend did not shut down")
    logger.info("SMOKE PASS: UI, tray icon, scan, semantic fallback, sqlite-vec %s, clean shutdown", version)


def desktop_entry() -> int:
    smoke = sys.argv[1:] == ["--smoke-test"]
    try:
        with single_instance() as acquired:
            if not acquired:
                if os.name == "nt" and not smoke:
                    import ctypes

                    ctypes.windll.user32.MessageBoxW(None, "程序已运行，请从托盘打开。", "本地文件助手", 0x40)
                return 3
            configure_desktop_logging()
            if smoke:
                smoke_test()
            else:
                desktop = DesktopApplication()
                try:
                    desktop.run()
                finally:
                    desktop._cleanup()
        return 0
    except Exception as exc:
        logger.exception("Desktop startup failed")
        if os.name == "nt" and not smoke:
            import ctypes

            ctypes.windll.user32.MessageBoxW(None, f"启动失败。请查看 logs/file_assistant.log。\n{exc}", "本地文件助手", 0x10)
        return 1


if __name__ == "__main__":
    sys.exit(desktop_entry())
