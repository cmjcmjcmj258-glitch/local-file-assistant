"""Check local assets, model setup, and zero-model backend startup."""

import argparse
import http.client
import importlib.util
import json
import os
import re
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.offline import LOOPBACK, OFFLINE_ENV, configure_offline, restrict_python_network


MODEL_PATHS = {
    "ocr_det_model_path": "ocr/ch_PP-OCRv4_det_infer.onnx",
    "ocr_rec_model_path": "ocr/ch_PP-OCRv4_rec_infer.onnx",
    "ocr_cls_model_path": "ocr/ch_ppocr_mobile_v2.0_cls_infer.onnx",
    "text_embedding_model_path": "bge-small-zh/model.onnx",
    "text_embedding_tokenizer_path": "bge-small-zh/tokenizer.json",
    "clip_text_model_path": "chinese-clip/text.onnx",
    "clip_image_model_path": "chinese-clip/image.onnx",
    "clip_tokenizer_path": "chinese-clip/tokenizer.json",
    "llama_server_bin": "bin/llama-server.exe",
    "llm_model_path": "llama/qwen2.5-3b-instruct-q4_k_m.gguf",
}
URL = re.compile(r'''https?://[^\s"'<>`\\(){};,]+''', re.IGNORECASE)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def line(status, message):
    print(f"[{status}] {message}", flush=True)


def install_loopback_audit():
    """Enforce and record Python networking in this short-lived verifier."""
    attempts = []
    restrict_python_network(lambda event, host: attempts.append((event, host)))
    return attempts


def read_user_config(path=None, portable_root=None):
    from core.config import default_config_path, load_config
    from core.paths import runtime_path

    root = Path(portable_root).resolve() if portable_root else None
    path = Path(path or (root / "data/config.json" if root else default_config_path()))
    if root is None and path.parent.name.lower() == "data" and (path.parent.parent / "FileAssistant.exe").is_file():
        root = path.parent.parent.resolve()
    config = load_config(path)
    if root:
        for field in MODEL_PATHS:
            setattr(config, field, config.model_path(field, portable_root=root))
        config.models_dir = str(runtime_path("models", config.models_dir, portable_root=root))
    return path, config



def scan_ui():
    files = sorted(path for path in (ROOT / "ui").rglob("*") if path.is_file())
    errors = []
    for file in files:
        raw = file.read_bytes()
        encoding = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8"
        for number, source in enumerate(raw.decode(encoding, errors="replace").splitlines(), 1):
            for match in URL.finditer(source):
                try:
                    url = urlsplit(match[0])
                    allowed = url.hostname in LOOPBACK and url.username is None and url.password is None
                except ValueError:
                    allowed = False
                if not allowed:
                    errors.append(f"{file.relative_to(ROOT)}:{number} {match[0]}")
    line("PASS" if files and not errors else "FAIL", f"UI audit: {len(files)} files, {len(errors)} external references")
    for error in errors:
        line("FAIL", error)
    return bool(files) and not errors


def check_models(config, required):
    from core.path_utils import checked_path, is_subpath, to_os_path

    docs = (ROOT / "MODELS_SETUP.md").read_text(encoding="utf-8")
    root = Path(config.resolved_models_dir)
    root_exists = os.path.isdir(to_os_path(root))
    line("PASS" if root_exists else "SKIP", f"models_dir: {root} ({'present' if root_exists else 'optional directory absent'})")
    success = True
    for field, suggested in MODEL_PATHS.items():
        declared = all(part in docs for part in Path(suggested).parts) and field in docs
        configured = getattr(config, field)
        try:
            default_path = (ROOT / suggested) if field == "llama_server_bin" else (root / suggested)
            candidate = checked_path(config.model_path(field) or default_path)
            exists = os.path.isfile(to_os_path(candidate))
            nonempty = exists and os.path.getsize(to_os_path(candidate)) > 0
        except (ValueError, OSError) as exc:
            line("FAIL", f"{field}: {exc}")
            success = False
            continue
        suffix = Path(suggested).suffix.casefold()
        if not declared or (configured and (not nonempty or Path(candidate).suffix.casefold() != suffix)) or (exists and not nonempty):
            success = False
            line("FAIL", f"{field}: {candidate} (missing, empty, wrong file type, or inconsistent with model guide)")
        elif configured:
            placement = "configured model root" if is_subpath(candidate, root) else "explicit custom local path"
            line("PASS", f"{field}: {candidate} ({placement}, {os.path.getsize(to_os_path(candidate))} bytes)")
        else:
            success &= not required
            detail = "found on disk, not configured" if nonempty else "optional, not configured or installed"
            line("FAIL" if required else "SKIP", f"{field}: {candidate} ({detail})")
    for dependency in ("onnxruntime", "rapidocr_onnxruntime", "tokenizers"):
        present = importlib.util.find_spec(dependency) is not None
        success &= present or not required
        line("PASS" if present else "FAIL" if required else "SKIP", f"Optional module {dependency}: {'installed' if present else 'absent'}")
    return success


class LocalBackend:
    def __init__(self, app, port):
        self.app = app
        self.port = port

    def request(self, method, path, payload=None, *, expected=200):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
        try:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
            conn.request(method, path, body=body, headers={"Content-Type": "application/json",
                         "X-LFA-Session": self.app.state.session_token})
            response = conn.getresponse()
            raw = response.read()
            require(response.status == expected, f"{method} {path}: HTTP {response.status}, wanted {expected}: {raw[:400]!r}")
            return json.loads(raw) if "json" in response.getheader("Content-Type", "") else raw
        finally:
            conn.close()


@contextmanager
def running_backend(config):
    from app import UvicornServerThread, find_available_port
    from main import create_app

    port = find_available_port(preferred_port=0)
    app = create_app(config, start_watcher=False, start_scheduler=False, local_origin=f"http://127.0.0.1:{port}")
    server = UvicornServerThread(app, port=port)
    try:
        server.start_and_wait()
        yield LocalBackend(app, port)
    finally:
        worker = server._thread
        server.stop()
        require(worker is None or not worker.is_alive(), "Backend thread remained alive after shutdown")


def check_backend():
    from core.config import AppConfig

    with tempfile.TemporaryDirectory(prefix="lfa-offline-") as directory:
        temp = Path(directory)
        watch = temp / "documents"
        watch.mkdir()
        (watch / "离线验收.txt").write_text("offline backend smoke sample", encoding="utf-8")
        config = AppConfig(data_dir=str(temp / "state"), watch_dirs=[str(watch)], models_dir=str(temp / "models"))
        with running_backend(config) as backend:
            require(b"/static/app.js" in backend.request("GET", "/"), "Local UI bundle unavailable")
            status = backend.request("GET", "/api/status")
            require(status["offline_only"] and status["sqlite"]["journal_mode"] == "wal", "Offline status or SQLite WAL unavailable")
            scan = backend.request("POST", "/api/scan", {})["stats"]
            require(scan["indexed"] == 1, f"Expected one indexed file, received {scan}")
            search = backend.request("GET", "/api/search?mode=semantic&q=smoke")
            require(search["total"] == 1 and search["degraded_reason"], "Zero-model semantic fallback failed")
            file_id = search["items"][0]["id"]
            backend.request("POST", f"/api/ai/summarize/{file_id}", expected=503)
        line("PASS", f"Real loopback backend: WAL, indexed={scan['indexed']}, search fallback, LLM unavailable=503, clean shutdown")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="Local configuration file (default: LFA_CONFIG_PATH or data/config.json)")
    parser.add_argument("--require-models", action="store_true", help="Fail if optional models or AI packages are unavailable")
    parser.add_argument("--portable-root", type=Path, help="Resolve models and bin under this portable installation")
    args = parser.parse_args()
    if args.portable_root:
        args.portable_root = args.portable_root.resolve()
    config_path = Path(args.config).absolute() if args.config else None
    configure_offline()
    os.chdir(ROOT)
    attempts = install_loopback_audit()
    line("PASS", "Offline environment: " + ", ".join(f"{key}={os.environ[key]}" for key in OFFLINE_ENV if key.isupper()))
    ui_ok = scan_ui()
    model_ok = backend_ok = False
    try:
        path, config = read_user_config(config_path, args.portable_root)
        line("INFO", f"Configuration: {path} (defaults used if absent)")
        model_ok = check_models(config, args.require_models)
    except Exception as exc:
        line("FAIL", f"Model inventory: {exc}")
    try:
        check_backend()
        backend_ok = True
    except Exception as exc:
        line("FAIL", f"Backend smoke test: {exc}")
    line("FAIL" if attempts else "PASS", f"Python non-loopback attempts: {len(attempts)} {attempts or ''}")
    line("INFO", "Python socket audit covers this process. Native DLL, WebView2, and subprocess egress requires OS-level verification.")
    return 0 if ui_ok and model_ok and backend_ok and not attempts else 1


if __name__ == "__main__":
    sys.exit(main())
