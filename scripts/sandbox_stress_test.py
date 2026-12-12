"""Exercise the local backend and process cleanup using disposable files."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.offline import configure_offline
from scripts.check_offline import install_loopback_audit, line, read_user_config, require, running_backend


MIB = 1024 * 1024


def lock_child(file, marker):
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    create.restype = wintypes.HANDLE
    # Permit reads and writes; deny delete sharing, which also blocks rename.
    handle = create(file, 0x80000000, 3, None, 3, 0, None)
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        Path(marker).touch()
        sys.stdin.buffer.read(1)
    finally:
        kernel.CloseHandle(wintypes.HANDLE(handle))


@contextmanager
def external_lock(file, marker):
    proc = subprocess.Popen([sys._base_executable, str(__file__), "--lock-child", str(file), str(marker)],
                            stdin=subprocess.PIPE)
    try:
        deadline = time.monotonic() + 10
        while not marker.is_file():
            require(proc.poll() is None and time.monotonic() < deadline, "External lock worker did not become ready")
            time.sleep(0.02)
        line("PASS", f"Windows file handle held by external PID {proc.pid}, delete sharing denied")
        yield proc.pid
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def make_sparse(path, size):
    import ctypes
    import msvcrt
    from ctypes import wintypes

    with path.open("wb") as file:
        handle = wintypes.HANDLE(msvcrt.get_osfhandle(file.fileno()))
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        transferred = wintypes.DWORD()
        if not kernel.DeviceIoControl(handle, 0x000900C4, None, 0, None, 0, ctypes.byref(transferred), None):
            raise ctypes.WinError(ctypes.get_last_error())
        file.truncate(size)
        file.seek(0)
        file.write(b"sandbox sparse document\n")


def make_fixtures(root, files, sparse_mib):
    from PIL import Image

    watch = root / "documents"
    watch.mkdir()
    incoming = watch / "收件 & 校对" / "第一层" / "第二层"
    incoming.mkdir(parents=True)
    for index in range(files):
        path = incoming / f"move-样本 #{index:04d} [版本].txt"
        path.write_text(f"离线压测文档 {index}\n" + "摘要、编号和日期。\n" * 120, encoding="utf-8")
    locked = incoming / "move-外部占用.txt"
    locked.write_text("外部应用正在使用此文件。", encoding="utf-8")
    duplicate = "沙盒重复内容 duplicate-content-marker\n" * 30
    (watch / "副本 A.txt").write_text(duplicate, encoding="utf-8")
    (incoming / "副本 B - 不同文件名.txt").write_text(duplicate, encoding="utf-8")
    make_sparse(watch / "超大模拟文档.txt", sparse_mib * MIB)
    for index in range(4):
        with Image.new("RGB", (640 + 64 * index, 480), color=(80, 20 * index, 160)) as image:
            image.save(incoming / f"图片 {index}.png")
    return watch, locked


def snapshot(root):
    result = {}
    for path in root.rglob("*"):
        key = path.relative_to(root).as_posix()
        if path.is_dir():
            result[key] = ("directory",)
        else:
            info = path.stat()
            with path.open("rb") as file:
                result[key] = ("file", info.st_size, info.st_mtime_ns, hashlib.file_digest(file, "sha256").hexdigest())
    return result


class ResourceMonitor:
    def __init__(self):
        import psutil

        self.psutil = psutil
        self.parent = psutil.Process()
        self.initial = {(proc.pid, proc.create_time()) for proc in self.parent.children(recursive=True)}
        self.observed = set()
        self.phase = "standby"
        self.peaks = {}
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name="lfa-stress-rss")

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(timeout=3)
        require(not self.thread.is_alive(), "RSS monitor did not stop")

    def _record(self):
        with self.lock:
            parent_rss = self.parent.memory_info().rss
            child_rss = count = 0
            for proc in self.parent.children(recursive=True):
                try:
                    key = (proc.pid, proc.create_time())
                    if key not in self.initial:
                        self.observed.add(key)
                        child_rss += proc.memory_info().rss
                        count += 1
                except self.psutil.NoSuchProcess:
                    continue
            metrics = {"parent_rss_mib": round(parent_rss / MIB, 2),
                       "child_rss_mib": round(child_rss / MIB, 2),
                       "total_rss_mib": round((parent_rss + child_rss) / MIB, 2), "children": count}
            peak = self.peaks.setdefault(self.phase, metrics.copy())
            for key, value in metrics.items():
                peak[key] = max(peak[key], value)
            return metrics

    def _run(self):
        while not self.stop.wait(0.025):
            self._record()

    def mark(self, phase):
        with self.lock:
            self.phase = phase
        self._record()

    def report(self, label):
        current = self._record()
        line("METRIC", json.dumps({"phase": label, "current": current, "peak": self.peaks[self.phase]}, ensure_ascii=False))

    def check_children_exited(self):
        current = self._record()
        with self.lock:
            identities = list(self.observed)
        remaining = []
        for pid, creation in identities:
            try:
                proc = self.psutil.Process(pid)
                if proc.create_time() == creation:
                    remaining.append((pid, proc.status()))
            except self.psutil.NoSuchProcess:
                continue
        require(current["children"] == 0 and not remaining, f"Leaked children (including zombies): {remaining}")
        line("PASS", f"Verified exited: {len(identities)} observed child process identities; live=0, zombie=0")


def run_file_workflow(backend, watch, locked, sandbox, files, resources):
    baseline = snapshot(watch)
    resources.mark("scan")
    with external_lock(locked, sandbox / "locked.ready") as locked_pid:
        start = time.perf_counter()
        first = backend.request("POST", "/api/scan", {})["stats"]
        require(first["scanned"] == files + 8 and first["errors"] == 0, f"Unexpected full scan: {first}")
        line("PASS", f"Full scan in {time.perf_counter() - start:.3f}s: {first}")
        resources.report("scan")
        modified = locked.parent / "move-样本 #0000 [版本].txt"
        original = modified.read_bytes()
        modified.write_bytes(original + b"\nincremental edit")
        inc = backend.request("POST", "/api/scan", {})["stats"]
        require(inc["indexed"] == 1 and inc["skipped_unchanged"] == files + 7, f"Unexpected incremental scan: {inc}")
        line("PASS", f"Incremental scan with one edit: {inc}")
        modified.write_bytes(original)
        expected_mtime = baseline[modified.relative_to(watch).as_posix()][2]
        os.utime(modified, ns=(modified.stat().st_atime_ns, expected_mtime))
        backend.request("POST", "/api/scan", {})

        dedup = backend.request("GET", "/api/dedup")
        require(dedup["total_groups"] == 1 and dedup["total_duplicate_files"] == 2, f"Unexpected duplicate groups: {dedup}")
        line("PASS", f"Dedup groups=1, files=2, wasted_bytes={dedup['wasted_bytes']}")
        archive = watch / "按规则归档" / "结果"
        plan = backend.request("POST", "/api/rules/plan", {"rules": [{
            "name": "Sandbox archive", "condition": {"extensions": [".txt"], "filename_regex": "^move-"},
            "action": {"type": "move", "target_dir": str(archive)},
        }]})
        require(plan["executable_count"] == files + 1 and snapshot(watch) == baseline, "Dry-Run changed the tree or omitted an item")
        line("PASS", f"Dry-Run items={plan['executable_count']}; unchanged paths, sizes, mtimes and SHA-256")
        result = backend.request("POST", "/api/rules/execute", {"plan_id": plan["plan_id"]})
        failures = [item for item in result["logs"] if item["status"] == "failed"]
        require(result["succeeded_items"] == files and len(failures) == 1 and
                Path(failures[0]["src_path"]) == locked and locked.is_file() and
                not (archive / locked.name).exists() and "[WinError 32]" in failures[0]["error_message"],
                f"Expected only the externally locked file to stay put: {failures}")
        line("PASS", f"Execute applied={files}; locked file preserved, logged as failed: {failures[0]['error_message']}")
        rollback = backend.request("POST", f"/api/tx/rollback/{result['batch_id']}", {})
        require(rollback["status"] == "rolled_back" and rollback["restored_items"] == files, "Rollback failed")
        require(snapshot(watch) == baseline, "Directory snapshot after rollback differs from original")
        line("PASS", f"Rollback restored={files}, removed_dirs={len(rollback['cleaned_dirs'])}; full tree snapshot matches")


SHIM = r'''
import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

p = argparse.ArgumentParser()
p.add_argument('--port', type=int, required=True)
p.add_argument('--api-key', required=True)
args, _ = p.parse_known_args()
resident = bytearray(8 * 1024 * 1024)

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == '/health' else 404)
        self.end_headers()

    def do_POST(self):
        if self.path != '/v1/chat/completions' or self.headers.get('Authorization') != 'Bearer ' + args.api_key:
            self.send_error(403)
            return
        self.rfile.read(int(self.headers['Content-Length']))
        content = json.dumps({'summary': 'Sandbox loopback test', 'tags': ['sandbox']})
        payload = json.dumps({'choices': [{'message': {'content': content}}]}).encode()
        self.send_response(200)
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

HTTPServer(('127.0.0.1', args.port), Handler).serve_forever()
'''


def run_llm_lifecycle(sandbox, user_config, required, resources):
    from ai.llm_manager import OnDemandLLMManager
    from app import find_available_port
    from core.path_utils import file_identity

    model_paths = (user_config.model_path("llama_server_bin"), user_config.model_path("llm_model_path"))
    real = all(model_paths)
    if any(model_paths):
        require(real and all(file_identity(path)[2] > 0 for path in model_paths),
                "Configured llama-server and GGUF must both be nonempty local files")
    require(real or not required, "--require-llama needs a configured local binary and GGUF")
    config = user_config.model_copy(update={"data_dir": str(sandbox / "state"),
                                           "llm_port": find_available_port(preferred_port=0),
                                           "llm_idle_timeout_seconds": 2})
    if real:
        manager = OnDemandLLMManager(config, reaper_interval_seconds=0.1)
        label = "real llama-server and configured GGUF"
    else:
        shim = sandbox / "local_completion_fixture.py"
        shim.write_text(SHIM, encoding="utf-8")
        marker = sandbox / "shim.model"
        marker.write_text("Lifecycle-only fixture, no model weights", encoding="utf-8")
        config.llama_server_bin = sys._base_executable
        config.llm_model_path = str(marker)

        class ShimManager(OnDemandLLMManager):
            def _spawn(self, cmd):
                super()._spawn([sys._base_executable, str(shim), *cmd[1:]])

        manager = ShimManager(config, reaper_interval_seconds=0.1)
        label = "real loopback shim subprocess (no GGUF inference)"
        line("SKIP", "Real llama-server/GGUF unavailable; exercising start, HTTP, idle reaper and OS process exit with a local shim")
    resources.mark("llm active")
    try:
        reply = manager._chat_completion([{"role": "user", "content": "Reply with a short local test acknowledgement."}])
        pid = manager.status()["pid"]
        require(pid and reply.strip(), f"{label} did not return a completion")
        resources.report("llm active")
        start = time.monotonic()
        deadline = start + 12
        while manager.status()["running"] and time.monotonic() < deadline:
            time.sleep(0.05)
        require(not manager.status()["running"], f"Idle reaper did not terminate PID {pid}")
        resources.mark("llm reaped")
        resources.report("llm reaped")
        line("PASS", f"{label}: PID {pid} automatically reaped after {time.monotonic() - start:.2f}s")
    finally:
        manager.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files", type=int, default=80, help="Number of movable documents (default: 80)")
    parser.add_argument("--sparse-mib", type=int, default=1024, help="Logical sparse document size in MiB")
    parser.add_argument("--config", help="Read LLM configuration from this local file")
    parser.add_argument("--require-llama", action="store_true", help="Require real llama-server and GGUF, with no shim fallback")
    parser.add_argument("--portable-root", type=Path, help="Resolve models and bin under this portable installation")
    args = parser.parse_args()
    if args.portable_root:
        args.portable_root = args.portable_root.resolve()
    config_path = Path(args.config).absolute() if args.config else None
    if not 1 <= args.files <= 5000 or not 32 <= args.sparse_mib <= 8192:
        parser.error("files must be 1–5000 and sparse-mib must be 32–8192")
    if os.name != "nt":
        parser.error("This verifier needs Windows delete-sharing and a sparse-capable Windows filesystem")
    configure_offline()
    os.chdir(ROOT)
    attempts = install_loopback_audit()
    from core.config import AppConfig

    try:
        _, user_config = read_user_config(config_path, args.portable_root)
        with tempfile.TemporaryDirectory(prefix="lfa-stress-") as directory, ResourceMonitor() as resources:
            sandbox = Path(directory)
            watch, locked = make_fixtures(sandbox, args.files, args.sparse_mib)
            line("INFO", f"Disposable fixture: {args.files + 8} files, {args.sparse_mib} MiB logical sparse document")
            config = AppConfig(watch_dirs=[str(watch)], data_dir=str(sandbox / "state"), models_dir=str(sandbox / "models"))
            try:
                with running_backend(config) as backend:
                    resources.mark("standby")
                    resources.report("standby")
                    run_file_workflow(backend, watch, locked, sandbox, args.files, resources)
                    run_llm_lifecycle(sandbox, user_config, args.require_llama, resources)
            finally:
                resources.mark("shutdown")
                resources.report("shutdown")
                resources.check_children_exited()
        require(not attempts, f"Non-loopback Python networking attempted: {attempts}")
        line("PASS", "Python non-loopback attempts=0; sandbox removed")
        return 0
    except Exception as exc:
        line("FAIL", f"{type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    if sys.argv[1:2] == ["--lock-child"]:
        lock_child(*sys.argv[2:])
    else:
        sys.exit(main())
