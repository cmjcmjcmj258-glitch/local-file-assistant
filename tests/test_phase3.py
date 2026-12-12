from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest
from tests.conftest import local_client as TestClient

from ai.embedder import LocalEmbedder
from ai.llm_manager import OnDemandLLMManager
from ai.ocr import OCRResult, OfflineOCREngine
from core.config import AppConfig
from core.scheduler import BackgroundAIScheduler
from core.search import HybridSearchEngine
from main import create_app
from tests.conftest import create_jpeg_with_exif


def test_sqlite_vec_upsert_knn_and_cascade_delete(env):
    ws: Path = env["workspace"]
    scanner = env["scanner"]
    db = env["db"]

    assert db.vec_available is True

    f1 = ws / "finance_report.txt"
    f2 = ws / "travel_plan.txt"
    f1.write_text("annual finance budget", encoding="utf-8")
    f2.write_text("summer vacation itinerary", encoding="utf-8")
    scanner.scan_paths()

    r1 = db.get_file_by_path(str(f1))
    r2 = db.get_file_by_path(str(f2))
    assert r1 is not None and r2 is not None

    v1 = np.zeros(512, dtype=np.float32)
    v1[0] = 1.0
    v2 = np.zeros(512, dtype=np.float32)
    v2[1] = 1.0
    db.upsert_text_embedding(r1["id"], v1)
    db.upsert_text_embedding(r2["id"], v2)

    q = np.zeros(512, dtype=np.float32)
    q[0] = 0.98
    q[1] = 0.10
    hits = db.search_text_embeddings(q, limit=5)
    assert len(hits) == 2
    assert hits[0][0] == r1["id"]

    # Deleting file cleans vec_text_embeddings
    assert db.delete_file_by_path(str(f1)) is True
    hits_after = db.search_text_embeddings(q, limit=5)
    assert len(hits_after) == 1
    assert hits_after[0][0] == r2["id"]


def test_background_scheduler_cpu_throttle_dnd_and_checkpoint_recovery(env, monkeypatch):
    ws: Path = env["workspace"]
    config: AppConfig = env["config"]
    db = env["db"]
    scanner = env["scanner"]

    img_path = create_jpeg_with_exif(ws / "screenshot_invoice.jpg")
    doc_path = ws / "policy.txt"
    doc_path.write_text("报销流程说明", encoding="utf-8")
    scanner.scan_paths()

    img_row = db.get_file_by_path(str(img_path))
    doc_row = db.get_file_by_path(str(doc_path))
    assert img_row is not None and doc_row is not None

    ocr = OfflineOCREngine(config)
    embedder = LocalEmbedder(config)

    monkeypatch.setattr(ocr, "is_ready", lambda: True)
    monkeypatch.setattr(
        ocr,
        "extract_text",
        lambda _p: OCRResult(text="报销单号 INV-2026-0088 金额 1200元", line_count=1, avg_confidence=0.97),
    )
    monkeypatch.setattr(embedder, "is_text_ready", lambda: True)
    monkeypatch.setattr(embedder, "is_clip_image_ready", lambda: True)
    monkeypatch.setattr(
        embedder,
        "encode_text",
        lambda txt: np.ones(512, dtype=np.float32) * (2.0 if "INV-2026" in txt else 1.0),
    )
    monkeypatch.setattr(
        embedder,
        "encode_image",
        lambda _p: np.eye(1, 512, 3, dtype=np.float32).reshape(-1),
    )

    scheduler = BackgroundAIScheduler(config, db, ocr, embedder)
    assert scheduler.enqueue_all_indexed() == 3

    # Simulate an interrupted task left in 'running' state after a crash
    with db.write_tx() as conn:
        conn.execute("UPDATE ai_tasks SET status = 'running' WHERE task_type = 'ocr'")
    assert db.reset_interrupted_ai_tasks() == 1

    # 1) CPU > 60% pauses queue
    monkeypatch.setattr("core.scheduler.psutil.cpu_percent", lambda interval=None: 82.5)
    res_cpu = scheduler.process_one_batch()
    assert res_cpu["status"] == "paused_high_cpu"
    assert res_cpu["processed"] == 0

    # 2) Do-Not-Disturb pauses queue even when CPU is low
    monkeypatch.setattr("core.scheduler.psutil.cpu_percent", lambda interval=None: 15.0)
    scheduler.set_dnd(True)
    res_dnd = scheduler.process_one_batch()
    assert res_dnd["status"] == "paused_dnd"
    assert res_dnd["processed"] == 0

    # 3) Resume -> processes batch, persists OCR into FTS and embeddings into sqlite-vec
    scheduler.set_dnd(False)
    res_ok = scheduler.process_one_batch()
    assert res_ok["status"] == "processed"
    assert res_ok["processed"] >= 1

    # Drain any follow-up text_embed queued after OCR
    scheduler.process_one_batch()

    # Screenshot OCR text is now searchable via FTS!
    hits, total = db.search_files(q="INV-2026-0088")
    assert total == 1
    assert hits[0]["filename"] == "screenshot_invoice.jpg"

    stats = db.get_status_stats()
    assert stats["text_embeddings"] >= 2
    assert stats["image_embeddings"] == 1


def test_hybrid_search_three_way_rrf_and_graceful_degradation(env, monkeypatch):
    ws: Path = env["workspace"]
    config: AppConfig = env["config"]
    db = env["db"]
    scanner = env["scanner"]

    f_kw = ws / "季度总结.txt"
    f_sem = ws / "财务报告.md"
    f_img = create_jpeg_with_exif(ws / "sunset_beach.jpg")
    f_kw.write_text("普通工作日志", encoding="utf-8")
    f_sem.write_text("本季度营收与现金流核算明细", encoding="utf-8")
    scanner.scan_paths()

    embedder = LocalEmbedder(config)
    engine = HybridSearchEngine(config, db, embedder)

    # Without models configured, semantic mode gracefully degrades without crashing
    degraded = engine.search(q="营收", mode="semantic")
    assert degraded.degraded_reason is not None
    assert degraded.total == 1
    assert degraded.items[0]["filename"] == "财务报告.md"

    # With vector embeddings present & mocked query encoder, 3-way RRF fuses semantic + image + text
    r_sem = db.get_file_by_path(str(f_sem))
    r_img = db.get_file_by_path(str(f_img))
    assert r_sem is not None and r_img is not None

    vec_doc = np.zeros(512, dtype=np.float32)
    vec_doc[10] = 1.0
    db.upsert_text_embedding(r_sem["id"], vec_doc)

    vec_img = np.zeros(512, dtype=np.float32)
    vec_img[20] = 1.0
    db.upsert_image_embedding(r_img["id"], vec_img)

    monkeypatch.setattr(embedder, "is_text_ready", lambda: True)
    monkeypatch.setattr(embedder, "is_clip_text_ready", lambda: True)
    monkeypatch.setattr(embedder, "encode_text", lambda _q: vec_doc)
    monkeypatch.setattr(embedder, "encode_clip_text", lambda _q: vec_img)

    # Query doesn't match keyword literally ("Q4 profit analysis"), yet hits via vector channel!
    sem_res = engine.search(q="Q4 profit analysis", mode="semantic")
    assert sem_res.degraded_reason is None
    assert sem_res.total == 2
    returned_names = {item["filename"] for item in sem_res.items}
    assert returned_names == {"财务报告.md", "sunset_beach.jpg"}
    assert all("vector" in item["match_sources"] for item in sem_res.items)


def test_embedder_and_ocr_idle_unload(env):
    config: AppConfig = env["config"]
    config.embedder_idle_unload_seconds = 5

    ocr = OfflineOCREngine(config)
    embedder = LocalEmbedder(config)

    # Simulate loaded sessions that became idle past timeout
    ocr._engine = object()
    ocr._last_used_at = time.monotonic() - 10.0
    assert ocr.unload_if_idle() is True
    assert ocr._engine is None

    embedder._text_session = object()
    embedder._text_tokenizer = object()
    embedder._last_used_text = time.monotonic() - 10.0
    unloaded = embedder.unload_if_idle()
    assert "text_embedder" in unloaded
    assert embedder._text_session is None


def test_on_demand_llm_manager_summarize_rules_and_idle_kill(env, monkeypatch):
    ws: Path = env["workspace"]
    config: AppConfig = env["config"]

    # Create dummy executable/model marker files
    fake_bin = env["data_dir"] / "llama-server.exe"
    fake_gguf = env["data_dir"] / "model.gguf"
    fake_bin.write_text("stub", encoding="utf-8")
    fake_gguf.write_bytes(b"GGUF")
    config.llama_server_bin = str(fake_bin)
    config.llm_model_path = str(fake_gguf)
    config.llm_idle_timeout_seconds = 10
    requests = []

    # Local loopback HTTP server mocking llama-server /health and /v1/chat/completions
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return None

        def do_GET(self):
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"status":"ok"}')
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            requests.append(body)
            user_msg = body["messages"][-1]["content"]
            if "正文内容" in user_msg:
                content = json.dumps(
                    {
                        "summary": "这是一份关于年度预算审批的本地技术文档。",
                        "tags": ["预算", "审批", "年度规划"],
                    },
                    ensure_ascii=False,
                )
            elif "invalid-schema" in user_msg:
                content = "not valid json at all"
            else:
                content = json.dumps(
                    [
                        {
                            "name": "Clean Old Installers",
                            "enabled": True,
                            "condition": {"extensions": [".exe"], "older_than_days": 30},
                            "action": {"type": "quarantine"},
                        }
                    ],
                    ensure_ascii=False,
                )
            resp = json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(resp)

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    config.llm_port = srv.server_address[1]
    srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_thread.start()

    class _FakeProc:
        def __init__(self):
            self.pid = 42424
            self.terminated = False
            self.killed = False

        def poll(self):
            return 0 if (self.terminated or self.killed) else None

        def terminate(self):
            self.terminated = True

        def kill(self):
            self.killed = True

        def wait(self, timeout=None):
            return 0

    spawned: list[_FakeProc] = []

    def fake_popen(*args, **kwargs):
        p = _FakeProc()
        spawned.append(p)
        return p

    monkeypatch.setattr("ai.llm_manager.subprocess.Popen", fake_popen)

    llm = OnDemandLLMManager(config, reaper_interval_seconds=0.5)
    try:
        # Initially NOT running (never resident)
        assert llm.status()["state"] == "standby"
        assert len(spawned) == 0

        # 1) Summarize & tag spawns subprocess on demand
        sum_res = llm.summarize_and_tag(text="2026年度预算与采购审批明细", filename="budget.txt")
        assert len(spawned) == 1
        assert "预算" in sum_res.tags
        assert llm.status()["running"] is True

        # 2) Generate rules returns validated Rule objects without modifying disk
        rules = llm.generate_rules(instruction="清理30天前的exe安装包", watch_dirs=[str(ws)])
        assert len(rules) == 1
        assert rules[0].action.type == "quarantine"
        assert len(spawned) == 1  # reused active instance
        assert "response_format" not in requests[0]
        response_format = requests[1]["response_format"]
        assert response_format["type"] == "json_schema"
        actions = response_format["json_schema"]["schema"]["$defs"]["RuleAction"]["properties"]
        assert actions["date_source"]["enum"] == ["exif_or_mtime", "mtime", "exif_only"]
        assert actions["conflict_policy"]["enum"] == ["skip", "rename"]

        # 3) Malformed LLM output is rejected cleanly
        with pytest.raises(ValueError):
            llm.generate_rules(instruction="invalid-schema", watch_dirs=[str(ws)])

        # 4) Idle reaper kills subprocess when idle > timeout
        llm._last_activity = time.monotonic() - 20.0
        assert llm.reap_if_idle() is True
        assert spawned[0].terminated is True
        assert llm.status()["running"] is False
    finally:
        llm.shutdown()
        srv.shutdown()
        srv.server_close()


@pytest.mark.parametrize("regenerates_valid_rules", [True, False])
def test_rule_preview_retries_copied_enum_options(env, monkeypatch, regenerates_valid_rules):
    workspace = env["workspace"]
    source = workspace / "report.pdf"
    other = workspace / "unknown.zxq"
    source.write_bytes(b"fixture")
    other.write_bytes(b"fixture")
    rule = {
        "name": "PDF by date",
        "condition": {"extensions": [".pdf"]},
        "action": {
            "type": "move",
            "target_dir": str(workspace / "PDF" / "{year}"),
            "date_source": "mtime",
            "conflict_policy": "skip",
        },
    }
    invalid_rule = {
        **rule,
        "action": {
            **rule["action"],
            "date_source": "exif_or_mtime | mtime | exif_only",
            "conflict_policy": "skip | rename | quarantine_existing",
        },
    }
    app = create_app(config=env["config"], start_watcher=False, start_scheduler=False)
    prompts = []

    def complete(messages, *, temperature, response_schema):
        prompts.append(messages[0]["content"])
        return json.dumps([rule if len(prompts) > 1 and regenerates_valid_rules else invalid_rule])

    with TestClient(app) as client:
        monkeypatch.setattr(app.state.llm, "_chat_completion", complete)
        assert client.post("/api/scan", json={}).status_code == 200
        response = client.post("/api/ai/rules/generate", json={
            "instruction": "PDF 按修改日期归档，其余跳过", "auto_plan": True,
        })

    assert len(prompts) == 2
    assert invalid_rule["action"]["date_source"] not in prompts[0]
    assert invalid_rule["action"]["conflict_policy"] not in prompts[0]
    assert "action.date_source、action.conflict_policy" in prompts[1]
    if regenerates_valid_rules:
        assert response.status_code == 200
        plan = response.json()["plan"]
        assert [Path(item["src_path"]) for item in plan["items"]] == [source]
        assert Path(plan["items"][0]["dst_path"]).parent.parent == workspace / "PDF"
    else:
        assert response.status_code == 400
        assert "action.date_source" in response.json()["detail"]
        assert "pydantic.dev" not in response.json()["detail"]
    assert source.exists() and other.exists()
    assert not (workspace / "PDF").exists()


def test_phase3_api_zero_model_boot_and_endpoints(env):
    ws: Path = env["workspace"]
    config: AppConfig = env["config"]
    config.scheduler_enabled = False

    (ws / "项目计划.txt").write_text("本地离线语义检索与零显存残留设计文档。", encoding="utf-8")

    app = create_app(config=config, start_watcher=False, start_scheduler=False)
    with TestClient(app) as client:
        client.post("/api/scan", json={})

        ai_st = client.get("/api/ai/status")
        assert ai_st.status_code == 200
        ai_data = ai_st.json()
        assert ai_data["llm"]["state"] == "unconfigured"
        assert ai_data["embedder"]["text_embedder"]["state"] in ("unconfigured", "missing_dependency")
        assert "queue" in ai_data["scheduler"]
        assert "total" in ai_data["scheduler"]["queue"]
        assert "finished" in ai_data["scheduler"]["queue"]
        assert "percent" in ai_data["scheduler"]["queue"]
        assert ai_data["scheduler"]["current_task"] is None

        # Search works in both fast and semantic mode even with zero models placed
        fast_res = client.get("/api/search", params={"q": "显存", "mode": "fast"})
        assert fast_res.status_code == 200
        assert fast_res.json()["total"] == 1

        sem_res = client.get("/api/search", params={"q": "显存", "mode": "semantic"})
        assert sem_res.status_code == 200
        assert sem_res.json()["total"] == 1
        assert sem_res.json()["degraded_reason"] is not None

        # DND toggle & unload endpoints succeed cleanly
        assert client.post("/api/ai/dnd", json={"enabled": True}).status_code == 200
        assert client.post("/api/ai/unload").status_code == 200
        assert client.post("/api/ai/queue/enqueue").status_code == 200

        # Summarize returns 503 clearly when local LLM binary/model is not configured
        fid = fast_res.json()["items"][0]["id"]
        sum_resp = client.post(f"/api/ai/summarize/{fid}")
        assert sum_resp.status_code == 503
