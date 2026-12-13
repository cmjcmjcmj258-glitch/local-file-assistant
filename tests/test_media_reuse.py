import shutil
from unittest.mock import Mock

import numpy as np

from ai.embedder import LocalEmbedder
from ai.ocr import OfflineOCREngine, OCRResult
from conftest import create_jpeg_with_exif, create_pdf
from core.scheduler import BackgroundAIScheduler


def test_media_reuse(env, monkeypatch):
    root, db, config = env["workspace"], env["db"], env["config"]
    image = create_jpeg_with_exif(root / "first.jpg")
    pdf = create_pdf(root / "scan.pdf", "")
    ocr = OfflineOCREngine(config)
    embedder = LocalEmbedder(config)
    monkeypatch.setattr(ocr, "is_ready", lambda: True)
    monkeypatch.setattr(embedder, "is_clip_image_ready", lambda: True)
    monkeypatch.setattr(embedder, "is_text_ready", lambda: False)
    recognize = Mock(return_value=OCRResult(text="uniqueinvoice", line_count=1, avg_confidence=0.9))
    recognize_pdf = Mock(return_value=OCRResult(text="pdfinvoice"))
    encode = Mock(return_value=np.ones(512, dtype=np.float32))
    monkeypatch.setattr(ocr, "extract_text", recognize)
    monkeypatch.setattr(ocr, "extract_pdf_text", recognize_pdf)
    monkeypatch.setattr(embedder, "encode_image", encode)

    def run():
        env["scanner"].scan_paths()
        scheduler = BackgroundAIScheduler(config, db, ocr, embedder)
        scheduler.enqueue_all_indexed()
        while tasks := db.claim_pending_ai_tasks(1):
            scheduler._execute_task(tasks[0])

    run()
    shutil.copyfile(image, root / "copy.jpg")
    shutil.copyfile(pdf, root / "copy.pdf")
    run()
    assert recognize.call_count == recognize_pdf.call_count == encode.call_count == 1
    assert db.search_files(q="uniqueinvoice")[1] == db.search_files(q="pdfinvoice")[1] == 2
    with db.read_conn() as conn:
        assert len(conn.execute("SELECT embedding FROM vec_image_embeddings").fetchall()) == 2
    with (root / "copy.jpg").open("ab") as stream:
        stream.write(b"changed")
    run()
    assert recognize.call_count == encode.call_count == 2
