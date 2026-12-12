from __future__ import annotations

import os
from pathlib import Path

import docx
import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from core.config import AppConfig
from core.db import Database
from core.dedup import DedupEngine
from core.rules import RuleEngine
from core.scanner import FileScanner
from core.transaction import TransactionEngine


def local_client(app):
    return TestClient(app, base_url="http://127.0.0.1:8765",
                      headers={"X-LFA-Session": app.state.session_token})


@pytest.fixture
def env(tmp_path: Path):
    """Create an isolated workspace, SQLite DB, quarantine dir, and core engines."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    data_dir = tmp_path / "app_data"
    data_dir.mkdir()

    config = AppConfig(
        data_dir=str(data_dir),
        watch_dirs=[str(workspace)],
        watchdog_debounce_seconds=0.05,
        enable_watchdog=False,
    )
    db = Database(config.resolved_db_path, busy_timeout_ms=config.sqlite_busy_timeout_ms)
    db.init_schema()
    scanner = FileScanner(config, db)
    dedup = DedupEngine(db)
    rules = RuleEngine(config, db)
    tx = TransactionEngine(config, db, scanner)

    return {
        "tmp_path": tmp_path,
        "workspace": workspace,
        "data_dir": data_dir,
        "config": config,
        "db": db,
        "scanner": scanner,
        "dedup": dedup,
        "rules": rules,
        "tx": tx,
    }


def create_pdf(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()
    return path


def create_docx(path: Path, paragraphs: list[str], table_rows: list[list[str]] | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    document = docx.Document()
    for p in paragraphs:
        document.add_paragraph(p)
    if table_rows:
        table = document.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, val in enumerate(row):
                table.cell(r_idx, c_idx).text = val
    document.save(str(path))
    return path


def create_jpeg_with_exif(
    path: Path,
    *,
    size: tuple[int, int] = (120, 80),
    taken_at: str = "2024:08:15 14:30:00",
    make: str = "Sony",
    model: str = "A7C2",
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color=(30, 120, 200))
    exif = Image.Exif()
    exif[271] = make
    exif[272] = model
    exif[306] = taken_at
    # Sub-IFD Exif (0x8769) containing DateTimeOriginal (36867)
    exif[0x8769] = {36867: taken_at, 36868: taken_at}
    img.save(str(path), format="JPEG", exif=exif.tobytes())
    img.close()
    return path
