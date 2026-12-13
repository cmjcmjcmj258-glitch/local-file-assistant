from __future__ import annotations

import codecs
import os
import re
import xml.etree.ElementTree as ET
import zipfile
from typing import Any

from PIL import Image
from pydantic import BaseModel, Field

from core.path_utils import to_os_path

TEXT_EXTENSIONS = {
    ".txt", ".md", ".py", ".json", ".csv", ".log",
    ".js", ".ts", ".jsx", ".tsx", ".html", ".htm", ".css",
    ".xml", ".yaml", ".yml", ".ini", ".cfg", ".conf", ".toml",
    ".sql", ".sh", ".bat", ".ps1", ".c", ".cpp", ".h", ".hpp",
    ".java", ".go", ".rs",
}
PDF_EXTENSIONS = {".pdf"}
DOCX_EXTENSIONS = {".docx"}
SPREADSHEET_EXTENSIONS = {".xlsx"}
PRESENTATION_EXTENSIONS = {".pptx"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp", ".gif"}
DOCUMENT_EXTENSIONS = (
    TEXT_EXTENSIONS | PDF_EXTENSIONS | DOCX_EXTENSIONS | SPREADSHEET_EXTENSIONS | PRESENTATION_EXTENSIONS
)

_LOCKED_WINERRORS = {5, 32, 33}


class ParseResult(BaseModel):
    """Result of parsing content and metadata from a local file."""

    content: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)
    index_state: str = "indexed"
    error: str | None = None


def _is_locked_error(exc: BaseException) -> bool:
    if isinstance(exc, PermissionError):
        return True
    winerror = getattr(exc, "winerror", None)
    return winerror in _LOCKED_WINERRORS


def _decode_text_bytes(raw: bytes, *, at_eof: bool) -> tuple[str, str]:
    if raw.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        encodings = ("utf-32",)
    elif raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        encodings = ("utf-16",)
    else:
        encodings = ("utf-8-sig", "gb18030", "latin-1")
    for encoding in encodings:
        try:
            decoder = codecs.getincrementaldecoder(encoding)()
            return decoder.decode(raw, final=at_eof), encoding
        except UnicodeDecodeError:
            continue
    return raw.decode(encodings[0], errors="replace"), encodings[0]


def _normalize_exif_datetime(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        value = value.decode("ascii", errors="ignore")
    text = str(value).strip().rstrip("\x00")
    if not text:
        return None
    # Standard EXIF format: "YYYY:MM:DD HH:MM:SS"
    parts = text.split(" ", 1)
    if len(parts) == 2 and ":" in parts[0]:
        date_part = parts[0].replace(":", "-")
        return f"{date_part} {parts[1]}"
    if len(text) >= 10 and text[4] == ":" and text[7] == ":":
        return text[:4] + "-" + text[5:7] + "-" + text[8:]
    return text


def _clean_exif_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="ignore")
    cleaned = str(value).strip().rstrip("\x00").strip()
    return cleaned or None


def _parse_text(os_path: str, max_chars: int) -> ParseResult:
    with open(os_path, "rb") as f:
        raw = f.read(max_chars * 4 + 4)
        at_eof = not f.read(1)
    text, encoding = _decode_text_bytes(raw, at_eof=at_eof)
    truncated = not at_eof or len(text) > max_chars
    if truncated:
        text = text[:max_chars]
    return ParseResult(
        content=text,
        metadata={"encoding": encoding, "truncated": truncated},
        index_state="indexed",
    )


def _parse_pdf(os_path: str, max_chars: int) -> ParseResult:
    import pymupdf

    chunks: list[str] = []
    total_len = 0
    truncated = False

    with pymupdf.open(os_path) as doc:
        page_count = len(doc)
        if getattr(doc, "needs_pass", False):
            return ParseResult(
                content="",
                metadata={"page_count": page_count, "encrypted": True},
                index_state="error",
                error="PDF is password-protected",
            )
        for i, page in enumerate(doc):
            if i >= 250:
                truncated = True
                break
            page_text = page.get_text("text") or ""
            if page_text:
                remaining = max_chars - total_len
                if remaining <= 0:
                    truncated = True
                    break
                if len(page_text) > remaining:
                    chunks.append(page_text[:remaining])
                    total_len += remaining
                    truncated = True
                    break
                chunks.append(page_text)
                total_len += len(page_text)
    content_text = "\n".join(chunks)
    needs_ocr = page_count > 0 and len(content_text.strip()) < 20
    return ParseResult(
        content=content_text,
        metadata={"page_count": page_count, "truncated": truncated, "needs_ocr": needs_ocr},
        index_state="indexed",
    )


def _safe_xml_root(raw_bytes: bytes) -> ET.Element:
    if b"<!ENTITY" in raw_bytes or b"<!DOCTYPE" in raw_bytes:
        raise ValueError("Unsupported XML declaration in archive")
    return ET.fromstring(raw_bytes)


def _parse_xlsx(os_path: str, max_chars: int) -> ParseResult:
    parts: list[str] = []
    total_len = 0
    truncated = False
    sheet_count = 0

    def _append(text: str) -> bool:
        nonlocal total_len, truncated
        cleaned = text.strip()
        if not cleaned:
            return True
        remaining = max_chars - total_len
        if remaining <= 0:
            truncated = True
            return False
        if len(cleaned) > remaining:
            parts.append(cleaned[:remaining])
            total_len += remaining
            truncated = True
            return False
        parts.append(cleaned)
        total_len += len(cleaned)
        return True

    with open(os_path, "rb") as f:
        with zipfile.ZipFile(f) as archive:
            entries = archive.infolist()
            if len(entries) > 2000 or sum(item.file_size for item in entries) > 64 * 1024 * 1024:
                raise ValueError("XLSX exceeds the extraction budget")
            names = set(archive.namelist())
            shared_strings: list[str] = []
            if "xl/sharedStrings.xml" in names:
                ss_root = _safe_xml_root(archive.read("xl/sharedStrings.xml"))
                for si in ss_root:
                    if not si.tag.endswith("si"):
                        continue
                    text_runs = [el.text or "" for el in si.iter() if el.tag.endswith("t")]
                    shared_strings.append("".join(text_runs))

            sheet_names = sorted(
                n for n in names if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n)
            )
            sheet_count = len(sheet_names)
            for sname in sheet_names:
                if truncated:
                    break
                sroot = _safe_xml_root(archive.read(sname))
                for row_el in sroot.iter():
                    if not row_el.tag.endswith("}row") and row_el.tag != "row":
                        continue
                    cells: list[str] = []
                    for cell in row_el:
                        if not (cell.tag.endswith("}c") or cell.tag == "c"):
                            continue
                        ctype = cell.attrib.get("t", "")
                        val_text = ""
                        if ctype == "inlineStr":
                            val_text = "".join(el.text or "" for el in cell.iter() if el.tag.endswith("t"))
                        else:
                            v_el = next((el for el in cell if el.tag.endswith("}v") or el.tag == "v"), None)
                            if v_el is not None and v_el.text is not None:
                                if ctype == "s":
                                    try:
                                        val_text = shared_strings[int(v_el.text)]
                                    except (ValueError, IndexError):
                                        val_text = v_el.text
                                else:
                                    val_text = v_el.text
                        if val_text.strip():
                            cells.append(val_text.strip())
                    if cells and not _append(" | ".join(cells)):
                        break

    return ParseResult(
        content="\n".join(parts),
        metadata={"sheet_count": sheet_count, "truncated": truncated},
        index_state="indexed",
    )


def _parse_pptx(os_path: str, max_chars: int) -> ParseResult:
    parts: list[str] = []
    total_len = 0
    truncated = False
    slide_count = 0

    def _append(text: str) -> bool:
        nonlocal total_len, truncated
        cleaned = text.strip()
        if not cleaned:
            return True
        remaining = max_chars - total_len
        if remaining <= 0:
            truncated = True
            return False
        if len(cleaned) > remaining:
            parts.append(cleaned[:remaining])
            total_len += remaining
            truncated = True
            return False
        parts.append(cleaned)
        total_len += len(cleaned)
        return True

    with open(os_path, "rb") as f:
        with zipfile.ZipFile(f) as archive:
            entries = archive.infolist()
            if len(entries) > 2000 or sum(item.file_size for item in entries) > 64 * 1024 * 1024:
                raise ValueError("PPTX exceeds the extraction budget")
            slide_names = [
                n for n in archive.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)
            ]
            slide_names.sort(key=lambda n: int(re.search(r"(\d+)\.xml$", n).group(1)))
            slide_count = len(slide_names)
            for sname in slide_names:
                if truncated:
                    break
                sroot = _safe_xml_root(archive.read(sname))
                texts = [
                    (el.text or "").strip()
                    for el in sroot.iter()
                    if (el.tag.endswith("}t") or el.tag == "t") and (el.text or "").strip()
                ]
                if texts and not _append(" ".join(texts)):
                    break

    return ParseResult(
        content="\n".join(parts),
        metadata={"slide_count": slide_count, "truncated": truncated},
        index_state="indexed",
    )


def _parse_docx(os_path: str, max_chars: int) -> ParseResult:
    with open(os_path, "rb") as f:
        with zipfile.ZipFile(f) as archive:
            entries = archive.infolist()
            if len(entries) > 2000 or sum(item.file_size for item in entries) > 64 * 1024 * 1024:
                raise ValueError("DOCX exceeds the extraction budget")
        import docx

        document = docx.Document(f)

    parts: list[str] = []
    total_len = 0
    truncated = False

    def _append(text: str) -> bool:
        nonlocal total_len, truncated
        cleaned = text.strip()
        if not cleaned:
            return True
        remaining = max_chars - total_len
        if remaining <= 0:
            truncated = True
            return False
        if len(cleaned) > remaining:
            parts.append(cleaned[:remaining])
            total_len += remaining
            truncated = True
            return False
        parts.append(cleaned)
        total_len += len(cleaned)
        return True

    for para in document.paragraphs:
        if not _append(para.text):
            break

    if not truncated:
        for table in document.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text and not _append(row_text):
                    break
            if truncated:
                break

    return ParseResult(
        content="\n".join(parts),
        metadata={
            "paragraph_count": len(document.paragraphs),
            "table_count": len(document.tables),
            "truncated": truncated,
        },
        index_state="indexed",
    )


def _parse_image(os_path: str) -> ParseResult:
    with Image.open(os_path) as img:
        width, height = img.size
        img_format = img.format
        exif = img.getexif()

        make = _clean_exif_str(exif.get(271))
        model = _clean_exif_str(exif.get(272))
        orientation = exif.get(274)
        ifd0_dt = _normalize_exif_datetime(exif.get(306))

        exif_ifd: dict[int, Any] = {}
        try:
            exif_ifd = exif.get_ifd(0x8769) or {}
        except Exception:
            exif_ifd = {}

        dt_original = _normalize_exif_datetime(exif_ifd.get(36867))
        dt_digitized = _normalize_exif_datetime(exif_ifd.get(36868))
        taken_at = dt_original or dt_digitized or ifd0_dt

        metadata: dict[str, Any] = {
            "width": width,
            "height": height,
            "format": img_format,
        }
        if make:
            metadata["camera_make"] = make
        if model:
            metadata["camera_model"] = model
        if orientation is not None:
            metadata["orientation"] = int(orientation)
        if taken_at:
            metadata["taken_at"] = taken_at

    return ParseResult(content="", metadata=metadata, index_state="indexed")


def check_image_budget(img: Image.Image) -> None:
    width, height = img.size
    if width * height > 24_000_000 or max(width, height) > 32 * min(width, height):
        raise ValueError("Image exceeds the supported pixel or aspect-ratio budget")


def parse_file(
    path: str,
    size: int,
    *,
    max_parse_size_bytes: int,
    max_extracted_chars: int,
) -> ParseResult:
    """Extract text or EXIF/metadata from supported local files without crashing."""
    ext = os.path.splitext(path)[1].lower()
    is_supported = (
        ext in TEXT_EXTENSIONS
        or ext in PDF_EXTENSIONS
        or ext in DOCX_EXTENSIONS
        or ext in SPREADSHEET_EXTENSIONS
        or ext in PRESENTATION_EXTENSIONS
        or ext in IMAGE_EXTENSIONS
    )
    if not is_supported:
        return ParseResult(content="", metadata={}, index_state="unsupported")

    if size > max_parse_size_bytes and ext not in IMAGE_EXTENSIONS:
        return ParseResult(
            content="",
            metadata={"skipped_reason": f"size {size} > max_parse_size_bytes {max_parse_size_bytes}"},
            index_state="skipped_too_large",
        )

    os_path = to_os_path(path)
    try:
        if ext in TEXT_EXTENSIONS:
            return _parse_text(os_path, max_extracted_chars)
        if ext in PDF_EXTENSIONS:
            return _parse_pdf(os_path, max_extracted_chars)
        if ext in DOCX_EXTENSIONS:
            return _parse_docx(os_path, max_extracted_chars)
        if ext in SPREADSHEET_EXTENSIONS:
            return _parse_xlsx(os_path, max_extracted_chars)
        if ext in PRESENTATION_EXTENSIONS:
            return _parse_pptx(os_path, max_extracted_chars)
        if ext in IMAGE_EXTENSIONS:
            return _parse_image(os_path)
        return ParseResult(content="", metadata={}, index_state="unsupported")
    except Exception as exc:
        if _is_locked_error(exc):
            return ParseResult(
                content="",
                metadata={},
                index_state="locked",
                error=str(exc) or "Permission denied / file in use",
            )
        return ParseResult(
            content="",
            metadata={},
            index_state="error",
            error=f"{type(exc).__name__}: {exc}",
        )
