from __future__ import annotations

import base64
import re
import zipfile
from pathlib import Path
from uuid import uuid4
from xml.etree import ElementTree

try:
    from pypdf import PdfReader
except Exception:  # pragma: no cover - optional dependency
    PdfReader = None


TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".markdown",
    ".json",
    ".jsonl",
    ".csv",
    ".tsv",
    ".yaml",
    ".yml",
    ".xml",
    ".html",
    ".htm",
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".css",
    ".scss",
    ".java",
    ".c",
    ".cpp",
    ".h",
    ".hpp",
    ".rs",
    ".go",
    ".rb",
    ".php",
    ".sql",
    ".sh",
    ".ps1",
    ".toml",
    ".ini",
    ".cfg",
    ".conf",
    ".log",
}


def decode_upload_payload(content_base64: str) -> bytes:
    payload = content_base64.strip()
    if "," in payload and payload.startswith("data:"):
        payload = payload.split(",", 1)[1]
    return base64.b64decode(payload, validate=False)


def infer_attachment_kind(file_name: str, mime_type: str) -> str:
    suffix = Path(file_name).suffix.lower()
    mime = (mime_type or "").lower()
    if mime.startswith("image/") or suffix in {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}:
        return "image"
    if mime.startswith("audio/") or suffix in {".mp3", ".wav", ".m4a", ".ogg"}:
        return "audio"
    if mime.startswith("video/") or suffix in {".mp4", ".mov", ".mkv", ".webm"}:
        return "video"
    if mime == "application/pdf" or suffix == ".pdf":
        return "pdf"
    if suffix == ".docx":
        return "docx"
    if mime.startswith("text/") or suffix in TEXT_EXTENSIONS:
        return "text"
    if suffix in {".zip", ".rar", ".7z", ".tar", ".gz"}:
        return "archive"
    return "binary"


def make_storage_name(file_name: str) -> str:
    source = Path(file_name).stem or "upload"
    safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "-", source).strip("-") or "upload"
    suffix = Path(file_name).suffix[:12]
    return f"{safe_stem}-{uuid4().hex[:12]}{suffix}"


def store_upload(uploads_dir: Path, stored_name: str, raw_bytes: bytes) -> Path:
    uploads_dir.mkdir(parents=True, exist_ok=True)
    path = uploads_dir / stored_name
    path.write_bytes(raw_bytes)
    return path


def _decode_text(raw_bytes: bytes) -> str:
    for encoding in ("utf-8", "utf-16", "latin-1"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="ignore")


def _extract_docx_text(raw_bytes: bytes) -> str:
    import io

    try:
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as archive:
            xml_payload = archive.read("word/document.xml")
    except Exception:
        return ""

    try:
        root = ElementTree.fromstring(xml_payload)
    except Exception:
        return ""

    namespaces = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    parts: list[str] = []
    for paragraph in root.findall(".//w:p", namespaces):
        text_runs = []
        for node in paragraph.findall(".//w:t", namespaces):
            if node.text:
                text_runs.append(node.text)
        if text_runs:
            parts.append("".join(text_runs))
    return "\n".join(parts)


def extract_text_preview(file_name: str, mime_type: str, raw_bytes: bytes) -> str:
    kind = infer_attachment_kind(file_name, mime_type)
    if kind == "text":
        return _decode_text(raw_bytes)
    if kind == "docx":
        return _extract_docx_text(raw_bytes)
    if kind == "pdf" and PdfReader:
        try:
            import io

            reader = PdfReader(io.BytesIO(raw_bytes))
            parts = [(page.extract_text() or "") for page in reader.pages]
            return "\n".join(part for part in parts if part.strip())
        except Exception:
            return ""
    return ""


def summarize_preview(text: str, limit: int = 1800) -> str:
    compact = re.sub(r"\s+", " ", text or "").strip()
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3].rstrip() + "..."
