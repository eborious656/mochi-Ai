from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .config import STORY_DIR
from .schemas import AttachmentRecord, ConversationMessage, Persona


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (value or "").lower()).strip("-") or "chapter"


def compact_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


def thread_dir(thread_id: str) -> Path:
    return STORY_DIR / "threads" / thread_id


def ensure_thread_dirs(thread_id: str) -> Path:
    root = thread_dir(thread_id)
    (root / "chapters").mkdir(parents=True, exist_ok=True)
    (root / "attachments").mkdir(parents=True, exist_ok=True)
    (root / "indexes").mkdir(parents=True, exist_ok=True)
    return root


def transcript_paths(thread_id: str) -> tuple[Path, Path]:
    root = ensure_thread_dirs(thread_id)
    return root / "transcript.jsonl", root / "transcript.md"


def persona_dir(persona_id: str) -> Path:
    return STORY_DIR / "personas" / persona_id


def ensure_persona_dirs(persona_id: str) -> Path:
    root = persona_dir(persona_id)
    root.mkdir(parents=True, exist_ok=True)
    return root


def journal_paths(persona_id: str) -> tuple[Path, Path]:
    root = ensure_persona_dirs(persona_id)
    return root / "journal.jsonl", root / "journal.md"


def append_persona_journal(persona: Persona, entry: dict[str, Any]) -> None:
    jsonl_path, markdown_path = journal_paths(persona.id)
    payload = {
        "persona_id": persona.id,
        "persona_label": persona.label(),
        **(entry or {}),
    }
    with jsonl_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

    created_at = payload.get("created_at") or ""
    stage = payload.get("stage") or ""
    mood = payload.get("mood") or ""
    arc = payload.get("current_arc") or ""
    reflection = str(payload.get("reflection") or "").strip()
    lines: list[str] = [f"## {created_at} Â· {stage} Â· mood: {mood}".strip(" Â·")]
    if arc:
        lines.extend(["", f"Arc: {arc}"])
    if reflection:
        lines.extend(["", reflection])
    with markdown_path.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines).strip() + "\n\n")


def store_attachment_extract(thread_id: str, attachment_id: str, text: str) -> Path:
    root = ensure_thread_dirs(thread_id) / "attachments" / attachment_id
    root.mkdir(parents=True, exist_ok=True)
    target = root / "extract.txt"
    target.write_text(text or "", encoding="utf-8")
    return target


def append_transcript(thread_id: str, persona: Persona, message: ConversationMessage) -> None:
    jsonl_path, markdown_path = transcript_paths(thread_id)
    entry = {
        "created_at": message.created_at,
        "persona_id": persona.id,
        "persona_label": persona.label(),
        "role": message.role,
        "content": message.content,
        "attachments": [
            {
                "id": attachment.id,
                "file_name": attachment.file_name,
                "kind": attachment.kind,
                "size": attachment.size,
                "meta": attachment.meta,
            }
            for attachment in message.attachments
        ],
    }
    with jsonl_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    label = "User" if message.role == "user" else f"{persona.label()}"
    parts = [f"## {message.created_at} · {label}", "", message.content or ""]
    if message.attachments:
        parts.extend(
            [
                "",
                "Attachments:",
                *[f"- {attachment.file_name} ({attachment.kind})" for attachment in message.attachments],
            ]
        )
    with markdown_path.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(parts).strip() + "\n\n")


def choose_document_title(text: str, fallback: str) -> str:
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    if lines:
        first = lines[0]
        if len(first) <= 120:
            return first
    compact = compact_whitespace(text)
    if compact:
        return compact[:72].rstrip(" .,;:-")
    return fallback


def store_story_document(
    thread_id: str,
    document_id: str,
    title: str,
    text: str,
    *,
    source_file_name: str = "",
) -> dict[str, str]:
    chapter_root = ensure_thread_dirs(thread_id) / "chapters" / document_id
    chapter_root.mkdir(parents=True, exist_ok=True)
    source_path = chapter_root / "source.txt"
    manifest_path = chapter_root / "manifest.json"

    source_path.write_text(text or "", encoding="utf-8")
    manifest = {
        "id": document_id,
        "title": title,
        "word_count": word_count(text),
        "source_file_name": source_file_name,
        "source_path": str(source_path),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "root": str(chapter_root),
        "source_path": str(source_path),
        "manifest_path": str(manifest_path),
    }


def story_index_path(thread_id: str) -> Path:
    root = ensure_thread_dirs(thread_id)
    return root / "indexes" / "story_index.json"


def _extract_proper_names(text: str, *, limit: int = 10) -> list[str]:
    raw = (text or "").strip()
    if not raw:
        return []
    candidates = re.findall(r"\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})*\b", raw)
    stop = {"Chapter", "User", "Mochi", "Ollama", "JSON", "FastAPI", "Windows"}
    seen: set[str] = set()
    names: list[str] = []
    for item in candidates:
        item = " ".join(item.split()).strip()
        if not item or item in stop:
            continue
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)
        names.append(item)
        if len(names) >= limit:
            break
    return names


def load_story_index(thread_id: str) -> dict[str, Any]:
    path = story_index_path(thread_id)
    if not path.exists():
        return {"thread_id": thread_id, "updated_at": "", "documents": [], "characters": {}}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"thread_id": thread_id, "updated_at": "", "documents": [], "characters": {}}


def save_story_index(thread_id: str, index: dict[str, Any]) -> Path:
    path = story_index_path(thread_id)
    path.write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def update_story_index(
    thread_id: str,
    *,
    document_id: str,
    source_ref: str,
    title: str,
    created_at: str,
    word_count: int,
    source_kind: str,
    file_name: str,
    notes: dict[str, Any] | None,
) -> Path:
    index = load_story_index(thread_id)
    documents = list(index.get("documents") or [])
    characters = dict(index.get("characters") or {})

    notes = notes or {}
    plot_points = [str(item) for item in (notes.get("important_plot_points") or [])][:6]
    open_questions = [str(item) for item in (notes.get("open_questions_or_foreshadowing") or [])][:6]
    character_changes = [str(item) for item in (notes.get("character_changes") or [])][:8]
    chapter_summary = str(notes.get("chapter_summary") or "").strip()

    name_pool = "\n".join([title, chapter_summary, *character_changes, *plot_points, *open_questions])
    extracted = _extract_proper_names(name_pool, limit=14)

    entry = {
        "document_id": document_id,
        "source_ref": source_ref,
        "title": title,
        "created_at": created_at,
        "word_count": int(word_count or 0),
        "source_kind": source_kind,
        "file_name": file_name,
        "characters": extracted,
        "chapter_summary": chapter_summary[:800],
        "plot_points": plot_points,
        "open_questions": open_questions,
        "character_changes": character_changes,
    }

    replaced = False
    for idx, existing in enumerate(documents):
        if (existing or {}).get("document_id") == document_id:
            documents[idx] = entry
            replaced = True
            break
    if not replaced:
        documents.append(entry)

    for name in extracted[:10]:
        rec = dict(characters.get(name) or {})
        rec["mentions"] = int(rec.get("mentions") or 0) + 1
        rec["last_seen_document_id"] = document_id
        rec["last_seen_title"] = title
        rec["last_seen_at"] = created_at
        snippets: list[str] = list(rec.get("snippets") or [])
        for line in character_changes:
            if name.lower() in line.lower():
                snippets.append(line.strip()[:240])
        if not snippets and plot_points:
            snippets.append(plot_points[0].strip()[:240])
        snippets = [s for s in snippets if s]
        snippets = snippets[-12:]
        rec["snippets"] = snippets
        characters[name] = rec

    index["thread_id"] = thread_id
    index["updated_at"] = created_at
    index["documents"] = sorted(documents, key=lambda item: (item.get("created_at") or "", item.get("document_id") or ""))
    index["characters"] = characters
    return save_story_index(thread_id, index)


def write_story_notes(
    thread_id: str,
    document_id: str,
    title: str,
    sections: dict[str, Any],
) -> Path:
    chapter_root = ensure_thread_dirs(thread_id) / "chapters" / document_id
    chapter_root.mkdir(parents=True, exist_ok=True)
    notes_path = chapter_root / "notes.md"
    lines = [f"# {title}", ""]
    for heading in (
        "chapter_summary",
        "character_changes",
        "important_plot_points",
        "open_questions_or_foreshadowing",
    ):
        label = heading.replace("_", " ").title()
        value = sections.get(heading) or ""
        lines.append(f"## {label}")
        if isinstance(value, list):
            if value:
                lines.extend(f"- {item}" for item in value)
            else:
                lines.append("- None recorded yet.")
        else:
            lines.append(str(value).strip() or "None recorded yet.")
        lines.append("")
    notes_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    return notes_path


def split_story_chunks(text: str, *, chunk_words: int = 420, overlap_words: int = 80) -> list[str]:
    words = re.findall(r"\S+", text or "")
    if not words:
        return []
    if len(words) <= chunk_words:
        return [" ".join(words)]

    chunks: list[str] = []
    start = 0
    step = max(chunk_words - overlap_words, 1)
    while start < len(words):
        chunk = words[start : start + chunk_words]
        if not chunk:
            break
        chunks.append(" ".join(chunk))
        if start + chunk_words >= len(words):
            break
        start += step
    return chunks


def format_story_context(items: list[dict[str, Any]]) -> str:
    if not items:
        return "- No archival story passages recalled."
    lines = []
    for item in items:
        meta = item.get("meta") or {}
        title = meta.get("title") or "Untitled chapter"
        chunk_index = int(meta.get("chunk_index", 0) or 0)
        chunk_kind = meta.get("chunk_kind") or "source"
        content = item.get("content", "").strip()
        if len(content) > 520:
            content = content[:517].rstrip() + "..."
        label = "notes" if chunk_kind == "notes" else f"chunk {chunk_index + 1}"
        lines.append(f"- {title} [{label}]: {content}")
    return "\n".join(lines)
