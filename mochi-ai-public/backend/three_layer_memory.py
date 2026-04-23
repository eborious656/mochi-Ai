from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .config import ROOT_DIR
from .story_memory import compact_whitespace, ensure_thread_dirs

MAX_INDEX_LINES = 200

TOPIC_SPECS: tuple[dict[str, Any], ...] = (
    {
        "key": "current_state",
        "file_name": "current_state.md",
        "title": "Current State",
        "description": "What this thread is actively focused on right now.",
        "limit": 8,
    },
    {
        "key": "facts_preferences",
        "file_name": "facts_preferences.md",
        "title": "Facts And Preferences",
        "description": "Durable user facts, preferences, canon details, and grounded facts worth recalling.",
        "limit": 24,
    },
    {
        "key": "open_loops",
        "file_name": "open_loops.md",
        "title": "Open Loops",
        "description": "Unresolved questions, promised follow-ups, and loose ends.",
        "limit": 20,
    },
    {
        "key": "story_threads",
        "file_name": "story_threads.md",
        "title": "Story Threads",
        "description": "Plot connections, foreshadowing, chapter links, and character threads.",
        "limit": 24,
    },
    {
        "key": "relationship_notes",
        "file_name": "relationship_notes.md",
        "title": "Relationship Notes",
        "description": "Observed tone, trust changes, boundaries, and texting rhythm.",
        "limit": 18,
    },
    {
        "key": "workflow_notes",
        "file_name": "workflow_notes.md",
        "title": "Workflow Notes",
        "description": "Repeated steps, commands, setup notes, and operational patterns.",
        "limit": 18,
    },
)


DEFAULT_STATIC_CONTEXT = """# Mochi Project Context

This file is always loaded as static project context for Mochi AI.

Core memory rules:
- Treat MEMORY.md as a hint layer, not absolute truth.
- Verify details against linked deep-memory files or the current conversation when needed.
- Only save durable facts, canon decisions, real preferences, useful workflow notes, and meaningful relationship shifts.
- Ignore fluff, greetings, filler, and failed ideas when saving memory.
- Prefer absolute dates over relative time words when memory mentions timing.
- Keep MEMORY.md concise. It is an index, not a dump.

Three-layer structure:
1. CLAUDE.md: stable project-level rules that always load.
2. MEMORY.md: concise active index with short pointers to deeper notes.
3. memories/*.md: deeper topic files that are only searched when relevant.
"""


def static_context_path() -> Path:
    return ROOT_DIR / "CLAUDE.md"


def ensure_static_context_file() -> Path:
    path = static_context_path()
    if not path.exists():
        path.write_text(DEFAULT_STATIC_CONTEXT.strip() + "\n", encoding="utf-8")
    return path


def thread_memory_root(thread_id: str) -> Path:
    return ensure_thread_dirs(thread_id)


def thread_memory_dir(thread_id: str) -> Path:
    root = thread_memory_root(thread_id) / "memories"
    root.mkdir(parents=True, exist_ok=True)
    return root


def thread_memory_index_path(thread_id: str) -> Path:
    return thread_memory_root(thread_id) / "MEMORY.md"


def thread_session_history_path(thread_id: str) -> Path:
    return thread_memory_root(thread_id) / "session_history.log"


def thread_topic_paths(thread_id: str) -> dict[str, Path]:
    base = thread_memory_dir(thread_id)
    return {
        spec["key"]: base / str(spec["file_name"])
        for spec in TOPIC_SPECS
    }


def _clean_line(value: str, *, limit: int = 220) -> str:
    item = compact_whitespace(value or "")
    item = re.sub(r"^[\-\*\u2022]+\s*", "", item)
    if not item:
        return ""
    if len(item) <= limit:
        return item
    return item[: limit - 3].rstrip() + "..."


def _dedupe_keep_latest(lines: list[str], *, limit: int) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for raw in lines:
        item = _clean_line(raw)
        if not item:
            continue
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)
        ordered.append(item)
        if len(ordered) >= limit:
            break
    return ordered[:limit]


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def _read_bullets(path: Path) -> list[str]:
    lines: list[str] = []
    for raw in _read_text(path).splitlines():
        stripped = raw.strip()
        if not stripped.startswith("- "):
            continue
        item = _clean_line(stripped[2:])
        if item:
            lines.append(item)
    return lines


def _write_topic_file(path: Path, *, title: str, description: str, bullets: list[str]) -> None:
    body = [f"# {title}", "", description.strip(), ""]
    if bullets:
        body.extend(f"- {item}" for item in bullets)
    else:
        body.append("- No durable notes yet.")
    path.write_text("\n".join(body).strip() + "\n", encoding="utf-8")


def _summary_hook(path: Path) -> str:
    bullets = _read_bullets(path)
    if bullets and bullets[0] != "No durable notes yet.":
        return bullets[0][:140]
    return "No durable notes yet."


def rebuild_memory_index(thread_id: str) -> Path:
    paths = thread_topic_paths(thread_id)
    index_path = thread_memory_index_path(thread_id)
    lines = [
        "# Thread Memory Index",
        "",
        "Treat this file as a hint layer. Verify details in the linked files when precision matters.",
        "",
    ]
    for spec in TOPIC_SPECS:
        key = str(spec["key"])
        rel = f"memories/{spec['file_name']}"
        hook = _summary_hook(paths[key])
        lines.append(f"- [{spec['title']}]({rel}) - {hook}")
    index_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    return index_path


def ensure_thread_memory_files(thread_id: str) -> dict[str, Path]:
    ensure_static_context_file()
    paths = thread_topic_paths(thread_id)
    for spec in TOPIC_SPECS:
        key = str(spec["key"])
        path = paths[key]
        if not path.exists():
            _write_topic_file(
                path,
                title=str(spec["title"]),
                description=str(spec["description"]),
                bullets=[],
            )
    log_path = thread_session_history_path(thread_id)
    if not log_path.exists():
        log_path.write_text("", encoding="utf-8")
    if not thread_memory_index_path(thread_id).exists():
        rebuild_memory_index(thread_id)
    return paths


def read_static_context(*, max_chars: int = 10000) -> str:
    path = ensure_static_context_file()
    text = _read_text(path)
    if max_chars and len(text) > max_chars:
        return text[:max_chars].rstrip() + "\n"
    return text


def read_memory_index(thread_id: str, *, max_lines: int = MAX_INDEX_LINES) -> str:
    ensure_thread_memory_files(thread_id)
    lines = _read_text(thread_memory_index_path(thread_id)).splitlines()
    if max_lines and len(lines) > max_lines:
        lines = lines[:max_lines]
    return "\n".join(lines).strip()


def read_recent_session_history(thread_id: str, *, max_entries: int = 12) -> str:
    ensure_thread_memory_files(thread_id)
    text = _read_text(thread_session_history_path(thread_id)).strip()
    if not text:
        return ""
    blocks = [block.strip() for block in re.split(r"\n(?=\[\d{4}-\d{2}-\d{2}T)", text) if block.strip()]
    return "\n\n".join(blocks[-max_entries:]).strip()


def load_thread_memory_snapshot(thread_id: str) -> dict[str, Any]:
    ensure_thread_memory_files(thread_id)
    topic_contents = {
        spec["key"]: _read_text(thread_topic_paths(thread_id)[str(spec["key"])])
        for spec in TOPIC_SPECS
    }
    return {
        "static_context": read_static_context(),
        "memory_index": read_memory_index(thread_id),
        "session_history": read_recent_session_history(thread_id),
        "topics": topic_contents,
    }


def append_session_history(thread_id: str, created_at: str, summary_lines: list[str]) -> Path:
    ensure_thread_memory_files(thread_id)
    cleaned = _dedupe_keep_latest(list(summary_lines or []), limit=5)
    if not cleaned:
        return thread_session_history_path(thread_id)
    block = [f"[{created_at}]"]
    block.extend(f"- {item}" for item in cleaned[:3])
    block.append("")
    path = thread_session_history_path(thread_id)
    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(block).strip() + "\n\n")
    return path


def apply_thread_memory_update(thread_id: str, created_at: str, payload: dict[str, Any] | None) -> None:
    if not payload:
        return
    paths = ensure_thread_memory_files(thread_id)

    session_lines = payload.get("session_entry") if isinstance(payload.get("session_entry"), list) else []
    append_session_history(thread_id, created_at, [str(item) for item in session_lines])

    for spec in TOPIC_SPECS:
        key = str(spec["key"])
        path = paths[key]
        existing = _read_bullets(path)
        additions: list[str] = []

        if key == "current_state":
            current_state = _clean_line(str(payload.get("current_state") or ""))
            if current_state:
                additions.append(f"As of {created_at}: {current_state}")
        else:
            raw_items = payload.get(key)
            if isinstance(raw_items, list):
                additions.extend(str(item) for item in raw_items)

        merged = _dedupe_keep_latest([*additions, *existing], limit=int(spec["limit"]))
        _write_topic_file(
            path,
            title=str(spec["title"]),
            description=str(spec["description"]),
            bullets=merged,
        )

    rebuild_memory_index(thread_id)


def _query_words(query: str) -> set[str]:
    return {piece.lower() for piece in re.findall(r"\w+", query or "") if len(piece) > 2}


def search_deep_memory(thread_id: str, query: str, *, limit: int = 4) -> list[dict[str, Any]]:
    ensure_thread_memory_files(thread_id)
    words = _query_words(query)
    if not words:
        return []

    hits: list[dict[str, Any]] = []
    for spec in TOPIC_SPECS:
        key = str(spec["key"])
        path = thread_topic_paths(thread_id)[key]
        text = _read_text(path)
        if not text.strip():
            continue
        lowered = text.lower()
        overlap = sum(1 for word in words if word in lowered)
        if overlap <= 0:
            continue
        summary = _summary_hook(path)
        hits.append(
            {
                "key": key,
                "title": str(spec["title"]),
                "path": str(path),
                "score": overlap,
                "summary": summary,
                "content": text[:1800].strip(),
            }
        )

    hits.sort(key=lambda item: (-int(item["score"]), str(item["title"]).lower()))
    return hits[:limit]


def format_deep_memory_hits(hits: list[dict[str, Any]]) -> str:
    if not hits:
        return "- No deep memory files matched the current topic."
    lines: list[str] = []
    for item in hits:
        title = str(item.get("title") or "Memory")
        path = str(item.get("path") or "")
        content = compact_whitespace(str(item.get("content") or ""))
        if len(content) > 420:
            content = content[:417].rstrip() + "..."
        lines.append(f"- {title} ({path}): {content}")
    return "\n".join(lines)


def load_three_layer_context(thread_id: str, query: str) -> dict[str, str]:
    ensure_thread_memory_files(thread_id)
    hits = search_deep_memory(thread_id, query, limit=4)
    return {
        "static_context": read_static_context(),
        "memory_index": read_memory_index(thread_id),
        "deep_memory": format_deep_memory_hits(hits),
        "session_history": read_recent_session_history(thread_id),
    }

