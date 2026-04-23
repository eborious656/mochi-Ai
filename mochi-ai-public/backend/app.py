from __future__ import annotations

import json
import asyncio
import logging
import re
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .brain import MochiBrain
from .config import (
    DB_PATH,
    OLLAMA_CHAT_MODEL,
    OLLAMA_EMBED_MODEL,
    OLLAMA_NUM_CTX,
    OLLAMA_VISION_MODEL,
    REAL_HUMAN_DIR,
    ROOT_DIR,
    SEED_DIR,
    STORY_DIR,
    STATIC_DIR,
    UPLOADS_DIR,
    IDLE_CHECKIN_COOLDOWN_MINUTES,
    IDLE_CHECKIN_ENABLED,
    IDLE_CHECKIN_MINUTES,
    ensure_directories,
)
from .db import MochiDB
from .files import (
    decode_upload_payload,
    extract_text_preview,
    infer_attachment_kind,
    make_storage_name,
    store_upload,
    summarize_preview,
)
from .importer import refresh_imports
from .llm import OllamaClient
from .real_human_trainer import train_lilly_persona
from .schemas import (
    ChatRequest,
    ImportReport,
    Persona,
    PersonaCreateRequest,
    ThreadCreateRequest,
    ThreadDetailResponse,
    ThreadUpdateRequest,
    utcnow,
)
from .story_memory import append_transcript, journal_paths, store_attachment_extract, word_count

log = logging.getLogger(__name__)


ensure_directories()
db = MochiDB(DB_PATH)
db.initialize()
ollama = OllamaClient()
brain = MochiBrain(db, ollama)

app = FastAPI(title="Mochi AI", version="0.2.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

MAX_UPLOAD_BYTES = 15 * 1024 * 1024


def seed_personas() -> None:
    for file_path in sorted(SEED_DIR.glob("*.json")):
        payload = json.loads(file_path.read_text(encoding="utf-8"))
        persona = Persona.model_validate(payload)
        # Seeds should behave like defaults, not overwrite evolved/custom personas.
        if db.get_persona(persona.id):
            continue
        db.upsert_persona(persona)


@app.on_event("startup")
def startup() -> None:
    seed_personas()
    refresh_imports(db)


@app.on_event("startup")
async def startup_background_tasks() -> None:
    asyncio.create_task(generation_worker())
    asyncio.create_task(idle_checkin_worker())
    asyncio.create_task(asyncio.to_thread(train_lilly_persona, db))


def make_slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-") or "persona"


def _seconds_since(ts: str) -> float:
    if not ts:
        return 99999999.0
    try:
        value = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return 99999999.0
    return max((datetime.utcnow() - value.replace(tzinfo=None)).total_seconds(), 0.0)


async def generation_worker() -> None:
    # Let the server finish booting first.
    await asyncio.sleep(0.4)
    while True:
        job = db.fetch_next_generation_job()
        if not job:
            await asyncio.sleep(0.25)
            continue

        thread_id = str(job.get("thread_id") or "")
        thread = db.get_thread(thread_id)
        if not thread:
            db.clear_generation_job(thread_id)
            await asyncio.sleep(0.05)
            continue

        persona = db.get_persona(str(job.get("persona_id") or thread.persona_id))
        if not persona:
            db.clear_generation_job(thread_id)
            await asyncio.sleep(0.05)
            continue

        db.mark_generation_job_running(thread_id)
        current = db.get_generation_job(thread_id) or job
        upto_id = int(current.get("last_user_message_id") or 0)
        mode = str(current.get("mode") or "chat")

        try:
            await brain.generate_assistant_turn(
                thread,
                persona,
                upto_user_message_id=upto_id,
                mode=mode,
            )
        except Exception as exc:
            log.error("generation worker failed for %s: %s", thread_id, exc, exc_info=True)
            db.mark_generation_job_error(thread_id, str(exc))
            await asyncio.sleep(0.6)
            continue

        latest = db.get_generation_job(thread_id)
        if latest and int(latest.get("last_user_message_id") or 0) > upto_id:
            # More user messages arrived while we were generating; leave the job queued.
            await asyncio.sleep(0.05)
            continue

        db.clear_generation_job(thread_id)
        await asyncio.sleep(0.05)


async def idle_checkin_worker() -> None:
    if not IDLE_CHECKIN_ENABLED:
        return

    await asyncio.sleep(2.5)
    min_idle_seconds = max(IDLE_CHECKIN_MINUTES, 1) * 60
    cooldown_seconds = max(IDLE_CHECKIN_COOLDOWN_MINUTES, 5) * 60

    while True:
        try:
            threads = db.list_threads()
        except Exception as exc:
            log.error("idle checkin worker list_threads failed: %s", exc, exc_info=True)
            threads = []

        for thread in threads:
            if db.get_generation_job(thread.id):
                continue
            messages = db.list_thread_messages(thread.id, limit=60)
            if not messages:
                continue
            last_message = messages[-1]
            if last_message.role != "assistant":
                continue

            last_user = next((msg for msg in reversed(messages) if msg.role == "user"), None)
            if not last_user:
                continue

            last_assistant_idle = _seconds_since(last_message.created_at)
            if last_assistant_idle < min_idle_seconds:
                continue

            persona = db.get_persona(thread.persona_id)
            if not persona:
                continue
            relationship, emotion, mind = db.get_state(persona.id, persona)
            del emotion, mind

            check = db.get_thread_checkin(thread.id) or {}
            same_user_turn = int(check.get("last_user_message_id") or 0) == int(last_user.id or 0)
            checkins_since_user = int(check.get("checkins_since_user") or 0)
            last_checkin_idle = _seconds_since(str(check.get("last_checkin_at") or ""))
            if same_user_turn and checkins_since_user > 0 and last_checkin_idle < cooldown_seconds:
                continue

            stage = relationship.stage()
            if stage == "stranger":
                text = "Hey, are you still there?"
            elif stage == "familiar":
                text = "Hey, you around?"
            else:
                text = "heyy, you there?"

            saved = db.save_message(thread.id, persona.id, "assistant", text)
            append_transcript(thread.id, persona, saved)
            db.record_thread_checkin(thread.id, last_user_message_id=int(last_user.id or 0))

        await asyncio.sleep(45)


def serialize_thread(thread) -> dict[str, object]:
    persona = db.get_persona(thread.persona_id)
    preview = " ".join((thread.preview or "").split()).strip()
    if len(preview) > 120:
        preview = preview[:117].rstrip() + "..."
    return {
        **thread.model_dump(),
        "preview": preview,
        "persona_label": persona.label() if persona else thread.persona_id,
        "persona_theme": persona.visual_theme if persona else "#f07f5a",
    }


def _safe_story_path(path_value: str) -> Path | None:
    if not path_value:
        return None
    candidate = Path(path_value)
    try:
        resolved = candidate.resolve()
    except OSError:
        return None
    story_root = STORY_DIR.resolve()
    try:
        resolved.relative_to(story_root)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid story file path") from exc
    return resolved


def _read_story_text(path_value: str, *, max_chars: int = 12000) -> dict[str, object]:
    path = _safe_story_path(path_value)
    if not path or not path.exists():
        return {"text": "", "truncated": False}
    text = path.read_text(encoding="utf-8", errors="replace")
    if max_chars and len(text) > max_chars:
        return {"text": text[:max_chars].rstrip() + "\n\n...(truncated)...\n", "truncated": True}
    return {"text": text, "truncated": False}


def persist_uploads(thread_id: str, uploads) -> list[str]:
    attachment_ids: list[str] = []
    for upload in uploads:
        raw_bytes = decode_upload_payload(upload.content_base64)
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"{upload.file_name} is too large. Keep uploads under 15 MB each.",
            )
        kind = infer_attachment_kind(upload.file_name, upload.mime_type)
        stored_name = make_storage_name(upload.file_name)
        store_upload(UPLOADS_DIR, stored_name, raw_bytes)
        extracted_text = extract_text_preview(upload.file_name, upload.mime_type, raw_bytes)
        preview = summarize_preview(extracted_text)
        meta = {"uploaded_at": utcnow()}
        if extracted_text.strip():
            extract_path = store_attachment_extract(thread_id, stored_name, extracted_text)
            meta.update(
                {
                    "extract_path": str(extract_path),
                    "word_count": word_count(extracted_text),
                }
            )
        record = db.create_attachment(
            thread_id,
            file_name=upload.file_name,
            stored_name=stored_name,
            mime_type=upload.mime_type,
            kind=kind,
            size=len(raw_bytes),
            preview_text=preview,
            meta=meta,
        )
        attachment_ids.append(record.id)
    return attachment_ids


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict[str, object]:
    return {
        "ok": True,
        "ollama": await ollama.health(),
        "db_path": str(DB_PATH),
        "root": str(ROOT_DIR),
        "models": {
            "chat": OLLAMA_CHAT_MODEL,
            "vision": OLLAMA_VISION_MODEL,
            "embed": OLLAMA_EMBED_MODEL,
            "num_ctx": OLLAMA_NUM_CTX,
        },
    }


@app.get("/api/personas")
def list_personas() -> list[dict[str, object]]:
    personas = db.list_personas()
    return [
        {
            **persona.model_dump(),
            "label": persona.label(),
            "thread_count": len(db.list_threads(persona.id)),
        }
        for persona in personas
    ]


@app.get("/api/personas/{persona_id}")
def get_persona(persona_id: str) -> dict[str, object]:
    persona = db.get_persona(persona_id)
    if not persona:
        raise HTTPException(status_code=404, detail="Persona not found")
    relationship, emotion, mind = db.get_state(persona_id, persona)
    return {
        "persona": persona.model_dump(),
        "relationship": relationship.model_dump(),
        "emotion": emotion.model_dump(),
        "mind": mind.model_dump(),
        "relationship_stage": relationship.stage(),
    }


@app.get("/api/personas/{persona_id}/versions")
def list_persona_versions(persona_id: str, limit: int = 40) -> dict[str, object]:
    if not db.get_persona(persona_id):
        raise HTTPException(status_code=404, detail="Persona not found")
    return {"ok": True, "versions": db.list_persona_versions(persona_id, limit=limit)}


@app.post("/api/personas/{persona_id}/versions/{version_id}/restore")
def restore_persona_version(persona_id: str, version_id: int) -> dict[str, object]:
    persona = db.restore_persona_version(persona_id, version_id)
    if not persona:
        raise HTTPException(status_code=404, detail="Version not found")
    return {"ok": True, "persona": persona.model_dump()}


@app.get("/api/personas/{persona_id}/versions/{version_id}")
def get_persona_version(persona_id: str, version_id: int) -> dict[str, object]:
    if not db.get_persona(persona_id):
        raise HTTPException(status_code=404, detail="Persona not found")
    record = db.get_persona_version(version_id)
    if not record or record["persona_id"] != persona_id:
        raise HTTPException(status_code=404, detail="Version not found")
    persona = Persona.model_validate_json(record["payload"])
    return {
        "ok": True,
        "version": {
            "id": record["id"],
            "persona_id": record["persona_id"],
            "reason": record["reason"],
            "meta": record["meta"],
            "created_at": record["created_at"],
            "persona": persona.model_dump(),
        },
    }


@app.get("/api/personas/{persona_id}/journal")
def get_persona_journal(persona_id: str, limit: int = 40) -> dict[str, object]:
    persona = db.get_persona(persona_id)
    if not persona:
        raise HTTPException(status_code=404, detail="Persona not found")
    jsonl_path, markdown_path = journal_paths(persona_id)
    entries: list[dict[str, object]] = []
    if jsonl_path.exists():
        try:
            lines = jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            lines = []
        for raw in lines[-max(1, min(int(limit), 200)) :]:
            try:
                entries.append(json.loads(raw))
            except json.JSONDecodeError:
                continue
    return {
        "ok": True,
        "persona_id": persona_id,
        "entries": entries,
        "paths": {
            "jsonl": str(jsonl_path),
            "markdown": str(markdown_path),
        },
    }


@app.get("/api/personas/{persona_id}/journal-markdown")
def get_persona_journal_markdown(persona_id: str, max_chars: int = 18000) -> dict[str, object]:
    if not db.get_persona(persona_id):
        raise HTTPException(status_code=404, detail="Persona not found")
    _, markdown_path = journal_paths(persona_id)
    return {"ok": True, "markdown": _read_story_text(str(markdown_path), max_chars=max_chars)}


@app.post("/api/personas")
def create_persona(payload: PersonaCreateRequest) -> dict[str, object]:
    base_id = payload.id or payload.nickname or payload.name
    persona_id = make_slug(base_id)
    persona = Persona(
        id=persona_id,
        name=payload.name.strip(),
        full_name=payload.full_name.strip(),
        nickname=payload.nickname.strip(),
        age=payload.age,
        role=payload.role.strip(),
        summary=payload.summary.strip(),
        backstory=payload.backstory.strip(),
        tone=payload.tone.strip(),
        style_traits=payload.style_traits,
        hobbies=payload.hobbies,
        quirks=payload.quirks,
        inner_world=payload.inner_world.strip(),
        opening_line=payload.opening_line.strip(),
        system_rules=payload.system_rules,
        visual_theme=payload.visual_theme,
        trainable=payload.trainable,
        source="mochi-custom",
        source_type="custom",
        updated_at=utcnow(),
    )
    db.upsert_persona(persona)
    return {"ok": True, "persona": persona.model_dump()}


@app.get("/api/threads")
def list_threads(persona_id: str | None = None) -> list[dict[str, object]]:
    return [serialize_thread(thread) for thread in db.list_threads(persona_id)]


@app.post("/api/threads")
def create_thread(payload: ThreadCreateRequest) -> dict[str, object]:
    persona = db.get_persona(payload.persona_id)
    if not persona:
        raise HTTPException(status_code=404, detail="Persona not found")
    thread = db.create_thread(payload.persona_id, payload.title)
    return {"ok": True, "thread": serialize_thread(thread)}


@app.get("/api/threads/{thread_id}")
def get_thread(thread_id: str) -> ThreadDetailResponse:
    thread = db.get_thread(thread_id)
    if not thread:
        raise HTTPException(status_code=404, detail="Thread not found")
    persona = db.get_persona(thread.persona_id)
    if not persona:
        raise HTTPException(status_code=404, detail="Persona not found")
    relationship, emotion, mind = db.get_state(persona.id, persona)
    return ThreadDetailResponse(
        thread=thread,
        persona=persona,
        relationship=relationship,
        emotion=emotion,
        mind=mind,
        relationship_stage=relationship.stage(),
        messages=db.list_thread_messages(thread_id, limit=200),
    )


@app.get("/api/threads/{thread_id}/messages")
def get_thread_messages(thread_id: str, after_id: int = 0, limit: int = 120) -> dict[str, object]:
    thread = db.get_thread(thread_id)
    if not thread:
        raise HTTPException(status_code=404, detail="Thread not found")
    persona = db.get_persona(thread.persona_id)
    if not persona:
        raise HTTPException(status_code=404, detail="Persona not found")
    relationship, emotion, mind = db.get_state(persona.id, persona)
    messages = db.list_thread_messages_after(thread_id, after_id, limit=limit)
    job = db.get_generation_job(thread_id)
    return {
        "ok": True,
        "thread": serialize_thread(thread),
        "messages": [item.model_dump() for item in messages],
        "relationship": relationship.model_dump(),
        "emotion": emotion.model_dump(),
        "mind": mind.model_dump(),
        "relationship_stage": relationship.stage(),
        "generation": job,
    }


@app.get("/api/story/documents")
def list_story_documents(thread_id: str, limit: int = 200) -> dict[str, object]:
    thread = db.get_thread(thread_id)
    if not thread:
        raise HTTPException(status_code=404, detail="Thread not found")
    documents = db.list_story_documents(thread_id, limit=limit)
    return {"ok": True, "documents": [doc.model_dump() for doc in documents]}


@app.get("/api/story/documents/{document_id}")
def get_story_document(
    document_id: str,
    include_source: bool = True,
    max_chars: int = 12000,
) -> dict[str, object]:
    document = db.get_story_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Story document not found")
    notes = _read_story_text(document.notes_path, max_chars=max(2000, max_chars // 2))
    source = {"text": "", "truncated": False}
    if include_source:
        source = _read_story_text(document.storage_path, max_chars=max_chars)
    return {"ok": True, "document": document.model_dump(), "notes": notes, "source": source}


@app.get("/api/story/search")
async def search_story(thread_id: str, q: str, limit: int = 10) -> dict[str, object]:
    thread = db.get_thread(thread_id)
    if not thread:
        raise HTTPException(status_code=404, detail="Thread not found")
    query = (q or "").strip()
    if not query:
        return {"ok": True, "hits": []}
    try:
        query_embedding = await ollama.embed(query)
    except Exception:
        query_embedding = []
    hits = db.search_story_chunks(thread_id, query, query_embedding, limit=limit)
    return {"ok": True, "hits": hits}


@app.patch("/api/threads/{thread_id}")
def patch_thread(thread_id: str, payload: ThreadUpdateRequest) -> dict[str, object]:
    thread = db.update_thread(thread_id, payload)
    if not thread:
        raise HTTPException(status_code=404, detail="Thread not found")
    return {"ok": True, "thread": serialize_thread(thread)}


@app.delete("/api/threads/{thread_id}")
def delete_thread(thread_id: str) -> dict[str, bool]:
    deleted = db.delete_thread(thread_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Thread not found")
    return {"ok": True}


@app.get("/api/conversations/{persona_id}")
def list_conversation(persona_id: str) -> list[dict[str, object]]:
    if not db.get_persona(persona_id):
        raise HTTPException(status_code=404, detail="Persona not found")
    threads = db.list_threads(persona_id)
    if not threads:
        return []
    return [item.model_dump() for item in db.list_thread_messages(threads[0].id, limit=120)]


@app.post("/api/chat")
async def chat(payload: ChatRequest):
    if not payload.message.strip() and not payload.uploads:
        raise HTTPException(status_code=400, detail="Message or uploads required")
    thread = db.get_thread(payload.thread_id)
    if not thread:
        raise HTTPException(status_code=404, detail="Thread not found")
    persona = db.get_persona(payload.persona_id or thread.persona_id)
    if not persona:
        raise HTTPException(status_code=404, detail="Persona not found")
    if persona.id != thread.persona_id:
        raise HTTPException(status_code=400, detail="Thread/persona mismatch")

    attachment_ids = persist_uploads(thread.id, payload.uploads)
    normalized = (payload.message or "").strip()
    saved_user = db.save_message(
        thread.id,
        persona.id,
        "user",
        normalized,
        attachment_ids=attachment_ids,
    )
    append_transcript(thread.id, persona, saved_user)
    db.reset_thread_checkins(thread.id, last_user_message_id=int(saved_user.id or 0))
    db.upsert_generation_job(
        thread.id,
        persona.id,
        last_user_message_id=int(saved_user.id or 0),
        mode=payload.mode,
    )
    return {
        "ok": True,
        "status": "queued",
        "user_message": saved_user.model_dump(),
        "thread": serialize_thread(db.get_thread(thread.id) or thread),
    }


@app.post("/api/import-personas")
def import_personas() -> ImportReport:
    return refresh_imports(db)
