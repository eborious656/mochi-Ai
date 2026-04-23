from __future__ import annotations

import json
import math
import shutil
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from .config import STORY_DIR, UPLOADS_DIR
from .schemas import (
    AttachmentRecord,
    ChatThread,
    ConversationMessage,
    EmotionState,
    MindState,
    Persona,
    RelationshipState,
    StoryDocument,
    ThreadUpdateRequest,
    utcnow,
)


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _days_since(ts: str) -> float:
    try:
        value = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return 365.0
    return max((datetime.utcnow() - value.replace(tzinfo=None)).total_seconds() / 86400.0, 0.0)


def _short_preview(text: str, limit: int = 96) -> str:
    compact = " ".join((text or "").split()).strip()
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3].rstrip() + "..."


class MochiDB:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._story_fts_ok: bool | None = None

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def _has_column(self, conn: sqlite3.Connection, table: str, column: str) -> bool:
        rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
        return any(row["name"] == column for row in rows)

    def initialize(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS personas (
                    id TEXT PRIMARY KEY,
                    payload TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    source_path TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS persona_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    persona_id TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    reason TEXT NOT NULL DEFAULT '',
                    meta_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chat_threads (
                    id TEXT PRIMARY KEY,
                    persona_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    pinned INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL DEFAULT '',
                    persona_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    attachments_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS attachments (
                    id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    message_id INTEGER,
                    file_name TEXT NOT NULL,
                    stored_name TEXT NOT NULL,
                    mime_type TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    size INTEGER NOT NULL DEFAULT 0,
                    preview_text TEXT NOT NULL DEFAULT '',
                    meta_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS story_documents (
                    id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    persona_id TEXT NOT NULL,
                    source_kind TEXT NOT NULL,
                    source_ref TEXT NOT NULL UNIQUE,
                    title TEXT NOT NULL,
                    file_name TEXT NOT NULL DEFAULT '',
                    storage_path TEXT NOT NULL DEFAULT '',
                    notes_path TEXT NOT NULL DEFAULT '',
                    word_count INTEGER NOT NULL DEFAULT 0,
                    meta_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS story_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id TEXT NOT NULL,
                    thread_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    embedding TEXT NOT NULL DEFAULT '',
                    meta_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    persona_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    content TEXT NOT NULL,
                    salience REAL NOT NULL,
                    embedding TEXT NOT NULL DEFAULT '',
                    meta_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS states (
                    persona_id TEXT PRIMARY KEY,
                    relationship_json TEXT NOT NULL,
                    emotion_json TEXT NOT NULL,
                    mind_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS generation_jobs (
                    thread_id TEXT PRIMARY KEY,
                    persona_id TEXT NOT NULL,
                    mode TEXT NOT NULL DEFAULT 'chat',
                    status TEXT NOT NULL DEFAULT 'queued',
                    last_user_message_id INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS thread_checkins (
                    thread_id TEXT PRIMARY KEY,
                    last_user_message_id INTEGER NOT NULL DEFAULT 0,
                    last_checkin_at TEXT NOT NULL DEFAULT '',
                    checkins_since_user INTEGER NOT NULL DEFAULT 0
                );

                CREATE INDEX IF NOT EXISTS idx_threads_updated
                    ON chat_threads(pinned DESC, updated_at DESC, created_at DESC);

                CREATE INDEX IF NOT EXISTS idx_attachments_thread
                    ON attachments(thread_id, created_at);

                CREATE INDEX IF NOT EXISTS idx_attachments_message
                    ON attachments(message_id);

                CREATE INDEX IF NOT EXISTS idx_story_documents_thread
                    ON story_documents(thread_id, created_at DESC);

                CREATE INDEX IF NOT EXISTS idx_story_chunks_thread
                    ON story_chunks(thread_id, document_id, chunk_index);

                CREATE INDEX IF NOT EXISTS idx_persona_versions_persona
                    ON persona_versions(persona_id, id DESC);

                CREATE INDEX IF NOT EXISTS idx_memories_persona_created
                    ON memories(persona_id, created_at);

                CREATE INDEX IF NOT EXISTS idx_generation_jobs_status
                    ON generation_jobs(status, updated_at);
                """
            )

            if not self._has_column(conn, "messages", "thread_id"):
                conn.execute("ALTER TABLE messages ADD COLUMN thread_id TEXT NOT NULL DEFAULT ''")
            if not self._has_column(conn, "messages", "attachments_json"):
                conn.execute("ALTER TABLE messages ADD COLUMN attachments_json TEXT NOT NULL DEFAULT '[]'")
            conn.execute("UPDATE messages SET thread_id = '' WHERE thread_id IS NULL")
            conn.execute("UPDATE messages SET attachments_json = '[]' WHERE attachments_json IS NULL OR attachments_json = ''")
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_messages_thread_created
                ON messages(thread_id, id)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_messages_persona_created
                ON messages(persona_id, created_at)
                """
            )
            self._migrate_legacy_threads(conn)

            # Optional: full-text index for story chunks to keep search fast on large novels.
            try:
                conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS story_chunks_fts
                    USING fts5(content, content='story_chunks', content_rowid='id')
                    """
                )
                conn.executescript(
                    """
                    CREATE TRIGGER IF NOT EXISTS story_chunks_ai AFTER INSERT ON story_chunks BEGIN
                      INSERT INTO story_chunks_fts(rowid, content) VALUES (new.id, new.content);
                    END;
                    CREATE TRIGGER IF NOT EXISTS story_chunks_ad AFTER DELETE ON story_chunks BEGIN
                      INSERT INTO story_chunks_fts(story_chunks_fts, rowid, content) VALUES('delete', old.id, old.content);
                    END;
                    CREATE TRIGGER IF NOT EXISTS story_chunks_au AFTER UPDATE ON story_chunks BEGIN
                      INSERT INTO story_chunks_fts(story_chunks_fts, rowid, content) VALUES('delete', old.id, old.content);
                      INSERT INTO story_chunks_fts(rowid, content) VALUES (new.id, new.content);
                    END;
                    """
                )
                chunks_count = int(conn.execute("SELECT COUNT(1) FROM story_chunks").fetchone()[0] or 0)
                fts_count = int(conn.execute("SELECT COUNT(1) FROM story_chunks_fts").fetchone()[0] or 0)
                if chunks_count and (fts_count == 0 or abs(chunks_count - fts_count) > 25):
                    conn.execute("INSERT INTO story_chunks_fts(story_chunks_fts) VALUES('rebuild')")
                self._story_fts_ok = True
            except sqlite3.OperationalError:
                self._story_fts_ok = False

    def _row_to_attachment(self, row: sqlite3.Row) -> AttachmentRecord:
        return AttachmentRecord(
            id=row["id"],
            thread_id=row["thread_id"],
            message_id=row["message_id"],
            file_name=row["file_name"],
            stored_name=row["stored_name"],
            mime_type=row["mime_type"],
            kind=row["kind"],
            size=row["size"],
            preview_text=row["preview_text"] or "",
            meta=json.loads(row["meta_json"] or "{}"),
            created_at=row["created_at"],
        )

    def _row_to_thread(self, row: sqlite3.Row) -> ChatThread:
        return ChatThread(
            id=row["id"],
            persona_id=row["persona_id"],
            title=row["title"],
            pinned=bool(row["pinned"]),
            preview=row["preview"] or "",
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            message_count=int(row["message_count"] or 0),
        )

    def _row_to_story_document(self, row: sqlite3.Row) -> StoryDocument:
        return StoryDocument(
            id=row["id"],
            thread_id=row["thread_id"],
            persona_id=row["persona_id"],
            source_kind=row["source_kind"],
            source_ref=row["source_ref"],
            title=row["title"],
            file_name=row["file_name"] or "",
            storage_path=row["storage_path"] or "",
            notes_path=row["notes_path"] or "",
            word_count=int(row["word_count"] or 0),
            meta=json.loads(row["meta_json"] or "{}"),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def _migrate_legacy_threads(self, conn: sqlite3.Connection) -> None:
        rows = conn.execute(
            """
            SELECT persona_id, MIN(created_at) AS first_created, MAX(created_at) AS last_created, COUNT(*) AS total
            FROM messages
            WHERE thread_id = ''
            GROUP BY persona_id
            """
        ).fetchall()

        for row in rows:
            persona_id = row["persona_id"]
            persona_row = conn.execute(
                "SELECT payload FROM personas WHERE id = ?",
                (persona_id,),
            ).fetchone()
            persona = Persona.model_validate_json(persona_row["payload"]) if persona_row else None
            title = f"Earlier chat with {(persona.label() if persona else persona_id)}"
            thread_id = f"legacy-{persona_id}"
            conn.execute(
                """
                INSERT INTO chat_threads (id, persona_id, title, pinned, created_at, updated_at)
                VALUES (?, ?, ?, 0, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    updated_at = excluded.updated_at
                """,
                (thread_id, persona_id, title, row["first_created"], row["last_created"]),
            )
            conn.execute(
                """
                UPDATE messages
                SET thread_id = ?
                WHERE persona_id = ? AND thread_id = ''
                """,
                (thread_id, persona_id),
            )

    def upsert_persona(self, persona: Persona) -> None:
        payload = persona.model_dump_json()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO personas (id, payload, source_type, source_path, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    payload = excluded.payload,
                    source_type = excluded.source_type,
                    source_path = excluded.source_path,
                    updated_at = excluded.updated_at
                """,
                (
                    persona.id,
                    payload,
                    persona.source_type,
                    persona.source_path,
                    persona.created_at,
                    persona.updated_at,
                ),
            )

    def persona_has_versions(self, persona_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM persona_versions WHERE persona_id = ? LIMIT 1",
                (persona_id,),
            ).fetchone()
        return bool(row)

    def create_persona_version(self, persona: Persona, *, reason: str, meta: dict[str, Any] | None = None) -> int:
        payload = persona.model_dump_json()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO persona_versions (persona_id, payload, reason, meta_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    persona.id,
                    payload,
                    (reason or "").strip(),
                    json.dumps(meta or {}),
                    utcnow(),
                ),
            )
            return int(cursor.lastrowid or 0)

    def list_persona_versions(self, persona_id: str, *, limit: int = 40) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, reason, meta_json, created_at
                FROM persona_versions
                WHERE persona_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (persona_id, limit),
            ).fetchall()
        return [
            {
                "id": int(row["id"]),
                "reason": row["reason"] or "",
                "meta": json.loads(row["meta_json"] or "{}"),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def get_persona_version(self, version_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, persona_id, payload, reason, meta_json, created_at
                FROM persona_versions
                WHERE id = ?
                """,
                (int(version_id),),
            ).fetchone()
        if not row:
            return None
        return {
            "id": int(row["id"]),
            "persona_id": row["persona_id"],
            "payload": row["payload"],
            "reason": row["reason"] or "",
            "meta": json.loads(row["meta_json"] or "{}"),
            "created_at": row["created_at"],
        }

    def restore_persona_version(self, persona_id: str, version_id: int) -> Persona | None:
        record = self.get_persona_version(version_id)
        if not record:
            return None
        if record["persona_id"] != persona_id:
            return None
        persona = Persona.model_validate_json(record["payload"])
        persona.updated_at = utcnow()
        self.upsert_persona(persona)
        return persona

    def list_personas(self) -> list[Persona]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload FROM personas ORDER BY updated_at DESC, id ASC"
            ).fetchall()
        personas = [Persona.model_validate_json(row["payload"]) for row in rows]
        return sorted(
            personas,
            key=lambda item: (
                0 if item.source_type == "custom" else 1 if item.source_type == "seed" else 2,
                item.label().lower(),
            ),
        )

    def get_persona(self, persona_id: str) -> Persona | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload FROM personas WHERE id = ?",
                (persona_id,),
            ).fetchone()
        if not row:
            return None
        return Persona.model_validate_json(row["payload"])

    def create_thread(self, persona_id: str, title: str = "New chat") -> ChatThread:
        now = utcnow()
        thread = ChatThread(
            id=uuid4().hex,
            persona_id=persona_id,
            title=(title or "New chat").strip() or "New chat",
            created_at=now,
            updated_at=now,
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO chat_threads (id, persona_id, title, pinned, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    thread.id,
                    thread.persona_id,
                    thread.title,
                    int(thread.pinned),
                    thread.created_at,
                    thread.updated_at,
                ),
            )
        return thread

    def list_threads(self, persona_id: str | None = None) -> list[ChatThread]:
        query = """
            SELECT
                t.id,
                t.persona_id,
                t.title,
                t.pinned,
                t.created_at,
                t.updated_at,
                COALESCE(
                    (
                        SELECT CASE
                            WHEN m.content != '' THEN m.content
                            ELSE '[attachment]'
                        END
                        FROM messages m
                        WHERE m.thread_id = t.id
                        ORDER BY m.id DESC
                        LIMIT 1
                    ),
                    ''
                ) AS preview,
                COALESCE(
                    (SELECT COUNT(1) FROM messages m WHERE m.thread_id = t.id),
                    0
                ) AS message_count
            FROM chat_threads t
        """
        params: tuple[Any, ...] = ()
        if persona_id:
            query += " WHERE t.persona_id = ?"
            params = (persona_id,)
        query += " ORDER BY t.pinned DESC, t.updated_at DESC, t.created_at DESC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_thread(row) for row in rows]

    def get_thread(self, thread_id: str) -> ChatThread | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    t.id,
                    t.persona_id,
                    t.title,
                    t.pinned,
                    t.created_at,
                    t.updated_at,
                    COALESCE(
                        (
                            SELECT CASE
                                WHEN m.content != '' THEN m.content
                                ELSE '[attachment]'
                            END
                            FROM messages m
                            WHERE m.thread_id = t.id
                            ORDER BY m.id DESC
                            LIMIT 1
                        ),
                        ''
                    ) AS preview,
                    COALESCE(
                        (SELECT COUNT(1) FROM messages m WHERE m.thread_id = t.id),
                        0
                    ) AS message_count
                FROM chat_threads t
                WHERE t.id = ?
                """,
                (thread_id,),
            ).fetchone()
        return self._row_to_thread(row) if row else None

    def update_thread(self, thread_id: str, payload: ThreadUpdateRequest) -> ChatThread | None:
        thread = self.get_thread(thread_id)
        if not thread:
            return None
        title = thread.title if payload.title is None else (payload.title.strip() or thread.title)
        pinned = thread.pinned if payload.pinned is None else payload.pinned
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE chat_threads
                SET title = ?, pinned = ?, updated_at = ?
                WHERE id = ?
                """,
                (title, int(pinned), utcnow(), thread_id),
            )
        return self.get_thread(thread_id)

    def _attachment_rows_for_message_ids(
        self, conn: sqlite3.Connection, message_ids: list[int]
    ) -> dict[int, list[AttachmentRecord]]:
        if not message_ids:
            return {}
        placeholders = ", ".join("?" for _ in message_ids)
        rows = conn.execute(
            f"""
            SELECT *
            FROM attachments
            WHERE message_id IN ({placeholders})
            ORDER BY created_at ASC
            """,
            tuple(message_ids),
        ).fetchall()
        grouped: dict[int, list[AttachmentRecord]] = {}
        for row in rows:
            attachment = self._row_to_attachment(row)
            if attachment.message_id is None:
                continue
            grouped.setdefault(attachment.message_id, []).append(attachment)
        return grouped

    def list_thread_messages(self, thread_id: str, limit: int = 120) -> list[ConversationMessage]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, role, content, created_at
                FROM messages
                WHERE thread_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (thread_id, limit),
            ).fetchall()
            ordered_rows = list(reversed(rows))
            attachments_by_message = self._attachment_rows_for_message_ids(
                conn, [row["id"] for row in ordered_rows]
            )
        return [
            ConversationMessage(
                id=row["id"],
                role=row["role"],
                content=row["content"],
                attachments=attachments_by_message.get(row["id"], []),
                created_at=row["created_at"],
            )
            for row in ordered_rows
        ]

    def list_thread_messages_after(
        self,
        thread_id: str,
        after_id: int,
        *,
        limit: int = 120,
    ) -> list[ConversationMessage]:
        after_id = int(after_id or 0)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, role, content, created_at
                FROM messages
                WHERE thread_id = ? AND id > ?
                ORDER BY id ASC
                LIMIT ?
                """,
                (thread_id, after_id, limit),
            ).fetchall()
            attachments_by_message = self._attachment_rows_for_message_ids(
                conn, [row["id"] for row in rows]
            )
        return [
            ConversationMessage(
                id=row["id"],
                role=row["role"],
                content=row["content"],
                attachments=attachments_by_message.get(row["id"], []),
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def create_attachment(
        self,
        thread_id: str,
        *,
        file_name: str,
        stored_name: str,
        mime_type: str,
        kind: str,
        size: int,
        preview_text: str = "",
        meta: dict[str, Any] | None = None,
    ) -> AttachmentRecord:
        attachment = AttachmentRecord(
            id=uuid4().hex,
            thread_id=thread_id,
            file_name=file_name,
            stored_name=stored_name,
            mime_type=mime_type or "application/octet-stream",
            kind=kind,
            size=size,
            preview_text=preview_text,
            meta=meta or {},
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO attachments (
                    id, thread_id, message_id, file_name, stored_name, mime_type,
                    kind, size, preview_text, meta_json, created_at
                )
                VALUES (?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    attachment.id,
                    attachment.thread_id,
                    attachment.file_name,
                    attachment.stored_name,
                    attachment.mime_type,
                    attachment.kind,
                    attachment.size,
                    attachment.preview_text,
                    json.dumps(attachment.meta),
                    attachment.created_at,
                ),
            )
        return attachment

    def get_attachments(self, attachment_ids: list[str]) -> list[AttachmentRecord]:
        if not attachment_ids:
            return []
        placeholders = ", ".join("?" for _ in attachment_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT *
                FROM attachments
                WHERE id IN ({placeholders})
                """,
                tuple(attachment_ids),
            ).fetchall()
        items = [self._row_to_attachment(row) for row in rows]
        order = {value: index for index, value in enumerate(attachment_ids)}
        return sorted(items, key=lambda item: order.get(item.id, 999999))

    def _get_attachments_with_conn(
        self,
        conn: sqlite3.Connection,
        attachment_ids: list[str],
    ) -> list[AttachmentRecord]:
        if not attachment_ids:
            return []
        placeholders = ", ".join("?" for _ in attachment_ids)
        rows = conn.execute(
            f"""
            SELECT *
            FROM attachments
            WHERE id IN ({placeholders})
            """,
            tuple(attachment_ids),
        ).fetchall()
        items = [self._row_to_attachment(row) for row in rows]
        order = {value: index for index, value in enumerate(attachment_ids)}
        return sorted(items, key=lambda item: order.get(item.id, 999999))

    def _suggest_thread_title(self, content: str, attachments: list[AttachmentRecord]) -> str:
        if content.strip():
            return _short_preview(content.strip(), limit=54)
        if attachments:
            return _short_preview(attachments[0].file_name, limit=54)
        return "New chat"

    def get_story_document_by_source_ref(self, source_ref: str) -> StoryDocument | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT *
                FROM story_documents
                WHERE source_ref = ?
                """,
                (source_ref,),
            ).fetchone()
        return self._row_to_story_document(row) if row else None

    def create_story_document(
        self,
        *,
        thread_id: str,
        persona_id: str,
        source_kind: str,
        source_ref: str,
        title: str,
        file_name: str,
        storage_path: str,
        word_count: int,
        meta: dict[str, Any] | None = None,
    ) -> StoryDocument:
        existing = self.get_story_document_by_source_ref(source_ref)
        if existing:
            return existing
        now = utcnow()
        document = StoryDocument(
            id=uuid4().hex,
            thread_id=thread_id,
            persona_id=persona_id,
            source_kind=source_kind,
            source_ref=source_ref,
            title=title,
            file_name=file_name,
            storage_path=storage_path,
            word_count=word_count,
            meta=meta or {},
            created_at=now,
            updated_at=now,
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO story_documents (
                    id, thread_id, persona_id, source_kind, source_ref, title,
                    file_name, storage_path, notes_path, word_count, meta_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document.id,
                    document.thread_id,
                    document.persona_id,
                    document.source_kind,
                    document.source_ref,
                    document.title,
                    document.file_name,
                    document.storage_path,
                    document.notes_path,
                    document.word_count,
                    json.dumps(document.meta),
                    document.created_at,
                    document.updated_at,
                ),
            )
        return document

    def update_story_document_notes(
        self,
        document_id: str,
        *,
        notes_path: str,
        meta_updates: dict[str, Any] | None = None,
    ) -> StoryDocument | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM story_documents WHERE id = ?",
                (document_id,),
            ).fetchone()
            if not row:
                return None
            current = self._row_to_story_document(row)
            next_meta = dict(current.meta)
            next_meta.update(meta_updates or {})
            updated_at = utcnow()
            conn.execute(
                """
                UPDATE story_documents
                SET notes_path = ?, meta_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (notes_path, json.dumps(next_meta), updated_at, document_id),
            )
        return self.get_story_document(document_id)

    def get_story_document(self, document_id: str) -> StoryDocument | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT *
                FROM story_documents
                WHERE id = ?
                """,
                (document_id,),
            ).fetchone()
        return self._row_to_story_document(row) if row else None

    def list_story_documents(self, thread_id: str, limit: int = 200) -> list[StoryDocument]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT *
                FROM story_documents
                WHERE thread_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (thread_id, limit),
            ).fetchall()
        return [self._row_to_story_document(row) for row in rows]

    def get_story_documents(self, document_ids: list[str]) -> list[StoryDocument]:
        if not document_ids:
            return []
        placeholders = ", ".join("?" for _ in document_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT *
                FROM story_documents
                WHERE id IN ({placeholders})
                """,
                tuple(document_ids),
            ).fetchall()
        items = [self._row_to_story_document(row) for row in rows]
        order = {value: index for index, value in enumerate(document_ids)}
        return sorted(items, key=lambda item: order.get(item.id, 999999))

    def replace_story_chunks(
        self,
        document_id: str,
        thread_id: str,
        chunks: list[dict[str, Any]],
    ) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM story_chunks WHERE document_id = ?", (document_id,))
            for index, chunk in enumerate(chunks):
                conn.execute(
                    """
                    INSERT INTO story_chunks (
                        document_id, thread_id, chunk_index, content, embedding, meta_json, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        document_id,
                        thread_id,
                        index,
                        chunk["content"],
                        json.dumps(chunk.get("embedding") or []),
                        json.dumps(chunk.get("meta") or {}),
                        utcnow(),
                    ),
                )

    def story_chunk_window(
        self,
        thread_id: str,
        document_id: str,
        *,
        center_index: int,
        window: int = 1,
    ) -> list[dict[str, Any]]:
        low = max(int(center_index) - int(window), 0)
        high = int(center_index) + int(window)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT document_id, chunk_index, content, meta_json, created_at
                FROM story_chunks
                WHERE thread_id = ? AND document_id = ? AND chunk_index BETWEEN ? AND ?
                ORDER BY chunk_index ASC
                """,
                (thread_id, document_id, low, high),
            ).fetchall()
        return [
            {
                "document_id": row["document_id"],
                "chunk_index": row["chunk_index"],
                "content": row["content"],
                "meta": json.loads(row["meta_json"] or "{}"),
                "created_at": row["created_at"],
                "score": 0.0,
            }
            for row in rows
        ]

    def search_story_chunks(
        self,
        thread_id: str,
        query: str,
        query_embedding: list[float] | None,
        limit: int = 10,
        document_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        query_words = {piece.lower() for piece in query.split() if len(piece) > 2}
        doc_filter = ""
        params: list[Any] = [thread_id]
        if document_ids:
            placeholders = ", ".join("?" for _ in document_ids)
            doc_filter = f" AND sc.document_id IN ({placeholders})"
            params.extend(document_ids)

        with self._connect() as conn:
            use_fts = bool(query_words) and (self._story_fts_ok is not False)
            rows: list[sqlite3.Row]
            if use_fts:
                match_query = " OR ".join(sorted(list(query_words))[:10])
                try:
                    rows = conn.execute(
                        f"""
                        SELECT sc.id, sc.document_id, sc.chunk_index, sc.content, sc.embedding, sc.meta_json, sc.created_at
                        FROM story_chunks_fts fts
                        JOIN story_chunks sc ON sc.id = fts.rowid
                        WHERE sc.thread_id = ? {doc_filter} AND fts MATCH ?
                        ORDER BY bm25(fts) ASC
                        LIMIT 450
                        """,
                        (*params, match_query),
                    ).fetchall()
                    self._story_fts_ok = True
                except sqlite3.OperationalError:
                    self._story_fts_ok = False
                    rows = []
            else:
                rows = []

            if not rows:
                # Fallback: consider recent chunks, optionally filtered by document ids.
                rows = conn.execute(
                    f"""
                    SELECT id, document_id, chunk_index, content, embedding, meta_json, created_at
                    FROM story_chunks sc
                    WHERE sc.thread_id = ? {doc_filter}
                    ORDER BY id DESC
                    LIMIT 1200
                    """,
                    tuple(params),
                ).fetchall()

        ranked: list[tuple[float, dict[str, Any]]] = []
        for row in rows:
            content = row["content"]
            embedding = json.loads(row["embedding"] or "[]")
            overlap = 0.0
            if query_words:
                content_words = {piece.lower() for piece in content.split() if len(piece) > 2}
                overlap = len(query_words & content_words) / max(len(query_words), 1)
            cosine = _cosine(query_embedding or [], embedding)
            recency = 1.0 / (1.0 + (_days_since(row["created_at"]) / 30.0))
            score = (cosine * 0.65) + (overlap * 0.3) + (recency * 0.05)
            ranked.append(
                (
                    score,
                    {
                        "id": row["id"],
                        "document_id": row["document_id"],
                        "chunk_index": row["chunk_index"],
                        "content": content,
                        "meta": json.loads(row["meta_json"] or "{}"),
                        "created_at": row["created_at"],
                        "score": score,
                    },
                )
            )
        ranked.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in ranked[:limit] if item[0] > 0.05]

    def save_message(
        self,
        thread_id: str,
        persona_id: str,
        role: str,
        content: str,
        attachment_ids: list[str] | None = None,
    ) -> ConversationMessage:
        attachment_ids = attachment_ids or []
        created_at = utcnow()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO messages (thread_id, persona_id, role, content, attachments_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (thread_id, persona_id, role, content, json.dumps(attachment_ids), created_at),
            )
            message_id = int(cursor.lastrowid)

            if attachment_ids:
                placeholders = ", ".join("?" for _ in attachment_ids)
                conn.execute(
                    f"""
                    UPDATE attachments
                    SET message_id = ?, thread_id = ?
                    WHERE id IN ({placeholders})
                    """,
                    (message_id, thread_id, *attachment_ids),
                )

            thread_row = conn.execute(
                """
                SELECT title
                FROM chat_threads
                WHERE id = ?
                """,
                (thread_id,),
            ).fetchone()
            next_title = thread_row["title"] if thread_row else "New chat"
            if role == "user" and next_title == "New chat":
                bound = self._get_attachments_with_conn(conn, attachment_ids)
                next_title = self._suggest_thread_title(content, bound)
            conn.execute(
                """
                UPDATE chat_threads
                SET title = ?, updated_at = ?
                WHERE id = ?
                """,
                (next_title, created_at, thread_id),
            )

            attachments_by_message = self._attachment_rows_for_message_ids(conn, [message_id])

        return ConversationMessage(
            id=message_id,
            role=role,
            content=content,
            attachments=attachments_by_message.get(message_id, []),
            created_at=created_at,
        )

    def upsert_generation_job(
        self,
        thread_id: str,
        persona_id: str,
        *,
        last_user_message_id: int,
        mode: str = "chat",
    ) -> None:
        now = utcnow()
        last_user_message_id = int(last_user_message_id or 0)
        mode = (mode or "chat").strip() or "chat"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO generation_jobs (
                    thread_id, persona_id, mode, status, last_user_message_id, last_error, created_at, updated_at
                )
                VALUES (?, ?, ?, 'queued', ?, '', ?, ?)
                ON CONFLICT(thread_id) DO UPDATE SET
                    persona_id = excluded.persona_id,
                    mode = excluded.mode,
                    status = 'queued',
                    last_user_message_id = excluded.last_user_message_id,
                    last_error = '',
                    updated_at = excluded.updated_at
                """,
                (thread_id, persona_id, mode, last_user_message_id, now, now),
            )

    def get_generation_job(self, thread_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT thread_id, persona_id, mode, status, last_user_message_id, last_error, created_at, updated_at
                FROM generation_jobs
                WHERE thread_id = ?
                """,
                (thread_id,),
            ).fetchone()
        if not row:
            return None
        return {
            "thread_id": row["thread_id"],
            "persona_id": row["persona_id"],
            "mode": row["mode"],
            "status": row["status"],
            "last_user_message_id": int(row["last_user_message_id"] or 0),
            "last_error": row["last_error"] or "",
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def fetch_next_generation_job(self) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT thread_id, persona_id, mode, status, last_user_message_id, last_error, created_at, updated_at
                FROM generation_jobs
                WHERE status = 'queued'
                ORDER BY updated_at ASC
                LIMIT 1
                """
            ).fetchone()
        if not row:
            return None
        return {
            "thread_id": row["thread_id"],
            "persona_id": row["persona_id"],
            "mode": row["mode"],
            "status": row["status"],
            "last_user_message_id": int(row["last_user_message_id"] or 0),
            "last_error": row["last_error"] or "",
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def mark_generation_job_running(self, thread_id: str) -> None:
        now = utcnow()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE generation_jobs
                SET status = 'running', updated_at = ?
                WHERE thread_id = ?
                """,
                (now, thread_id),
            )

    def mark_generation_job_error(self, thread_id: str, error: str) -> None:
        now = utcnow()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE generation_jobs
                SET status = 'queued', last_error = ?, updated_at = ?
                WHERE thread_id = ?
                """,
                ((error or "")[:400], now, thread_id),
            )

    def clear_generation_job(self, thread_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM generation_jobs WHERE thread_id = ?", (thread_id,))

    def reset_thread_checkins(self, thread_id: str, *, last_user_message_id: int) -> None:
        now = utcnow()
        last_user_message_id = int(last_user_message_id or 0)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO thread_checkins (
                    thread_id, last_user_message_id, last_checkin_at, checkins_since_user
                )
                VALUES (?, ?, '', 0)
                ON CONFLICT(thread_id) DO UPDATE SET
                    last_user_message_id = excluded.last_user_message_id,
                    last_checkin_at = '',
                    checkins_since_user = 0
                """,
                (thread_id, last_user_message_id),
            )
            # Keep a tiny audit trail in generation_jobs.updated_at for check-in loops that only
            # scan updated threads; no-op if the row isn't present.
            conn.execute(
                """
                UPDATE generation_jobs
                SET updated_at = ?
                WHERE thread_id = ?
                """,
                (now, thread_id),
            )

    def get_thread_checkin(self, thread_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT thread_id, last_user_message_id, last_checkin_at, checkins_since_user
                FROM thread_checkins
                WHERE thread_id = ?
                """,
                (thread_id,),
            ).fetchone()
        if not row:
            return None
        return {
            "thread_id": row["thread_id"],
            "last_user_message_id": int(row["last_user_message_id"] or 0),
            "last_checkin_at": row["last_checkin_at"] or "",
            "checkins_since_user": int(row["checkins_since_user"] or 0),
        }

    def record_thread_checkin(self, thread_id: str, *, last_user_message_id: int) -> None:
        now = utcnow()
        last_user_message_id = int(last_user_message_id or 0)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO thread_checkins (
                    thread_id, last_user_message_id, last_checkin_at, checkins_since_user
                )
                VALUES (?, ?, ?, 1)
                ON CONFLICT(thread_id) DO UPDATE SET
                    last_user_message_id = excluded.last_user_message_id,
                    last_checkin_at = excluded.last_checkin_at,
                    checkins_since_user = thread_checkins.checkins_since_user + 1
                """,
                (thread_id, last_user_message_id, now),
            )

    def delete_thread(self, thread_id: str) -> bool:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT stored_name
                FROM attachments
                WHERE thread_id = ?
                """,
                (thread_id,),
            ).fetchall()
            deleted = conn.execute(
                "DELETE FROM chat_threads WHERE id = ?",
                (thread_id,),
            ).rowcount
            conn.execute("DELETE FROM messages WHERE thread_id = ?", (thread_id,))
            conn.execute("DELETE FROM attachments WHERE thread_id = ?", (thread_id,))
            conn.execute("DELETE FROM story_chunks WHERE thread_id = ?", (thread_id,))
            conn.execute("DELETE FROM story_documents WHERE thread_id = ?", (thread_id,))

        for row in rows:
            path = UPLOADS_DIR / row["stored_name"]
            try:
                if path.exists():
                    path.unlink()
            except OSError:
                pass
        story_path = STORY_DIR / "threads" / thread_id
        try:
            if story_path.exists():
                shutil.rmtree(story_path)
        except OSError:
            pass
        return bool(deleted)

    def clear_messages(self, persona_id: str) -> None:
        threads = self.list_threads(persona_id)
        for thread in threads:
            self.delete_thread(thread.id)

    def list_messages(self, persona_id: str, limit: int = 80) -> list[dict[str, Any]]:
        threads = self.list_threads(persona_id)
        if not threads:
            return []
        items = self.list_thread_messages(threads[0].id, limit=limit)
        return [item.model_dump() for item in items]

    def save_memory(
        self,
        persona_id: str,
        kind: str,
        content: str,
        salience: float,
        embedding: list[float] | None = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO memories (persona_id, kind, content, salience, embedding, meta_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    persona_id,
                    kind,
                    content,
                    salience,
                    json.dumps(embedding or []),
                    json.dumps(meta or {}),
                    utcnow(),
                ),
            )

    def search_memories(
        self,
        persona_id: str,
        query: str,
        query_embedding: list[float] | None,
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        query_words = {piece.lower() for piece in query.split() if len(piece) > 2}
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, kind, content, salience, embedding, meta_json, created_at
                FROM memories
                WHERE persona_id = ?
                ORDER BY salience DESC, id DESC
                """,
                (persona_id,),
            ).fetchall()

        ranked: list[tuple[float, dict[str, Any]]] = []
        for row in rows:
            content = row["content"]
            embedding = json.loads(row["embedding"] or "[]")
            overlap = 0.0
            if query_words:
                content_words = {piece.lower() for piece in content.split() if len(piece) > 2}
                overlap = len(query_words & content_words) / max(len(query_words), 1)
            cosine = _cosine(query_embedding or [], embedding)
            salience = float(row["salience"])
            recency = 1.0 / (1.0 + (_days_since(row["created_at"]) / 7.0))
            score = (cosine * 0.55) + (overlap * 0.2) + (salience * 0.2) + (recency * 0.05)
            ranked.append(
                (
                    score,
                    {
                        "id": row["id"],
                        "kind": row["kind"],
                        "content": content,
                        "salience": salience,
                        "meta": json.loads(row["meta_json"] or "{}"),
                        "created_at": row["created_at"],
                    },
                )
            )
        ranked.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in ranked[:limit] if item[0] > 0.08]

    def get_state(self, persona_id: str, persona: Persona | None = None) -> tuple[RelationshipState, EmotionState, MindState]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT relationship_json, emotion_json, mind_json
                FROM states
                WHERE persona_id = ?
                """,
                (persona_id,),
            ).fetchone()
        if row:
            return (
                RelationshipState.model_validate_json(row["relationship_json"]),
                EmotionState.model_validate_json(row["emotion_json"]),
                MindState.model_validate_json(row["mind_json"]),
            )

        mind = MindState(inner_world=(persona.inner_world if persona else ""))
        relationship = RelationshipState()
        emotion = EmotionState()
        self.save_state(persona_id, relationship, emotion, mind)
        return relationship, emotion, mind

    def save_state(
        self,
        persona_id: str,
        relationship: RelationshipState,
        emotion: EmotionState,
        mind: MindState,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO states (persona_id, relationship_json, emotion_json, mind_json, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(persona_id) DO UPDATE SET
                    relationship_json = excluded.relationship_json,
                    emotion_json = excluded.emotion_json,
                    mind_json = excluded.mind_json,
                    updated_at = excluded.updated_at
                """,
                (
                    persona_id,
                    relationship.model_dump_json(),
                    emotion.model_dump_json(),
                    mind.model_dump_json(),
                    utcnow(),
                ),
            )
