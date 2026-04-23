from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


def utcnow() -> str:
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


class RelationshipState(BaseModel):
    formality: float = 0.6
    warmth: float = 0.28
    humor: float = 0.18
    depth: float = 0.26
    trust: float = 0.24
    energy: float = 0.38
    resilience: float = 0.22
    updated_at: str = Field(default_factory=utcnow)

    def stage(self) -> str:
        closeness = (self.warmth + self.trust + self.depth) / 3.0
        if closeness < 0.35:
            return "stranger"
        if closeness < 0.55:
            return "familiar"
        if closeness < 0.75:
            return "friend"
        return "close"


class EmotionState(BaseModel):
    valence: float = 0.0
    arousal: float = 0.0
    mood_label: str = "steady"
    dominant_emotion: str = "neutral"
    confidence: float = 0.3
    updated_at: str = Field(default_factory=utcnow)


class MindState(BaseModel):
    preferences: dict[str, Any] = Field(
        default_factory=lambda: {
            "verbosity": "balanced",
            "emoji": "natural",
            "directness": "balanced",
            "style": "human",
        }
    )
    adaptive_traits: list[str] = Field(default_factory=list)
    current_arc: str = ""
    self_story: str = ""
    inner_world: str = ""
    relationship_layers: dict[str, str] = Field(default_factory=dict)
    last_reflection_at: str = ""
    last_reflection: str = ""
    last_reflection_summary: str = ""
    last_persona_evolution_at: str = ""
    last_persona_evolution_summary: str = ""
    last_persona_evolution_version_id: int | None = None
    updated_at: str = Field(default_factory=utcnow)


class Persona(BaseModel):
    id: str
    name: str
    full_name: str = ""
    nickname: str = ""
    age: int = 21
    role: str = "companion"
    summary: str = ""
    backstory: str = ""
    tone: str = ""
    style_traits: list[str] = Field(default_factory=list)
    hobbies: list[str] = Field(default_factory=list)
    quirks: list[str] = Field(default_factory=list)
    inner_world: str = ""
    opening_line: str = ""
    system_rules: list[str] = Field(default_factory=list)
    visual_theme: str = "#f07f5a"
    trainable: bool = True
    source: str = "mochi"
    source_type: str = "seed"
    source_path: str = ""
    created_at: str = Field(default_factory=utcnow)
    updated_at: str = Field(default_factory=utcnow)

    def label(self) -> str:
        return self.nickname or self.name


class AttachmentRecord(BaseModel):
    id: str
    thread_id: str
    message_id: int | None = None
    file_name: str
    stored_name: str
    mime_type: str = "application/octet-stream"
    kind: str = "binary"
    size: int = 0
    preview_text: str = ""
    meta: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utcnow)


class ConversationMessage(BaseModel):
    id: int | None = None
    role: str
    content: str
    attachments: list[AttachmentRecord] = Field(default_factory=list)
    created_at: str


class ChatThread(BaseModel):
    id: str
    persona_id: str
    title: str = "New chat"
    pinned: bool = False
    preview: str = ""
    created_at: str = Field(default_factory=utcnow)
    updated_at: str = Field(default_factory=utcnow)
    message_count: int = 0


class StoryDocument(BaseModel):
    id: str
    thread_id: str
    persona_id: str
    source_kind: str
    source_ref: str
    title: str
    file_name: str = ""
    storage_path: str = ""
    notes_path: str = ""
    word_count: int = 0
    meta: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utcnow)
    updated_at: str = Field(default_factory=utcnow)


class MemoryRecord(BaseModel):
    id: int | None = None
    persona_id: str
    kind: str
    content: str
    salience: float = 0.5
    meta: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utcnow)


class PersonaCreateRequest(BaseModel):
    id: str | None = None
    name: str
    full_name: str = ""
    nickname: str = ""
    age: int = 21
    role: str = "companion"
    summary: str = ""
    backstory: str = ""
    tone: str = ""
    style_traits: list[str] = Field(default_factory=list)
    hobbies: list[str] = Field(default_factory=list)
    quirks: list[str] = Field(default_factory=list)
    inner_world: str = ""
    opening_line: str = ""
    system_rules: list[str] = Field(default_factory=list)
    visual_theme: str = "#f07f5a"
    trainable: bool = True


class ThreadCreateRequest(BaseModel):
    persona_id: str
    title: str = "New chat"


class ThreadUpdateRequest(BaseModel):
    title: str | None = None
    pinned: bool | None = None


class UploadPayload(BaseModel):
    file_name: str
    mime_type: str = "application/octet-stream"
    size: int = 0
    content_base64: str


class ChatRequest(BaseModel):
    thread_id: str
    persona_id: str | None = None
    message: str = ""
    user_id: str = "local-user"
    mode: Literal["chat", "vision"] = "chat"
    uploads: list[UploadPayload] = Field(default_factory=list)


class ChatResponse(BaseModel):
    thread_id: str
    persona_id: str
    reply: str
    mood: str
    dominant_emotion: str
    relationship_stage: str
    relationship: RelationshipState
    emotion: EmotionState
    layers: dict[str, str]
    memories_used: list[str] = Field(default_factory=list)
    message: ConversationMessage
    thread: ChatThread


class ThreadDetailResponse(BaseModel):
    thread: ChatThread
    persona: Persona
    relationship: RelationshipState
    emotion: EmotionState
    mind: MindState
    relationship_stage: str
    messages: list[ConversationMessage] = Field(default_factory=list)


class ImportReport(BaseModel):
    scanned_repos: int
    imported_repo_personas: int
    imported_explicit_personas: int
    artifact_path: str
