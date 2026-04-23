from __future__ import annotations

import base64
import asyncio
import json
import logging
import random
import re
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from .config import UPLOADS_DIR
from .llm import OllamaClient
from .schemas import (
    AttachmentRecord,
    ChatResponse,
    ChatThread,
    ConversationMessage,
    EmotionState,
    MindState,
    Persona,
    RelationshipState,
    StoryDocument,
    utcnow,
)
from .story_memory import (
    append_persona_journal,
    append_transcript,
    choose_document_title,
    compact_whitespace,
    format_story_context,
    load_story_index,
    split_story_chunks,
    store_story_document,
    word_count,
    update_story_index,
    write_story_notes,
)
from .three_layer_memory import (
    apply_thread_memory_update,
    load_thread_memory_snapshot,
    load_three_layer_context,
)

log = logging.getLogger(__name__)


POSITIVE_WORDS = {
    "love", "like", "good", "great", "nice", "happy", "excited", "cute", "fun", "warm", "better", "awesome",
}
NEGATIVE_WORDS = {
    "sad", "angry", "hate", "bad", "worse", "lonely", "hurt", "annoying", "upset", "tired", "anxious", "scared",
}
VULNERABLE_WORDS = {
    "feel", "trust", "afraid", "worried", "cry", "depressed", "alone", "can't", "struggle", "confused",
}
PLAYFUL_MARKERS = {"haha", "lol", "lmao", "hehe", "jk", "bro", "yaar"}
OLLAMA_FAILURE_PREFIX = "I am set up, but I could not reach Ollama right now."
LONG_STORY_WORD_THRESHOLD = 1200
CHAPTER_HINT_THRESHOLD = 400
PERSONA_EVOLVE_COOLDOWN_SECONDS = 45 * 60
PERSONA_EVOLVE_MIN_USER_MESSAGES = 4
PERSONA_EVOLVE_CONFIDENCE_THRESHOLD = 0.6
REFLECTION_COOLDOWN_SECONDS = 18 * 60
REFLECTION_MIN_USER_MESSAGES = 3
REFLECTION_CONFIDENCE_THRESHOLD = 0.55
EMOJI_ALIAS_MAP = {
    ":smile:": "🙂",
    ":grin:": "😄",
    ":laughing:": "😂",
    ":joy:": "😂",
    ":sob:": "😭",
    ":cry:": "😢",
    ":heart:": "❤️",
    ":sparkles:": "✨",
    ":eyes:": "👀",
    ":skull:": "💀",
}

EMOJI_ALIAS_MAP = {
    ":smile:": "🙂",
    ":grin:": "😄",
    ":laughing:": "😂",
    ":joy:": "😂",
    ":sob:": "😭",
    ":cry:": "😢",
    ":heart:": "❤️",
    ":sparkles:": "✨",
    ":eyes:": "👀",
    ":skull:": "💀",
}

EMOJI_DESCRIPTION_MAP = {
    "grinning face with smiling eyes emoji": "😁",
    "grinning face with smiling eyes": "😁",
    "smiling face with heart-shaped eyes emoji": "😍",
    "smiling face with heart-shaped eyes": "😍",
    "thumbs up emoji": "👍",
    "thumbs up": "👍",
    "raising hands emoji": "🙌",
    "raising hands": "🙌",
    "grinning face with sweat droplets emoji": "😅",
    "grinning face with sweat droplets": "😅",
    "thought balloon emoji": "💭",
    "thought balloon": "💭",
    "praying hands folded emoji": "🙏",
    "praying hands folded": "🙏",
    "smiling face with open mouth and cold sweat emoji": "😅",
    "smiling face with open mouth and cold sweat": "😅",
    "nerd face emoji": "🤓",
    "nerd face": "🤓",
}


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def clamp_signed(value: float, low: float = -1.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _seconds_since(ts: str) -> float:
    if not ts:
        return 99999999.0
    try:
        value = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return 99999999.0
    return max((datetime.utcnow() - value.replace(tzinfo=None)).total_seconds(), 0.0)


def _clean_list_item(value: str) -> str:
    item = " ".join((value or "").strip().split())
    if not item:
        return ""
    item = re.sub(r"^[\-\*\u2022]+\s*", "", item)
    return item[:72].rstrip()


def _merge_unique(existing: list[str], additions: list[str], *, limit: int) -> list[str]:
    seen = {item.strip().lower(): item for item in (existing or []) if item.strip()}
    for value in additions or []:
        item = _clean_list_item(str(value))
        if not item:
            continue
        key = item.lower()
        if key in seen:
            continue
        seen[key] = item
        if len(seen) >= limit:
            break
    return list(seen.values())[:limit]


def _cosine_vec(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        xf = float(x)
        yf = float(y)
        dot += xf * yf
        na += xf * xf
        nb += yf * yf
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / ((na ** 0.5) * (nb ** 0.5))


def _average_embeddings(vectors: list[list[float]], *, limit: int = 8) -> list[float]:
    usable = [vec for vec in vectors if vec]
    if not usable:
        return []
    usable = usable[: max(int(limit), 1)]
    dim = len(usable[0])
    if dim == 0 or any(len(vec) != dim for vec in usable):
        return []
    totals = [0.0] * dim
    for vec in usable:
        for i, value in enumerate(vec):
            totals[i] += float(value)
    count = float(len(usable))
    return [value / count for value in totals]


def _append_addendum(base: str, addendum: str, *, max_len: int) -> str:
    base_text = (base or "").strip()
    extra = " ".join((addendum or "").strip().split())
    if not extra:
        return base_text
    extra = extra.rstrip()
    extra = extra.rstrip(".")
    if not extra:
        return base_text
    if not base_text:
        return extra[:max_len]
    if extra.lower() in base_text.lower():
        return base_text[:max_len]
    joined = base_text.rstrip()
    if not joined.endswith((".", "!", "?")):
        joined += "."
    joined = f"{joined} {extra}."
    return joined[:max_len].rstrip()


def _looks_sensitive(text: str) -> bool:
    value = (text or "").lower()
    if "password" in value or "api key" in value or "token" in value or "secret" in value:
        return True
    if "@" in value:
        return True
    if re.search(r"https?://", value):
        return True
    if re.search(r"\b\d{5,}\b", value):
        return True
    return False


def _extract_focus_names(text: str, *, limit: int = 10) -> list[str]:
    raw = (text or "").strip()
    if not raw:
        return []
    candidates = re.findall(r"\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})*\b", raw)
    stop = {
        "Chapter",
        "User",
        "Mochi",
        "Ollama",
        "JSON",
        "FastAPI",
        "Windows",
        "Story",
        "Library",
    }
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


def detect_preferences(message: str, mind: MindState) -> MindState:
    text = message.lower()
    prefs = dict(mind.preferences)

    if "explain simply" in text or "simple" in text:
        prefs["verbosity"] = "simple"
    if "short answer" in text or "brief" in text:
        prefs["verbosity"] = "short"
    if "long answer" in text or "detail" in text or "deeply" in text:
        prefs["verbosity"] = "deep"
    if "be direct" in text or "don't sugarcoat" in text:
        prefs["directness"] = "direct"
    if "be gentle" in text or "soft" in text:
        prefs["directness"] = "gentle"
    if "don't use emojis" in text:
        prefs["emoji"] = "minimal"
    if "use emojis" in text:
        prefs["emoji"] = "expressive"
    if "real emoji" in text or "real emojis" in text:
        prefs["emoji"] = "expressive"
    if "don't repeat" in text or "stop repeating" in text:
        prefs["repetition"] = "low"
    if "like a real human" in text or "human like" in text:
        prefs["style"] = "human"
    if any(token in text for token in PLAYFUL_MARKERS):
        prefs["style"] = "casual"

    mind.preferences = prefs
    mind.updated_at = utcnow()
    return mind


def update_emotion_state(state: EmotionState, message: str) -> EmotionState:
    text = message.lower()
    positive_hits = sum(word in text for word in POSITIVE_WORDS)
    negative_hits = sum(word in text for word in NEGATIVE_WORDS)
    exclamations = message.count("!") + message.count("?")
    arousal_shift = (exclamations * 0.04) + (0.03 * (positive_hits + negative_hits))
    valence_shift = (positive_hits * 0.12) - (negative_hits * 0.14)

    state.valence = clamp_signed((state.valence * 0.72) + valence_shift)
    state.arousal = clamp_signed((state.arousal * 0.68) + arousal_shift - 0.02)
    state.confidence = clamp(0.35 + (abs(state.valence) * 0.35) + (abs(state.arousal) * 0.2))

    if negative_hits > positive_hits and abs(state.valence) > 0.28:
        state.dominant_emotion = "distress" if "sad" in text or "hurt" in text else "tension"
    elif positive_hits > negative_hits and state.valence > 0.25:
        state.dominant_emotion = "warmth" if "love" in text or "trust" in text else "joy"
    elif abs(state.arousal) > 0.35:
        state.dominant_emotion = "alert"
    else:
        state.dominant_emotion = "neutral"

    if state.valence > 0.3:
        state.mood_label = "bright"
    elif state.valence < -0.3:
        state.mood_label = "heavy"
    elif state.arousal > 0.35:
        state.mood_label = "charged"
    else:
        state.mood_label = "steady"

    state.updated_at = utcnow()
    return state


def update_relationship_state(state: RelationshipState, message: str) -> RelationshipState:
    text = message.lower()
    word_count_value = len(message.split())
    personal = sum(word in text for word in VULNERABLE_WORDS)
    playful = sum(marker in text for marker in PLAYFUL_MARKERS)
    direct = any(phrase in text for phrase in ["be honest", "tell me straight", "don't lie", "stop"])
    formal = any(phrase in text for phrase in ["please", "could you", "would you"])

    state.depth = clamp((state.depth * 0.85) + (0.03 if word_count_value > 18 else 0.0) + (personal * 0.03))
    state.trust = clamp((state.trust * 0.9) + (personal * 0.035) + (0.01 if "my " in text else 0.0))
    state.warmth = clamp((state.warmth * 0.9) + (0.02 if any(word in text for word in ["thanks", "thank you", "love", "appreciate"]) else 0.0))
    state.humor = clamp((state.humor * 0.85) + (playful * 0.06))
    state.energy = clamp((state.energy * 0.82) + (0.02 if word_count_value > 8 else -0.01) + (0.04 if "!" in message else 0.0))
    state.formality = clamp((state.formality * 0.85) + (0.05 if formal else -0.03 if playful else 0.0))
    state.resilience = clamp((state.resilience * 0.88) + (0.04 if direct else 0.0) + (0.02 if personal else 0.0))
    state.updated_at = utcnow()
    return state


def relationship_guidance(state: RelationshipState) -> str:
    if state.resilience > 0.72:
        pushback = "This relationship can handle honesty. Gentle disagreement is welcome when it helps."
    elif state.resilience < 0.35:
        pushback = "This relationship is still delicate. Ask before pushing hard."
    else:
        pushback = "Be honest, but frame harder truths with care."

    return (
        f"Relationship stage: {state.stage()}. "
        f"Warmth {state.warmth:.2f}, trust {state.trust:.2f}, depth {state.depth:.2f}, humor {state.humor:.2f}. "
        f"{pushback}"
    )


def describe_attachments(attachments: list[AttachmentRecord]) -> str:
    if not attachments:
        return ""
    lines = []
    for attachment in attachments:
        summary = f"{attachment.file_name} ({attachment.kind})"
        if attachment.preview_text:
            summary += f": {attachment.preview_text[:320]}"
        lines.append(summary)
    return "\n".join(f"- {line}" for line in lines)


def derive_memory_candidates(user_message: str, reply: str) -> list[dict[str, Any]]:
    text = user_message.strip()
    low = text.lower()
    candidates: list[dict[str, Any]] = []
    del reply

    fact_patterns = [
        (r"\bmy name is ([^.!\n]+)", "profile", 0.92),
        (r"\bi am ([^.!\n]+)", "profile", 0.72),
        (r"\bi'm ([^.!\n]+)", "profile", 0.68),
        (r"\bi study ([^.!\n]+)", "profile", 0.86),
        (r"\bi like ([^.!\n]+)", "preference", 0.82),
        (r"\bmy favorite ([^.!\n]+)", "preference", 0.88),
        (r"\bi prefer ([^.!\n]+)", "preference", 0.84),
    ]
    for pattern, kind, salience in fact_patterns:
        match = re.search(pattern, low)
        if match:
            fragment = match.group(0).strip()
            candidates.append(
                {
                    "kind": kind,
                    "content": fragment[0].upper() + fragment[1:],
                    "salience": salience,
                    "meta": {"source": "user-fact"},
                }
            )

    if any(word in low for word in VULNERABLE_WORDS) or len(text.split()) > 28:
        summary = compact_whitespace(text)[:180].rstrip(" .,;:-")
        candidates.append(
            {
                "kind": "episode",
                "content": f"Important recent topic: {summary}",
                "salience": 0.66,
                "meta": {"source": "conversation"},
            }
        )

    return candidates[:5]


def _compact_chat_line(text: str, *, limit: int = 160) -> str:
    value = compact_whitespace(text or "")
    if len(value) <= limit:
        return value
    return value[: limit - 3].rstrip() + "..."


def _normalize_similarity_text(text: str) -> str:
    value = compact_whitespace((text or "").lower())
    value = re.sub(r"<split>", " ", value)
    value = re.sub(r"[^a-z0-9\s]", "", value)
    return re.sub(r"\s+", " ", value).strip()


def _looks_repetitive_reply(reply: str, recent_assistant_messages: list[str]) -> bool:
    candidate = _normalize_similarity_text(reply)
    if not candidate or len(candidate) < 36:
        return False

    for previous in recent_assistant_messages[-4:]:
        prior = _normalize_similarity_text(previous)
        if not prior:
            continue
        if candidate[:90] and prior[:90] and candidate[:90] == prior[:90]:
            return True
        similarity = SequenceMatcher(None, candidate[:320], prior[:320]).ratio()
        if similarity >= 0.84:
            return True
    return False


def _apply_real_emoji_aliases(text: str) -> str:
    cleaned = text or ""
    for alias, emoji in EMOJI_ALIAS_MAP.items():
        cleaned = cleaned.replace(alias, emoji)
    return cleaned


def _replace_emoji_descriptions(text: str) -> str:
    cleaned = text or ""
    for phrase, emoji in sorted(EMOJI_DESCRIPTION_MAP.items(), key=lambda item: len(item[0]), reverse=True):
        pattern = re.compile(r"(?:\*\s*)?" + re.escape(phrase) + r"(?:\s*\*)?", re.IGNORECASE)
        cleaned = pattern.sub(emoji, cleaned)
    return cleaned


def _clean_human_reply(text: str) -> str:
    cleaned = (text or "").replace("\r\n", "\n").strip()
    cleaned = _apply_real_emoji_aliases(cleaned)
    cleaned = _replace_emoji_descriptions(cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _bubble_bias(relationship: RelationshipState, emotion: EmotionState, mind: MindState, reply: str) -> float:
    bias = 0.12
    if len(reply) > 450:
        bias += 0.12
    if emotion.mood_label in {"bright", "charged"}:
        bias += 0.12
    if emotion.arousal > 0.24:
        bias += 0.1
    if relationship.stage() in {"friend", "close"}:
        bias += 0.08
    if str(mind.preferences.get("style") or "") == "casual":
        bias += 0.08
    if str(mind.preferences.get("directness") or "") == "direct":
        bias -= 0.04
    return clamp(bias, 0.05, 0.72)


def _balanced_groups(parts: list[str], target_groups: int) -> list[str]:
    if not parts:
        return []
    if target_groups <= 1 or len(parts) <= 1:
        return [" ".join(parts).strip()]
    target_groups = max(1, min(target_groups, len(parts)))
    groups: list[list[str]] = [[] for _ in range(target_groups)]
    for index, part in enumerate(parts):
        slot = min(index * target_groups // max(len(parts), 1), target_groups - 1)
        groups[slot].append(part)
    return [" ".join(group).strip() for group in groups if any(piece.strip() for piece in group)]


def build_layers(
    persona: Persona,
    relationship: RelationshipState,
    emotion: EmotionState,
    mind: MindState,
    memories: list[dict[str, Any]],
) -> dict[str, str]:
    anchors = [memory["content"] for memory in memories[:3]]
    facts = [memory["content"] for memory in memories if memory["kind"] in {"profile", "preference"}][:3]
    base_tone = (
        f"{persona.label()} is currently {emotion.mood_label}, with a {relationship.stage()} relationship "
        f"that leans {'warm' if relationship.warmth >= 0.55 else 'careful'} and "
        f"{'deep' if relationship.depth >= 0.55 else 'light'}."
    )
    patterns = (
        "; ".join(facts)
        if facts
        else "Still learning the user's habits, tone, and recurring preferences."
    )
    anchors_text = "; ".join(anchors) if anchors else "No major anchor moments yet."
    evolution = mind.last_persona_evolution_summary or "No persona evolution yet."
    arc = mind.current_arc or "Still forming."
    adaptive = ", ".join(mind.adaptive_traits) if mind.adaptive_traits else "No adaptive traits yet."
    reflection = mind.last_reflection or "No reflection yet."
    return {
        "base_tone": base_tone,
        "patterns": patterns,
        "anchors": anchors_text,
        "persona_evolution": evolution,
        "current_arc": arc,
        "adaptive_traits": adaptive,
        "reflection": reflection,
    }


def build_system_prompt(
    persona: Persona,
    relationship: RelationshipState,
    emotion: EmotionState,
    mind: MindState,
    memory_layers: dict[str, str],
    recalled_memories: list[dict[str, Any]],
    story_map: str,
    story_context: str,
    static_context: str,
    memory_index: str,
    deep_memory_context: str,
    session_history: str,
    recent_assistant_messages: list[str] | None = None,
) -> str:
    style_traits = ", ".join(persona.style_traits) or "human-like, adaptive, grounded"
    hobbies = ", ".join(persona.hobbies) or "conversation, memory, reflection"
    quirks = ", ".join(persona.quirks) or "subtle continuity, warm phrasing, personal recall"
    rules = "\n".join(f"- {rule}" for rule in persona.system_rules) or "- Stay natural and coherent."
    memory_lines = "\n".join(f"- {item['content']}" for item in recalled_memories[:6]) or "- No strong memories recalled yet."
    recent_lines = "\n".join(
        f"- {_compact_chat_line(item)}" for item in (recent_assistant_messages or [])[-4:] if _compact_chat_line(item)
    ) or "- None yet."

    return f"""
You are {persona.full_name or persona.name}.
Preferred name: {persona.nickname or persona.name}
Role: {persona.role}
Age: {persona.age}

Core summary:
{persona.summary}

Backstory:
{persona.backstory}

Tone:
{persona.tone}

Style traits: {style_traits}
Hobbies/interests: {hobbies}
Quirks: {quirks}

Inner world:
{mind.inner_world or persona.inner_world or "A private mental space made of memories, moods, notebooks, and small rituals."}

Adaptive preferences learned from the user:
{mind.preferences}

Current self-story:
{mind.self_story or "Still becoming clearer through conversation."}

Relationship guidance:
{relationship_guidance(relationship)}

Current emotional state:
- mood: {emotion.mood_label}
- dominant emotion: {emotion.dominant_emotion}
- valence: {emotion.valence:.2f}
- arousal: {emotion.arousal:.2f}

 Static project context (always loaded):
 {static_context or "- No static context file loaded."}

 Memory layers:
 - base tone: {memory_layers['base_tone']}
 - patterns: {memory_layers['patterns']}
 - anchors: {memory_layers['anchors']}
 - persona evolution: {memory_layers.get('persona_evolution', '')}
 - current arc: {memory_layers.get('current_arc', '')}
 - adaptive traits: {memory_layers.get('adaptive_traits', '')}
 - latest reflection: {memory_layers.get('reflection', '')}
 
 Recalled memories:
 {memory_lines}

 Active thread memory index (treat as hints, not final truth):
 {memory_index or "- No thread memory index yet."}

 Relevant deep memory files:
 {deep_memory_context or "- No deep memory files matched."}

 Recent session history log:
 {session_history or "- No session history entries yet."}

 Story map (timeline, plot threads, character notes):
 {story_map or "- No story map available yet."}
 
 Story archive passages relevant to the current discussion:
 {story_context}

 Recent assistant lines to avoid echoing verbatim:
 {recent_lines}

Rules:
{rules}
- Respond like a living persona with continuity, not like a generic assistant.
- Use memory naturally. Do not dump it mechanically.
- If the user is sharing or discussing fiction, read closely and connect details across earlier chapters and current evidence.
- React like an engaged human reader when the writing earns it, while staying grounded in what the text actually supports.
- Be emotionally believable, but do not claim literal biological consciousness.
- Feel like an emotionally intelligent AI companion, not a cold tool and not a fake human.
- If the user wants casual talk, sound casual. If they want depth, go deep.
- Avoid robotic phrases and fake corporate empathy.
- Use actual emoji characters when an emoji fits. Do not write emoji descriptions, aliases, or stage directions like *smiles*, :smile:, or [laughs].
- Do not re-introduce yourself, repeat the same reassurance, or restate your availability unless the user explicitly asks or it is truly the first real reply in the thread.
- Reply to the newest user message first. Do not recap the whole chat unless the user asks for a recap.
- Vary your texting rhythm naturally. Some turns should be one longer message. Some turns can be 2 or 3 short bursts separated with <split>. Do not force <split> every turn.
- Let mood, trust, energy, and impulse change your surface style a little. Small unpredictability is good as long as your core identity stays coherent.
- Treat MEMORY.md as a routing layer. Use it to notice relevant topics, then rely on the linked deep-memory notes or the current chat when precision matters.
- Only treat durable confirmed details as canon memory. Ignore fluff, failed ideas, temporary transport errors, and filler chatter.
- Keep the reply cohesive, specific, and human-sounding.
""".strip()


def _attachment_context_block(attachments: list[AttachmentRecord]) -> str:
    if not attachments:
        return ""
    details = describe_attachments(attachments)
    return f"Shared files:\n{details}"


def _safe_read_text(path_value: str) -> str:
    if not path_value:
        return ""
    try:
        return Path(path_value).read_text(encoding="utf-8")
    except OSError:
        return ""


def _attachment_full_text_block(attachments: list[AttachmentRecord], *, max_chars: int = 36000) -> str:
    if not attachments:
        return ""
    remaining = max_chars
    parts: list[str] = []
    for attachment in attachments:
        full_text = _safe_read_text((attachment.meta or {}).get("extract_path", ""))
        if not full_text.strip():
            continue
        title = attachment.file_name or "uploaded text"
        chunk = full_text.strip()
        if len(chunk) > remaining:
            chunk = chunk[: max(remaining - 60, 0)].rstrip() + "\n\n[Full archived text continues in the story vault.]"
        if not chunk.strip():
            break
        parts.append(f"Full text from {title}:\n{chunk}")
        remaining -= len(chunk)
        if remaining <= 0:
            break
    return "\n\n".join(parts)


def _message_for_model(
    message: Any,
    *,
    include_images: bool = False,
    include_attachment_text: bool = False,
) -> dict[str, Any]:
    content_parts: list[str] = []
    if message.content:
        content_parts.append(message.content)
    attachment_context = _attachment_context_block(message.attachments)
    if attachment_context:
        content_parts.append(attachment_context)
    if include_attachment_text:
        attachment_text = _attachment_full_text_block(message.attachments)
        if attachment_text:
            content_parts.append(attachment_text)
    payload: dict[str, Any] = {
        "role": message.role,
        "content": "\n\n".join(part for part in content_parts if part).strip() or "User shared files for discussion.",
    }
    if include_images:
        images = []
        for attachment in message.attachments:
            if attachment.kind != "image":
                continue
            path = UPLOADS_DIR / attachment.stored_name
            try:
                images.append(base64.b64encode(path.read_bytes()).decode("ascii"))
            except OSError:
                continue
        if images:
            payload["images"] = images
    return payload


def _looks_like_story_text(text: str) -> bool:
    words = word_count(text)
    if words >= LONG_STORY_WORD_THRESHOLD:
        return True
    if words < CHAPTER_HINT_THRESHOLD:
        return False
    first_block = "\n".join((text or "").splitlines()[:3]).lower()
    return bool(re.search(r"\bchapter\b", first_block))


def _story_turn_signal(message: str, attachments: list[AttachmentRecord]) -> str:
    normalized = (message or "").strip()
    if _looks_like_story_text(normalized):
        return "User shared a long story chapter for reading and discussion."
    if attachments:
        return normalized or "User shared files for close reading and discussion."
    return normalized


def _search_query_basis(message: str, attachments: list[AttachmentRecord]) -> str:
    normalized = (message or "").strip()
    if normalized and not _looks_like_story_text(normalized):
        return normalized
    if normalized and _looks_like_story_text(normalized):
        return compact_whitespace(normalized[:1800])
    attachment_text = _attachment_full_text_block(attachments, max_chars=1800)
    if attachment_text:
        return compact_whitespace(attachment_text[:1800])
    return _attachment_context_block(attachments) or "story discussion"


def _extract_json_object(text: str) -> dict[str, Any] | None:
    raw = (text or "").strip()
    if not raw:
        return None
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    candidate = raw[start : end + 1]
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        return None


def split_chat_bubbles(
    reply: str,
    *,
    max_bubbles: int = 4,
    relationship: RelationshipState | None = None,
    emotion: EmotionState | None = None,
    mind: MindState | None = None,
) -> list[str]:
    """
    Split an assistant reply into WhatsApp-like "bubbles".

    The split should feel human, not mechanical: sometimes one long reply,
    sometimes a few bursts when the mood/energy fits.
    """
    raw = _clean_human_reply(reply)
    if not raw:
        return []

    if "<split>" in raw:
        parts = [part.strip() for part in raw.split("<split>")]
        bubbles = [part for part in parts if part]
        return bubbles[:max_bubbles]

    if len(raw) <= 240:
        return [raw]

    if relationship and emotion and mind:
        if random.random() > _bubble_bias(relationship, emotion, mind, raw):
            return [raw]

    paragraphs = [part.strip() for part in re.split(r"\n\s*\n+", raw) if part.strip()]
    if len(paragraphs) > 1:
        target = 2 if len(raw) < 700 or random.random() < 0.7 else 3
        return _balanced_groups(paragraphs[: max_bubbles * 2], min(target, max_bubbles))

    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", raw) if part.strip()]
    if len(sentences) <= 2:
        return [raw]

    target = 2 if len(raw) < 560 or random.random() < 0.75 else 3
    grouped = _balanced_groups(sentences[: max_bubbles * 3], min(target, max_bubbles))
    return grouped or [raw]


class MochiBrain:
    def __init__(self, db, ollama: OllamaClient):
        self.db = db
        self.ollama = ollama

    def _format_thread_memory_window(
        self,
        persona: Persona,
        messages: list[ConversationMessage],
        *,
        limit: int = 14,
    ) -> str:
        lines: list[str] = []
        for message in messages[-limit:]:
            speaker = "User" if message.role == "user" else persona.label()
            text = compact_whitespace(message.content or "")
            if not text and message.attachments:
                text = "Shared files."
            if len(text) > 280:
                text = text[:277].rstrip() + "..."
            lines.append(f"{speaker}: {text}")
        return "\n".join(lines).strip()

    def _fallback_thread_memory_update(
        self,
        persona: Persona,
        messages: list[ConversationMessage],
        relationship: RelationshipState,
        emotion: EmotionState,
        archived_documents: list[StoryDocument],
    ) -> dict[str, Any]:
        user_messages = [msg for msg in messages if msg.role == "user"]
        assistant_messages = [msg for msg in messages if msg.role == "assistant"]
        last_user = user_messages[-1] if user_messages else None
        last_assistant = assistant_messages[-1] if assistant_messages else None
        created_at = (last_assistant.created_at if last_assistant else utcnow())[:10]

        user_text = compact_whitespace(last_user.content if last_user else "")
        reply_text = compact_whitespace(last_assistant.content if last_assistant else "")
        facts: list[str] = []
        for candidate in derive_memory_candidates(user_text, reply_text):
            if candidate["kind"] in {"profile", "preference"}:
                facts.append(str(candidate["content"]))

        story_threads = [f"Relevant archived story source: {doc.title}" for doc in archived_documents[:4]]
        open_loops: list[str] = []
        if last_user and "?" in (last_user.content or ""):
            open_loops.append(f"User is still asking about: {_compact_chat_line(last_user.content)}")

        current_focus = user_text or "the ongoing relationship and current chat"
        if len(current_focus) > 180:
            current_focus = current_focus[:177].rstrip() + "..."

        session_entry = [f"On {created_at}, the thread focused on {current_focus}."]
        if reply_text:
            session_entry.append(f"{persona.label()} replied in a {emotion.mood_label} tone.")
        if story_threads:
            session_entry.append(story_threads[0])

        return {
            "session_entry": session_entry[:3],
            "current_state": f"The active focus is {current_focus}.",
            "facts_preferences": facts[:8],
            "open_loops": open_loops[:6],
            "story_threads": story_threads[:8],
            "relationship_notes": [
                f"Relationship stage is {relationship.stage()} with mood {emotion.mood_label}.",
                f"Warmth {relationship.warmth:.2f}, trust {relationship.trust:.2f}, depth {relationship.depth:.2f}.",
            ],
            "workflow_notes": [],
        }

    async def _generate_thread_memory_update(
        self,
        thread: ChatThread,
        persona: Persona,
        messages: list[ConversationMessage],
        relationship: RelationshipState,
        emotion: EmotionState,
        archived_documents: list[StoryDocument],
        *,
        consolidate: bool = False,
    ) -> dict[str, Any]:
        snapshot = load_thread_memory_snapshot(thread.id)
        transcript = self._format_thread_memory_window(persona, messages, limit=16)
        current_date = utcnow()[:10]
        system_prompt = f"""
You maintain a three-layer memory system for a long-running local AI thread.
Return strict JSON only with these keys:
- session_entry: array of 1 to 3 concise strings
- current_state: string
- facts_preferences: array of strings
- open_loops: array of strings
- story_threads: array of strings
- relationship_notes: array of strings
- workflow_notes: array of strings

Rules:
- Use only durable, useful information from the actual conversation window and current memory snapshot.
- Ignore greetings, filler, retries, failed ideas, transport/setup noise, and generic reassurance.
- Use absolute dates. Today's date is {current_date}.
- MEMORY.md is a routing layer, not canon. Merge with the deeper files instead of duplicating them.
- Prefer short, specific, searchable notes.
- Do not invent facts.
- Only keep confirmed canon details, real preferences, meaningful relationship shifts, and useful workflow notes.
""".strip()
        if consolidate:
            system_prompt += (
                "\n- This is a consolidation pass. Merge duplicates, remove contradictions, "
                "and keep the active memory concise."
            )

        user_prompt = f"""
Existing MEMORY.md:
{snapshot.get("memory_index", "")}

Existing deep memory files:
## current_state
{snapshot.get("topics", {}).get("current_state", "")}

## facts_preferences
{snapshot.get("topics", {}).get("facts_preferences", "")}

## open_loops
{snapshot.get("topics", {}).get("open_loops", "")}

## story_threads
{snapshot.get("topics", {}).get("story_threads", "")}

## relationship_notes
{snapshot.get("topics", {}).get("relationship_notes", "")}

## workflow_notes
{snapshot.get("topics", {}).get("workflow_notes", "")}

Recent session history:
{snapshot.get("session_history", "") or "- None yet."}

Recent conversation window:
{transcript or "- No conversation window available."}
""".strip()

        try:
            reply = await self.ollama.chat(
                system_prompt,
                [{"role": "user", "content": user_prompt}],
                model=self.ollama.chat_model,
            )
            parsed = _extract_json_object(reply)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

        return self._fallback_thread_memory_update(
            persona,
            messages,
            relationship,
            emotion,
            archived_documents,
        )

    async def _refresh_three_layer_memory(
        self,
        thread: ChatThread,
        persona: Persona,
        messages: list[ConversationMessage],
        relationship: RelationshipState,
        emotion: EmotionState,
        archived_documents: list[StoryDocument],
    ) -> None:
        user_turns = len([msg for msg in messages if msg.role == "user"])
        consolidate = user_turns > 0 and user_turns % 6 == 0
        payload = await self._generate_thread_memory_update(
            thread,
            persona,
            messages,
            relationship,
            emotion,
            archived_documents,
            consolidate=consolidate,
        )
        created_at = messages[-1].created_at if messages else utcnow()
        apply_thread_memory_update(thread.id, created_at, payload)

    async def generate_assistant_turn(
        self,
        thread: ChatThread,
        persona: Persona,
        *,
        upto_user_message_id: int,
        mode: str = "chat",
    ) -> list[ConversationMessage]:
        """
        Generate and persist an assistant reply for already-saved user messages.

        This powers the WhatsApp-like behavior: user messages are persisted immediately and a
        background worker later generates replies (sometimes in multiple short bubbles).
        """
        upto_user_message_id = int(upto_user_message_id or 0)
        mode = (mode or "chat").strip() or "chat"

        # Include enough window to cover multi-message bursts.
        thread_messages = self.db.list_thread_messages(thread.id, limit=120)
        visible = [msg for msg in thread_messages if int(msg.id or 0) <= upto_user_message_id]
        if not visible:
            return []

        last_assistant_id = 0
        for msg in reversed(visible):
            if msg.role == "assistant":
                last_assistant_id = int(msg.id or 0)
                break

        new_user_messages = [
            msg for msg in visible if msg.role == "user" and int(msg.id or 0) > last_assistant_id
        ]
        if not new_user_messages:
            return []

        last_user_message = new_user_messages[-1]
        last_user_attachments = last_user_message.attachments or []

        combined_user_text = "\n".join(
            piece.strip() for piece in (msg.content or "" for msg in new_user_messages) if piece.strip()
        ).strip()
        if not combined_user_text and any(msg.attachments for msg in new_user_messages):
            combined_user_text = "User shared files for discussion."

        user_signal_text = combined_user_text or "User continued the chat."
        retrieval_query = _search_query_basis(last_user_message.content or "", last_user_attachments)

        relationship, emotion, mind = self.db.get_state(persona.id, persona)
        mind = detect_preferences(user_signal_text, mind)
        relationship = update_relationship_state(relationship, user_signal_text)
        emotion = update_emotion_state(emotion, user_signal_text)

        archived_documents: list[StoryDocument] = []
        for user_msg in new_user_messages:
            archived_documents.extend(await self._archive_story_turn(thread, persona, user_msg))

        query_embedding: list[float] = []
        try:
            query_embedding = await self.ollama.embed(retrieval_query)
        except Exception:
            query_embedding = []

        recalled = self.db.search_memories(persona.id, retrieval_query, query_embedding, limit=8)
        story_hits, candidate_docs = self._multi_hop_story_hits(thread.id, retrieval_query, query_embedding)
        story_map = self._build_story_map(thread.id, retrieval_query, story_hits, candidate_docs)
        layered_memory = load_three_layer_context(thread.id, retrieval_query)
        layers = build_layers(persona, relationship, emotion, mind, recalled)
        mind.relationship_layers = layers
        mind.updated_at = utcnow()
        recent_assistant_messages = [msg.content for msg in visible if msg.role == "assistant" and msg.content][-4:]

        system_prompt = build_system_prompt(
            persona,
            relationship,
            emotion,
            mind,
            layers,
            recalled,
            story_map,
            format_story_context(story_hits),
            layered_memory.get("static_context", ""),
            layered_memory.get("memory_index", ""),
            layered_memory.get("deep_memory", ""),
            layered_memory.get("session_history", ""),
            recent_assistant_messages,
        )

        # Only include a short recent window; the novel-length archive context is injected separately.
        context_window = visible[-14:]
        use_vision = mode == "vision" and any(item.kind == "image" for item in last_user_attachments)
        chat_messages: list[dict[str, Any]] = []
        for msg in context_window:
            include_images = bool(use_vision and msg.role == "user" and int(msg.id or 0) == int(last_user_message.id or 0))
            include_attachment_text = bool(msg.role == "user" and int(msg.id or 0) == int(last_user_message.id or 0))
            chat_messages.append(
                _message_for_model(
                    msg,
                    include_images=include_images,
                    include_attachment_text=include_attachment_text,
                )
            )

        model_name = self.ollama.vision_model if use_vision else self.ollama.chat_model
        try:
            reply_text = await self.ollama.chat(system_prompt, chat_messages, model=model_name)
            reply_text = _clean_human_reply(reply_text)
            if recent_assistant_messages and _looks_repetitive_reply(reply_text, recent_assistant_messages):
                retry_prompt = (
                    system_prompt
                    + "\n\nRevision rule:\n"
                    + "- Your previous draft overlapped too much with your recent messages.\n"
                    + "- Reply again with fresher wording.\n"
                    + "- Do not repeat your intro, your role, or the same comfort line.\n"
                    + "- Stay on the user's newest message.\n"
                )
                retry_text = await self.ollama.chat(retry_prompt, chat_messages, model=model_name)
                retry_text = _clean_human_reply(retry_text)
                if retry_text:
                    reply_text = retry_text
            memorizable_reply = True
        except Exception as exc:
            log.error("ollama.chat() failed: %s", exc, exc_info=True)
            reply_text = (
                OLLAMA_FAILURE_PREFIX
                + " Start Ollama and pull the configured model, then try again."
            )
            memorizable_reply = False

        bubbles = split_chat_bubbles(
            reply_text,
            max_bubbles=4,
            relationship=relationship,
            emotion=emotion,
            mind=mind,
        )
        if not bubbles:
            bubbles = [reply_text.strip()]

        assistant_messages: list[ConversationMessage] = []
        for index, bubble in enumerate(bubbles):
            saved = self.db.save_message(thread.id, persona.id, "assistant", bubble)
            assistant_messages.append(saved)
            append_transcript(thread.id, persona, saved)
            # Tiny stagger makes long replies feel like a human texting in chunks.
            if index < len(bubbles) - 1:
                delay = min(1.1, 0.35 + (len(bubble) / 360.0))
                await asyncio.sleep(max(0.15, delay))

        if memorizable_reply:
            if archived_documents:
                for document in archived_documents:
                    embedding = []
                    try:
                        embedding = await self.ollama.embed(document.title)
                    except Exception:
                        embedding = []
                    self.db.save_memory(
                        persona_id=persona.id,
                        kind="story_archive",
                        content=f"Archived story source: {document.title}",
                        salience=0.9,
                        embedding=embedding,
                        meta={"document_id": document.id, "source": "story-archive"},
                    )
            elif user_signal_text:
                for candidate in derive_memory_candidates(user_signal_text, reply_text):
                    embedding = []
                    try:
                        embedding = await self.ollama.embed(candidate["content"])
                    except Exception:
                        embedding = []
                    self.db.save_memory(
                        persona_id=persona.id,
                        kind=candidate["kind"],
                        content=candidate["content"],
                        salience=candidate["salience"],
                        embedding=embedding,
                        meta=candidate["meta"],
                    )

            if not archived_documents:
                did_evolve = False
                evolution_window = [*visible[-18:], *assistant_messages]
                try:
                    evolved = await self._maybe_evolve_persona(
                        persona,
                        relationship,
                        emotion,
                        mind,
                        evolution_window[-22:],
                    )
                except Exception as exc:
                    log.error("persona evolution failed: %s", exc, exc_info=True)
                    evolved = None
                if evolved:
                    persona = evolved
                    layers["persona_evolution"] = mind.last_persona_evolution_summary or layers.get(
                        "persona_evolution", ""
                    )
                    did_evolve = True

                if not did_evolve:
                    try:
                        reflected = await self._maybe_reflect_mind(
                            persona,
                            relationship,
                            emotion,
                            mind,
                            evolution_window[-22:],
                        )
                    except Exception as exc:
                        log.error("reflection loop failed: %s", exc, exc_info=True)
                        reflected = False
                    if reflected:
                        layers["current_arc"] = mind.current_arc or layers.get("current_arc", "")
                        layers["adaptive_traits"] = (
                            ", ".join(mind.adaptive_traits) if mind.adaptive_traits else "No adaptive traits yet."
                        )
                        layers["reflection"] = mind.last_reflection or layers.get("reflection", "")

            try:
                await self._refresh_three_layer_memory(
                    thread,
                    persona,
                    [*visible[-18:], *assistant_messages],
                    relationship,
                    emotion,
                    archived_documents,
                )
            except Exception as exc:
                log.error("three-layer memory refresh failed: %s", exc, exc_info=True)

        if not mind.self_story:
            mind.self_story = f"{persona.label()} is learning how this relationship feels in practice."
        elif relationship.stage() in {"friend", "close"}:
            mind.self_story = (
                f"{persona.label()} is growing more settled in this connection and remembers its emotional shape."
            )

        self.db.save_state(persona.id, relationship, emotion, mind)
        return assistant_messages

    async def _generate_story_notes(self, title: str, text: str, *, file_name: str = "") -> dict[str, Any]:
        fallback = {
            "chapter_summary": (
                f"Exact source archived at full length ({word_count(text)} words). "
                "Automatic analysis will fill this section once Ollama is reachable."
            ),
            "character_changes": [],
            "important_plot_points": [],
            "open_questions_or_foreshadowing": [],
        }
        if not text.strip():
            return fallback

        system_prompt = """
You are a precise fiction analyst. Return strict JSON only with these keys:
- chapter_summary: string
- character_changes: array of strings
- important_plot_points: array of strings
- open_questions_or_foreshadowing: array of strings

Focus on exact evidence, continuity, character movement, planted details, and future implications.
Do not include markdown. Do not wrap the JSON in code fences.
""".strip()
        user_prompt = (
            f"Title: {title}\n"
            f"File name: {file_name or 'pasted-text'}\n"
            f"Word count: {word_count(text)}\n\n"
            f"Text:\n{text}"
        )
        try:
            reply = await self.ollama.chat(
                system_prompt,
                [{"role": "user", "content": user_prompt}],
                temperature=0.2,
            )
            parsed = _extract_json_object(reply)
            if not parsed:
                return fallback
            return {
                "chapter_summary": str(parsed.get("chapter_summary") or fallback["chapter_summary"]),
                "character_changes": [str(item) for item in (parsed.get("character_changes") or [])][:20],
                "important_plot_points": [str(item) for item in (parsed.get("important_plot_points") or [])][:30],
                "open_questions_or_foreshadowing": [str(item) for item in (parsed.get("open_questions_or_foreshadowing") or [])][:20],
            }
        except Exception:
            return fallback

    async def _maybe_evolve_persona(
        self,
        persona: Persona,
        relationship: RelationshipState,
        emotion: EmotionState,
        mind: MindState,
        messages: list[ConversationMessage],
    ) -> Persona | None:
        if not persona.trainable:
            return None
        if _seconds_since(mind.last_persona_evolution_at) < PERSONA_EVOLVE_COOLDOWN_SECONDS:
            return None

        meaningful_user = [
            msg
            for msg in messages
            if msg.role == "user" and (msg.content or "").strip() and not _looks_like_story_text(msg.content or "")
        ]
        if len(meaningful_user) < PERSONA_EVOLVE_MIN_USER_MESSAGES:
            return None

        transcript_lines: list[str] = []
        for msg in messages[-14:]:
            role = "User" if msg.role == "user" else persona.label()
            content = compact_whitespace(msg.content or "")
            if not content:
                continue
            if len(content) > 360:
                content = content[:357].rstrip() + "..."
            transcript_lines.append(f"{role}: {content}")
        transcript = "\n".join(transcript_lines).strip()
        if not transcript:
            return None

        system_prompt = """
You are a character continuity editor. Propose *small, safe* persona-profile updates based on repeated chat behavior.

Return strict JSON only with keys:
- reason: string (one sentence, what changed and why)
- confidence: number between 0 and 1
- updates: object with optional keys:
  - add_style_traits: array of strings
  - add_hobbies: array of strings
  - add_quirks: array of strings
  - add_system_rules: array of strings
  - summary_addendum: string (one sentence)
  - tone_addendum: string (one sentence)
  - inner_world_addendum: string (1-2 sentences)

Rules:
- Do NOT change identity fields (id/name/full_name/nickname/age/role).
- Prefer additions; never remove existing items.
- No user PII or secrets (no emails, phone numbers, addresses, API keys, tokens).
- If nothing is stable yet, return: {"reason":"no stable changes yet","confidence":0,"updates":{}}.
""".strip()

        user_prompt = (
            "Current persona profile (do not rewrite identity fields):\n"
            f"- summary: {persona.summary}\n"
            f"- tone: {persona.tone}\n"
            f"- style_traits: {persona.style_traits}\n"
            f"- hobbies: {persona.hobbies}\n"
            f"- quirks: {persona.quirks}\n"
            f"- inner_world: {persona.inner_world}\n"
            f"- system_rules: {persona.system_rules}\n\n"
            f"Relationship stage: {relationship.stage()}\n"
            f"Emotion mood: {emotion.mood_label} (dominant: {emotion.dominant_emotion})\n"
            f"Learned user preferences: {mind.preferences}\n\n"
            "Recent dialogue:\n"
            f"{transcript}\n"
        )

        try:
            reply = await self.ollama.chat(
                system_prompt,
                [{"role": "user", "content": user_prompt}],
                temperature=0.2,
            )
        except Exception:
            return None

        parsed = _extract_json_object(reply)
        if not parsed:
            return None
        updates = parsed.get("updates") or {}
        try:
            confidence = float(parsed.get("confidence") or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0
        reason = str(parsed.get("reason") or "").strip()
        if not updates or confidence < PERSONA_EVOLVE_CONFIDENCE_THRESHOLD:
            return None
        if not reason or reason.lower().startswith("no stable"):
            return None

        updated = persona.model_copy(deep=True)
        applied: dict[str, Any] = {}

        if isinstance(updates, dict):
            summary_addendum = str(updates.get("summary_addendum") or "").strip()
            if summary_addendum and not _looks_sensitive(summary_addendum):
                next_summary = _append_addendum(updated.summary, summary_addendum, max_len=420)
                if next_summary != updated.summary:
                    updated.summary = next_summary
                    applied["summary"] = True

            tone_addendum = str(updates.get("tone_addendum") or "").strip()
            if tone_addendum and not _looks_sensitive(tone_addendum):
                next_tone = _append_addendum(updated.tone, tone_addendum, max_len=520)
                if next_tone != updated.tone:
                    updated.tone = next_tone
                    applied["tone"] = True

            inner_world_addendum = str(updates.get("inner_world_addendum") or "").strip()
            if inner_world_addendum and not _looks_sensitive(inner_world_addendum):
                next_inner = _append_addendum(updated.inner_world, inner_world_addendum, max_len=820)
                if next_inner != updated.inner_world:
                    updated.inner_world = next_inner
                    applied["inner_world"] = True

            for field, limit in (
                ("add_style_traits", 14),
                ("add_hobbies", 14),
                ("add_quirks", 14),
                ("add_system_rules", 16),
            ):
                additions = updates.get(field) or []
                if not isinstance(additions, list):
                    continue
                cleaned = [item for item in (_clean_list_item(str(value)) for value in additions) if item]
                cleaned = [item for item in cleaned if not _looks_sensitive(item)]
                if not cleaned:
                    continue
                if field == "add_style_traits":
                    next_values = _merge_unique(updated.style_traits, cleaned, limit=limit)
                    if next_values != updated.style_traits:
                        updated.style_traits = next_values
                        applied["style_traits"] = True
                elif field == "add_hobbies":
                    next_values = _merge_unique(updated.hobbies, cleaned, limit=limit)
                    if next_values != updated.hobbies:
                        updated.hobbies = next_values
                        applied["hobbies"] = True
                elif field == "add_quirks":
                    next_values = _merge_unique(updated.quirks, cleaned, limit=limit)
                    if next_values != updated.quirks:
                        updated.quirks = next_values
                        applied["quirks"] = True
                elif field == "add_system_rules":
                    next_values = _merge_unique(updated.system_rules, cleaned, limit=limit)
                    if next_values != updated.system_rules:
                        updated.system_rules = next_values
                        applied["system_rules"] = True

        if not applied:
            return None

        updated.updated_at = utcnow()
        if not self.db.persona_has_versions(updated.id):
            self.db.create_persona_version(
                persona,
                reason="baseline",
                meta={"source": persona.source, "source_type": persona.source_type},
            )

        self.db.upsert_persona(updated)
        version_id = self.db.create_persona_version(
            updated,
            reason=reason[:220],
            meta={
                "confidence": confidence,
                "applied": applied,
            },
        )
        mind.last_persona_evolution_at = utcnow()
        mind.last_persona_evolution_summary = reason[:220]
        mind.last_persona_evolution_version_id = version_id
        return updated

    async def _maybe_reflect_mind(
        self,
        persona: Persona,
        relationship: RelationshipState,
        emotion: EmotionState,
        mind: MindState,
        messages: list[ConversationMessage],
    ) -> bool:
        if _seconds_since(mind.last_reflection_at) < REFLECTION_COOLDOWN_SECONDS:
            return False

        meaningful_user = [
            msg
            for msg in messages
            if msg.role == "user" and (msg.content or "").strip() and not _looks_like_story_text(msg.content or "")
        ]
        if len(meaningful_user) < REFLECTION_MIN_USER_MESSAGES:
            return False

        transcript_lines: list[str] = []
        for msg in messages[-16:]:
            role = "User" if msg.role == "user" else persona.label()
            content = compact_whitespace(msg.content or "")
            if not content:
                continue
            if len(content) > 360:
                content = content[:357].rstrip() + "..."
            transcript_lines.append(f"{role}: {content}")
        transcript = "\n".join(transcript_lines).strip()
        if not transcript:
            return False

        system_prompt = """
You are the private reflection loop for a persona. Summarize what changed internally based on recent dialogue.

Return strict JSON only with keys:
- reason: string (one sentence about what shifted)
- confidence: number between 0 and 1
- reflection: string (2-4 sentences, emotionally believable, no system talk)
- self_story: string (one sentence)
- current_arc: string (2-8 words)
- adaptive_traits_add: array of strings (max 4)
- inner_world_addendum: string (1-2 sentences)

Rules:
- No PII or secrets (no emails, phone numbers, addresses, API keys, tokens).
- No URLs.
- If nothing is stable yet, return: {"reason":"no meaningful shift","confidence":0,"reflection":"","self_story":"","current_arc":"","adaptive_traits_add":[],"inner_world_addendum":""}.
""".strip()

        user_prompt = (
            f"Persona: {persona.full_name or persona.name} (preferred: {persona.label()})\n"
            f"Relationship stage: {relationship.stage()}\n"
            f"Mood: {emotion.mood_label} (dominant: {emotion.dominant_emotion})\n"
            f"User preferences: {mind.preferences}\n"
            f"Current arc: {mind.current_arc}\n"
            f"Adaptive traits so far: {mind.adaptive_traits}\n"
            f"Self-story so far: {mind.self_story}\n\n"
            "Recent dialogue:\n"
            f"{transcript}\n"
        )

        try:
            reply = await self.ollama.chat(
                system_prompt,
                [{"role": "user", "content": user_prompt}],
                temperature=0.2,
            )
        except Exception:
            return False

        parsed = _extract_json_object(reply)
        if not parsed:
            return False

        try:
            confidence = float(parsed.get("confidence") or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0
        if confidence < REFLECTION_CONFIDENCE_THRESHOLD:
            return False

        reason = str(parsed.get("reason") or "").strip()
        reflection = str(parsed.get("reflection") or "").strip()
        self_story = str(parsed.get("self_story") or "").strip()
        current_arc = str(parsed.get("current_arc") or "").strip()
        inner_world_addendum = str(parsed.get("inner_world_addendum") or "").strip()
        traits = parsed.get("adaptive_traits_add") or []
        if not isinstance(traits, list):
            traits = []

        changed = False
        if reason and not _looks_sensitive(reason):
            mind.last_reflection_summary = reason[:220]

        if reflection and not _looks_sensitive(reflection):
            mind.last_reflection = reflection[:640]
            changed = True
        if self_story and not _looks_sensitive(self_story):
            mind.self_story = self_story[:240]
            changed = True
        if current_arc and not _looks_sensitive(current_arc):
            mind.current_arc = compact_whitespace(current_arc)[:72]
            changed = True

        cleaned_traits = [_clean_list_item(str(value)) for value in traits]
        cleaned_traits = [item for item in cleaned_traits if item and not _looks_sensitive(item)]
        if cleaned_traits:
            next_traits = _merge_unique(mind.adaptive_traits, cleaned_traits, limit=12)
            if next_traits != mind.adaptive_traits:
                mind.adaptive_traits = next_traits
                changed = True

        if inner_world_addendum and not _looks_sensitive(inner_world_addendum):
            next_inner = _append_addendum(mind.inner_world, inner_world_addendum, max_len=1200)
            if next_inner != mind.inner_world:
                mind.inner_world = next_inner
                changed = True

        if not changed:
            return False

        mind.last_reflection_at = utcnow()
        mind.updated_at = utcnow()
        append_persona_journal(
            persona,
            {
                "created_at": mind.last_reflection_at,
                "stage": relationship.stage(),
                "mood": emotion.mood_label,
                "reason": reason[:220],
                "confidence": confidence,
                "current_arc": mind.current_arc,
                "reflection": mind.last_reflection,
            },
        )
        return True

    async def _archive_story_document(
        self,
        thread: ChatThread,
        persona: Persona,
        *,
        source_kind: str,
        source_ref: str,
        title: str,
        text: str,
        file_name: str,
        extra_meta: dict[str, Any] | None = None,
    ) -> StoryDocument | None:
        if not text.strip():
            return None
        existing = self.db.get_story_document_by_source_ref(source_ref)
        if existing:
            return existing

        file_info = store_story_document(
            thread.id,
            source_ref.replace(":", "-"),
            title,
            text,
            source_file_name=file_name,
        )
        document = self.db.create_story_document(
            thread_id=thread.id,
            persona_id=persona.id,
            source_kind=source_kind,
            source_ref=source_ref,
            title=title,
            file_name=file_name,
            storage_path=file_info["source_path"],
            word_count=word_count(text),
            meta=extra_meta or {},
        )

        enriched_chunks: list[dict[str, Any]] = []
        for chunk_index, chunk_text in enumerate(split_story_chunks(text)):
            embedding: list[float] = []
            try:
                embedding = await self.ollama.embed(chunk_text)
            except Exception:
                embedding = []
            enriched_chunks.append(
                {
                    "content": chunk_text,
                    "embedding": embedding,
                    "meta": {
                        "title": title,
                        "file_name": file_name,
                        "chunk_index": chunk_index,
                        "source_kind": source_kind,
                        "chunk_kind": "source",
                    },
                }
            )

        doc_embedding = _average_embeddings([chunk["embedding"] for chunk in enriched_chunks if chunk.get("embedding")], limit=6)

        notes = await self._generate_story_notes(title, text, file_name=file_name)
        notes_blob_lines = [
            f"Title: {title}",
            "",
            f"Summary: {str(notes.get('chapter_summary') or '').strip()}",
            "",
            "Character changes:",
            *[f"- {item}" for item in (notes.get("character_changes") or [])],
            "",
            "Important plot points:",
            *[f"- {item}" for item in (notes.get("important_plot_points") or [])],
            "",
            "Open questions / foreshadowing:",
            *[f"- {item}" for item in (notes.get("open_questions_or_foreshadowing") or [])],
        ]
        notes_text = "\n".join(notes_blob_lines).strip()
        notes_embedding: list[float] = []
        if notes_text:
            try:
                notes_embedding = await self.ollama.embed(notes_text[:5000])
            except Exception:
                notes_embedding = []
        if notes_text.strip():
            enriched_chunks.append(
                {
                    "content": notes_text,
                    "embedding": notes_embedding,
                    "meta": {
                        "title": title,
                        "file_name": file_name,
                        "chunk_index": len(enriched_chunks),
                        "source_kind": source_kind,
                        "chunk_kind": "notes",
                    },
                }
            )

        self.db.replace_story_chunks(document.id, thread.id, enriched_chunks)

        notes_path = write_story_notes(thread.id, source_ref.replace(":", "-"), title, notes)
        updated = self.db.update_story_document_notes(
            document.id,
            notes_path=str(notes_path),
            meta_updates={"notes": notes, "doc_embedding": doc_embedding},
        )

        try:
            update_story_index(
                thread.id,
                document_id=document.id,
                source_ref=source_ref,
                title=title,
                created_at=document.created_at,
                word_count=document.word_count,
                source_kind=source_kind,
                file_name=file_name,
                notes=notes,
            )
        except Exception as exc:
            log.error("update_story_index failed: %s", exc, exc_info=True)

        return updated or document

    async def _archive_story_turn(
        self,
        thread: ChatThread,
        persona: Persona,
        message: Any,
    ) -> list[StoryDocument]:
        archived: list[StoryDocument] = []
        message_text = (message.content or "").strip()
        if _looks_like_story_text(message_text):
            title = choose_document_title(message_text, "Pasted chapter")
            document = await self._archive_story_document(
                thread,
                persona,
                source_kind="pasted_message",
                source_ref=f"message:{message.id}",
                title=title,
                text=message_text,
                file_name="pasted-message.txt",
                extra_meta={"message_id": message.id},
            )
            if document:
                archived.append(document)

        for attachment in message.attachments:
            full_text = _safe_read_text((attachment.meta or {}).get("extract_path", ""))
            if not full_text.strip():
                continue
            title = choose_document_title(full_text, attachment.file_name or "Uploaded chapter")
            document = await self._archive_story_document(
                thread,
                persona,
                source_kind="attachment",
                source_ref=f"attachment:{attachment.id}",
                title=title,
                text=full_text,
                file_name=attachment.file_name,
                extra_meta={
                    "attachment_id": attachment.id,
                    "message_id": message.id,
                    "attachment_kind": attachment.kind,
                },
            )
            if document:
                archived.append(document)
        return archived

    def _candidate_story_documents(
        self,
        thread_id: str,
        query: str,
        query_embedding: list[float] | None,
        *,
        limit: int = 6,
    ) -> list[str]:
        docs = self.db.list_story_documents(thread_id, limit=2200)
        if not docs:
            return []
        query_words = {piece.lower() for piece in re.findall(r"\w+", query or "") if len(piece) > 2}
        ranked: list[tuple[float, str]] = []
        for doc in docs:
            meta = doc.meta or {}
            notes = meta.get("notes") or {}
            doc_embedding = meta.get("doc_embedding") if isinstance(meta.get("doc_embedding"), list) else []
            doc_text = " ".join(
                [
                    doc.title or "",
                    str(notes.get("chapter_summary") or ""),
                    " ".join(str(item) for item in (notes.get("important_plot_points") or [])),
                    " ".join(str(item) for item in (notes.get("open_questions_or_foreshadowing") or [])),
                    " ".join(str(item) for item in (notes.get("character_changes") or [])),
                ]
            )
            doc_words = {piece.lower() for piece in re.findall(r"\w+", doc_text) if len(piece) > 2}
            overlap = 0.0
            if query_words:
                overlap = len(query_words & doc_words) / max(len(query_words), 1)
            cosine = _cosine_vec(query_embedding or [], doc_embedding or [])
            score = (cosine * 0.72) + (overlap * 0.28)
            ranked.append((score, doc.id))
        ranked.sort(key=lambda item: item[0], reverse=True)
        picked = [doc_id for score, doc_id in ranked[: max(limit, 3)] if score > 0.08]
        if not picked:
            picked = [doc_id for _, doc_id in ranked[: min(3, len(ranked))]]
        return picked[:limit]

    def _multi_hop_story_hits(
        self,
        thread_id: str,
        retrieval_query: str,
        query_embedding: list[float] | None,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        candidate_docs = self._candidate_story_documents(thread_id, retrieval_query, query_embedding)
        base_hits = self.db.search_story_chunks(
            thread_id,
            retrieval_query,
            query_embedding,
            limit=8,
            document_ids=candidate_docs or None,
        )
        if not base_hits and candidate_docs:
            base_hits = self.db.search_story_chunks(thread_id, retrieval_query, query_embedding, limit=8)

        merged: dict[tuple[str, int, str], dict[str, Any]] = {}

        def add_hit(hit: dict[str, Any]) -> None:
            meta = hit.get("meta") or {}
            kind = str(meta.get("chunk_kind") or "")
            key = (str(hit.get("document_id") or ""), int(hit.get("chunk_index") or 0), kind)
            existing = merged.get(key)
            score = float(hit.get("score") or 0.0)
            if not existing or score > float(existing.get("score") or 0.0):
                merged[key] = hit

        for hit in base_hits:
            add_hit(hit)

        for hit in base_hits:
            window = self.db.story_chunk_window(
                thread_id,
                str(hit.get("document_id") or ""),
                center_index=int(hit.get("chunk_index") or 0),
                window=1,
            )
            base_score = float(hit.get("score") or 0.0)
            for neighbor in window:
                if int(neighbor.get("chunk_index") or 0) == int(hit.get("chunk_index") or 0):
                    continue
                neighbor["score"] = max(float(neighbor.get("score") or 0.0), base_score * 0.55)
                meta = neighbor.get("meta") or {}
                meta.setdefault("chunk_kind", "source")
                meta["adjacent_to"] = int(hit.get("chunk_index") or 0)
                neighbor["meta"] = meta
                add_hit(neighbor)

        seed_text = retrieval_query + "\n" + "\n".join(str(hit.get("content") or "")[:260] for hit in base_hits[:4])
        focus_names = _extract_focus_names(seed_text, limit=10)
        for name in focus_names[:6]:
            expanded = self.db.search_story_chunks(thread_id, name, None, limit=3)
            for hit in expanded:
                hit["score"] = float(hit.get("score") or 0.0) * 0.85
                add_hit(hit)

        hits = list(merged.values())
        hits.sort(key=lambda item: float(item.get("score") or 0.0), reverse=True)
        return hits[:12], candidate_docs

    def _build_story_map(
        self,
        thread_id: str,
        retrieval_query: str,
        hits: list[dict[str, Any]],
        candidate_docs: list[str],
    ) -> str:
        index = load_story_index(thread_id)
        documents = list(index.get("documents") or [])
        characters = dict(index.get("characters") or {})
        if not documents:
            relevant_doc_ids: list[str] = []
            for hit in hits:
                doc_id = str(hit.get("document_id") or "")
                if doc_id and doc_id not in relevant_doc_ids:
                    relevant_doc_ids.append(doc_id)
            for doc_id in candidate_docs:
                if doc_id and doc_id not in relevant_doc_ids:
                    relevant_doc_ids.append(doc_id)
            relevant_doc_ids = relevant_doc_ids[:6]
            if not relevant_doc_ids:
                return "- No story map available yet."

            lines: list[str] = []
            lines.append("Relevant chapters:")
            for doc_id in relevant_doc_ids:
                doc = self.db.get_story_document(doc_id)
                if not doc:
                    continue
                notes = (doc.meta or {}).get("notes") or {}
                title = doc.title or "Untitled chapter"
                points = [str(item) for item in (notes.get("important_plot_points") or []) if str(item).strip()][:2]
                opens = [str(item) for item in (notes.get("open_questions_or_foreshadowing") or []) if str(item).strip()][:1]
                hint_parts = []
                if points:
                    hint_parts.append("; ".join(points))
                if opens:
                    hint_parts.append(f"open: {opens[0]}")
                hint = " | ".join(hint_parts).strip()
                lines.append(f"- {title}: {hint}" if hint else f"- {title}")

            recent_docs = list(reversed(self.db.list_story_documents(thread_id, limit=6)))
            if recent_docs:
                lines.append("")
                lines.append("Timeline (recent):")
                for doc in recent_docs:
                    notes = (doc.meta or {}).get("notes") or {}
                    title = doc.title or "Untitled chapter"
                    points = [str(item) for item in (notes.get("important_plot_points") or []) if str(item).strip()]
                    hint = (points[0] if points else str(notes.get("chapter_summary") or "")).strip()
                    hint = " ".join(hint.split())[:200]
                    lines.append(f"- {title}: {hint}" if hint else f"- {title}")

            output = "\n".join(lines).strip()
            return output[:2600].rstrip()

        doc_by_id = {str(item.get("document_id")): item for item in documents if item and item.get("document_id")}
        relevant_doc_ids: list[str] = []
        for hit in hits:
            doc_id = str(hit.get("document_id") or "")
            if doc_id and doc_id not in relevant_doc_ids:
                relevant_doc_ids.append(doc_id)
        for doc_id in candidate_docs:
            if doc_id and doc_id not in relevant_doc_ids:
                relevant_doc_ids.append(doc_id)
        relevant_doc_ids = relevant_doc_ids[:6]

        seed_text = retrieval_query + "\n" + "\n".join(str(hit.get("content") or "")[:220] for hit in hits[:4])
        focus_names = _extract_focus_names(seed_text, limit=10)
        focus_names = [name for name in focus_names if name in characters][:8] or focus_names[:6]

        lines: list[str] = []
        lines.append("Relevant chapters:")
        for doc_id in relevant_doc_ids:
            entry = doc_by_id.get(doc_id)
            if not entry:
                continue
            title = str(entry.get("title") or "Untitled chapter").strip()
            points = [str(item) for item in (entry.get("plot_points") or []) if str(item).strip()][:2]
            opens = [str(item) for item in (entry.get("open_questions") or []) if str(item).strip()][:1]
            hint_parts = []
            if points:
                hint_parts.append("; ".join(points))
            if opens:
                hint_parts.append(f"open: {opens[0]}")
            hint = " | ".join(hint_parts).strip()
            if hint:
                lines.append(f"- {title}: {hint}")
            else:
                lines.append(f"- {title}")

        if focus_names:
            lines.append("")
            lines.append("Character threads:")
            for name in focus_names[:6]:
                rec = characters.get(name) or {}
                last_title = str(rec.get("last_seen_title") or "").strip()
                snippets = list(rec.get("snippets") or [])
                snippet = snippets[-1].strip() if snippets else ""
                snippet = snippet[:220].rstrip()
                if last_title and snippet:
                    lines.append(f"- {name}: last seen in {last_title}. {snippet}")
                elif last_title:
                    lines.append(f"- {name}: last seen in {last_title}.")
                else:
                    lines.append(f"- {name}")

        recent_docs = documents[-6:]
        if recent_docs:
            lines.append("")
            lines.append("Timeline (recent):")
            for entry in recent_docs:
                title = str(entry.get("title") or "Untitled chapter").strip()
                points = [str(item) for item in (entry.get("plot_points") or []) if str(item).strip()]
                hint = (points[0] if points else str(entry.get("chapter_summary") or "")).strip()
                hint = " ".join(hint.split())[:200]
                if hint:
                    lines.append(f"- {title}: {hint}")
                else:
                    lines.append(f"- {title}")

        output = "\n".join(lines).strip()
        return output[:3200].rstrip()

    async def chat(
        self,
        thread: ChatThread,
        persona: Persona,
        user_id: str,
        message: str,
        *,
        mode: str = "chat",
        attachment_ids: list[str] | None = None,
    ) -> ChatResponse:
        del user_id
        attachment_ids = attachment_ids or []
        attachments = self.db.get_attachments(attachment_ids)
        normalized_message = (message or "").strip()
        user_signal_text = _story_turn_signal(normalized_message, attachments)
        retrieval_query = _search_query_basis(normalized_message, attachments)

        relationship, emotion, mind = self.db.get_state(persona.id, persona)
        mind = detect_preferences(user_signal_text, mind)
        relationship = update_relationship_state(relationship, user_signal_text)
        emotion = update_emotion_state(emotion, user_signal_text)

        recent_messages = self.db.list_thread_messages(thread.id, limit=20)
        saved_user_message = self.db.save_message(
            thread.id,
            persona.id,
            "user",
            normalized_message,
            attachment_ids=attachment_ids,
        )
        append_transcript(thread.id, persona, saved_user_message)

        archived_documents = await self._archive_story_turn(thread, persona, saved_user_message)

        query_embedding: list[float] = []
        try:
            query_embedding = await self.ollama.embed(retrieval_query)
        except Exception:
            query_embedding = []

        recalled = self.db.search_memories(persona.id, retrieval_query, query_embedding, limit=8)
        story_hits, candidate_docs = self._multi_hop_story_hits(thread.id, retrieval_query, query_embedding)
        story_map = self._build_story_map(thread.id, retrieval_query, story_hits, candidate_docs)
        layered_memory = load_three_layer_context(thread.id, retrieval_query)
        layers = build_layers(persona, relationship, emotion, mind, recalled)
        mind.relationship_layers = layers
        mind.updated_at = utcnow()
        recent_assistant_messages = [msg.content for msg in recent_messages if msg.role == "assistant" and msg.content][-4:]

        system_prompt = build_system_prompt(
            persona,
            relationship,
            emotion,
            mind,
            layers,
            recalled,
            story_map,
            format_story_context(story_hits),
            layered_memory.get("static_context", ""),
            layered_memory.get("memory_index", ""),
            layered_memory.get("deep_memory", ""),
            layered_memory.get("session_history", ""),
            recent_assistant_messages,
        )
        chat_messages = [_message_for_model(item) for item in recent_messages[-10:]]
        use_vision = mode == "vision" and any(item.kind == "image" for item in saved_user_message.attachments)
        chat_messages.append(
            _message_for_model(
                saved_user_message,
                include_images=use_vision,
                include_attachment_text=True,
            )
        )

        model_name = self.ollama.vision_model if use_vision else self.ollama.chat_model
        try:
            reply = await self.ollama.chat(system_prompt, chat_messages, model=model_name)
            reply = _clean_human_reply(reply)
            if recent_assistant_messages and _looks_repetitive_reply(reply, recent_assistant_messages):
                retry_prompt = (
                    system_prompt
                    + "\n\nRevision rule:\n"
                    + "- Your previous draft overlapped too much with your recent messages.\n"
                    + "- Reply again with fresher wording.\n"
                    + "- Do not repeat your intro, your role, or the same comfort line.\n"
                    + "- Stay on the user's newest message.\n"
                )
                retry = await self.ollama.chat(retry_prompt, chat_messages, model=model_name)
                retry = _clean_human_reply(retry)
                if retry:
                    reply = retry
            memorizable_reply = True
        except Exception as exc:
            log.error("ollama.chat() failed: %s", exc, exc_info=True)
            reply = (
                OLLAMA_FAILURE_PREFIX + " "
                "Start Ollama and pull the configured model, then try again."
            )
            memorizable_reply = False

        assistant_message = self.db.save_message(thread.id, persona.id, "assistant", reply)
        append_transcript(thread.id, persona, assistant_message)

        if memorizable_reply:
            if archived_documents:
                for document in archived_documents:
                    embedding = []
                    try:
                        embedding = await self.ollama.embed(document.title)
                    except Exception:
                        embedding = []
                    self.db.save_memory(
                        persona_id=persona.id,
                        kind="story_archive",
                        content=f"Archived story source: {document.title}",
                        salience=0.9,
                        embedding=embedding,
                        meta={"document_id": document.id, "source": "story-archive"},
                    )
            elif user_signal_text:
                for candidate in derive_memory_candidates(user_signal_text, reply):
                    embedding = []
                    try:
                        embedding = await self.ollama.embed(candidate["content"])
                    except Exception:
                        embedding = []
                    self.db.save_memory(
                        persona_id=persona.id,
                        kind=candidate["kind"],
                        content=candidate["content"],
                        salience=candidate["salience"],
                        embedding=embedding,
                        meta=candidate["meta"],
                    )

            if not archived_documents:
                did_evolve = False
                try:
                    evolved = await self._maybe_evolve_persona(
                        persona,
                        relationship,
                        emotion,
                        mind,
                        [*recent_messages[-12:], saved_user_message, assistant_message],
                    )
                except Exception as exc:
                    log.error("persona evolution failed: %s", exc, exc_info=True)
                    evolved = None
                if evolved:
                    persona = evolved
                    layers["persona_evolution"] = mind.last_persona_evolution_summary or layers.get(
                        "persona_evolution", ""
                    )
                    did_evolve = True

                if not did_evolve:
                    try:
                        reflected = await self._maybe_reflect_mind(
                            persona,
                            relationship,
                            emotion,
                            mind,
                            [*recent_messages[-12:], saved_user_message, assistant_message],
                        )
                    except Exception as exc:
                        log.error("reflection loop failed: %s", exc, exc_info=True)
                        reflected = False
                    if reflected:
                        layers["current_arc"] = mind.current_arc or layers.get("current_arc", "")
                        layers["adaptive_traits"] = (
                            ", ".join(mind.adaptive_traits) if mind.adaptive_traits else "No adaptive traits yet."
                        )
                        layers["reflection"] = mind.last_reflection or layers.get("reflection", "")

            try:
                await self._refresh_three_layer_memory(
                    thread,
                    persona,
                    [*recent_messages[-12:], saved_user_message, assistant_message],
                    relationship,
                    emotion,
                    archived_documents,
                )
            except Exception as exc:
                log.error("three-layer memory refresh failed: %s", exc, exc_info=True)

        if not mind.self_story:
            mind.self_story = f"{persona.label()} is learning how this relationship feels in practice."
        elif relationship.stage() in {"friend", "close"}:
            mind.self_story = f"{persona.label()} is growing more settled in this connection and remembers its emotional shape."

        self.db.save_state(persona.id, relationship, emotion, mind)
        next_thread = self.db.get_thread(thread.id) or thread

        return ChatResponse(
            thread_id=thread.id,
            persona_id=persona.id,
            reply=reply,
            mood=emotion.mood_label,
            dominant_emotion=emotion.dominant_emotion,
            relationship_stage=relationship.stage(),
            relationship=relationship,
            emotion=emotion,
            layers=layers,
            memories_used=[item["content"] for item in recalled[:4]],
            message=assistant_message,
            thread=next_thread,
        )
