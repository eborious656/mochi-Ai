from __future__ import annotations

import ast
import csv
import json
import re
import statistics
from pathlib import Path
from typing import Any

from .config import ARTIFACTS_DIR, REAL_HUMAN_DIR
from .schemas import Persona, utcnow


TRAINING_MARKER = "[real-human-training:v1]"


def _iter_dialog_csvs(root: Path) -> list[Path]:
    candidates = [root / "train.csv", root / "validation.csv", root / "test.csv"]
    return [path for path in candidates if path.exists() and path.is_file()]


def _parse_dialog_cell(value: str) -> list[str]:
    raw = (value or "").strip()
    if not raw:
        return []
    try:
        parsed = ast.literal_eval(raw)
    except Exception:
        return []
    if not isinstance(parsed, list):
        return []
    utterances: list[str] = []
    for item in parsed:
        text = str(item or "").strip()
        text = re.sub(r"\s+", " ", text).strip()
        if text:
            utterances.append(text)
    return utterances


def _safe_word_count(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


def sample_real_human_dialogues(*, max_dialogues: int = 260) -> list[list[str]]:
    dialogues: list[list[str]] = []
    bad_words = {"weed", "blow", "ganja", "chronic", "coke", "meth", "porn"}

    for csv_path in _iter_dialog_csvs(REAL_HUMAN_DIR):
        try:
            with csv_path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    cell = row.get("dialog") or ""
                    turns = _parse_dialog_cell(cell)
                    if not turns:
                        continue
                    joined = " ".join(turns).lower()
                    if any(word in joined for word in bad_words):
                        continue
                    dialogues.append(turns[:10])
                    if len(dialogues) >= max_dialogues:
                        return dialogues
        except OSError:
            continue

    return dialogues


def derive_conversation_style(dialogues: list[list[str]]) -> dict[str, Any]:
    utterances = [utt for convo in dialogues for utt in convo if utt]
    word_counts = [_safe_word_count(utt) for utt in utterances if utt]
    median_words = int(statistics.median(word_counts)) if word_counts else 0

    question_ratio = 0.0
    if utterances:
        question_ratio = sum(1 for utt in utterances if "?" in utt) / max(len(utterances), 1)

    starters: dict[str, int] = {}
    for utt in utterances[:2500]:
        first = (utt.split()[:1] or [""])[0].strip(".,!?\"'()[]{}").lower()
        if not first:
            continue
        starters[first] = starters.get(first, 0) + 1
    top_starters = [key for key, _ in sorted(starters.items(), key=lambda item: item[1], reverse=True)[:10]]

    greetings = {"hey", "hello", "hi", "morning", "good"}
    greeting_ratio = 0.0
    if utterances:
        greeting_ratio = sum(1 for utt in utterances if any(g in utt.lower() for g in greetings)) / max(len(utterances), 1)

    return {
        "dialogues_sampled": len(dialogues),
        "utterances_sampled": len(utterances),
        "median_words_per_utterance": median_words,
        "question_ratio": round(question_ratio, 3),
        "greeting_ratio": round(greeting_ratio, 3),
        "top_starters": top_starters,
    }


def build_style_addendum(stats: dict[str, Any]) -> str:
    starters = ", ".join(str(item) for item in (stats.get("top_starters") or [])[:6])
    median_words = stats.get("median_words_per_utterance") or 0
    question_ratio = stats.get("question_ratio") or 0.0
    greeting_ratio = stats.get("greeting_ratio") or 0.0
    return (
        f"{TRAINING_MARKER}\n"
        f"Dataset cues: median {median_words} words/utterance; questions in ~{int(question_ratio * 100)}% of turns; "
        f"greetings appear in ~{int(greeting_ratio * 100)}% of turns. Common openers: {starters}."
    )


def train_lilly_persona(db) -> dict[str, Any] | None:
    """
    Best-effort local training: summarize the 'real human' folder conversation dataset into a small
    persona addendum and persist it as part of Lilly's backstory.
    """
    persona = db.get_persona("lilly")
    if not persona:
        return None

    artifact_path = ARTIFACTS_DIR / "lilly_training_v1.json"
    if artifact_path.exists():
        try:
            return json.loads(artifact_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    dialogues = sample_real_human_dialogues()
    stats = derive_conversation_style(dialogues)
    addendum = build_style_addendum(stats)

    if TRAINING_MARKER not in (persona.backstory or ""):
        if not db.persona_has_versions(persona.id):
            db.create_persona_version(persona, reason="baseline before real-human training", meta={"trainer": "v1"})
        persona.backstory = (persona.backstory or "").rstrip() + "\n\n" + addendum
        persona.updated_at = utcnow()
        db.upsert_persona(persona)

    try:
        artifact_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except OSError:
        pass

    return stats

