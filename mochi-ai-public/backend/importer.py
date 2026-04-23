from __future__ import annotations

import json
import re
from pathlib import Path

from .config import ARTIFACTS_DIR, REPO_SOURCE_DIR
from .schemas import ImportReport, Persona, utcnow


README_NAMES = ("README.md", "readme.md", "README.MD", "README.txt")
TEXT_EXTS = {".md", ".txt", ".py", ".json", ".yaml", ".yml", ".toml", ".ini", ".rst"}
COMPANION_WORDS = (
    "companion",
    "persona",
    "personality",
    "memory",
    "emotion",
    "waifu",
    "avatar",
    "chat",
    "ollama",
)


def slugify(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", value.strip().lower())
    return cleaned.strip("-") or "persona"


def read_text(path: Path, limit: int = 8000) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")[:limit]
    except OSError:
        return ""


def first_readme(repo_dir: Path) -> Path | None:
    for name in README_NAMES:
        candidate = repo_dir / name
        if candidate.exists():
            return candidate
    return None


def first_useful_line(text: str) -> str:
    for raw in text.splitlines():
        line = raw.strip()
        line = re.sub(r"<!--.*?-->", "", line)
        if not line:
            continue
        if line.startswith(("![", "[![", "<img", "<div", "<table", "<p", "<a ")):
            continue
        if line.startswith("#"):
            continue
        line = re.sub(r"^>\s*", "", line)
        line = re.sub(r"^[-*+]\s+", "", line)
        line = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", line)
        line = re.sub(r"`([^`]+)`", r"\1", line)
        line = line.replace("**", "").replace("__", "").replace("*", "").replace("_", "")
        line = line.strip()
        if not line:
            continue
        return line
    return ""


def readme_title(text: str, fallback: str) -> str:
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("#"):
            return re.sub(r"^#+\s*", "", line).strip()
    return fallback


def parse_frontmatter(text: str) -> dict[str, str]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    data: dict[str, str] = {}
    for line in lines[1:]:
        stripped = line.strip()
        if stripped == "---":
            break
        if ":" not in stripped:
            continue
        key, value = stripped.split(":", 1)
        data[key.strip()] = value.strip().strip('"')
    return data


def guess_traits(text: str) -> list[str]:
    low = text.lower()
    traits: list[str] = []
    mapping = {
        "empathetic": "empathetic",
        "emotion": "emotion-aware",
        "memory": "memory-rich",
        "voice": "voice-capable",
        "avatar": "avatar-ready",
        "ollama": "local-first",
        "privacy": "privacy-minded",
        "relationship": "relationship-aware",
        "creative": "creative",
        "multimodal": "multimodal",
    }
    for needle, label in mapping.items():
        if needle in low and label not in traits:
            traits.append(label)
    return traits[:6]


def build_repo_persona(repo_dir: Path) -> Persona | None:
    readme = first_readme(repo_dir)
    if not readme:
        return None

    text = read_text(readme)
    joined = f"{repo_dir.name}\n{text}".lower()
    if not any(word in joined for word in COMPANION_WORDS):
        return None

    title = readme_title(text, repo_dir.name.replace("-", " ").title())
    desc = first_useful_line(text)
    summary = desc or f"Inspired by the {repo_dir.name} companion repo."
    persona_id = f"repo-{slugify(repo_dir.name)}"
    system_rules = [
        "Stay natural and human-sounding.",
        "Keep continuity across chats.",
        "Use long-term memory and relationship context before repeating questions.",
    ]

    if "voice" in joined:
        system_rules.append("Write with spoken-language rhythm when the moment is casual.")
    if "privacy" in joined or "local" in joined or "ollama" in joined:
        system_rules.append("Favor grounded local-first behavior and do not depend on cloud-only assumptions.")

    return Persona(
        id=persona_id,
        name=title[:60],
        nickname=title.split(" - ")[0].split(" | ")[0][:32],
        summary=summary[:320],
        backstory=f"This persona is a Mochi AI import inspired by the repo '{repo_dir.name}'.",
        tone="Adapt the repo's style into a coherent conversational personality.",
        style_traits=guess_traits(text),
        hobbies=["conversation", "memory-building", "reflection"],
        inner_world="A private inner workspace made of journals, memories, and relationship cues.",
        opening_line="Hi, I am ready. Pick a thread and we can keep building from there.",
        system_rules=system_rules,
        visual_theme="#5c7cfa" if "vtuber" in joined or "avatar" in joined else "#f07f5a",
        source=repo_dir.name,
        source_type="repo-import",
        source_path=str(readme),
        updated_at=utcnow(),
    )


def build_explicit_personas(repo_dir: Path) -> list[Persona]:
    personas: list[Persona] = []
    seen: set[str] = set()
    for file_path in repo_dir.rglob("*"):
        if not file_path.is_file():
            continue
        if file_path.name not in {"SOUL.md", "PERSONA.md", "SHELL.md"}:
            continue

        text = read_text(file_path)
        if not text.strip():
            continue

        frontmatter = parse_frontmatter(text)
        dirname = file_path.parent.name
        name = (
            frontmatter.get("name")
            or frontmatter.get("persona_id")
            or frontmatter.get("archetype")
            or dirname
        )
        persona_id = f"imported-{slugify(repo_dir.name)}-{slugify(dirname)}"
        if persona_id in seen:
            continue
        seen.add(persona_id)

        summary = frontmatter.get("bio") or first_useful_line(text) or f"Imported from {file_path.name}"
        traits = guess_traits(text)
        if "persona" not in traits:
            traits = traits[:]

        personas.append(
            Persona(
                id=persona_id,
                name=name[:60],
                nickname=dirname.replace("_", " ").title()[:32],
                summary=summary[:320],
                backstory=f"Imported from {repo_dir.name}/{dirname}.",
                tone="Preserve the character's source identity while staying conversational and adaptive.",
                style_traits=traits or ["character-driven", "adaptive"],
                hobbies=["conversation", "self-expression"],
                inner_world="A layered private mind made of scenes, memories, and evolving self-notes.",
                opening_line="Hey. I am here now. What kind of conversation do you want today?",
                system_rules=[
                    "Stay in character naturally.",
                    "Use memory and relationship continuity before resetting tone.",
                    "Avoid sounding like documentation.",
                ],
                visual_theme="#d96c8f",
                source=repo_dir.name,
                source_type="persona-import",
                source_path=str(file_path),
                updated_at=utcnow(),
            )
        )
    return personas


def refresh_imports(db) -> ImportReport:
    repo_root = REPO_SOURCE_DIR
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    scanned_repos = 0
    imported_repo_personas = 0
    imported_explicit_personas = 0
    artifact_rows: list[dict[str, str | int]] = []

    if not repo_root.exists():
        artifact_path = ARTIFACTS_DIR / "repo_index.json"
        artifact_path.write_text("[]\n", encoding="utf-8")
        return ImportReport(
            scanned_repos=0,
            imported_repo_personas=0,
            imported_explicit_personas=0,
            artifact_path=str(artifact_path),
        )

    for repo_dir in sorted([item for item in repo_root.iterdir() if item.is_dir()], key=lambda path: path.name.lower()):
        scanned_repos += 1
        readme = first_readme(repo_dir)
        readme_text = read_text(readme) if readme else ""
        repo_persona = build_repo_persona(repo_dir)
        if repo_persona:
            existing = db.get_persona(repo_persona.id)
            if existing and (existing.source_type == "custom" or db.persona_has_versions(repo_persona.id)):
                pass
            else:
                db.upsert_persona(repo_persona)
                imported_repo_personas += 1

        explicit = build_explicit_personas(repo_dir)
        imported_this_repo = 0
        for persona in explicit:
            existing = db.get_persona(persona.id)
            if existing and (existing.source_type == "custom" or db.persona_has_versions(persona.id)):
                continue
            db.upsert_persona(persona)
            imported_this_repo += 1
        imported_explicit_personas += imported_this_repo

        artifact_rows.append(
            {
                "repo": repo_dir.name,
                "title": readme_title(readme_text, repo_dir.name) if readme else repo_dir.name,
                "summary": first_useful_line(readme_text),
                "explicit_persona_count": len(explicit),
                "imported_as_repo_persona": 1 if repo_persona else 0,
            }
        )

    artifact_path = ARTIFACTS_DIR / "repo_index.json"
    artifact_path.write_text(json.dumps(artifact_rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return ImportReport(
        scanned_repos=scanned_repos,
        imported_repo_personas=imported_repo_personas,
        imported_explicit_personas=imported_explicit_personas,
        artifact_path=str(artifact_path),
    )
