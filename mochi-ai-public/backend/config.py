from __future__ import annotations

import os
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RUNTIME_DIR = DATA_DIR / "runtime"
ARTIFACTS_DIR = DATA_DIR / "artifacts"
UPLOADS_DIR = DATA_DIR / "uploads"
STORY_DIR = DATA_DIR / "storyvault"
SEED_DIR = ROOT_DIR / "seed" / "personas"
STATIC_DIR = ROOT_DIR / "backend" / "static"
DB_PATH = RUNTIME_DIR / "mochi.db"

REPO_SOURCE_DIR = Path(
    os.getenv(
        "MOCHI_REPO_SOURCE_DIR",
        str(ROOT_DIR / "external_repos"),
    )
)

REAL_HUMAN_DIR = Path(
    os.getenv(
        "MOCHI_REAL_HUMAN_DIR",
        str(ROOT_DIR / "real_human"),
    )
)

OLLAMA_BASE_URL = os.getenv("MOCHI_OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_CHAT_MODEL = os.getenv("MOCHI_OLLAMA_CHAT_MODEL", "mistral:latest")
OLLAMA_VISION_MODEL = os.getenv("MOCHI_OLLAMA_VISION_MODEL", "llava:latest")
OLLAMA_EMBED_MODEL = os.getenv("MOCHI_OLLAMA_EMBED_MODEL", "llama3.2:3b")
OLLAMA_NUM_CTX = int(os.getenv("MOCHI_OLLAMA_NUM_CTX", "24576"))
DEFAULT_USER_ID = os.getenv("MOCHI_USER_ID", "local-user")

IDLE_CHECKIN_ENABLED = os.getenv("MOCHI_IDLE_CHECKIN_ENABLED", "1").strip().lower() not in {"0", "false", "no"}
IDLE_CHECKIN_MINUTES = int(os.getenv("MOCHI_IDLE_CHECKIN_MINUTES", "45"))
IDLE_CHECKIN_COOLDOWN_MINUTES = int(os.getenv("MOCHI_IDLE_CHECKIN_COOLDOWN_MINUTES", "240"))


def ensure_directories() -> None:
    for path in (DATA_DIR, RUNTIME_DIR, ARTIFACTS_DIR, UPLOADS_DIR, STORY_DIR, SEED_DIR, STATIC_DIR):
        path.mkdir(parents=True, exist_ok=True)
