# mochi-Ai
Mochi AI is a local-first AI companion framework built with FastAPI, SQLite, and Ollama, featuring selectable personas, persistent chat threads, emotional and relationship state tracking, file uploads, story-aware memory, and a Claude-style three-layer memory system.
ochi AI is a local-first AI companion project with selectable personas, long-running chat threads, story-aware memory, relationship state, emotional state, and a Claude-style three-layer memory structure for persistent recall.

It is built as a personal companion framework that runs locally with Ollama, FastAPI, and SQLite. The goal is not literal consciousness. The goal is a memory-rich, emotionally expressive AI companion that can feel more continuous, adaptive, and story-aware over time.

## What It Includes

- local chat with Ollama
- selectable personas in the UI
- custom persona creation
- async chat generation with multi-message reply support
- relationship and emotional state tracking
- long-term memory retrieval
- story and chapter archiving for large text discussions
- Claude-inspired three-layer memory:
  - `CLAUDE.md` for static project context
  - `MEMORY.md` for a concise thread index
  - `memories/*.md` for deeper topic notes
- local file upload support for text-heavy discussion flows

## Tech Stack

- Python `3.11` recommended
- FastAPI
- Uvicorn
- SQLite
- Ollama
- HTTPX

## Memory Architecture

Mochi currently uses:

- SQLite for personas, threads, messages, memories, and state
- local file-based memory layers for thread summaries and deep notes
- Ollama embeddings for retrieval and story-search ranking

Mochi does **not** currently require ChromaDB or Zep to run.

If you want to extend it later, ChromaDB can be added as a future vector store layer, but the current public repo works without it.

## Models

By default the code is configured to use these Ollama models:

- chat model: `mistral:latest`
- vision model: `llava:latest`
- embedding model: `llama3.2:3b`

You can change them with environment variables:

- `MOCHI_OLLAMA_BASE_URL`
- `MOCHI_OLLAMA_CHAT_MODEL`
- `MOCHI_OLLAMA_VISION_MODEL`
- `MOCHI_OLLAMA_EMBED_MODEL`
- `MOCHI_OLLAMA_NUM_CTX`
- `MOCHI_REPO_SOURCE_DIR`
- `MOCHI_REAL_HUMAN_DIR`

Example Ollama setup:

```powershell
ollama pull mistral:latest
ollama pull llava:latest
ollama pull llama3.2:3b
```

## How This Was Built

This project takes inspiration from:

- companion-style persona systems
- local Ollama-based AI apps
- memory-and-persona repo patterns
- Claude-style layered memory design

The three-layer memory idea here is inspired by the public architectural pattern of:

- always-loaded static context
- a concise active memory index
- deeper topic files loaded only when relevant

This repo does not include proprietary Claude code. It implements a local version of that architecture.

## Install

1. Clone the repo.
2. Make sure Python `3.11` is installed.
3. Make sure Ollama is installed and running locally.
4. Create a virtual environment.
5. Install dependencies.
6. Pull the Ollama models.

### Windows PowerShell

```powershell
cd mochi-ai-public
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
ollama pull mistral:latest
ollama pull llava:latest
ollama pull llama3.2:3b
```

## Run

Start Ollama first, then start the app:

```powershell
cd mochi-ai-public
.\venv\Scripts\Activate.ps1
uvicorn backend.app:app --reload --host 127.0.0.1 --port 8010
```

Or use:

```powershell
.\start.ps1
```

Then open:

```text
http://127.0.0.1:8010
```

## First Run Notes

- the app seeds default personas from `seed/personas`
- it creates local runtime folders under `data/`
- it initializes a local SQLite database automatically
- it can optionally scan a configured repo folder and generate persona import artifacts
- it runs background workers for queued replies and idle check-ins

## Project Structure

```text
backend/
  app.py
  brain.py
  db.py
  importer.py
  llm.py
  story_memory.py
  three_layer_memory.py
  static/
seed/
  personas/
data/
  runtime/
  storyvault/
  uploads/
  artifacts/
CLAUDE.md
```

## Optional Inputs

You can point Mochi at your own local folders with environment variables:

- `MOCHI_REPO_SOURCE_DIR`
  Use this if you want persona import scanning from local repo folders.

- `MOCHI_REAL_HUMAN_DIR`
  Use this if you want to train the Lilly persona from your own local conversation dataset.

If you do not set these, the app still runs.

## Current Limitations

- this is still a local prototype-style system, not a hosted production platform
- persona behavior depends heavily on the Ollama models you choose
- vision quality depends on the installed vision model
- large memory quality is improved by the layered memory system, but it is still bounded by model quality and context handling

## Safety / Privacy

- this public repo does not include chat history, uploads, or personal runtime data
- local runtime data is stored under `data/` and should stay gitignored
- if you publish your own fork, do not commit your database, uploads, logs, or transcripts

## Requirements

Current Python dependencies:

- `fastapi>=0.115.0`
- `uvicorn[standard]>=0.30.0`
- `httpx>=0.27.0`

FastAPI will install Pydantic transitively.

## License
