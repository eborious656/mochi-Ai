# Mochi Project Context

This file is always loaded as static project context for Mochi AI.

Core memory rules:
- Treat MEMORY.md as a hint layer, not absolute truth.
- Verify details against linked deep-memory files or the current conversation when needed.
- Only save durable facts, canon decisions, real preferences, useful workflow notes, and meaningful relationship shifts.
- Ignore fluff, greetings, filler, and failed ideas when saving memory.
- Prefer absolute dates over relative time words when memory mentions timing.
- Keep MEMORY.md concise. It is an index, not a dump.

Three-layer structure:
1. AGENTS.md: stable project-level rules that always load.
2. MEMORY.md: concise active index with short pointers to deeper notes.
3. memories/*.md: deeper topic files that are only searched when relevant.
