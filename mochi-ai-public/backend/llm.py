from __future__ import annotations

from typing import Any

import httpx

from .config import (
    OLLAMA_BASE_URL,
    OLLAMA_CHAT_MODEL,
    OLLAMA_EMBED_MODEL,
    OLLAMA_NUM_CTX,
    OLLAMA_VISION_MODEL,
)


class OllamaClient:
    def __init__(
        self,
        base_url: str = OLLAMA_BASE_URL,
        chat_model: str = OLLAMA_CHAT_MODEL,
        vision_model: str = OLLAMA_VISION_MODEL,
        embed_model: str = OLLAMA_EMBED_MODEL,
        num_ctx: int = OLLAMA_NUM_CTX,
    ):
        self.base_url = base_url.rstrip("/")
        self.chat_model = chat_model
        self.vision_model = vision_model
        self.embed_model = embed_model
        self.num_ctx = num_ctx

    async def health(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(f"{self.base_url}/api/tags")
            return response.is_success
        except Exception:
            return False

    async def chat(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.8,
        num_ctx: int | None = None,
        model: str | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "model": model or self.chat_model,
            "stream": False,
            "messages": [{"role": "system", "content": system_prompt}, *messages],
            "options": {
                "temperature": temperature,
                "num_ctx": num_ctx or self.num_ctx,
            },
        }
        async with httpx.AsyncClient(timeout=180.0) as client:
            response = await client.post(f"{self.base_url}/api/chat", json=payload)
            response.raise_for_status()
            data = response.json()
        return data.get("message", {}).get("content", "").strip()

    async def embed(self, text: str) -> list[float]:
        if not text.strip():
            return []

        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                f"{self.base_url}/api/embed",
                json={"model": self.embed_model, "input": text},
            )
            if response.is_success:
                data = response.json()
                embeddings = data.get("embeddings") or []
                if embeddings:
                    return embeddings[0]

            legacy = await client.post(
                f"{self.base_url}/api/embeddings",
                json={"model": self.embed_model, "prompt": text},
            )
            legacy.raise_for_status()
            data = legacy.json()
        return data.get("embedding", [])
