from __future__ import annotations

import json
from collections.abc import AsyncIterator

from bot.llm.base import LLMError, LLMProvider
from bot.models import ChatMessage


class GeminiProvider(LLMProvider):
    """Streaming SSE adapter for Google Gemini generateContent REST API."""

    async def stream_chat(
        self,
        system_prompt: str,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.85,
        max_tokens: int = 900,
    ) -> AsyncIterator[str]:
        url = f"{self.config.base_url}/models/{self.config.model}:streamGenerateContent"
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "x-goog-api-key": self.config.api_key,
            **self.config.extra_headers,
        }
        contents = [
            {
                "role": "model" if msg.role == "assistant" else "user",
                "parts": [{"text": msg.content}],
            }
            for msg in messages
        ]
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }

        async with self.client.stream(
            "POST",
            url,
            params={"alt": "sse"},
            headers=headers,
            json=payload,
        ) as resp:
            if resp.status_code >= 400:
                body = (await resp.aread()).decode("utf-8", errors="replace")
                raise LLMError(
                    f"[{self.config.name}] HTTP {resp.status_code}: {body[:400]}"
                )

            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                try:
                    event = json.loads(data)
                except json.JSONDecodeError:
                    continue

                candidates = event.get("candidates") or []
                if not candidates:
                    continue
                parts = ((candidates[0].get("content") or {}).get("parts")) or []
                for part in parts:
                    text = part.get("text")
                    if text:
                        yield text
