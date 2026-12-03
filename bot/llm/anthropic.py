from __future__ import annotations

import json
from collections.abc import AsyncIterator

from bot.llm.base import LLMError, LLMProvider
from bot.models import ChatMessage


class AnthropicProvider(LLMProvider):
    """Streaming SSE adapter for the Anthropic Messages API."""

    async def stream_chat(
        self,
        system_prompt: str,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.85,
        max_tokens: int = 900,
    ) -> AsyncIterator[str]:
        url = f"{self.config.base_url}/messages"
        headers = {
            "x-api-key": self.config.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            **self.config.extra_headers,
        }
        payload = {
            "model": self.config.model,
            "system": system_prompt,
            "messages": [{"role": msg.role, "content": msg.content} for msg in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }

        async with self.client.stream("POST", url, headers=headers, json=payload) as resp:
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

                if event.get("type") == "content_block_delta":
                    delta = event.get("delta") or {}
                    if delta.get("type") == "text_delta":
                        text = delta.get("text")
                        if text:
                            yield text
                elif event.get("type") == "message_stop":
                    break
