from __future__ import annotations

import json
from collections.abc import AsyncIterator

from bot.llm.base import LLMError, LLMProvider
from bot.models import ChatMessage


class OpenAICompatibleProvider(LLMProvider):
    """Streaming SSE adapter for DeepSeek, OpenAI, OpenRouter, Groq, Ollama, and Custom."""

    async def stream_chat(
        self,
        system_prompt: str,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.85,
        max_tokens: int = 900,
    ) -> AsyncIterator[str]:
        url = f"{self.config.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            **self.config.extra_headers,
        }
        payload_messages = [{"role": "system", "content": system_prompt}]
        payload_messages.extend(
            {"role": msg.role, "content": msg.content} for msg in messages
        )
        payload = {
            "model": self.config.model,
            "messages": payload_messages,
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
                if data == "[DONE]":
                    break
                try:
                    event = json.loads(data)
                except json.JSONDecodeError:
                    continue

                choices = event.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                content = delta.get("content")
                if content:
                    yield content
