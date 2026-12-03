from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
import httpx

from bot.models import ChatMessage, ProviderConfig


class LLMError(RuntimeError):
    """Raised when an upstream LLM provider returns an error."""


class LLMProvider(ABC):
    """Abstract base class for streaming and non-streaming LLM platforms."""

    def __init__(self, config: ProviderConfig, client: httpx.AsyncClient) -> None:
        self.config = config
        self.client = client

    @abstractmethod
    def stream_chat(
        self,
        system_prompt: str,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.85,
        max_tokens: int = 900,
    ) -> AsyncIterator[str]:
        """Yield incremental text deltas from the model."""

    async def complete(
        self,
        system_prompt: str,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.4,
        max_tokens: int = 800,
    ) -> str:
        """Collect a full completion into a single string."""
        chunks: list[str] = []
        async for delta in self.stream_chat(
            system_prompt,
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
        ):
            chunks.append(delta)
        return "".join(chunks)


class ProviderRegistry:
    """Registry managing initialized multi-platform LLM providers."""

    def __init__(
        self,
        configs: dict[str, ProviderConfig],
        default_provider: str,
        memory_provider: str | None = None,
        timeout_seconds: float = 60.0,
    ) -> None:
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds, connect=15.0),
            follow_redirects=True,
        )
        self._providers: dict[str, LLMProvider] = {}
        self.default_provider = default_provider
        self.memory_provider = memory_provider or default_provider

        from bot.llm.anthropic import AnthropicProvider
        from bot.llm.gemini import GeminiProvider
        from bot.llm.openai_compat import OpenAICompatibleProvider

        for name, cfg in configs.items():
            if cfg.kind == "openai_compat":
                self._providers[name] = OpenAICompatibleProvider(cfg, self._client)
            elif cfg.kind == "anthropic":
                self._providers[name] = AnthropicProvider(cfg, self._client)
            elif cfg.kind == "gemini":
                self._providers[name] = GeminiProvider(cfg, self._client)
            else:
                raise ValueError(f"Unsupported provider kind: {cfg.kind}")

    def get(self, name: str | None = None) -> LLMProvider:
        """Return a configured provider by name, falling back to default."""
        target = (name or self.default_provider).lower()
        if target in self._providers:
            return self._providers[target]
        return self._providers[self.default_provider]

    def get_memory_provider(self) -> LLMProvider:
        """Return the provider configured for background memory tasks."""
        return self.get(self.memory_provider)

    def available_names(self) -> list[str]:
        """Return sorted list of configured provider names."""
        return sorted(self._providers)

    def describe_all(self) -> list[ProviderConfig]:
        """Return configs for all configured providers."""
        return [self._providers[name].config for name in self.available_names()]

    async def aclose(self) -> None:
        """Close the shared HTTP client."""
        await self._client.aclose()
