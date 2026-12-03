from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

from bot.models import ProviderConfig


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int_set(value: str | None) -> frozenset[int]:
    if not value or not value.strip():
        return frozenset()
    result: set[int] = set()
    for part in value.split(","):
        cleaned = part.strip()
        if cleaned:
            result.add(int(cleaned))
    return frozenset(result)


@dataclass(frozen=True, slots=True)
class Settings:
    """Application configuration loaded from environment variables."""

    telegram_bot_token: str
    allowed_user_ids: frozenset[int]
    main_provider: str
    memory_provider: str
    providers: dict[str, ProviderConfig] = field(default_factory=dict)

    telegram_bootstrap_retries: int = 5
    telegram_connect_timeout: float = 20.0
    telegram_read_timeout: float = 20.0
    telegram_write_timeout: float = 20.0
    telegram_proxy: str | None = None

    default_character: str = "mia"
    default_world: str = "late_night_texting"
    characters_dir: Path = Path("characters")

    debounce_seconds: float = 2.2
    incomplete_grace_seconds: float = 1.2

    stream_mode: str = "auto"  # auto | draft | edit
    stream_edit_interval_sec: float = 0.55
    typing_pause_min_sec: float = 0.5
    typing_pause_max_sec: float = 1.3

    database_path: Path = Path("data/bot.db")
    max_history_messages: int = 24
    consolidate_every_n_turns: int = 10
    log_level: str = "INFO"

    @classmethod
    def from_env(cls, env_file: str | Path | None = None) -> Settings:
        """Load settings from `.env` (if present) and process environment."""
        if env_file is not None:
            load_dotenv(env_file, override=False)
        else:
            load_dotenv(override=False)

        telegram_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        if not telegram_token or telegram_token == "your_telegram_bot_token_here":
            raise ValueError(
                "TELEGRAM_BOT_TOKEN is missing or still set to the placeholder "
                "'your_telegram_bot_token_here' in .env. Set your real BotFather token."
            )
        if ":" not in telegram_token:
            raise ValueError(
                "TELEGRAM_BOT_TOKEN looks invalid (expected '<bot_id>:<secret>')."
            )

        providers = cls._load_providers()
        if not providers:
            raise ValueError(
                "No LLM providers configured. Provide at least DEEPSEEK_API_KEY "
                "or another supported provider API key."
            )

        main_provider = os.getenv("MAIN_PROVIDER", "deepseek").strip().lower()
        if main_provider not in providers:
            available = ", ".join(sorted(providers))
            raise ValueError(
                f"MAIN_PROVIDER='{main_provider}' is not configured. "
                f"Available configured providers: {available}"
            )

        memory_provider = os.getenv("MEMORY_PROVIDER", "").strip().lower() or main_provider
        if memory_provider not in providers:
            memory_provider = main_provider

        stream_mode = os.getenv("STREAM_MODE", "auto").strip().lower()
        if stream_mode not in {"auto", "draft", "edit"}:
            stream_mode = "auto"

        return cls(
            telegram_bot_token=telegram_token,
            allowed_user_ids=_parse_int_set(os.getenv("ALLOWED_USER_IDS")),
            main_provider=main_provider,
            memory_provider=memory_provider,
            providers=providers,
            telegram_bootstrap_retries=int(os.getenv("TELEGRAM_BOOTSTRAP_RETRIES", "5")),
            telegram_connect_timeout=float(os.getenv("TELEGRAM_CONNECT_TIMEOUT", "20.0")),
            telegram_read_timeout=float(os.getenv("TELEGRAM_READ_TIMEOUT", "20.0")),
            telegram_write_timeout=float(os.getenv("TELEGRAM_WRITE_TIMEOUT", "20.0")),
            telegram_proxy=os.getenv("TELEGRAM_PROXY", "").strip() or None,
            default_character=os.getenv("DEFAULT_CHARACTER", "mia").strip().lower() or "mia",
            default_world=os.getenv("DEFAULT_WORLD", "late_night_texting").strip().lower()
            or "late_night_texting",
            characters_dir=Path(os.getenv("CHARACTERS_DIR", "characters")),
            debounce_seconds=float(os.getenv("DEBOUNCE_SECONDS", "2.2")),
            incomplete_grace_seconds=float(os.getenv("INCOMPLETE_GRACE_SECONDS", "1.2")),
            stream_mode=stream_mode,
            stream_edit_interval_sec=float(os.getenv("STREAM_EDIT_INTERVAL_SEC", "0.55")),
            typing_pause_min_sec=float(os.getenv("TYPING_PAUSE_MIN_SEC", "0.5")),
            typing_pause_max_sec=float(os.getenv("TYPING_PAUSE_MAX_SEC", "1.3")),
            database_path=Path(os.getenv("DATABASE_PATH", "data/bot.db")),
            max_history_messages=int(os.getenv("MAX_HISTORY_MESSAGES", "24")),
            consolidate_every_n_turns=int(os.getenv("CONSOLIDATE_EVERY_N_TURNS", "10")),
            log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper(),
        )

    @staticmethod
    def _load_providers() -> dict[str, ProviderConfig]:
        providers: dict[str, ProviderConfig] = {}

        def add_openai_compat(
            name: str,
            key_env: str,
            url_env: str,
            default_url: str,
            model_env: str,
            default_model: str,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            api_key = os.getenv(key_env, "").strip()
            if not api_key:
                return
            providers[name] = ProviderConfig(
                name=name,
                kind="openai_compat",
                api_key=api_key,
                base_url=os.getenv(url_env, default_url).strip().rstrip("/"),
                model=os.getenv(model_env, default_model).strip(),
                extra_headers=extra_headers or {},
            )

        add_openai_compat(
            name="deepseek",
            key_env="DEEPSEEK_API_KEY",
            url_env="DEEPSEEK_BASE_URL",
            default_url="https://api.deepseek.com/v1",
            model_env="DEEPSEEK_MODEL",
            default_model="deepseek-chat",
        )
        add_openai_compat(
            name="openai",
            key_env="OPENAI_API_KEY",
            url_env="OPENAI_BASE_URL",
            default_url="https://api.openai.com/v1",
            model_env="OPENAI_MODEL",
            default_model="gpt-4o-mini",
        )
        add_openai_compat(
            name="openrouter",
            key_env="OPENROUTER_API_KEY",
            url_env="OPENROUTER_BASE_URL",
            default_url="https://openrouter.ai/api/v1",
            model_env="OPENROUTER_MODEL",
            default_model="deepseek/deepseek-chat",
            extra_headers={"X-Title": "Humanlike-Roleplay-Telegram-Bot"},
        )
        add_openai_compat(
            name="groq",
            key_env="GROQ_API_KEY",
            url_env="GROQ_BASE_URL",
            default_url="https://api.groq.com/openai/v1",
            model_env="GROQ_MODEL",
            default_model="llama-3.3-70b-versatile",
        )
        add_openai_compat(
            name="nvidia",
            key_env="NVIDIA_API_KEY",
            url_env="NVIDIA_BASE_URL",
            default_url="https://integrate.api.nvidia.com/v1",
            model_env="NVIDIA_MODEL",
            default_model="nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
        )
        add_openai_compat(
            name="custom",
            key_env="CUSTOM_API_KEY",
            url_env="CUSTOM_BASE_URL",
            default_url="",
            model_env="CUSTOM_MODEL",
            default_model="default",
        )

        if anthropic_key := os.getenv("ANTHROPIC_API_KEY", "").strip():
            providers["anthropic"] = ProviderConfig(
                name="anthropic",
                kind="anthropic",
                api_key=anthropic_key,
                base_url=os.getenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1")
                .strip()
                .rstrip("/"),
                model=os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-latest").strip(),
            )

        if gemini_key := os.getenv("GEMINI_API_KEY", "").strip():
            providers["gemini"] = ProviderConfig(
                name="gemini",
                kind="gemini",
                api_key=gemini_key,
                base_url=os.getenv(
                    "GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta"
                )
                .strip()
                .rstrip("/"),
                model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip(),
            )

        if _parse_bool(os.getenv("OLLAMA_ENABLED"), default=False):
            providers["ollama"] = ProviderConfig(
                name="ollama",
                kind="openai_compat",
                api_key="ollama",
                base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
                .strip()
                .rstrip("/"),
                model=os.getenv("OLLAMA_MODEL", "llama3.1").strip(),
            )

        # Drop custom if base_url wasn't set
        if "custom" in providers and not providers["custom"].base_url:
            providers.pop("custom")

        return providers
