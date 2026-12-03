from __future__ import annotations

import pytest

from bot.config import Settings
from main import build_application


def test_settings_loads_multi_provider_config(monkeypatch) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:test-token")
    monkeypatch.setenv("MAIN_PROVIDER", "deepseek")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds-test")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-oai-test")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-test")
    monkeypatch.setenv("OLLAMA_ENABLED", "true")

    settings = Settings.from_env(env_file="nonexistent.env")

    assert settings.main_provider == "deepseek"
    assert set(settings.providers) == {
        "deepseek",
        "openai",
        "openrouter",
        "nvidia",
        "anthropic",
        "gemini",
        "ollama",
    }
    assert settings.providers["nvidia"].model == "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
    assert settings.providers["nvidia"].base_url == "https://integrate.api.nvidia.com/v1"
    assert settings.providers["deepseek"].kind == "openai_compat"
    assert settings.providers["anthropic"].kind == "anthropic"
    assert settings.providers["gemini"].kind == "gemini"


def test_build_application_registers_handlers(monkeypatch) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123456:ABC-DEF1234ghIkl-zyx57W2v1u123ew11")
    monkeypatch.setenv("MAIN_PROVIDER", "deepseek")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds-test")

    settings = Settings.from_env(env_file="nonexistent.env")
    app = build_application(settings)

    assert len(app.handlers[0]) == 10


def test_placeholder_telegram_token_raises_clear_error(monkeypatch) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "your_telegram_bot_token_here")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds-test")

    with pytest.raises(ValueError, match="placeholder"):
        Settings.from_env(env_file="nonexistent.env")
