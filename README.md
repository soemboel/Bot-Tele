# Human-Like Roleplay Telegram Bot (Multi-Platform LLM + DeepSeek)

An asynchronous Python Telegram roleplay bot built for natural, human-style texting with **DeepSeek** as the primary roleplay model and seamless multi-platform switching across **OpenAI, OpenRouter, Groq, Anthropic Claude, Google Gemini, Ollama, and custom OpenAI-compatible APIs**.

## Features

- **Human-like Multi-Message Detection (`bot/telegram_app/debouncer.py`)**:
  Wait-debounces rapid consecutive messages (`hey mia` -> `i feel sad`) into a single natural turn instead of replying mechanically message-by-message.
- **Multi-Bubble Natural Replies & Real-Time Streaming (`bot/telegram_app/streamer.py`)**:
  Streams AI tokens live using Telegram's native `sendMessageDraft` (with automatic `edit_message_text` fallback) and splits responses into realistic separate chat bubbles with typing indicators and natural pauses.
- **Long-Term Character Memory (`bot/storage.py`, `bot/roleplay/engine.py`)**:
  Persists facts, preferences, events, promises, and rolling narrative summaries in SQLite, recalling relevant memories per conversation turn.
- **Scenario & World Creation (`bot/roleplay/presets.py`, `/world`)**:
  Includes built-in scenarios (`late_night_texting`, `rainy_cafe`, `cyberpunk_alley`, `fantasy_tavern`), custom `/world set`, and AI-powered `/world generate <idea>`.
- **Relationship Tracking**:
  Tracks `affection`, `trust`, `closeness`, `stage` (`stranger` → `acquaintance` → `friend` → `close_friend` → `confidant`), and dynamic notes.
- **Character Emotions & Mood**:
  Tracks `primary_mood`, `intensity`, `energy`, and `reason` across turns, dynamically shaping tone and texting cadence.
- **Multi-Platform LLM Routing (`bot/llm/`)**:
  DeepSeek (`deepseek-chat`) by default for main roleplay, with runtime switching via `/provider <name>` and optional separate `MEMORY_PROVIDER`.

## Setup

1. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. Configure environment variables:
   ```powershell
   Copy-Item .env.example .env
   ```
   Edit `.env` and add your `TELEGRAM_BOT_TOKEN` and `DEEPSEEK_API_KEY` (plus any additional platforms you want to switch between).

3. Run the bot:
   ```powershell
   python main.py
   ```

## Telegram Commands

- `/start` — Greet & show active world/platform
- `/status` — Inspect current mood, relationship stats, world scene, and AI provider
- `/memory` — View long-term memories and story summary
- `/remember <fact>` — Manually save a long-term memory
- `/world` — View current world & presets (`/world <preset>`, `/world set <text>`, `/world generate <idea>`)
- `/character` — View/switch character presets (`mia`, `ren`)
- `/provider` — List/switch configured AI platforms (`deepseek`, `openai`, `openrouter`, `groq`, `nvidia`, `anthropic`, `gemini`, `ollama`, `custom`)
- `/reset` — Clear short-term message history (`/reset all` wipes memories too)
