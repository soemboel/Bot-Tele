from __future__ import annotations

import logging
from telegram import Update
from telegram.constants import ChatType
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from bot.config import Settings
from bot.llm.base import LLMError, ProviderRegistry
from bot.models import NewMemoryCandidate, WorldState, utc_now_iso
from bot.roleplay.engine import RoleplayEngine
from bot.roleplay.presets import (
    WORLD_PRESETS,
    get_character_preset,
    get_world_preset,
    load_characters,
)
from bot.storage import SQLiteStorage
from bot.telegram_app.debouncer import MessageDebouncer
from bot.telegram_app.streamer import TelegramBubbleStreamer

logger = logging.getLogger(__name__)


class BotHandlers:
    """Telegram command and message handlers wired to the roleplay engine."""

    def __init__(
        self,
        settings: Settings,
        storage: SQLiteStorage,
        providers: ProviderRegistry,
        engine: RoleplayEngine,
        debouncer: MessageDebouncer,
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.providers = providers
        self.engine = engine
        self.debouncer = debouncer

    def _is_authorized(self, update: Update) -> bool:
        if not self.settings.allowed_user_ids:
            return True
        user = update.effective_user
        return user is not None and user.id in self.settings.allowed_user_ids

    async def _get_session_from_update(self, update: Update):
        chat = update.effective_chat
        user = update.effective_user
        assert chat is not None and user is not None
        display_name = user.first_name or user.username or "friend"
        return await self.engine.get_session(chat.id, user.id, display_name)

    async def cmd_start(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update) or not update.effective_message:
            return
        session = await self._get_session_from_update(update)
        char = get_character_preset(
            session.character_id, self.settings.characters_dir
        )
        await update.effective_message.reply_text(
            f"hey {session.user_name}, it's {char.name}.\n"
            f"world: {session.world.world_name}\n"
            f"provider: {session.provider_name} ({self.providers.get(session.provider_name).config.model})\n\n"
            "just text me normally — you can send a few messages in a row before i reply.\n"
            "use /help to see scenario, memory, mood, and provider commands."
        )

    async def cmd_help(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update) or not update.effective_message:
            return
        await update.effective_message.reply_text(
            "Commands:\n"
            "/status — mood, relationship, scene & active LLM\n"
            "/memory — view long-term memories & story summary\n"
            "/remember <fact> — save a long-term memory manually\n"
            "/world — view active world & presets\n"
            "/world <preset> — switch world preset\n"
            "/world set <description> — set custom world/scene\n"
            "/world generate <idea> — AI-generate a full world & opening scene\n"
            "/character — list or switch characters (/character <id>)\n"
            "/provider — list or switch AI platforms (/provider <name>)\n"
            "/reset — clear recent chat history (/reset all wipes memories too)"
        )

    async def cmd_status(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update) or not update.effective_message:
            return
        session = await self._get_session_from_update(update)
        char = get_character_preset(
            session.character_id, self.settings.characters_dir
        )
        provider_cfg = self.providers.get(session.provider_name).config
        r = session.relationship
        m = session.mood
        w = session.world
        await update.effective_message.reply_text(
            f"Character: {char.name} ({char.character_id})\n"
            f"AI Platform: {provider_cfg.name} ({provider_cfg.model})\n\n"
            f"Mood: {m.primary_mood} ({m.intensity}/10) | Energy: {m.energy}/100\n"
            f"Reason: {m.reason}\n\n"
            f"Relationship Stage: {r.stage}\n"
            f"Affection: {r.affection}/100 | Trust: {r.trust}/100 | Closeness: {r.closeness}/100\n"
            f"Notes: {r.notes}\n\n"
            f"World: {w.world_name}\n"
            f"Scene: {w.current_scene}\n"
            f"Turns: {session.turn_count}"
        )

    async def cmd_memory(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update) or not update.effective_message:
            return
        session = await self._get_session_from_update(update)
        memories = await self.storage.list_memories(session.chat_id, limit=20)
        summary = session.memory_summary.strip() or "(no consolidated summary yet)"
        if memories:
            mem_lines = "\n".join(
                f"• [{m.category} | {m.importance}/10] {m.content}" for m in memories
            )
        else:
            mem_lines = "(no saved memories yet)"
        await update.effective_message.reply_text(
            f"Story Summary:\n{summary}\n\nLong-Term Memories:\n{mem_lines}"
        )

    async def cmd_remember(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update) or not update.effective_message:
            return
        fact = " ".join(context.args or []).strip()
        if not fact:
            await update.effective_message.reply_text("Usage: /remember <fact to remember>")
            return
        session = await self._get_session_from_update(update)
        await self.storage.add_memories(
            session.chat_id,
            [NewMemoryCandidate(category="fact", content=fact, importance=8)],
        )
        await update.effective_message.reply_text(f"Remembered: {fact}")

    async def cmd_world(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update) or not update.effective_message:
            return
        session = await self._get_session_from_update(update)
        args = context.args or []

        if not args:
            presets = ", ".join(sorted(WORLD_PRESETS))
            w = session.world
            await update.effective_message.reply_text(
                f"Active World: {w.world_name}\n"
                f"Setting: {w.setting}\n"
                f"Lore: {w.lore}\n"
                f"Current Scene: {w.current_scene}\n\n"
                f"Available presets: {presets}\n"
                "Use /world <preset>, /world set <text>, or /world generate <idea>"
            )
            return

        sub = args[0].lower()
        if sub == "set":
            custom_text = " ".join(args[1:]).strip()
            if not custom_text:
                await update.effective_message.reply_text("Usage: /world set <description>")
                return
            session.world = WorldState(
                world_name="Custom Scenario",
                setting=custom_text,
                lore="Custom roleplay world defined by user.",
                current_scene=custom_text,
                updated_at=utc_now_iso(),
            )
            await self.storage.save_session(session)
            await update.effective_message.reply_text(
                f"Updated custom world & scene:\n{custom_text}"
            )
            return

        if sub == "generate":
            idea = " ".join(args[1:]).strip()
            if not idea:
                await update.effective_message.reply_text("Usage: /world generate <short idea>")
                return
            status_msg = await update.effective_message.reply_text("Creating world...")
            try:
                world = await self.engine.generate_world(session.chat_id, idea)
                session.world = world
                await self.storage.save_session(session)
                await status_msg.edit_text(
                    f"World Created: {world.world_name}\n\n"
                    f"Setting: {world.setting}\n"
                    f"Lore: {world.lore}\n"
                    f"Opening Scene: {world.current_scene}"
                )
            except Exception as exc:
                logger.exception("World generation failed")
                await status_msg.edit_text(f"Failed to generate world: {exc}")
            return

        if sub in WORLD_PRESETS:
            session.world = get_world_preset(sub)
            await self.storage.save_session(session)
            await update.effective_message.reply_text(
                f"Switched world to {session.world.world_name}.\n"
                f"Scene: {session.world.current_scene}"
            )
            return

        presets = ", ".join(sorted(WORLD_PRESETS))
        await update.effective_message.reply_text(
            f"Unknown preset '{sub}'. Available: {presets}"
        )

    async def cmd_character(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update) or not update.effective_message:
            return
        session = await self._get_session_from_update(update)
        characters = load_characters(self.settings.characters_dir)
        args = context.args or []
        if not args:
            names = ", ".join(
                f"{cid} ({c.name})" for cid, c in sorted(characters.items())
            )
            await update.effective_message.reply_text(
                f"Current character: {session.character_id}\n"
                f"Available characters: {names}\n"
                "Switch with: /character <id>"
            )
            return

        target = args[0].strip().lower()
        if target not in characters:
            await update.effective_message.reply_text(
                f"Unknown character '{target}'. Options: {', '.join(sorted(characters))}"
            )
            return

        session.character_id = target
        await self.storage.save_session(session)
        char = characters[target]
        await update.effective_message.reply_text(
            f"Switched character to {char.name}.\nStyle: {char.typing_style}"
        )

    async def cmd_provider(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update) or not update.effective_message:
            return
        session = await self._get_session_from_update(update)
        args = context.args or []

        if not args:
            lines = []
            for cfg in self.providers.describe_all():
                marker = " (active)" if cfg.name == session.provider_name else ""
                lines.append(f"• {cfg.name}{marker} — {cfg.model}")
            await update.effective_message.reply_text(
                "Configured AI Platforms:\n"
                + "\n".join(lines)
                + "\n\nSwitch with: /provider <name>"
            )
            return

        target = args[0].strip().lower()
        if target not in self.providers.available_names():
            await update.effective_message.reply_text(
                f"Provider '{target}' is not configured. Available: "
                f"{', '.join(self.providers.available_names())}"
            )
            return

        session.provider_name = target
        await self.storage.save_session(session)
        cfg = self.providers.get(target).config
        await update.effective_message.reply_text(
            f"Switched AI platform to {cfg.name} ({cfg.model})."
        )

    async def cmd_reset(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update) or not update.effective_message:
            return
        session = await self._get_session_from_update(update)
        wipe_all = bool(context.args and context.args[0].lower() == "all")
        await self.storage.clear_history(session.chat_id, clear_memories=wipe_all)
        if wipe_all:
            await update.effective_message.reply_text(
                "Cleared chat history and long-term memories."
            )
        else:
            await update.effective_message.reply_text(
                "Cleared recent chat history (long-term memories kept). Use /reset all to wipe memories too."
            )

    async def on_text_message(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        if not self._is_authorized(update):
            return
        msg = update.effective_message
        chat = update.effective_chat
        user = update.effective_user
        if msg is None or chat is None or user is None or not msg.text:
            return

        user_name = user.first_name or user.username or "friend"
        is_private = chat.type == ChatType.PRIVATE

        async def flush_turn(
            target_chat_id: int,
            target_user_id: int,
            target_user_name: str,
            batched_messages: list[str],
        ) -> None:
            streamer = TelegramBubbleStreamer(
                context.bot,
                target_chat_id,
                is_private_chat=is_private,
                stream_mode=self.settings.stream_mode,
                edit_interval_sec=self.settings.stream_edit_interval_sec,
                typing_pause_min_sec=self.settings.typing_pause_min_sec,
                typing_pause_max_sec=self.settings.typing_pause_max_sec,
            )
            try:
                events = self.engine.stream_turn(
                    chat_id=target_chat_id,
                    user_id=target_user_id,
                    user_name=target_user_name,
                    user_messages=batched_messages,
                )
                sent = await streamer.stream_events(events)
                if sent == 0:
                    await context.bot.send_message(
                        chat_id=target_chat_id, text="..."
                    )
            except LLMError as exc:
                logger.error("LLM error for chat_id=%s: %s", target_chat_id, exc)
                await context.bot.send_message(
                    chat_id=target_chat_id,
                    text=f"[provider error: {exc}]\ntry /provider to switch platforms.",
                )
            except Exception as exc:
                logger.exception("Unexpected error during chat turn")
                await context.bot.send_message(
                    chat_id=target_chat_id,
                    text=f"[unexpected error: {exc}]",
                )

        await self.debouncer.enqueue(
            chat_id=chat.id,
            user_id=user.id,
            user_name=user_name,
            text=msg.text,
            on_flush=flush_turn,
        )

    def register(self, app: Application) -> None:
        """Register all command and text message handlers on the Telegram application."""
        app.add_handler(CommandHandler("start", self.cmd_start))
        app.add_handler(CommandHandler("help", self.cmd_help))
        app.add_handler(CommandHandler("status", self.cmd_status))
        app.add_handler(CommandHandler("memory", self.cmd_memory))
        app.add_handler(CommandHandler("remember", self.cmd_remember))
        app.add_handler(CommandHandler("world", self.cmd_world))
        app.add_handler(CommandHandler("character", self.cmd_character))
        app.add_handler(CommandHandler("provider", self.cmd_provider))
        app.add_handler(CommandHandler("reset", self.cmd_reset))
        app.add_handler(
            MessageHandler(filters.TEXT & ~filters.COMMAND, self.on_text_message)
        )
