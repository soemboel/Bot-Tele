from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import AsyncIterator

from bot.config import Settings
from bot.llm.base import ProviderRegistry
from bot.models import (
    ChatMessage,
    ChatSessionState,
    NewMemoryCandidate,
    TurnStateDelta,
    WorldState,
    utc_now_iso,
)
from bot.roleplay.presets import get_character_preset, get_world_preset
from bot.roleplay.prompt_builder import build_system_prompt
from bot.roleplay.state_parser import StreamEvent, StreamingRoleplayParser
from bot.storage import SQLiteStorage

logger = logging.getLogger(__name__)


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def format_user_batch(messages: list[str]) -> str:
    """Combine consecutive user messages from one burst into a clean turn."""
    cleaned = [m.strip() for m in messages if m.strip()]
    if len(cleaned) <= 1:
        return cleaned[0] if cleaned else ""
    return "\n".join(cleaned)


class RoleplayEngine:
    """Coordinates memory, mood, relationship, scenario state, and streaming LLM turns."""

    def __init__(
        self,
        settings: Settings,
        storage: SQLiteStorage,
        providers: ProviderRegistry,
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.providers = providers
        self._background_tasks: set[asyncio.Task[None]] = set()

    async def get_session(
        self, chat_id: int, user_id: int, user_name: str
    ) -> ChatSessionState:
        return await self.storage.get_or_create_session(
            chat_id=chat_id,
            user_id=user_id,
            user_name=user_name or "friend",
            default_character=self.settings.default_character,
            default_world=get_world_preset(self.settings.default_world),
            default_provider=self.settings.main_provider,
        )

    async def stream_turn(
        self,
        *,
        chat_id: int,
        user_id: int,
        user_name: str,
        user_messages: list[str],
    ) -> AsyncIterator[StreamEvent]:
        """Process a user message burst and stream character bubble events."""
        combined_input = format_user_batch(user_messages)
        if not combined_input:
            return

        session = await self.get_session(chat_id, user_id, user_name)
        character = get_character_preset(
            session.character_id, self.settings.characters_dir
        )

        recent_messages = await self.storage.get_recent_messages(
            chat_id, limit=self.settings.max_history_messages
        )
        memories = await self.storage.get_relevant_memories(
            chat_id, query_text=combined_input, limit=12
        )

        system_prompt = build_system_prompt(session, character, memories)
        turn_messages = [*recent_messages, ChatMessage(role="user", content=combined_input)]

        provider = self.providers.get(session.provider_name)
        parser = StreamingRoleplayParser()

        async for chunk in provider.stream_chat(
            system_prompt,
            turn_messages,
            temperature=0.88,
            max_tokens=900,
        ):
            for event in parser.feed(chunk):
                yield event

        tail_events, parsed = parser.finish()
        for event in tail_events:
            yield event

        # Persist user message and assistant reply after successful stream
        await self.storage.append_message(
            chat_id, ChatMessage(role="user", content=combined_input)
        )
        reply_text = "\n".join(parsed.bubbles).strip()
        if reply_text:
            await self.storage.append_message(
                chat_id, ChatMessage(role="assistant", content=reply_text)
            )

        await self._apply_state_delta(session, parsed.state_delta)

        if (
            session.turn_count > 0
            and session.turn_count % self.settings.consolidate_every_n_turns == 0
        ):
            self._schedule_consolidation(chat_id)

    async def _apply_state_delta(
        self, session: ChatSessionState, delta: TurnStateDelta
    ) -> None:
        now = utc_now_iso()

        if delta.mood:
            session.mood.primary_mood = delta.mood
        if delta.mood_intensity is not None:
            session.mood.intensity = _clamp(delta.mood_intensity, 1, 10)
        session.mood.energy = _clamp(session.mood.energy + delta.energy_delta, 5, 100)
        if delta.mood_reason:
            session.mood.reason = delta.mood_reason
        session.mood.updated_at = now

        rel = session.relationship
        rel.affection = _clamp(rel.affection + delta.affection_delta, 0, 100)
        rel.trust = _clamp(rel.trust + delta.trust_delta, 0, 100)
        rel.closeness = _clamp(rel.closeness + delta.closeness_delta, 0, 100)
        rel.interaction_count += 1
        rel.stage = rel.compute_stage()
        if delta.relationship_note:
            rel.notes = delta.relationship_note
        rel.updated_at = now

        if delta.scene_update:
            session.world.current_scene = delta.scene_update
            session.world.updated_at = now

        session.turn_count += 1
        session.last_user_message_at = now

        await self.storage.save_session(session)
        if delta.new_memories:
            await self.storage.add_memories(session.chat_id, delta.new_memories)

    def _schedule_consolidation(self, chat_id: int) -> None:
        task = asyncio.create_task(self._consolidate_memories(chat_id))
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def _consolidate_memories(self, chat_id: int) -> None:
        """Summarize older history beyond the sliding window into long-term memory."""
        try:
            older = await self.storage.get_older_messages(
                chat_id, keep_latest=self.settings.max_history_messages
            )
            if len(older) < 6:
                return

            session = await self.storage.get_or_create_session(
                chat_id=chat_id,
                user_id=0,
                user_name="friend",
                default_character=self.settings.default_character,
                default_world=get_world_preset(self.settings.default_world),
                default_provider=self.settings.main_provider,
            )

            transcript = "\n".join(
                f"{'User' if m.role == 'user' else session.character_id.title()}: {m.content}"
                for _, m in older
            )
            prompt = (
                "Update the long-term roleplay story summary and extract enduring memories.\n"
                "Return ONLY valid JSON with keys:\n"
                '- "summary": concise updated narrative summary (max 120 words)\n'
                '- "memories": list of {"category":"fact|preference|event|promise|feeling","content":"...","importance":1-10}\n\n'
                f"Previous summary:\n{session.memory_summary or '(none)'}\n\n"
                f"Older conversation lines to fold in:\n{transcript}"
            )
            mem_provider = self.providers.get_memory_provider()
            raw = await mem_provider.complete(
                "You are a precise memory-consolidation engine. Output JSON only.",
                [ChatMessage(role="user", content=prompt)],
                temperature=0.2,
                max_tokens=500,
            )
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
            data = json.loads(cleaned)

            if isinstance(data.get("summary"), str) and data["summary"].strip():
                session.memory_summary = data["summary"].strip()
                await self.storage.save_session(session)

            raw_mems = data.get("memories") or []
            candidates: list[NewMemoryCandidate] = []
            for item in raw_mems[:6]:
                if isinstance(item, dict) and str(item.get("content", "")).strip():
                    candidates.append(
                        NewMemoryCandidate(
                            category=str(item.get("category", "fact")).strip().lower(),
                            content=str(item["content"]).strip(),
                            importance=int(item.get("importance", 6)),
                        )
                    )
            if candidates:
                await self.storage.add_memories(chat_id, candidates)

            max_id = older[-1][0]
            await self.storage.delete_messages_up_to(chat_id, max_id)
        except Exception:
            logger.exception("Memory consolidation failed for chat_id=%s", chat_id)

    async def generate_world(self, chat_id: int, idea: str) -> WorldState:
        """Generate a custom scenario/world from a short user idea."""
        provider = self.providers.get_memory_provider()
        prompt = (
            "Create an immersive roleplay world & opening scene from this idea.\n"
            "Return ONLY valid JSON with keys: world_name, setting, lore, current_scene.\n"
            f"Idea: {idea}"
        )
        raw = await provider.complete(
            "You are a concise worldbuilder. Output valid JSON only.",
            [ChatMessage(role="user", content=prompt)],
            temperature=0.7,
            max_tokens=450,
        )
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
        data = json.loads(cleaned)
        return WorldState(
            world_name=str(data.get("world_name") or "Custom World").strip(),
            setting=str(data.get("setting") or idea).strip(),
            lore=str(data.get("lore") or "").strip(),
            current_scene=str(data.get("current_scene") or "").strip(),
        )

    async def shutdown(self) -> None:
        if self._background_tasks:
            await asyncio.gather(*self._background_tasks, return_exceptions=True)
