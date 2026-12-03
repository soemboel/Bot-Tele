from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx

from bot.config import Settings
from bot.llm.base import LLMProvider, ProviderRegistry
from bot.models import ChatMessage, ProviderConfig
from bot.roleplay.engine import RoleplayEngine
from bot.roleplay.state_parser import BubbleComplete, BubbleDelta
from bot.storage import SQLiteStorage
from bot.telegram_app.streamer import TelegramBubbleStreamer


class _FakeProvider(LLMProvider):
    def __init__(self, chunks: list[str]) -> None:
        super().__init__(
            ProviderConfig(
                name="deepseek",
                kind="openai_compat",
                api_key="test",
                base_url="https://api.deepseek.com/v1",
                model="deepseek-chat",
            ),
            httpx.AsyncClient(),
        )
        self._chunks = chunks

    async def stream_chat(
        self,
        system_prompt: str,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.85,
        max_tokens: int = 900,
    ) -> AsyncIterator[str]:
        for ch in self._chunks:
            yield ch


async def test_engine_stream_turn_updates_mood_relationship_and_memory(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "engine.db"
    storage = SQLiteStorage(db_path)
    await storage.init()

    settings = Settings(
        telegram_bot_token="123:abc",
        allowed_user_ids=frozenset(),
        main_provider="deepseek",
        memory_provider="deepseek",
        providers={
            "deepseek": ProviderConfig(
                name="deepseek",
                kind="openai_compat",
                api_key="test",
                base_url="https://api.deepseek.com/v1",
                model="deepseek-chat",
            )
        },
        database_path=db_path,
    )
    registry = ProviderRegistry(settings.providers, default_provider="deepseek")
    fake = _FakeProvider(
        [
            "im sorry ",
            "to hear that||\n",
            "can u tell me plss?",
            '<state>{"mood":"concerned","mood_intensity":8,"energy_delta":-2,'
            '"mood_reason":"worried about user","affection_delta":2,"trust_delta":2,'
            '"closeness_delta":3,"relationship_note":"opening up about feelings",'
            '"scene_update":"sitting up attentively by the phone",'
            '"new_memories":[{"category":"feeling","content":"felt sad today","importance":7}]}</state>',
        ]
    )
    registry._providers["deepseek"] = fake

    engine = RoleplayEngine(settings=settings, storage=storage, providers=registry)
    try:
        events = []
        async for ev in engine.stream_turn(
            chat_id=99,
            user_id=5,
            user_name="Leo",
            user_messages=["hey mia", "i feel sad"],
        ):
            events.append(ev)

        completed = [e.full_text for e in events if isinstance(e, BubbleComplete)]
        assert completed == ["im sorry to hear that", "can u tell me plss?"]

        session = await engine.get_session(99, 5, "Leo")
        assert session.mood.primary_mood == "concerned"
        assert session.mood.intensity == 8
        assert session.mood.energy == 73
        assert session.relationship.affection == 32
        assert session.relationship.trust == 32
        assert session.relationship.closeness == 28
        assert session.world.current_scene == "sitting up attentively by the phone"

        mems = await storage.list_memories(99)
        assert len(mems) == 1
        assert mems[0].content == "felt sad today"

        history = await storage.get_recent_messages(99)
        assert len(history) == 2
        assert history[0].content == "hey mia\ni feel sad"
        assert history[1].content == "im sorry to hear that\ncan u tell me plss?"
    finally:
        await engine.shutdown()
        await registry.aclose()
        await fake.client.aclose()
        await storage.close()


async def test_telegram_streamer_sends_multiple_bubbles() -> None:
    bot = MagicMock()
    bot.send_chat_action = AsyncMock()
    bot.send_message_draft = AsyncMock()
    bot.send_message = AsyncMock()

    streamer = TelegramBubbleStreamer(
        bot,
        chat_id=12345,
        is_private_chat=True,
        stream_mode="draft",
        edit_interval_sec=0.0,
        typing_pause_min_sec=0.01,
        typing_pause_max_sec=0.02,
    )

    async def fake_events():
        yield BubbleDelta(0, "im sorry ")
        yield BubbleDelta(0, "to hear that")
        yield BubbleComplete(0, "im sorry to hear that")
        yield BubbleDelta(1, "can u tell me plss?")
        yield BubbleComplete(1, "can u tell me plss?")

    sent = await streamer.stream_events(fake_events())
    assert sent == 2
    assert bot.send_message.await_count == 2
    sent_texts = [call.kwargs["text"] for call in bot.send_message.await_args_list]
    assert sent_texts == ["im sorry to hear that", "can u tell me plss?"]
