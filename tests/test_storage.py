from __future__ import annotations

from pathlib import Path

from bot.models import ChatMessage, NewMemoryCandidate
from bot.roleplay.presets import get_world_preset
from bot.storage import SQLiteStorage


async def test_storage_session_memories_and_history(tmp_path: Path) -> None:
    db_path = tmp_path / "test_bot.db"
    storage = SQLiteStorage(db_path)
    await storage.init()

    try:
        session = await storage.get_or_create_session(
            chat_id=42,
            user_id=7,
            user_name="Sam",
            default_character="mia",
            default_world=get_world_preset("late_night_texting"),
            default_provider="deepseek",
        )
        assert session.chat_id == 42
        assert session.provider_name == "deepseek"
        assert session.relationship.stage == "acquaintance"

        await storage.add_memories(
            42,
            [
                NewMemoryCandidate(category="preference", content="Sam loves matcha lattes", importance=7),
                NewMemoryCandidate(category="preference", content="sam loves matcha lattes", importance=9),
                NewMemoryCandidate(category="event", content="Sam adopted a stray cat named Mochi", importance=8),
            ],
        )

        # Deduplicated to 2 memories, with updated higher importance (9)
        all_mems = await storage.list_memories(42)
        assert len(all_mems) == 2
        matcha = next(m for m in all_mems if "matcha" in m.content.lower())
        assert matcha.importance == 9

        # Querying about cat should rank Mochi high
        recalled = await storage.get_relevant_memories(42, "how is my cat doing?", limit=1)
        assert len(recalled) == 1
        assert "Mochi" in recalled[0].content

        await storage.append_message(42, ChatMessage(role="user", content="hey mia"))
        await storage.append_message(42, ChatMessage(role="assistant", content="hey sam"))
        recent = await storage.get_recent_messages(42, limit=10)
        assert [m.content for m in recent] == ["hey mia", "hey sam"]

        await storage.clear_history(42, clear_memories=False)
        assert await storage.get_recent_messages(42, limit=10) == []
        assert len(await storage.list_memories(42)) == 2
    finally:
        await storage.close()
