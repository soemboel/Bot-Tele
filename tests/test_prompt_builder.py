from __future__ import annotations

from pathlib import Path

from bot.models import ChatSessionState, MemoryItem, MoodState, RelationshipState
from bot.roleplay.presets import (
    get_character_preset,
    get_world_preset,
    load_characters,
    parse_character_markdown,
)
from bot.roleplay.prompt_builder import build_system_prompt


def test_prompt_builder_includes_all_roleplay_layers() -> None:
    session = ChatSessionState(
        chat_id=1,
        user_id=1,
        user_name="Nadia",
        character_id="mia",
        provider_name="deepseek",
        world=get_world_preset("rainy_cafe"),
        mood=MoodState(primary_mood="soft", intensity=7, energy=65, reason="cozy rain outside"),
        relationship=RelationshipState(
            affection=68, trust=72, closeness=70, stage="close_friend", notes="easy banter"
        ),
        memory_summary="Met at the cafe last week during a storm.",
    )
    memories = [MemoryItem(memory_id=1, category="preference", content="drinks oat flat white", importance=8)]

    prompt = build_system_prompt(session, get_character_preset("mia"), memories)

    assert "Mia" in prompt
    assert "Nadia" in prompt
    assert "Corner Cafe in the Rain" in prompt
    assert "soft (intensity 7/10)" in prompt
    assert "close_friend" in prompt
    assert "drinks oat flat white" in prompt
    assert "Met at the cafe last week" in prompt
    assert "<state>" in prompt


def test_character_loaded_from_markdown_files(tmp_path: Path) -> None:
    mia = get_character_preset("mia", Path("characters"))
    assert mia.name == "Mia"
    assert "illustrator" in mia.backstory
    assert "Stay emotionally present." in mia.extra_prompt
    assert len(mia.example_lines) == 3

    custom_md = tmp_path / "LUNA.md"
    custom_md.write_text("# Luna\n\nA mysterious stargazer who speaks softly.", encoding="utf-8")
    parsed = parse_character_markdown(custom_md)
    assert parsed.character_id == "luna"
    assert parsed.name == "Luna"
    assert "stargazer" in parsed.extra_prompt

    all_chars = load_characters(tmp_path)
    assert "luna" in all_chars
