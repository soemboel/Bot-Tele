from __future__ import annotations

from bot.roleplay.state_parser import (
    BubbleComplete,
    BubbleDelta,
    StreamingRoleplayParser,
)


def test_streaming_multi_bubble_and_hidden_state() -> None:
    parser = StreamingRoleplayParser()
    chunks = [
        "im sorry ",
        "to hear that",
        " |",
        "|\ncan u ",
        "tell me plss?\n<sta",
        'te>{"mood":"concerned","mood_intensity":7,"affection_delta":2,',
        '"trust_delta":1,"new_memories":[{"category":"feeling","content":"user felt sad today","importance":7}]}</state>',
    ]

    events = []
    for chunk in chunks:
        events.extend(parser.feed(chunk))
    tail_events, result = parser.finish()
    events.extend(tail_events)

    assert result.bubbles == ["im sorry to hear that", "can u tell me plss?"]
    assert result.state_delta.mood == "concerned"
    assert result.state_delta.mood_intensity == 7
    assert result.state_delta.affection_delta == 2
    assert result.state_delta.trust_delta == 1
    assert len(result.state_delta.new_memories) == 1
    assert result.state_delta.new_memories[0].content == "user felt sad today"

    # Ensure <state> never leaked into any streamed BubbleDelta
    streamed_text = "".join(e.text for e in events if isinstance(e, BubbleDelta))
    assert "<state" not in streamed_text
    assert "concerned" not in streamed_text

    completed = [e for e in events if isinstance(e, BubbleComplete)]
    assert [c.full_text for c in completed] == [
        "im sorry to hear that",
        "can u tell me plss?",
    ]


def test_trailing_heart_and_single_pipe_not_swallowed() -> None:
    parser = StreamingRoleplayParser()
    events = []
    for ch in ["i care abt u <", "3 |", " always"]:
        events.extend(parser.feed(ch))
    tail, result = parser.finish()
    events.extend(tail)

    assert result.bubbles == ["i care abt u <3 | always"]


def test_malformed_state_json_is_handled_gracefully() -> None:
    parser = StreamingRoleplayParser()
    parser.feed("hey there\n<state>{bad json</state>")
    _, result = parser.finish()

    assert result.bubbles == ["hey there"]
    assert result.state_delta.affection_delta == 0
    assert result.state_delta.new_memories == []


def test_deltas_are_clamped() -> None:
    parser = StreamingRoleplayParser()
    parser.feed('yay\n<state>{"affection_delta":99,"trust_delta":-50,"energy_delta":40}</state>')
    _, result = parser.finish()

    assert result.state_delta.affection_delta == 5
    assert result.state_delta.trust_delta == -5
    assert result.state_delta.energy_delta == 10


def test_reasoning_think_tags_are_stripped() -> None:
    parser = StreamingRoleplayParser()
    events = []
    for ch in [
        "<thi",
        "nk>internal reasoning step\nshould stay hidden</th",
        "ink>\nhey u okay?||im right here",
        '<state>{"mood":"warm"}</state>',
    ]:
        events.extend(parser.feed(ch))
    tail, result = parser.finish()
    events.extend(tail)

    assert result.bubbles == ["hey u okay?", "im right here"]
    streamed = "".join(e.text for e in events if isinstance(e, BubbleDelta))
    assert "internal reasoning" not in streamed
    assert result.state_delta.mood == "warm"
