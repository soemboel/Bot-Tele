from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from bot.models import NewMemoryCandidate, TurnStateDelta

STATE_OPEN_TAG = "<state>"
STATE_CLOSE_TAG = "</state>"
THINK_OPEN_TAG = "<think>"
THINK_CLOSE_TAG = "</think>"
BUBBLE_DELIMITER = "||"
_MAX_HOLDBACK_CANDIDATES = (BUBBLE_DELIMITER, STATE_OPEN_TAG, THINK_OPEN_TAG)


@dataclass(frozen=True, slots=True)
class BubbleDelta:
    """Incremental visible text for an active chat bubble."""

    bubble_index: int
    text: str


@dataclass(frozen=True, slots=True)
class BubbleComplete:
    """Marks that a bubble has finished streaming."""

    bubble_index: int
    full_text: str


StreamEvent = BubbleDelta | BubbleComplete


@dataclass(slots=True)
class ParsedTurnResult:
    """Final parsed output after the LLM stream completes."""

    bubbles: list[str]
    state_delta: TurnStateDelta
    raw_state_json: str | None = None


def _trailing_partial_prefix_len(text: str) -> int:
    """Return length of the longest suffix of `text` that starts a control token."""
    max_len = 0
    lowered = text.lower()
    for token in _MAX_HOLDBACK_CANDIDATES:
        token_lower = token.lower()
        upper = min(len(lowered), len(token_lower) - 1)
        for length in range(1, upper + 1):
            if lowered.endswith(token_lower[:length]):
                max_len = max(max_len, length)
    return max_len


def _strip_bubble_whitespace(text: str) -> str:
    return text.strip()


def _parse_state_payload(raw_json: str) -> TurnStateDelta:
    cleaned = raw_json.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    # Fix occasional trailing commas emitted by some models
    cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        return TurnStateDelta()

    if not isinstance(data, dict):
        return TurnStateDelta()

    def clamp_delta(val: object, limit: int = 5) -> int:
        try:
            num = int(val)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return 0
        return max(-limit, min(limit, num))

    memories: list[NewMemoryCandidate] = []
    raw_mems = data.get("new_memories")
    if isinstance(raw_mems, list):
        for entry in raw_mems[:5]:
            if not isinstance(entry, dict):
                continue
            content = str(entry.get("content", "")).strip()
            if not content:
                continue
            category = str(entry.get("category", "fact")).strip().lower() or "fact"
            if category not in {"fact", "preference", "event", "promise", "feeling"}:
                category = "fact"
            try:
                importance = max(1, min(10, int(entry.get("importance", 5))))
            except (TypeError, ValueError):
                importance = 5
            memories.append(
                NewMemoryCandidate(
                    category=category, content=content, importance=importance
                )
            )

    mood_intensity: int | None = None
    if data.get("mood_intensity") is not None:
        try:
            mood_intensity = max(1, min(10, int(data["mood_intensity"])))
        except (TypeError, ValueError):
            mood_intensity = None

    def opt_str(key: str) -> str | None:
        val = data.get(key)
        if val is None:
            return None
        text = str(val).strip()
        if not text or text.lower() in {"null", "none"}:
            return None
        return text

    return TurnStateDelta(
        mood=opt_str("mood"),
        mood_intensity=mood_intensity,
        energy_delta=clamp_delta(data.get("energy_delta"), limit=10),
        mood_reason=opt_str("mood_reason"),
        affection_delta=clamp_delta(data.get("affection_delta"), limit=5),
        trust_delta=clamp_delta(data.get("trust_delta"), limit=5),
        closeness_delta=clamp_delta(data.get("closeness_delta"), limit=5),
        relationship_note=opt_str("relationship_note"),
        scene_update=opt_str("scene_update"),
        new_memories=memories,
    )


class StreamingRoleplayParser:
    """Incrementally parses visible chat bubbles (`||`) and strips trailing `<state>`."""

    def __init__(self) -> None:
        self._buffer: str = ""
        self._in_state: bool = False
        self._in_think: bool = False
        self._state_buffer: str = ""
        self._bubble_index: int = 0
        self._current_bubble_chunks: list[str] = []
        self._completed_bubbles: list[str] = []

    def feed(self, chunk: str) -> list[StreamEvent]:
        """Consume a streamed text chunk and return safe-to-display events."""
        if not chunk:
            return []

        if self._in_state:
            self._state_buffer += chunk
            return []

        self._buffer += chunk
        events: list[StreamEvent] = []

        while self._buffer:
            if self._in_think:
                close_idx = self._buffer.lower().find(THINK_CLOSE_TAG)
                if close_idx == -1:
                    # Keep only a small suffix in case `</think>` is split across chunks
                    if len(self._buffer) > len(THINK_CLOSE_TAG):
                        self._buffer = self._buffer[-(len(THINK_CLOSE_TAG) - 1) :]
                    break
                self._buffer = self._buffer[close_idx + len(THINK_CLOSE_TAG) :]
                self._in_think = False
                continue

            lower_buf = self._buffer.lower()
            think_idx = lower_buf.find(THINK_OPEN_TAG)
            state_idx = lower_buf.find(STATE_OPEN_TAG)
            delim_idx = self._buffer.find(BUBBLE_DELIMITER)

            # Determine whichever control marker comes first
            earliest_idx = -1
            earliest_kind = ""
            for kind, idx in (
                ("think", think_idx),
                ("state", state_idx),
                ("delim", delim_idx),
            ):
                if idx != -1 and (earliest_idx == -1 or idx < earliest_idx):
                    earliest_idx = idx
                    earliest_kind = kind

            if earliest_kind == "think":
                visible_part = self._buffer[:earliest_idx]
                self._emit_visible(visible_part, events)
                self._buffer = self._buffer[earliest_idx + len(THINK_OPEN_TAG) :]
                self._in_think = True
                continue

            if earliest_kind == "state":
                visible_part = self._buffer[:earliest_idx]
                self._emit_visible(visible_part, events)
                self._state_buffer = self._buffer[earliest_idx + len(STATE_OPEN_TAG) :]
                self._buffer = ""
                self._in_state = True
                break

            if earliest_kind == "delim":
                visible_part = self._buffer[:earliest_idx]
                self._emit_visible(visible_part, events)
                self._finalize_current_bubble(events)
                self._buffer = self._buffer[earliest_idx + len(BUBBLE_DELIMITER) :]
                continue

            # No marker fully present; hold back only a possible prefix suffix
            hold = _trailing_partial_prefix_len(self._buffer)
            safe_len = len(self._buffer) - hold
            if safe_len > 0:
                self._emit_visible(self._buffer[:safe_len], events)
                self._buffer = self._buffer[safe_len:]
            break

        return events

    def finish(self) -> tuple[list[StreamEvent], ParsedTurnResult]:
        """Flush remaining held text and parse extracted state delta."""
        events: list[StreamEvent] = []
        if not self._in_state and not self._in_think and self._buffer:
            self._emit_visible(self._buffer, events)
            self._buffer = ""

        self._finalize_current_bubble(events)

        raw_state: str | None = None
        state_delta = TurnStateDelta()
        if self._in_state:
            close_idx = self._state_buffer.lower().find(STATE_CLOSE_TAG)
            raw_state = (
                self._state_buffer[:close_idx]
                if close_idx != -1
                else self._state_buffer
            ).strip()
            if raw_state:
                state_delta = _parse_state_payload(raw_state)

        return events, ParsedTurnResult(
            bubbles=list(self._completed_bubbles),
            state_delta=state_delta,
            raw_state_json=raw_state,
        )

    def _emit_visible(self, text: str, events: list[StreamEvent]) -> None:
        if not text:
            return
        # Avoid leading whitespace at the very start of a fresh bubble
        if not self._current_bubble_chunks:
            text = text.lstrip()
            if not text:
                return
        self._current_bubble_chunks.append(text)
        events.append(BubbleDelta(bubble_index=self._bubble_index, text=text))

    def _finalize_current_bubble(self, events: list[StreamEvent]) -> None:
        full_text = _strip_bubble_whitespace("".join(self._current_bubble_chunks))
        self._current_bubble_chunks.clear()
        if full_text:
            self._completed_bubbles.append(full_text)
            events.append(
                BubbleComplete(bubble_index=self._bubble_index, full_text=full_text)
            )
            self._bubble_index += 1
