from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


ProviderKind = Literal["openai_compat", "anthropic", "gemini"]
MemoryCategory = Literal["fact", "preference", "event", "promise", "feeling"]


@dataclass(frozen=True, slots=True)
class ProviderConfig:
    """Configuration for a single LLM platform/provider."""

    name: str
    kind: ProviderKind
    api_key: str
    base_url: str
    model: str
    extra_headers: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class CharacterProfile:
    """Static and semi-static persona definition for the AI character."""

    character_id: str
    name: str
    personality: str
    typing_style: str
    backstory: str
    example_lines: list[str] = field(default_factory=list)
    extra_prompt: str = ""


@dataclass(slots=True)
class WorldState:
    """Active scenario, world lore, and evolving scene state for a chat."""

    world_name: str
    setting: str
    lore: str
    current_scene: str
    updated_at: str = field(default_factory=utc_now_iso)


@dataclass(slots=True)
class MoodState:
    """Dynamic emotional and energy state of the character."""

    primary_mood: str = "warm"
    intensity: int = 5
    energy: int = 75
    reason: str = "relaxed and happy to chat"
    updated_at: str = field(default_factory=utc_now_iso)


@dataclass(slots=True)
class RelationshipState:
    """Persistent relationship metrics between the character and the user."""

    affection: int = 30
    trust: int = 30
    closeness: int = 25
    stage: str = "acquaintance"
    notes: str = "just getting to know each other"
    interaction_count: int = 0
    updated_at: str = field(default_factory=utc_now_iso)

    def compute_stage(self) -> str:
        """Derive a human-readable relationship stage from tracked metrics."""
        score = (self.affection + self.trust + self.closeness) / 3.0
        if score < 20:
            return "stranger"
        if score < 40:
            return "acquaintance"
        if score < 60:
            return "friend"
        if score < 80:
            return "close_friend"
        return "confidant"


@dataclass(slots=True)
class MemoryItem:
    """Long-term episodic or semantic memory entry."""

    memory_id: int | None
    category: str
    content: str
    importance: int = 5
    created_at: str = field(default_factory=utc_now_iso)
    last_recalled_at: str = field(default_factory=utc_now_iso)


@dataclass(slots=True)
class ChatMessage:
    """A persisted conversation message."""

    role: Literal["user", "assistant"]
    content: str
    created_at: str = field(default_factory=utc_now_iso)


@dataclass(slots=True)
class ChatSessionState:
    """Aggregate state for one Telegram chat."""

    chat_id: int
    user_id: int
    user_name: str
    character_id: str
    provider_name: str
    world: WorldState
    mood: MoodState
    relationship: RelationshipState
    memory_summary: str = ""
    turn_count: int = 0
    last_user_message_at: str | None = None


@dataclass(slots=True)
class NewMemoryCandidate:
    """Memory extracted from an LLM turn before DB persistence."""

    category: str
    content: str
    importance: int = 5


@dataclass(slots=True)
class TurnStateDelta:
    """Structured character-state updates emitted by the LLM after a reply."""

    mood: str | None = None
    mood_intensity: int | None = None
    energy_delta: int = 0
    mood_reason: str | None = None
    affection_delta: int = 0
    trust_delta: int = 0
    closeness_delta: int = 0
    relationship_note: str | None = None
    scene_update: str | None = None
    new_memories: list[NewMemoryCandidate] = field(default_factory=list)
