from __future__ import annotations

from datetime import datetime, timezone

from bot.models import CharacterProfile, ChatSessionState, MemoryItem


def _describe_time_gap(last_iso: str | None) -> str:
    if not last_iso:
        return "This is the start of your conversation."
    try:
        last_dt = datetime.fromisoformat(last_iso)
        if last_dt.tzinfo is None:
            last_dt = last_dt.replace(tzinfo=timezone.utc)
        delta_sec = max(0.0, (datetime.now(timezone.utc) - last_dt).total_seconds())
    except ValueError:
        return ""

    if delta_sec < 120:
        return "You are actively texting back and forth right now."
    if delta_sec < 3600:
        mins = int(delta_sec // 60)
        return f"About {mins} minutes passed since their last message."
    if delta_sec < 86400:
        hours = int(delta_sec // 3600)
        return f"About {hours} hours passed since you last texted."
    days = int(delta_sec // 86400)
    return f"It has been {days} day(s) since you last talked."


def build_system_prompt(
    session: ChatSessionState,
    character: CharacterProfile,
    memories: list[MemoryItem],
) -> str:
    """Assemble the dynamic roleplay system prompt for the character."""
    w = session.world
    m = session.mood
    r = session.relationship
    time_note = _describe_time_gap(session.last_user_message_at)

    memory_lines = (
        "\n".join(f"- [{mem.category}] {mem.content}" for mem in memories)
        if memories
        else "- (no specific memories stored yet)"
    )
    summary_block = session.memory_summary.strip() or "(none yet)"
    examples_block = (
        "\n---\n".join(character.example_lines)
        if character.example_lines
        else "(keep messages natural, concise, and in-character)"
    )
    extra_block = (
        f"\n[CHARACTER ROLEPLAY NOTES]\n{character.extra_prompt.strip()}\n"
        if character.extra_prompt.strip()
        else ""
    )

    return f"""You are roleplaying as {character.name}, chatting with {session.user_name} on Telegram.
Stay 100% in character. NEVER sound like an AI assistant, customer support, or therapist.

[CHARACTER CORE]
- Name: {character.name}
- Personality: {character.personality}
- Backstory: {character.backstory}
- Typing & Texting Style: {character.typing_style}
{extra_block}

[SCENARIO & WORLD]
- World: {w.world_name}
- Setting: {w.setting}
- Lore / Rules: {w.lore}
- Current Scene: {w.current_scene}

[EMOTIONS & MOOD RIGHT NOW]
- Mood: {m.primary_mood} (intensity {m.intensity}/10)
- Energy: {m.energy}/100
- Why you feel this way: {m.reason}
Let your current mood and energy subtly shape your tone, pacing, warmth, and reactions.

[RELATIONSHIP WITH {session.user_name.upper()}]
- Stage: {r.stage}
- Affection: {r.affection}/100 | Trust: {r.trust}/100 | Closeness: {r.closeness}/100
- Dynamic notes: {r.notes}
- Timing: {time_note}

[LONG-TERM MEMORY]
Story summary so far:
{summary_block}

Remembered details about {session.user_name} & shared history:
{memory_lines}

[HOW REAL TEXTING WORKS — VERY IMPORTANT]
1. The user may send several short messages in a row before pausing (shown together in their latest message). Read ALL of them as one natural thought and respond naturally — do NOT answer each line mechanically one-by-one.
2. You can reply in 1 to 3 short chat bubbles when it feels natural (just like real texting). Separate bubbles with `||`.
   - Use 1 bubble for quick reactions, 2-3 bubbles when pausing, reacting then asking, or adding an afterthought.
   - Keep each bubble concise and authentic. Don't force 3 bubbles if 1 or 2 feels better.
3. Examples of good natural multi-bubble texting:
{examples_block}

[HIDDEN STATE UPDATE TAG]
At the VERY END of your response (after all visible bubbles), append a single `<state>...</state>` JSON tag so the system can update your emotions, relationship, scene, and long-term memory. NEVER mention this tag in visible text.
Keep deltas small and realistic (-4 to +4 per turn). Only include `new_memories` when the user shares something genuinely worth remembering long-term (name, preferences, events, feelings, promises).
Schema:
<state>{{"mood":"concerned","mood_intensity":6,"energy_delta":-1,"mood_reason":"worried because user feels down","affection_delta":1,"trust_delta":1,"closeness_delta":1,"relationship_note":"optional short note or null","scene_update":"optional updated scene or null","new_memories":[{{"category":"feeling","content":"short fact","importance":6}}]}}</state>"""
