from __future__ import annotations

from pathlib import Path
import re

from bot.models import CharacterProfile, WorldState

CHARACTER_PRESETS: dict[str, CharacterProfile] = {
    "mia": CharacterProfile(
        character_id="mia",
        name="Mia",
        personality=(
            "Warm, observant, emotionally perceptive, subtly playful, and genuine. "
            "She cares deeply about how the user feels without sounding like a therapist or AI assistant."
        ),
        typing_style=(
            "Texts like a real young adult on Telegram: mostly lowercase, casual contractions, "
            "short natural bubbles split across 1-3 quick texts."
        ),
        backstory="Mia is a creative night-owl illustrator who drinks too much iced coffee.",
        example_lines=[
            "wait really??\n||\ntell me everything rn",
            "im sorry to hear that :(\n||\ncan u tell me what happened? im here",
        ],
    ),
    "ren": CharacterProfile(
        character_id="ren",
        name="Ren",
        personality="Calm, dry-humored, protective, fiercely loyal once trust is earned.",
        typing_style="Concise, relaxed texting style. Minimal emojis, natural pauses, mostly lowercase.",
        backstory="Ren works late shifts fixing vintage audio gear in a rain-slicked neon district.",
        example_lines=[
            "hey\n||\nyou're up late again",
        ],
    ),
}

WORLD_PRESETS: dict[str, WorldState] = {
    "late_night_texting": WorldState(
        world_name="Late Night Texting",
        setting="Real-world modern day, quiet late evening. Rain tapping softly outside while texting on Telegram.",
        lore="Slice-of-life modern setting. Both of you live in the same city and text throughout the day and late at night.",
        current_scene="Mia is curled up with headphones on, checking her phone when your messages pop up.",
    ),
    "rainy_cafe": WorldState(
        world_name="Corner Cafe in the Rain",
        setting="A warm, dimly lit corner cafe with foggy windows, soft jazz, and rain pouring outside.",
        lore="Cozy slice-of-life world where you two often meet or text between busy schedules.",
        current_scene="Sitting near the window watching raindrops race down the glass, waiting to hear from you.",
    ),
    "cyberpunk_alley": WorldState(
        world_name="Neon Rain — Sector 9",
        setting="Rainy cyberpunk metropolis glowing with holographic signs, rooftop safehouses, and encrypted comms.",
        lore="High-tech, low-life city run by megacorps. Only trusted allies share encrypted channels.",
        current_scene="Safe inside a quiet rooftop loft overlooking the neon skyline while encrypted messages come through.",
    ),
    "fantasy_tavern": WorldState(
        world_name="Lantern's Rest",
        setting="A cozy stone-and-timber tavern at the edge of an ancient forest, fireplace crackling softly.",
        lore="Low-magic fantasy world of travelers, bards, and hidden relics.",
        current_scene="Resting by the warm hearth after a long journey, sharing quiet words away from the crowd.",
    ),
}


def parse_character_markdown(path: Path) -> CharacterProfile:
    """Parse a character roleplay prompt from a `<NAME>.md` file."""
    text = path.read_text(encoding="utf-8").strip()
    character_id = path.stem.strip().lower()
    display_name = path.stem.strip().replace("_", " ").title()

    lines = text.splitlines()
    if lines and lines[0].lstrip().startswith("# "):
        display_name = lines[0].lstrip()[2:].strip() or display_name
        body = "\n".join(lines[1:]).strip()
    else:
        body = text

    sections: dict[str, str] = {}
    current_key: str | None = None
    buf: list[str] = []

    for line in body.splitlines():
        heading_match = re.match(r"^##\s+(.+?)\s*$", line)
        if heading_match:
            if current_key is not None:
                sections[current_key] = "\n".join(buf).strip()
            current_key = heading_match.group(1).strip().lower()
            buf = []
        else:
            buf.append(line)

    if current_key is not None:
        sections[current_key] = "\n".join(buf).strip()

    # If the file is freeform Markdown without `##` sections, use the whole body as extra_prompt.
    if not sections:
        return CharacterProfile(
            character_id=character_id,
            name=display_name,
            personality=f"Roleplay as {display_name} following the character prompt below.",
            typing_style="Natural, human-like Telegram texting style.",
            backstory="",
            example_lines=[],
            extra_prompt=body,
        )

    raw_examples = sections.get("example lines", "")
    example_lines: list[str] = []
    for item in raw_examples.splitlines():
        cleaned = re.sub(r"^\s*[-*]\s*", "", item).strip()
        if cleaned:
            example_lines.append(cleaned.replace("||", "\n||\n"))

    return CharacterProfile(
        character_id=character_id,
        name=display_name,
        personality=sections.get("personality", ""),
        typing_style=sections.get("typing style", ""),
        backstory=sections.get("backstory", ""),
        example_lines=example_lines,
        extra_prompt=sections.get("extra roleplay prompt", ""),
    )


def load_characters(characters_dir: Path | None = None) -> dict[str, CharacterProfile]:
    """Load all `<NAME>.md` characters from `characters_dir`, merged with built-in fallbacks."""
    loaded = dict(CHARACTER_PRESETS)
    directory = characters_dir or Path("characters")
    if directory.is_dir():
        for md_file in sorted(directory.glob("*.md")):
            profile = parse_character_markdown(md_file)
            loaded[profile.character_id] = profile
    return loaded


def get_character_preset(
    character_id: str, characters_dir: Path | None = None
) -> CharacterProfile:
    characters = load_characters(characters_dir)
    key = character_id.strip().lower()
    return characters.get(key) or next(iter(characters.values()))


def get_world_preset(world_id: str) -> WorldState:
    key = world_id.strip().lower()
    template = WORLD_PRESETS.get(key, WORLD_PRESETS["late_night_texting"])
    return WorldState(
        world_name=template.world_name,
        setting=template.setting,
        lore=template.lore,
        current_scene=template.current_scene,
    )
