"""Schemas for the input chapter JSON and voices.json.

Loaders validate with pydantic but return the original JSON dicts: the
pipeline hashes generate() arguments into cache keys, so values must reach
it exactly as written (e.g. an integer cfg_value must not become a float).

JSON Schema files exported from these models live in docs/schemas/
(`narrator schema` regenerates them).
"""

import json
import logging
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, RootModel, StrictBool, StrictFloat, StrictInt, ValidationError

log = logging.getLogger(__name__)


class Segment(BaseModel):
    """One line of narration or dialogue (see docs/reference/conversion_rules.md)."""

    model_config = ConfigDict(extra="forbid")

    role: str = Field(description="Role id; must match a key in voices.json ('narrator' for narration)")
    text: str = Field(description="Text to speak; empty text is skipped")
    style: str | None = Field(None, description="Delivery hint, used as a (...) prefix in controllable cloning")
    paragraph_end: StrictBool | None = Field(None, description="True if this segment ends a paragraph of the source")
    pause_after: StrictInt | None = Field(None, ge=0, description="Explicit pause after this segment (ms)")


class Chapter(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str | None = None
    chapter: str | None = None
    segments: list[Segment]


class VoiceProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str = Field("", description="Voice Design description, used when there is no seed audio")
    seed_audio: str | None = Field(None, description="Seed wav, relative to the project directory")
    prompt_text: str | None = Field(None, description="Transcript of seed_audio (ultimate cloning)")
    # Strict: the raw value is passed to model.generate(), so "2.0" or true must be rejected.
    cfg_value: StrictInt | StrictFloat | None = Field(None, description="Per-role override of generation.cfg_value")
    audition_text: str | None = Field(None, description="Text for seed candidates (`narrator seed`)")


class Voices(RootModel[dict[str, VoiceProfile]]):
    pass


class Lexicon(RootModel[dict[str, str]]):
    """<project>/lexicon.json: {"written": "spoken"} pronunciation overrides for the
    TTS input only, e.g. {"柏油": "博油"}. The input JSON and QA reports keep the
    written text; CER is scored against the spoken text."""


def _format_errors(err: ValidationError, what: str) -> str:
    lines = []
    for e in err.errors():
        loc = list(e["loc"])
        where = what
        if len(loc) >= 2 and loc[0] == "segments" and isinstance(loc[1], int):
            where = f"Segment {loc[1]}"
            loc = loc[2:]
        field = ".".join(str(x) for x in loc)
        if e["type"] == "missing":
            lines.append(f"{where}: missing '{field}'")
        else:
            lines.append(f"{where}: '{field}' {e['msg']}")
    return "; ".join(lines)


def _read_json(path: str | Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_input(input_path: str | Path) -> dict:
    """Load and validate a chapter JSON. Returns the raw dict."""
    data = _read_json(input_path)
    try:
        Chapter.model_validate(data)
    except ValidationError as e:
        raise ValueError(f"Invalid input JSON {input_path}: {_format_errors(e, 'Input')}") from None

    log.info(
        "Loaded input: %s - %s (%d segments)",
        data.get("title", "untitled"),
        data.get("chapter", ""),
        len(data["segments"]),
    )
    return data


def load_voices(voices_path: str | Path) -> dict:
    """Load and validate voices.json.

    Relative seed_audio paths are resolved against the project directory
    (voices.json lives in <project>/voices/).
    """
    voices_file = Path(voices_path)
    base_dir = voices_file.parent.parent
    voices = _read_json(voices_file)
    try:
        Voices.model_validate(voices)
    except ValidationError as e:
        raise ValueError(f"Invalid voices.json {voices_path}: {_format_errors(e, 'Voices')}") from None

    for profile in voices.values():
        seed = profile.get("seed_audio")
        if seed and not Path(seed).is_absolute():
            profile["seed_audio"] = str((base_dir / seed).resolve())

    log.info("Loaded %d voice profiles", len(voices))
    return voices


def json_schemas() -> dict[str, dict]:
    """JSON Schema of every user-facing file format, keyed by file name."""
    from .config import Config

    return {
        "config.schema.json": Config.model_json_schema(),
        "chapter.schema.json": Chapter.model_json_schema(),
        "voices.schema.json": Voices.model_json_schema(),
        "lexicon.schema.json": Lexicon.model_json_schema(),
    }


def write_json_schemas(out_dir: str | Path) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, schema in json_schemas().items():
        p = out / name
        p.write_text(json.dumps(schema, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        written.append(p)
    return written
