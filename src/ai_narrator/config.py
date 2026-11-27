"""Global settings (config.yaml) as a pydantic model.

All defaults live here. Relative paths in a config file are resolved against
the directory of that file; without a config file, against the current
working directory.
"""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

DEFAULT_CONFIG_NAME = "config.yaml"

DEFAULT_NARRATOR_AUDITION = (
    "夜幕低垂，城市的喧囂逐漸褪去。街角的路燈投下昏黃的光暈，"
    "照亮了被雨水打濕的石板路。遠處傳來幾聲犬吠，"
    "隨後一切又歸於沉寂。在這樣的夜裡，總有些不為人知的故事，"
    "悄悄地在某個角落上演著。"
)
DEFAULT_DIALOGUE_AUDITION = (
    "這是一段語音測試。今天天氣真不錯，你覺得呢？"
    "我想說的是，無論發生什麼事，我們都要堅持下去！"
    "畢竟，生活總是充滿了各種各樣的可能性。"
)


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelSettings(_Section):
    # str defaults (validated into Path) keep the JSON Schema portable
    path: Path = Field(default="models/VoxCPM2", validate_default=True)
    load_denoiser: bool = False


class GenerationSettings(_Section):
    cfg_value: float = 2.0
    inference_timesteps: int = Field(default=10, ge=1)
    clone_mode: Literal["controllable", "ultimate"] = "ultimate"


class SilenceSettings(_Section):
    """Pauses between segments, in milliseconds."""

    same_role: int = Field(default=300, ge=0)
    role_switch: int = Field(default=500, ge=0)
    narration_switch: int = Field(default=600, ge=0)
    paragraph_end: int = Field(default=800, ge=0)


class OutputSettings(_Section):
    format: Literal["wav", "segments", "both"] = "both"
    sample_rate: int = Field(default=48000, gt=0)


class SeedSettings(_Section):
    """Seed-audio candidate generation (`narrator seed`).

    A role's own `audition_text` in voices.json takes precedence.
    """

    candidates: int = Field(default=3, ge=1)
    narrator_audition_text: str = DEFAULT_NARRATOR_AUDITION
    dialogue_audition_text: str = DEFAULT_DIALOGUE_AUDITION


class Config(_Section):
    workspace: Path = Field(default="workspace", validate_default=True, description="Directory holding the projects")
    model: ModelSettings = ModelSettings()
    generation: GenerationSettings = GenerationSettings()
    silence: SilenceSettings = SilenceSettings()
    output: OutputSettings = OutputSettings()
    seed: SeedSettings = SeedSettings()

    def resolved(self, base_dir: Path) -> "Config":
        """Copy with relative paths made absolute against `base_dir`."""

        def fix(p: Path) -> Path:
            return p if p.is_absolute() else (base_dir / p).resolve()

        return self.model_copy(
            update={
                "workspace": fix(self.workspace),
                "model": self.model.model_copy(update={"path": fix(self.model.path)}),
            }
        )


def load_config(path: str | Path | None = None) -> Config:
    """Load settings.

    path=None looks for ./config.yaml and falls back to the defaults. An
    explicit path that does not exist is an error (a typo should not silently
    run with defaults).
    """
    if path is None:
        candidate = Path.cwd() / DEFAULT_CONFIG_NAME
        if not candidate.is_file():
            return Config().resolved(Path.cwd())
        path = candidate
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return Config.model_validate(raw).resolved(path.resolve().parent)
