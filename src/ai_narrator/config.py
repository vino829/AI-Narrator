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
    text_script: Literal["simplified", "original"] = Field(
        default="simplified",
        description="Script of the text sent to the model: 'simplified' converts Traditional (Taiwan) "
        "to Simplified with OpenCC tw2s (VoxCPM2 misreads some Traditional characters); "
        "'original' sends the input text unchanged",
    )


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


class SignalSettings(_Section):
    """Model-free audio checks. Each check adds a flag; flags gate only if
    listed in qa.thresholds.fail_flags. Defaults are heuristics, not tuned."""

    silence_dbfs: float = Field(default=-45.0, description="Frame RMS below this counts as silence")
    clip_ratio_max: float = Field(default=0.001, ge=0, description="Share of samples at |x|>=0.999 -> 'clipping'")
    max_gap_s: float = Field(default=1.5, gt=0, description="Longest internal silence -> 'long_gap'")
    tail_dbfs: float = Field(
        default=-30.0, description="Last 50 ms louder than this, with no trailing silence -> 'truncated'"
    )
    min_chars_per_s: float = Field(default=2.0, ge=0, description="Speech rate below this -> 'too_slow'")
    max_chars_per_s: float = Field(default=8.0, gt=0, description="Speech rate above this -> 'too_fast'")


class QAThresholds(_Section):
    """Gate. A null threshold is measured but never fails a segment.

    Defaults chosen by the developer from the ch01 distribution report
    (2026-11-27, 282 segments): CER > 0.2 -> 11 segments (3.9%); speaker_sim
    < 0.8 among segments >= 2 s -> 4 segments. Re-check with `narrator qa`
    when the TTS model or voices change.
    """

    cer_max: float | None = Field(default=0.2, ge=0)
    speaker_sim_min: float | None = Field(default=0.8, ge=-1, le=1)
    speaker_sim_min_duration_s: float = Field(
        default=2.0,
        ge=0,
        description="speaker_sim_min applies only to segments at least this long (embeddings of short clips are noisy)",
    )
    fail_flags: list[str] = Field(
        default_factory=lambda: ["truncated", "clipping", "no_speech", "long_gap"],
        description="Signal flags that fail a segment",
    )


class QASettings(_Section):
    """Automatic quality checks (docs/reference/qa_metrics.md)."""

    enabled: bool = Field(default=True, description="Run QA during `narrator generate` (--no-qa to skip)")
    device: str = Field(default="cpu", description="Device for the ASR / speaker models; cpu keeps the GPU for TTS")
    asr_model: str = "paraformer-zh"
    speaker_model: str = "cam++"
    model_hub: Literal["hf", "ms"] = Field(default="hf", description="Where funasr downloads models from")
    max_attempts: int = Field(
        default=3, ge=1, description="Generations per segment incl. the first; >1 retries failures"
    )
    report_worst: int = Field(default=10, ge=0, description="Worst segments listed in qa_report.md")
    thresholds: QAThresholds = QAThresholds()
    signal: SignalSettings = SignalSettings()


class Config(_Section):
    workspace: Path = Field(default="workspace", validate_default=True, description="Directory holding the projects")
    model: ModelSettings = ModelSettings()
    generation: GenerationSettings = GenerationSettings()
    silence: SilenceSettings = SilenceSettings()
    output: OutputSettings = OutputSettings()
    seed: SeedSettings = SeedSettings()
    qa: QASettings = QASettings()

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
