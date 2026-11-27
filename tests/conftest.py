"""Shared fixtures. The VoxCPM model is always mocked: no GPU or weights needed."""

import json
from unittest.mock import MagicMock

import numpy as np
import pytest
import soundfile as sf
import yaml

from ai_narrator.config import Config, GenerationSettings, ModelSettings

SAMPLE_RATE = 48000

# Controllable cloning: the style prefix reaches the prompt, so tests can see
# it. (The shipped default is ultimate, where style is ignored.)
# A non-existent model path gives the fixed fingerprint "unknown".
TEST_CONFIG = Config(
    model=ModelSettings(path="no-such-model"),  # pyright: ignore[reportArgumentType]
    # Original script: tests compare prompts to the (Traditional) fixture text.
    generation=GenerationSettings(clone_mode="controllable", text_script="original"),
)


def make_fake_wav(duration_s: float = 0.5) -> np.ndarray:
    """A short sine wave."""
    t = np.linspace(0, duration_s, int(SAMPLE_RATE * duration_s), dtype=np.float32)
    return 0.5 * np.sin(2 * np.pi * 440 * t)


@pytest.fixture
def fake_model():
    """Mock VoxCPM model whose .generate() returns a short sine wave."""
    model = MagicMock()
    model.generate.side_effect = lambda **kw: make_fake_wav(0.5)
    model.tts_model = MagicMock()
    model.tts_model.sample_rate = SAMPLE_RATE
    return model


@pytest.fixture
def tmp_workspace(tmp_path):
    """A project directory with input JSON, voices.json, a seed wav and config.yaml."""
    voices_dir = tmp_path / "voices"
    voices_dir.mkdir()
    sf.write(str(voices_dir / "narrator.wav"), make_fake_wav(1.0), SAMPLE_RATE)

    # narrator has a seed, 角色A does not
    voices = {
        "narrator": {"description": "成熟男性", "seed_audio": "voices/narrator.wav"},
        "角色A": {"description": "年輕女性", "seed_audio": None},
    }
    (voices_dir / "voices.json").write_text(json.dumps(voices, ensure_ascii=False, indent=2), encoding="utf-8")

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    input_data = {
        "title": "測試書",
        "chapter": "第一章",
        "segments": [
            {"role": "narrator", "text": "旁白第一句。"},
            {"role": "角色A", "style": "語氣輕快歡樂", "text": "角色A的台詞！"},
            {"role": "narrator", "text": "旁白第二句。"},
            {"role": "角色A", "text": ""},  # empty - should be skipped
            {"role": "角色A", "text": "角色A第二句。"},
        ],
    }
    (input_dir / "test_input.json").write_text(json.dumps(input_data, ensure_ascii=False, indent=2), encoding="utf-8")

    (tmp_path / "output").mkdir()

    config = {
        "model": {"path": "./models/VoxCPM2", "load_denoiser": False},
        "generation": {"cfg_value": 2.0, "inference_timesteps": 10},
        "silence": {"same_role": 300, "role_switch": 500, "narration_switch": 600, "paragraph_end": 800},
        "output": {"format": "both", "sample_rate": 48000},
    }
    (tmp_path / "config.yaml").write_text(yaml.dump(config, allow_unicode=True), encoding="utf-8")
    return tmp_path


def chapter_kwargs(ws) -> dict:
    """synthesize()/preview() path arguments for the tmp_workspace chapter."""
    return {
        "input_path": ws / "input" / "test_input.json",
        "voices_path": ws / "voices" / "voices.json",
        "output_dir": ws / "output",
    }
