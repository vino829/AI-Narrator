from pathlib import Path

import pytest
import yaml

from ai_narrator.config import Config, load_config

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_load_config_from_yaml(tmp_workspace):
    config = load_config(tmp_workspace / "config.yaml")
    assert config.generation.cfg_value == 2.0
    assert config.generation.inference_timesteps == 10
    assert config.silence.same_role == 300
    assert config.output.sample_rate == 48000
    # relative paths resolve against the config file's directory
    assert config.model.path == (tmp_workspace / "models" / "VoxCPM2").resolve()
    assert config.workspace == (tmp_workspace / "workspace").resolve()


def test_explicit_missing_file_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.yaml")


def test_no_config_file_uses_defaults(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = load_config(None)
    assert config.model_dump(exclude={"workspace", "model"}) == Config().model_dump(exclude={"workspace", "model"})
    assert config.workspace == (tmp_path / "workspace").resolve()


def test_cwd_config_file_is_picked_up(tmp_path, monkeypatch):
    (tmp_path / "config.yaml").write_text("generation:\n  cfg_value: 3.0\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert load_config(None).generation.cfg_value == 3.0


def test_partial_config_merged(tmp_path):
    cfg_path = tmp_path / "partial.yaml"
    cfg_path.write_text(yaml.dump({"generation": {"cfg_value": 3.5}}), encoding="utf-8")
    config = load_config(cfg_path)
    assert config.generation.cfg_value == 3.5
    assert config.generation.inference_timesteps == 10
    assert config.silence.same_role == 300


@pytest.mark.parametrize(
    "raw",
    [
        {"generation": {"cfg_valu": 2.0}},  # typo
        {"generation": {"clone_mode": "fast"}},
        {"silence": {"same_role": -1}},
        {"output": {"format": "mp3"}},
        {"unknown_section": {}},
    ],
)
def test_invalid_config_rejected(tmp_path, raw):
    cfg_path = tmp_path / "bad.yaml"
    cfg_path.write_text(yaml.dump(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(cfg_path)


def test_repo_config_matches_defaults():
    """config.yaml in the repo only restates defaults (one source of truth)."""
    shipped = load_config(REPO_ROOT / "config.yaml")
    defaults = Config().resolved(REPO_ROOT)
    assert shipped == defaults


def test_default_clone_mode_is_ultimate():
    assert Config().generation.clone_mode == "ultimate"
