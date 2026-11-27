import json
from pathlib import Path

import pytest

from ai_narrator.schemas import json_schemas, load_input, load_voices

REPO_ROOT = Path(__file__).resolve().parent.parent


def write(tmp_path, data, name="in.json"):
    p = tmp_path / name
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return p


class TestInputValidation:
    def test_missing_segments_key(self, tmp_path):
        with pytest.raises(ValueError, match="missing 'segments'"):
            load_input(write(tmp_path, {"title": "x"}))

    def test_missing_role(self, tmp_path):
        with pytest.raises(ValueError, match="Segment 0: missing 'role'"):
            load_input(write(tmp_path, {"segments": [{"text": "hi"}]}))

    def test_missing_text(self, tmp_path):
        with pytest.raises(ValueError, match="missing 'text'"):
            load_input(write(tmp_path, {"segments": [{"role": "x"}]}))

    def test_unknown_field_rejected(self, tmp_path):
        """Typos such as 'pargraph_end' must not be silently ignored."""
        with pytest.raises(ValueError, match="pargraph_end"):
            load_input(write(tmp_path, {"segments": [{"role": "x", "text": "hi", "pargraph_end": True}]}))

    @pytest.mark.parametrize(
        "field,value",
        [
            ("paragraph_end", "yes"),
            ("pause_after", -1),
            ("pause_after", 1.5),
            ("pause_after", True),
        ],
    )
    def test_invalid_pause_fields(self, tmp_path, field, value):
        seg = {"role": "narrator", "text": "hi", field: value}
        with pytest.raises(ValueError, match=field):
            load_input(write(tmp_path, {"segments": [seg]}))

    def test_valid_pause_fields(self, tmp_path):
        seg = {"role": "narrator", "text": "hi", "paragraph_end": True, "pause_after": 0}
        assert load_input(write(tmp_path, {"segments": [seg]}))["segments"][0]["pause_after"] == 0

    def test_valid_input_returned_verbatim(self, tmp_path):
        data = {"title": "T", "segments": [{"role": "narrator", "text": "hi", "style": "平靜"}]}
        assert load_input(write(tmp_path, data)) == data


class TestVoices:
    def test_resolve_relative_seed_audio(self, tmp_workspace):
        voices = load_voices(tmp_workspace / "voices" / "voices.json")
        seed = Path(voices["narrator"]["seed_audio"])
        assert seed.is_absolute() and seed.exists()
        assert voices["角色A"]["seed_audio"] is None

    def test_cfg_value_type_preserved(self, tmp_path):
        (tmp_path / "voices").mkdir()
        p = write(tmp_path / "voices", {"a": {"cfg_value": 3}}, "voices.json")
        assert isinstance(load_voices(p)["a"]["cfg_value"], int)

    def test_unknown_voice_field_rejected(self, tmp_path):
        (tmp_path / "voices").mkdir()
        p = write(tmp_path / "voices", {"a": {"descripton": "x"}}, "voices.json")
        with pytest.raises(ValueError, match="descripton"):
            load_voices(p)


@pytest.mark.parametrize("name,schema", sorted(json_schemas().items()))
def test_exported_schemas_up_to_date(name, schema):
    """docs/schemas/ must match the models; regenerate with `narrator schema`."""
    path = REPO_ROOT / "docs" / "schemas" / name
    assert path.is_file(), f"missing {path}; run `uv run narrator schema`"
    assert json.loads(path.read_text(encoding="utf-8")) == schema, f"{name} is stale; run `uv run narrator schema`"


def test_template_and_examples_validate():
    for proj in [REPO_ROOT / "src" / "ai_narrator" / "project_template", *(REPO_ROOT / "examples").iterdir()]:
        load_voices(proj / "voices" / "voices.json")
        for ch in (proj / "input").glob("*.json"):
            load_input(ch)


class TestReviewR3:
    """cfg_value must be a real number: it reaches model.generate() unconverted."""

    def _voices(self, tmp_path, value):
        (tmp_path / "voices").mkdir(exist_ok=True)
        return write(tmp_path / "voices", {"a": {"cfg_value": value}}, "voices.json")

    @pytest.mark.parametrize("value", ["2.0", "2", True])
    def test_non_numeric_cfg_value_rejected(self, tmp_path, value):
        with pytest.raises(ValueError, match="cfg_value"):
            load_voices(self._voices(tmp_path, value))

    @pytest.mark.parametrize("value", [2, 2.0])
    def test_numeric_cfg_value_keeps_type(self, tmp_path, value):
        loaded = load_voices(self._voices(tmp_path, value))["a"]["cfg_value"]
        assert loaded == value and type(loaded) is type(value)
