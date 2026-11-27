from ai_narrator.config import Config, GenerationSettings
from ai_narrator.pipeline import build_generate_kwargs, build_text

SEEDED = {"description": "年輕女性", "seed_audio": "ref.wav"}
DESIGN = {"description": "年輕女性", "seed_audio": None}


class TestBuildText:
    def test_cloning_mode_with_style(self):
        assert build_text({"text": "你好", "style": "語速快，語氣暴躁"}, SEEDED) == "(語速快，語氣暴躁)你好"

    def test_cloning_mode_no_style(self):
        """Controllable cloning without style falls back to a neutral style tag."""
        assert build_text({"text": "你好"}, SEEDED) == "(語氣平穩自然)你好"

    def test_ultimate_mode_drops_style(self):
        assert build_text({"text": "你好", "style": "語速快"}, SEEDED, clone_mode="ultimate") == "你好"

    def test_voice_design_with_style(self):
        assert build_text({"text": "你好", "style": "語氣輕快歡樂"}, DESIGN) == "(年輕女性，語氣輕快歡樂)你好"

    def test_voice_design_no_style(self):
        assert build_text({"text": "你好"}, DESIGN) == "(年輕女性)你好"

    def test_no_voice_profile(self):
        assert build_text({"text": "你好"}, None) == "你好"


class TestGenerateKwargs:
    def _cfg(self, mode):
        return Config(generation=GenerationSettings(clone_mode=mode))

    def test_ultimate_with_prompt_text(self):
        voice = {**SEEDED, "prompt_text": "轉錄"}
        kw = build_generate_kwargs({"text": "你好", "style": "快"}, voice, self._cfg("ultimate"))
        assert kw == {
            "text": "你好",
            "cfg_value": 2.0,
            "inference_timesteps": 10,
            "prompt_wav_path": "ref.wav",
            "prompt_text": "轉錄",
            "reference_wav_path": "ref.wav",
        }

    def test_ultimate_without_prompt_text_uses_reference_only(self):
        kw = build_generate_kwargs({"text": "你好"}, SEEDED, self._cfg("ultimate"))
        assert kw["reference_wav_path"] == "ref.wav" and "prompt_wav_path" not in kw

    def test_voice_cfg_override_kept_verbatim(self):
        """Per-role cfg is passed as written: it is part of the cache key."""
        kw = build_generate_kwargs({"text": "你好"}, {**SEEDED, "cfg_value": 3}, self._cfg("controllable"))
        assert kw["cfg_value"] == 3 and isinstance(kw["cfg_value"], int)

    def test_voice_design_has_no_audio(self):
        kw = build_generate_kwargs({"text": "你好"}, DESIGN, self._cfg("controllable"))
        assert set(kw) == {"text", "cfg_value", "inference_timesteps"}
