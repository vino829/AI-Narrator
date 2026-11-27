from typing import Literal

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
        return Config(generation=GenerationSettings(clone_mode=mode, text_script="original"))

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


class TestModelText:
    """TTS input is converted to Simplified and passed through the project lexicon;
    the input JSON keeps the written text."""

    def _cfg(self, script: Literal["simplified", "original"] = "simplified"):
        return Config(generation=GenerationSettings(clone_mode="ultimate", text_script=script))

    def test_traditional_converted_for_model(self):
        voice = {**SEEDED, "prompt_text": "這是測試"}
        kw = build_generate_kwargs({"text": "他抽著菸，說得很乾脆。"}, voice, self._cfg())
        assert kw["text"] == "他抽着烟，说得很干脆。"
        assert kw["prompt_text"] == "这是测试"

    def test_original_script_leaves_text(self):
        kw = build_generate_kwargs({"text": "說得很乾脆"}, SEEDED, self._cfg("original"))
        assert kw["text"] == "說得很乾脆"

    def test_phrase_aware_and_no_vocabulary_swap(self):
        kw = build_generate_kwargs({"text": "乾坤、著名、計程車"}, SEEDED, self._cfg())
        assert kw["text"] == "乾坤、著名、计程车"

    def test_lexicon_applied_before_conversion(self):
        kw = build_generate_kwargs({"text": "柏油路上"}, SEEDED, self._cfg(), lexicon={"柏油": "博油"})
        assert kw["text"] == "博油路上"

    def test_style_prefix_converted_in_controllable(self):
        cfg = Config(generation=GenerationSettings(clone_mode="controllable", text_script="simplified"))
        kw = build_generate_kwargs({"text": "你好", "style": "語氣輕鬆"}, SEEDED, cfg)
        assert kw["text"] == "(语气轻松)你好"

    def test_script_changes_cache_key(self):
        from ai_narrator.manifest import segment_key

        seg = {"text": "乾脆"}
        a = segment_key(build_generate_kwargs(seg, DESIGN, self._cfg()), "m")
        b = segment_key(build_generate_kwargs(seg, DESIGN, self._cfg("original")), "m")
        assert a != b


class TestLexicon:
    def test_longest_match_and_no_rescan(self):
        from ai_narrator.textnorm import apply_lexicon

        lex = {"柏": "擺", "柏油": "博油", "博": "X"}
        assert apply_lexicon("柏油與柏樹", lex) == "博油與擺樹"  # replacement output is not replaced again

    def test_load_lexicon(self, tmp_path):
        import json

        import pytest

        from ai_narrator.textnorm import load_lexicon

        assert load_lexicon(tmp_path) == {}
        (tmp_path / "lexicon.json").write_text(json.dumps({"柏油": "博油"}, ensure_ascii=False), encoding="utf-8")
        assert load_lexicon(tmp_path) == {"柏油": "博油"}
        (tmp_path / "lexicon.json").write_text(json.dumps({"柏油": 1}), encoding="utf-8")
        with pytest.raises(ValueError):
            load_lexicon(tmp_path)
