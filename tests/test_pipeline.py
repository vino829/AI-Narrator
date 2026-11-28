"""synthesize() end to end and its plan / cache / preview stages (mocked model)."""

import json
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile as sf

from ai_narrator import manifest as mf
from ai_narrator.pipeline import (
    LegacySegmentsError,
    match_cache,
    plan_segments,
    preview,
    seg_filename,
    synthesize,
)
from ai_narrator.schemas import load_input, load_voices

from conftest import SAMPLE_RATE, TEST_CONFIG, chapter_kwargs, make_fake_wav


def run(ws, model, **kw):
    return synthesize(**chapter_kwargs(ws), config=kw.pop("config", TEST_CONFIG), model=model, **kw)


def test_seg_filename():
    assert seg_filename(0, "narrator") == "001_narrator.wav"
    assert seg_filename(9, "角色A") == "010_角色A.wav"
    assert seg_filename(99, "x") == "100_x.wav"


class TestSynthesize:
    def test_basic_generation(self, fake_model, tmp_workspace):
        run(tmp_workspace, fake_model)
        seg_dir = tmp_workspace / "output" / "segments"
        # 5 segments total, 1 empty -> 4 segment files
        assert [p.name for p in sorted(seg_dir.glob("*.wav"))] == [
            "001_narrator.wav",
            "002_角色A.wav",
            "003_narrator.wav",
            "005_角色A.wav",
        ]
        assert (tmp_workspace / "output" / "測試書_第一章.wav").exists()
        assert fake_model.generate.call_count == 4

    def test_loads_model_when_not_given(self, fake_model, tmp_workspace):
        with patch("ai_narrator.pipeline.load_model", return_value=fake_model) as load:
            synthesize(**chapter_kwargs(tmp_workspace), config=TEST_CONFIG)
        load.assert_called_once_with("no-such-model", False)
        assert fake_model.generate.call_count == 4

    def test_resume_skips_existing(self, fake_model, tmp_workspace):
        run(tmp_workspace, fake_model)
        fake_model.generate.reset_mock()
        run(tmp_workspace, fake_model)
        assert fake_model.generate.call_count == 0
        assert len(list((tmp_workspace / "output" / "segments").glob("*.wav"))) == 4

    def test_force_regenerates_all(self, fake_model, tmp_workspace):
        seg_dir = tmp_workspace / "output" / "segments"
        seg_dir.mkdir(parents=True)
        for name in ("001_narrator.wav", "002_角色A.wav", "003_narrator.wav", "005_角色A.wav"):
            sf.write(str(seg_dir / name), make_fake_wav(0.5), SAMPLE_RATE)
        run(tmp_workspace, fake_model, force=True)
        assert fake_model.generate.call_count == 4

    def test_regenerate_indices_bypass_cache(self, fake_model, tmp_workspace):
        run(tmp_workspace, fake_model)
        fake_model.generate.reset_mock()
        run(tmp_workspace, fake_model, regenerate={1})
        assert fake_model.generate.call_count == 1
        assert fake_model.generate.call_args.kwargs["text"].endswith("角色A的台詞！")

    def test_format_segments_only(self, fake_model, tmp_workspace):
        run(tmp_workspace, fake_model, output_format="segments")
        assert len(list((tmp_workspace / "output" / "segments").glob("*.wav"))) == 4
        assert not (tmp_workspace / "output" / "測試書_第一章.wav").exists()

    def test_format_wav_only(self, fake_model, tmp_workspace):
        run(tmp_workspace, fake_model, output_format="wav")
        assert (tmp_workspace / "output" / "測試書_第一章.wav").exists()
        assert not (tmp_workspace / "output" / "segments").exists()

    def test_format_defaults_to_config(self, fake_model, tmp_workspace):
        cfg = TEST_CONFIG.model_copy(update={"output": TEST_CONFIG.output.model_copy(update={"format": "segments"})})
        run(tmp_workspace, fake_model, config=cfg)
        assert not (tmp_workspace / "output" / "測試書_第一章.wav").exists()

    def test_empty_text_skipped(self, fake_model, tmp_workspace):
        manifest = run(tmp_workspace, fake_model)
        assert not (tmp_workspace / "output" / "segments" / "004_角色A.wav").exists()
        assert manifest["segments"][3]["status"] == "skipped_empty"

    def test_generation_failure_skips_segment(self, tmp_workspace):
        """When model.generate() throws, no file is written but the run completes."""
        model = MagicMock()
        calls = {"n": 0}

        def side_effect(**kw):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("GPU exploded")
            return make_fake_wav(0.5)

        model.generate.side_effect = side_effect
        run(tmp_workspace, model)
        assert not (tmp_workspace / "output" / "segments" / "002_角色A.wav").exists()
        assert (tmp_workspace / "output" / "測試書_第一章.wav").exists()

    def test_legacy_segments_without_manifest_refused(self, fake_model, tmp_workspace):
        """Pre-manifest audio is never silently overwritten; user must migrate or --force."""
        seg_dir = tmp_workspace / "output" / "segments"
        seg_dir.mkdir(parents=True)
        sf.write(str(seg_dir / "001_narrator.wav"), make_fake_wav(0.5), SAMPLE_RATE)
        with pytest.raises(LegacySegmentsError, match="migrate"):
            run(tmp_workspace, fake_model)
        assert fake_model.generate.call_count == 0


class TestStages:
    def _plan(self, ws, seed=None):
        data = load_input(ws / "input" / "test_input.json")
        voices = load_voices(ws / "voices" / "voices.json")
        return data, plan_segments(data["segments"], voices, TEST_CONFIG, "unknown", seed)

    def test_plan_marks_empty_and_derives_seed(self, tmp_workspace):
        _, plan = self._plan(tmp_workspace)
        assert plan[3] is None
        for item in (p for p in plan if p):
            assert item.key and item.seed == mf.derive_seed(item.key)

    def test_plan_seed_override(self, tmp_workspace):
        _, plan = self._plan(tmp_workspace, seed=7)
        assert {p.seed for p in plan if p} == {7}

    def test_plan_missing_seed_audio_is_an_item_error(self, tmp_workspace):
        (tmp_workspace / "voices" / "narrator.wav").unlink()
        _, plan = self._plan(tmp_workspace)
        assert plan[0] is not None and plan[0].error and "FileNotFoundError" in plan[0].error

    def test_match_cache_counts_duplicates(self, fake_model, tmp_workspace):
        run(tmp_workspace, fake_model)
        _, plan = self._plan(tmp_workspace)
        old = mf.load_manifest(tmp_workspace / "output")
        assert old is not None
        m = match_cache(plan, old["segments"], tmp_workspace / "output" / "segments", SAMPLE_RATE)
        assert m.n_reused == 4 and all(own for _, own in m.assigned.values())
        forced = match_cache(plan, old["segments"], tmp_workspace / "output" / "segments", SAMPLE_RATE, force=True)
        assert forced.assigned == {}
        regen = match_cache(plan, old["segments"], tmp_workspace / "output" / "segments", SAMPLE_RATE, regenerate={1})
        assert regen.n_reused == 3 and 1 in regen.assigned  # still assigned: its previous take


class TestPreview:
    def test_preview_before_and_after_generation(self, fake_model, tmp_workspace):
        before = preview(**chapter_kwargs(tmp_workspace), config=TEST_CONFIG)
        assert before["generate"] == [1, 2, 3, 5] and before["reuse"] == [] and not before["has_manifest"]

        run(tmp_workspace, fake_model)
        after = preview(**chapter_kwargs(tmp_workspace), config=TEST_CONFIG)
        assert after["reuse"] == [1, 2, 3, 5] and after["generate"] == []
        assert after["skipped_empty"] == 1

    def test_preview_writes_nothing(self, tmp_workspace):
        preview(**chapter_kwargs(tmp_workspace), config=TEST_CONFIG)
        assert list((tmp_workspace / "output").iterdir()) == []

    def test_preview_refuses_legacy_segments(self, tmp_workspace):
        seg_dir = tmp_workspace / "output" / "segments"
        seg_dir.mkdir(parents=True)
        sf.write(str(seg_dir / "001_narrator.wav"), make_fake_wav(0.5), SAMPLE_RATE)
        with pytest.raises(LegacySegmentsError):
            preview(**chapter_kwargs(tmp_workspace), config=TEST_CONFIG)


class TestReviewRegressions:
    """Issues from review/p1-p2-review.md (R1, R2)."""

    def _duplicate_chapter(self, ws):
        data = {
            "title": "測試書",
            "segments": [{"role": "narrator", "text": "同一句。"}, {"role": "narrator", "text": "同一句。"}],
        }
        (ws / "input" / "test_input.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    def _constant_model(self, amplitude):
        model = MagicMock()
        model.generate.side_effect = lambda **kw: np.full(4800, amplitude, dtype=np.float32)
        model.tts_model.sample_rate = SAMPLE_RATE
        return model

    def _amplitude(self, path):
        wav, _ = sf.read(str(path), dtype="float32")
        return round(float(wav[0]), 1)

    def test_r1_regenerate_applies_to_requested_index_with_duplicates(self, tmp_workspace):
        self._duplicate_chapter(tmp_workspace)
        run(tmp_workspace, self._constant_model(0.1))
        run(tmp_workspace, self._constant_model(0.7), regenerate={0})
        seg = tmp_workspace / "output" / "segments"
        assert self._amplitude(seg / "001_narrator.wav") == 0.7
        assert self._amplitude(seg / "002_narrator.wav") == 0.1

    def test_r2_corrupt_cached_file_is_regenerated_alone(self, fake_model, tmp_workspace):
        run(tmp_workspace, fake_model)
        (tmp_workspace / "output" / "segments" / "003_narrator.wav").write_bytes(b"broken")

        p = preview(**chapter_kwargs(tmp_workspace), config=TEST_CONFIG)
        assert p["generate"] == [3] and p["reuse"] == [1, 2, 5]

        fake_model.generate.reset_mock()
        run(tmp_workspace, fake_model)
        assert fake_model.generate.call_count == 1
        assert fake_model.generate.call_args.kwargs["text"].endswith("旁白第二句。")
        assert sf.info(str(tmp_workspace / "output" / "segments" / "003_narrator.wav")).frames > 0


def test_missing_model_weights_give_clear_error(tmp_path):
    from ai_narrator.model import load_model

    with pytest.raises(FileNotFoundError, match="weights not found"):
        load_model(str(tmp_path / "no-model"))
