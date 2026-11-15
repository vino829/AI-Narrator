"""
Resume / cache-reuse tests (P1).
Behaviour-level tests: they drive synthesize() end to end with a mocked model,
so they ran (and failed) against the pre-P1 filename-based resume logic.

Usage:
    cd Narrator/
    python -m pytest test_resume.py -v
"""

import json
import zlib
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import soundfile as sf

from test_phase3 import SAMPLE_RATE, tmp_workspace  # noqa: F401  (fixture)


def _wav_for_text(text: str) -> np.ndarray:
    """Deterministic, text-dependent waveform so files can be traced to their text."""
    rng = np.random.default_rng(zlib.crc32(text.encode("utf-8")))
    n = int(SAMPLE_RATE * (0.2 + (zlib.crc32(text.encode("utf-8")) % 5) * 0.05))
    return np.clip(0.3 * rng.standard_normal(n), -0.9, 0.9).astype(np.float32)


def _text_keyed_model(fail_if=None):
    """Mock model whose output depends on the prompt text.
    `fail_if(text) -> bool` makes generate() raise for matching prompts."""
    model = MagicMock()

    def gen(**kw):
        if fail_if and fail_if(kw["text"]):
            raise RuntimeError("simulated generation failure")
        return _wav_for_text(kw["text"])

    model.generate.side_effect = gen
    model.tts_model = MagicMock()
    model.tts_model.sample_rate = SAMPLE_RATE
    return model


def _run(ws: Path, model, **kw):
    from narrator import synthesize, DEFAULT_CONFIG

    with patch("narrator.load_model", return_value=model):
        synthesize(
            input_path=str(ws / "input" / "test_input.json"),
            voices_path=str(ws / "voices" / "voices.json"),
            output_dir=str(ws / "output"),
            model_path="dummy",
            config=kw.pop("config", DEFAULT_CONFIG),
            **kw,
        )


def _prompts(model) -> list[str]:
    return [c.kwargs["text"] for c in model.generate.call_args_list]


def _read(path: Path) -> np.ndarray:
    wav, _ = sf.read(str(path), dtype="float32")
    return wav


# ---------------------------------------------------------------------------
# Issue 1: failed segments must not be cached as silence
# ---------------------------------------------------------------------------

class TestFailedSegmentRetry:
    def test_failed_segment_not_saved_and_retried(self, tmp_workspace):
        seg_dir = tmp_workspace / "output" / "segments"

        first = _text_keyed_model(fail_if=lambda t: "角色A的台詞" in t)
        _run(tmp_workspace, first)
        # No placeholder file for the failed segment
        assert not (seg_dir / "002_角色A.wav").exists()

        second = _text_keyed_model()
        _run(tmp_workspace, second)
        # Only the previously failed segment is regenerated
        prompts = _prompts(second)
        assert len(prompts) == 1
        assert "角色A的台詞" in prompts[0]
        assert (seg_dir / "002_角色A.wav").exists()

    def test_failed_segment_recorded_in_manifest(self, tmp_workspace):
        model = _text_keyed_model(fail_if=lambda t: "角色A的台詞" in t)
        _run(tmp_workspace, model)

        manifest = json.loads((tmp_workspace / "output" / "manifest.json").read_text(encoding="utf-8"))
        statuses = {e["index"]: e["status"] for e in manifest["segments"]}
        assert statuses[2] == "failed"
        assert statuses[1] == "ok"
        assert statuses[4] == "skipped_empty"


# ---------------------------------------------------------------------------
# Issue 3: editing the input JSON must not reuse audio of a different line
# ---------------------------------------------------------------------------

class TestInsertSegment:
    def test_insert_regenerates_only_new_segment(self, tmp_workspace):
        input_path = tmp_workspace / "input" / "test_input.json"
        seg_dir = tmp_workspace / "output" / "segments"

        _run(tmp_workspace, _text_keyed_model())
        old_n2 = _read(seg_dir / "003_narrator.wav")   # 旁白第二句
        old_a4 = _read(seg_dir / "005_角色A.wav")      # 角色A第二句

        # Insert a new narrator line between segment 2 and 3
        data = json.loads(input_path.read_text(encoding="utf-8"))
        data["segments"].insert(2, {"role": "narrator", "text": "新插入的旁白。"})
        input_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

        model = _text_keyed_model()
        _run(tmp_workspace, model)

        prompts = _prompts(model)
        assert len(prompts) == 1
        assert "新插入的旁白" in prompts[0]

        # Files follow the new order and contain the right audio
        assert np.allclose(_read(seg_dir / "004_narrator.wav"), old_n2, atol=1e-3)
        assert np.allclose(_read(seg_dir / "006_角色A.wav"), old_a4, atol=1e-3)
        new_wav = _read(seg_dir / "003_narrator.wav")
        assert np.allclose(new_wav, _wav_for_text(prompts[0]), atol=1e-3)
        # Stale file from the old numbering is gone
        assert not (seg_dir / "005_角色A.wav").exists()

    def test_text_edit_regenerates_that_segment(self, tmp_workspace):
        input_path = tmp_workspace / "input" / "test_input.json"
        _run(tmp_workspace, _text_keyed_model())

        data = json.loads(input_path.read_text(encoding="utf-8"))
        data["segments"][2]["text"] = "旁白第二句（改過）。"
        input_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

        model = _text_keyed_model()
        _run(tmp_workspace, model)
        prompts = _prompts(model)
        assert len(prompts) == 1
        assert "改過" in prompts[0]


# ---------------------------------------------------------------------------
# More cache behaviour
# ---------------------------------------------------------------------------

class TestCacheBehaviour:
    def test_delete_segment_regenerates_nothing(self, tmp_workspace):
        input_path = tmp_workspace / "input" / "test_input.json"
        _run(tmp_workspace, _text_keyed_model())

        data = json.loads(input_path.read_text(encoding="utf-8"))
        del data["segments"][1]
        input_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

        model = _text_keyed_model()
        _run(tmp_workspace, model)
        assert model.generate.call_count == 0
        names = sorted(p.name for p in (tmp_workspace / "output" / "segments").glob("*.wav"))
        assert names == ["001_narrator.wav", "002_narrator.wav", "004_角色A.wav"]

    def test_duplicate_lines_share_cache(self, tmp_workspace):
        input_path = tmp_workspace / "input" / "test_input.json"
        data = json.loads(input_path.read_text(encoding="utf-8"))
        data["segments"].append({"role": "narrator", "text": "旁白第一句。"})  # same as #1
        input_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

        _run(tmp_workspace, _text_keyed_model())
        model = _text_keyed_model()
        _run(tmp_workspace, model)
        assert model.generate.call_count == 0
        seg_dir = tmp_workspace / "output" / "segments"
        assert np.allclose(_read(seg_dir / "001_narrator.wav"), _read(seg_dir / "006_narrator.wav"))

    def test_seed_file_content_change_invalidates(self, tmp_workspace):
        _run(tmp_workspace, _text_keyed_model())
        # Overwrite narrator's seed audio with different content
        sf.write(str(tmp_workspace / "voices" / "narrator.wav"), np.zeros(4800, dtype=np.float32), SAMPLE_RATE)

        model = _text_keyed_model()
        _run(tmp_workspace, model)
        # Both narrator lines regenerate, 角色A (no seed audio) does not
        assert model.generate.call_count == 2

    def test_config_change_invalidates(self, tmp_workspace):
        from narrator import DEFAULT_CONFIG

        _run(tmp_workspace, _text_keyed_model())
        cfg = {**DEFAULT_CONFIG, "generation": {**DEFAULT_CONFIG["generation"], "inference_timesteps": 20}}
        model = _text_keyed_model()
        _run(tmp_workspace, model, config=cfg)
        assert model.generate.call_count == 4

    def test_pause_change_does_not_invalidate(self, tmp_workspace):
        input_path = tmp_workspace / "input" / "test_input.json"
        _run(tmp_workspace, _text_keyed_model())
        data = json.loads(input_path.read_text(encoding="utf-8"))
        data["segments"][0]["paragraph_end"] = True
        data["segments"][0]["pause_after"] = 1200
        input_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

        model = _text_keyed_model()
        _run(tmp_workspace, model)
        assert model.generate.call_count == 0

    def test_crash_leftovers_in_staging_are_reused(self, tmp_workspace):
        """If a run dies after staging, the next run still finds the audio."""
        import manifest as mf

        _run(tmp_workspace, _text_keyed_model())
        out = tmp_workspace / "output"
        man = mf.load_manifest(out)
        staging = out / "segments" / mf.STAGING_DIR
        staging.mkdir()
        for e in man["segments"]:
            if e["file"]:
                (out / "segments" / e["file"]).replace(staging / (e["key"] + ".wav"))
                e["status"], e["file"] = "pending", None
        mf.save_manifest(out, man)

        model = _text_keyed_model()
        _run(tmp_workspace, model)
        assert model.generate.call_count == 0
        assert not staging.exists()


# ---------------------------------------------------------------------------
# Issue 4: sample rate
# ---------------------------------------------------------------------------

class TestSampleRate:
    def test_output_uses_model_sample_rate(self, tmp_workspace):
        model = _text_keyed_model()
        model.tts_model.sample_rate = 24000  # config says 48000
        _run(tmp_workspace, model)
        seg = tmp_workspace / "output" / "segments" / "001_narrator.wav"
        assert sf.info(str(seg)).samplerate == 24000
        assert sf.info(str(tmp_workspace / "output" / "測試書_第一章.wav")).samplerate == 24000
        manifest = json.loads((tmp_workspace / "output" / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["sample_rate"] == 24000

    def test_cached_segment_with_other_rate_regenerated(self, tmp_workspace):
        _run(tmp_workspace, _text_keyed_model())  # 48 kHz
        model = _text_keyed_model()
        model.tts_model.sample_rate = 24000
        _run(tmp_workspace, model)
        assert model.generate.call_count == 4


# ---------------------------------------------------------------------------
# Seeds and manifest content
# ---------------------------------------------------------------------------

class TestSeedAndManifest:
    def test_seed_not_passed_to_generate_and_recorded(self, tmp_workspace):
        import manifest as mf

        model = _text_keyed_model()
        with patch("narrator.set_seed") as set_seed:
            _run(tmp_workspace, model)
        assert all("seed" not in c.kwargs for c in model.generate.call_args_list)

        man = mf.load_manifest(tmp_workspace / "output")
        ok = [e for e in man["segments"] if e["status"] == "ok"]
        assert [c.args[0] for c in set_seed.call_args_list] == [e["seed"] for e in ok]
        for e in ok:
            assert e["seed"] == mf.derive_seed(e["key"])
            assert e["origin"] == "generated"
            assert e["duration_s"] > 0 and e["gen_time_s"] >= 0
            assert e["metrics"] == {}

    def test_seed_is_deterministic_across_runs(self, tmp_workspace):
        import manifest as mf

        _run(tmp_workspace, _text_keyed_model(), force=True)
        first = [e["seed"] for e in mf.load_manifest(tmp_workspace / "output")["segments"]]
        _run(tmp_workspace, _text_keyed_model(), force=True)
        second = [e["seed"] for e in mf.load_manifest(tmp_workspace / "output")["segments"]]
        assert first == second

    def test_cli_seed_override_regenerates_and_records(self, tmp_workspace):
        import manifest as mf

        _run(tmp_workspace, _text_keyed_model())
        model = _text_keyed_model()
        _run(tmp_workspace, model, seed=1234)
        assert model.generate.call_count == 4
        seeds = {e["seed"] for e in mf.load_manifest(tmp_workspace / "output")["segments"] if e["status"] == "ok"}
        assert seeds == {1234}


# ---------------------------------------------------------------------------
# Migration of pre-manifest segments
# ---------------------------------------------------------------------------

class TestMigrate:
    def _legacy(self, ws: Path):
        """Simulate the old pipeline: files named NNN_role.wav, no manifest,
        and a silent placeholder for a failed segment."""
        seg_dir = ws / "output" / "segments"
        seg_dir.mkdir(parents=True)
        sf.write(str(seg_dir / "001_narrator.wav"), _wav_for_text("a"), SAMPLE_RATE)
        sf.write(str(seg_dir / "002_角色A.wav"), np.zeros(SAMPLE_RATE, dtype=np.float32), SAMPLE_RATE)
        sf.write(str(seg_dir / "003_narrator.wav"), _wav_for_text("c"), SAMPLE_RATE)
        sf.write(str(seg_dir / "005_角色A.wav"), _wav_for_text("e"), SAMPLE_RATE)
        sf.write(str(seg_dir / "099_old.wav"), _wav_for_text("x"), SAMPLE_RATE)
        return seg_dir

    def _migrate(self, ws: Path, **kw):
        from migrate import migrate_legacy
        from narrator import DEFAULT_CONFIG

        return migrate_legacy(
            input_path=str(ws / "input" / "test_input.json"),
            voices_path=str(ws / "voices" / "voices.json"),
            output_dir=str(ws / "output"),
            config=DEFAULT_CONFIG,
            model_path="dummy",
            **kw,
        )

    def test_dry_run_reports_and_writes_nothing(self, tmp_workspace):
        self._legacy(tmp_workspace)
        report = self._migrate(tmp_workspace, ignore_mtime=True)
        assert report["adopt"] == [1, 3, 5]
        assert [i for i, _ in report["regenerate"]] == [2]
        assert "silent" in report["regenerate"][0][1]
        assert report["unmatched_files"] == ["099_old.wav"]
        assert not (tmp_workspace / "output" / "manifest.json").exists()

    def test_apply_then_generate_reuses_adopted(self, tmp_workspace):
        seg_dir = self._legacy(tmp_workspace)
        self._migrate(tmp_workspace, apply=True, ignore_mtime=True)

        model = _text_keyed_model()
        _run(tmp_workspace, model)
        prompts = _prompts(model)
        assert len(prompts) == 1 and "角色A的台詞" in prompts[0]
        assert np.allclose(_read(seg_dir / "001_narrator.wav"), _wav_for_text("a"), atol=1e-3)

        man = json.loads((tmp_workspace / "output" / "manifest.json").read_text(encoding="utf-8"))
        by_idx = {e["index"]: e for e in man["segments"]}
        assert by_idx[1]["origin"] == "migrated" and by_idx[1]["seed"] is None
        assert by_idx[2]["origin"] == "generated"

    def test_files_older_than_input_rejected(self, tmp_workspace):
        import os

        self._legacy(tmp_workspace)
        input_path = tmp_workspace / "input" / "test_input.json"
        future = input_path.stat().st_mtime + 3600
        os.utime(input_path, (future, future))
        report = self._migrate(tmp_workspace)
        assert report["adopt"] == []
        assert all("older" in r for _, r in report["regenerate"])

    def test_refuses_when_manifest_exists(self, tmp_workspace):
        import pytest

        _run(tmp_workspace, _text_keyed_model())
        with pytest.raises(ValueError, match="already exists"):
            self._migrate(tmp_workspace)
