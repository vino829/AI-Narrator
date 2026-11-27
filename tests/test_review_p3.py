"""Regressions from review/p2-fixes-p3-review.md (F1-F5).

Ported from the reviewer's review/test_p2_p3_regressions.py; the F5 test passes
the input path, which regenerate_indices() now needs to map indices by content.
Extra cases the review asked for: a third run, every attempt failing, recovery
after a crash, and a signal-settings change.
"""

import json
from typing import cast
from unittest.mock import MagicMock

import numpy as np
import pytest
import soundfile as sf

from ai_narrator import manifest as mf
from ai_narrator import pipeline
from ai_narrator.cli import build_parser, map_to_current, regenerate_indices
from ai_narrator.config import Config, ModelSettings, QASettings, QAThresholds
from ai_narrator.qa import Evaluator
from ai_narrator.qa.runner import evaluate_chapter


@pytest.fixture
def case(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "set_seed", lambda seed: None)
    monkeypatch.setattr(pipeline, "_progress", lambda items, total: items)
    voices = tmp_path / "voices" / "voices.json"
    voices.parent.mkdir()
    voices.write_text('{"narrator": {}}', encoding="utf-8")
    inp = tmp_path / "input.json"
    inp.write_text(json.dumps({"segments": [{"role": "narrator", "text": "hello"}]}), encoding="utf-8")
    settings = QASettings(
        max_attempts=1,
        thresholds=QAThresholds(cer_max=0.2, speaker_sim_min=None, fail_flags=[]),
    )
    cfg = Config(model=ModelSettings(path=tmp_path / "no-model"), qa=settings)
    model = MagicMock()
    model.tts_model.sample_rate = 48000
    model.generate.return_value = np.full(4800, 0.1, dtype=np.float32)
    return {"input_path": inp, "voices_path": voices, "output_dir": tmp_path / "output", "config": cfg, "model": model}


def evaluator(case, text="hello", name="fake-asr"):
    asr = MagicMock()
    asr.name = name
    asr.transcribe.return_value = text
    speaker = MagicMock()
    speaker.name = "fake-speaker"
    return Evaluator(case["config"].qa, asr=asr, speaker=speaker)


def audio_path(case, index=1):
    return case["output_dir"] / "segments" / f"{index:03d}_narrator.wav"


def amp(path) -> float:
    return round(float(sf.read(str(path), dtype="float32")[0][0]), 1)


# --- F3: a previous take that wins keeps its provenance ---------------------------


def test_previous_winner_preserves_provenance(case):
    before = pipeline.synthesize(**case, qa=evaluator(case))["segments"][0]
    after = pipeline.synthesize(**case, qa=evaluator(case, "wrong"), regenerate={0})["segments"][0]
    fields = ("origin", "seed", "gen_time_s", "rtf")
    assert {k: after[k] for k in fields} == {k: before[k] for k in fields}
    assert [t["chosen"] for t in after["attempts"]] == [True, False]


def test_previous_winner_keeps_history_on_next_resume(case):
    pipeline.synthesize(**case, qa=evaluator(case))
    pipeline.synthesize(**case, qa=evaluator(case, "wrong"), regenerate={0})
    resumed = pipeline.synthesize(**case)["segments"][0]
    assert len(resumed["attempts"]) == 2
    assert resumed["metrics"]["cer"] == 0


# --- F1: a failing regeneration never loses the previous take --------------------


def test_generation_exception_does_not_discard_previous_audio(case):
    pipeline.synthesize(**case, qa=evaluator(case))
    original = audio_path(case).read_bytes()
    case["model"].generate.side_effect = RuntimeError("simulated TTS failure")
    result = pipeline.synthesize(**case, qa=evaluator(case), regenerate={0})["segments"][0]
    assert result["status"] == "ok", "A valid prior take must remain available when all new takes fail"
    assert audio_path(case).read_bytes() == original


def test_all_attempts_failing_keeps_previous_take_without_qa(case):
    pipeline.synthesize(**case)
    original = audio_path(case).read_bytes()
    case["model"].generate.side_effect = RuntimeError("simulated TTS failure")
    result = pipeline.synthesize(**case, regenerate={0})["segments"][0]
    assert result["status"] == "ok" and audio_path(case).read_bytes() == original
    assert result["origin"] == "generated" and result["seed"] is not None


def test_all_retries_failing_with_qa_keeps_previous_take(case):
    case["config"].qa.max_attempts = 3
    pipeline.synthesize(**case, qa=evaluator(case))
    original = audio_path(case).read_bytes()
    case["model"].generate.side_effect = RuntimeError("simulated TTS failure")
    result = pipeline.synthesize(**case, qa=evaluator(case), regenerate={0})["segments"][0]
    assert case["model"].generate.call_count == 4  # 1 original + 3 failed attempts
    assert result["status"] == "ok" and audio_path(case).read_bytes() == original
    assert len(result["attempts"]) == 4 and sum(t["chosen"] for t in result["attempts"]) == 1


def test_qa_exception_does_not_destroy_previous_audio(case):
    pipeline.synthesize(**case, qa=evaluator(case))
    original = audio_path(case).read_bytes()
    broken = evaluator(case)
    cast(MagicMock, broken.asr).transcribe.side_effect = RuntimeError("simulated ASR failure")
    with pytest.raises(RuntimeError, match="simulated ASR failure"):
        pipeline.synthesize(**case, qa=broken, regenerate={0})
    remaining = list((case["output_dir"] / "segments").rglob("*.wav"))
    assert any(p.read_bytes() == original for p in remaining)


def test_crash_during_regeneration_then_resume_recovers_previous_take(case):
    before = pipeline.synthesize(**case, qa=evaluator(case))["segments"][0]
    original = audio_path(case).read_bytes()
    broken = evaluator(case)
    cast(MagicMock, broken.asr).transcribe.side_effect = RuntimeError("simulated crash")
    with pytest.raises(RuntimeError):
        pipeline.synthesize(**case, qa=broken, regenerate={0})
    case["model"].generate.reset_mock()
    resumed = pipeline.synthesize(**case)["segments"][0]  # plain resume, no QA
    assert case["model"].generate.call_count == 0
    assert audio_path(case).read_bytes() == original
    assert (resumed["origin"], resumed["seed"]) == (before["origin"], before["seed"])


# --- F2: repeated lines keep their own takes across runs -------------------------


def test_duplicate_lines_preserve_selected_takes_on_resume(case):
    case["input_path"].write_text(
        json.dumps({"segments": [{"role": "narrator", "text": "hello"}] * 2}), encoding="utf-8"
    )
    pipeline.synthesize(**case)
    case["model"].generate.return_value = np.full(4800, 0.7, dtype=np.float32)
    selected = pipeline.synthesize(**case, regenerate={1})
    before = [audio_path(case, i).read_bytes() for i in (1, 2)]
    assert before[0] != before[1]
    case["model"].generate.reset_mock()
    resumed = pipeline.synthesize(**case)
    assert case["model"].generate.call_count == 0
    after = [audio_path(case, i).read_bytes() for i in (1, 2)]
    assert after == before, "Unchanged input must keep each segment's selected take"
    assert [e["seed"] for e in resumed["segments"]] == [e["seed"] for e in selected["segments"]]


def test_duplicate_lines_stay_consistent_over_three_runs(case):
    case["input_path"].write_text(
        json.dumps({"segments": [{"role": "narrator", "text": "hello"}] * 2}), encoding="utf-8"
    )
    pipeline.synthesize(**case, qa=evaluator(case))
    case["model"].generate.return_value = np.full(4800, 0.7, dtype=np.float32)
    # without QA the new take replaces the old (with QA a tie keeps the previous take)
    pipeline.synthesize(**case, regenerate={1})
    second = pipeline.synthesize(**case, qa=evaluator(case))  # scores the new take
    for _ in range(2):
        man = pipeline.synthesize(**case, qa=evaluator(case))
    assert [amp(audio_path(case, i)) for i in (1, 2)] == [0.1, 0.7]
    for a, b in zip(second["segments"], man["segments"], strict=True):
        assert (a["seed"], a["attempts"], a["metrics"]) == (b["seed"], b["attempts"], b["metrics"])
    assert man["segments"][1]["seed"] != man["segments"][0]["seed"]


# --- F4: metrics measured another way are recomputed ------------------------------


def test_qa_model_change_refreshes_cached_metrics(case):
    pipeline.synthesize(**case, qa=evaluator(case, name="fake-asr-A"))
    case["config"].qa.asr_model = "fake-asr-B"
    replacement = evaluator(case, text="wrong", name="fake-asr-B")
    case["model"].generate.reset_mock()
    result = pipeline.synthesize(**case, qa=replacement)["segments"][0]
    assert case["model"].generate.call_count == 0
    assert result["metrics"]["asr_model"] == "fake-asr-B"
    assert replacement.evaluated == 1


def test_signal_settings_change_refreshes_metrics_but_thresholds_do_not(case):
    pipeline.synthesize(**case, qa=evaluator(case))
    case["config"].qa.thresholds.cer_max = 0.5  # judgment only
    ev = evaluator(case)
    pipeline.synthesize(**case, qa=ev)
    assert ev.evaluated == 0
    case["config"].qa.signal.max_gap_s = 0.5  # changes what is measured
    ev = evaluator(case)
    pipeline.synthesize(**case, qa=ev)
    assert ev.evaluated == 1


def test_runner_reuse_metrics_uses_measure_id(case):
    pipeline.synthesize(**case, qa=evaluator(case))
    ev = evaluator(case)
    evaluate_chapter(**{k: case[k] for k in ("input_path", "voices_path", "output_dir", "config")},
                     evaluator=ev, reuse_metrics=True)  # fmt: skip
    assert ev.evaluated == 0
    case["config"].qa.speaker_model = "other"
    ev = evaluator(case)
    evaluate_chapter(**{k: case[k] for k in ("input_path", "voices_path", "output_dir", "config")},
                     evaluator=ev, reuse_metrics=True)  # fmt: skip
    assert ev.evaluated == 1


# --- F5: --regenerate-worst follows content, not stale indices --------------------


def test_worst_selection_tracks_content_after_insert(case):
    original = [{"role": "narrator", "text": text} for text in ("good", "bad")]
    case["input_path"].write_text(json.dumps({"segments": original}), encoding="utf-8")
    man = pipeline.synthesize(**case)
    for e, score in zip(man["segments"], (0.0, 0.8), strict=True):
        e["metrics"] = {"qa_version": 1, "cer": score, "flags": []}
    mf.save_manifest(case["output_dir"], man)
    current = [{"role": "narrator", "text": "inserted"}, *original]
    case["input_path"].write_text(json.dumps({"segments": current}), encoding="utf-8")
    args = build_parser().parse_args(["generate", "-p", "demo", "-c", "input.json", "--regenerate-worst", "1"])
    regen = regenerate_indices(args, case["config"], case["output_dir"], case["input_path"])
    assert regen == {2}
    paths = {k: v for k, v in case.items() if k != "model"}
    result = pipeline.preview(**paths, regenerate=regen)
    assert 3 in result["generate"] and 2 in result["reuse"], result


def test_map_to_current_handles_duplicates_and_edits():
    old = [
        {"index": 1, "role": "a", "text": "x"},
        {"index": 2, "role": "a", "text": "x"},
        {"index": 3, "role": "a", "text": "edited away"},
    ]
    cur = [{"role": "a", "text": "new"}, {"role": "a", "text": "x"}, {"role": "a", "text": "x"}]
    assert map_to_current(old, cur) == {1: 1, 2: 2, 3: None}


def test_regenerate_number_out_of_range(case):
    from ai_narrator.cli import CLIError

    args = build_parser().parse_args(["generate", "-p", "demo", "-c", "input.json", "--regenerate", "5"])
    with pytest.raises(CLIError, match="has 1 segments"):
        regenerate_indices(args, case["config"], case["output_dir"], case["input_path"])


def test_previous_take_without_history_is_recorded(case):
    """Found on the ch01 GPU run: a migrated take (no attempts) that wins must be
    the one `chosen` record, and its metrics must stay in the history."""
    pipeline.synthesize(**case, qa=evaluator(case))
    man = mf.load_manifest(case["output_dir"])
    assert man is not None
    man["segments"][0].update(attempts=[], origin="migrated", seed=None)  # pre-P3 / migrated entry
    mf.save_manifest(case["output_dir"], man)
    result = pipeline.synthesize(**case, qa=evaluator(case, "wrong"), regenerate={0})["segments"][0]
    assert result["origin"] == "migrated"
    assert [t["attempt"] for t in result["attempts"]] == [None, 1]
    assert [t["chosen"] for t in result["attempts"]] == [True, False]
    assert result["attempts"][0]["metrics"]["cer"] == 0.0

    # and when the new take wins, the old record stays but is no longer chosen
    man = mf.load_manifest(case["output_dir"])
    assert man is not None
    man["segments"][0]["attempts"] = []
    mf.save_manifest(case["output_dir"], man)
    case["config"].qa.thresholds.cer_max = 0.2
    ev = evaluator(case)
    cast(MagicMock, ev.asr).transcribe.side_effect = lambda wav, sr: "hello"
    old = mf.load_manifest(case["output_dir"])
    assert old is not None
    old["segments"][0]["metrics"]["cer"] = 0.9  # previous take was bad
    mf.save_manifest(case["output_dir"], old)
    result = pipeline.synthesize(**case, qa=ev, regenerate={0})["segments"][0]
    assert [t["chosen"] for t in result["attempts"]] == [False, True]
