"""Regressions from review/p4-p5-review.md (F1, F3, F4, F5; F2 is in test_p4.py).

Ported from the reviewer's review/test_p4_p5_review.py. Fake models and temporary files only.
"""

import importlib.util
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import yaml

from ai_narrator.config import Config

ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def p4():
    return load_module("review_p4", ROOT / "experiments/p4.py")


@pytest.fixture
def cfg():
    return yaml.safe_load((ROOT / "experiments/p4_config.yaml").read_text(encoding="utf-8"))


def fake_tts():
    model = MagicMock()
    model.tts_model.sample_rate = 48000
    model.generate.return_value = np.zeros(480, dtype=np.float32)
    return model


# --- F3: changed settings are not silently reused ------------------------------------------


def test_changed_experiment_text_is_not_silently_reused(p4, cfg, tmp_path, monkeypatch):
    cfg["results_dir"] = str(tmp_path / "results")
    res = Path(cfg["results_dir"])
    res.mkdir()
    clip = p4.Clip(id="E1_test_r0", exp="E1", voice="narrator", mode="design", text="changed")
    (res / "clips.jsonl").write_text(json.dumps({"id": clip.id, "text": "old"}) + "\n", encoding="utf-8")
    monkeypatch.setattr(p4, "plan", lambda cfg: [clip])
    monkeypatch.setattr(p4, "seed_clips", lambda cfg: [])
    monkeypatch.setattr("ai_narrator.model.set_seed", lambda seed: None)
    model = fake_tts()
    p4.generate(cfg, model)
    assert model.generate.call_count == 1


def test_current_clips_are_reused_and_stale_ones_rescored(p4, cfg, tmp_path, monkeypatch):
    cfg["results_dir"] = str(tmp_path / "results")
    a = p4.Clip(id="E1_a_r0", exp="E1", voice="narrator", mode="design", text="甲", seed=1)
    b = p4.Clip(id="E1_b_r0", exp="E1", voice="narrator", mode="design", text="乙", seed=2)
    monkeypatch.setattr(p4, "plan", lambda cfg: [a, b])
    monkeypatch.setattr(p4, "seed_clips", lambda cfg: [])
    monkeypatch.setattr("ai_narrator.model.set_seed", lambda seed: None)
    model = fake_tts()
    p4.generate(cfg, model)
    assert model.generate.call_count == 2
    p4.generate(cfg, model)
    assert model.generate.call_count == 2  # nothing changed: everything reused

    b.text = "丙"  # edit one clip's text in the config
    p4.generate(cfg, model)
    assert model.generate.call_count == 3
    res = Path(cfg["results_dir"])
    clips = p4.read_jsonl(res / "clips.jsonl")
    assert clips["E1_b_r0"]["text"] == "丙" and clips["E1_a_r0"]["text"] == "甲"

    # a score made for the old audio is stale; the unchanged clip's score is kept
    scores = [{"id": "E1_a_r0", "clip_ver": p4.clip_version(clips["E1_a_r0"]), "measure_id": "M"},
              {"id": "E1_b_r0", "clip_ver": "old-version", "measure_id": "M"}]  # fmt: skip
    (res / "scores.jsonl").write_text("\n".join(json.dumps(s) for s in scores) + "\n", encoding="utf-8")
    scored = []

    class FakeEvaluator:
        measure_id = "M"

        def __init__(self, settings):
            self.speaker = SimpleNamespace(embed=lambda wav, sr: np.ones(2))

        def evaluate(self, wav, sr, text, seed):
            scored.append(text)
            return {"cer": 0.0, "speaker_sim": None, "asr_text": text, "flags": [], "signal": {}}

    monkeypatch.setattr("ai_narrator.qa.Evaluator", FakeEvaluator)
    p4.score(cfg)
    assert scored == ["丙"]


# --- F4: a fresh `all` run includes profiling -------------------------------------------


def test_fresh_all_includes_profiling(p4, cfg, tmp_path, monkeypatch):
    cfg["results_dir"] = str(tmp_path / "results")
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    def generate(cfg, model, only):
        seeds = Path(cfg["results_dir"]) / "seeds"
        seeds.mkdir(parents=True)
        for voice in cfg["voices"]:
            (seeds / f"{voice}.wav").touch()

    profile = MagicMock()
    loads = []
    monkeypatch.setattr(p4, "generate", generate)
    monkeypatch.setattr(p4, "profile", profile)
    monkeypatch.setattr(p4, "profile_threads", lambda *args: None)
    monkeypatch.setattr(p4, "score", lambda *args: None)
    monkeypatch.setattr(p4, "analyze", lambda *args: {})
    monkeypatch.setattr("ai_narrator.model.load_model", lambda *args: loads.append(1) or object())
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: None)))
    monkeypatch.setattr(sys, "argv", ["p4.py", "all", "--config", str(cfg_path)])
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    monkeypatch.setattr(sys, "stderr", io.StringIO())
    p4.main()
    assert profile.call_count == 1
    assert len(loads) == 2  # the profiled model is freshly loaded, not the one that generated


# --- F5: an interrupted demo QA run resumes ----------------------------------------------


def _demo(tmp_path, monkeypatch):
    demo = load_module("review_build_demo", ROOT / "scripts/build_demo.py")
    monkeypatch.setattr(demo, "RUNS", tmp_path / "output")
    monkeypatch.setattr(demo, "PROJECT", tmp_path)
    monkeypatch.setattr(demo, "config", lambda *args: Config())
    monkeypatch.setattr(demo, "run_complete", lambda *args: True)  # both baseline runs done
    base = tmp_path / "output" / "simplified"
    base.mkdir(parents=True)
    seg = {"index": 1, "status": "ok", "file": "001_narrator.wav", "metrics": {"cer": 0.5, "flags": []}}
    (base / "manifest.json").write_text(json.dumps({"segments": [seg]}), encoding="utf-8")
    synthesize = MagicMock()
    monkeypatch.setattr("ai_narrator.pipeline.synthesize", synthesize)
    return demo, synthesize


def test_demo_resumes_existing_incomplete_qa_manifest(tmp_path, monkeypatch):
    demo, synthesize = _demo(tmp_path, monkeypatch)
    qa = tmp_path / "output" / "qa"
    qa.mkdir(parents=True)
    (qa / "manifest.json").write_text(
        json.dumps({"segments": [{"index": 1, "status": "pending", "file": None}]}), encoding="utf-8"
    )
    demo.stage_generate(MagicMock())
    assert synthesize.called, "An existing QA manifest must not be treated as proof of completion"
    assert synthesize.call_args.kwargs["regenerate"] == {0}


def test_demo_qa_done_is_skipped_and_stale_baseline_rebuilds(tmp_path, monkeypatch):
    demo, synthesize = _demo(tmp_path, monkeypatch)
    demo.stage_generate(MagicMock())
    assert synthesize.call_count == 1
    demo.stage_generate(MagicMock())
    assert synthesize.call_count == 1  # finished and baseline unchanged: skipped

    base = tmp_path / "output" / "simplified" / "manifest.json"
    seg = {"index": 1, "status": "ok", "file": "001_narrator.wav", "metrics": {"cer": 0.0, "flags": []}}
    base.write_text(json.dumps({"segments": [seg]}), encoding="utf-8")  # baseline regenerated
    demo.stage_generate(MagicMock())
    assert synthesize.call_count == 2
    state = json.loads((tmp_path / "output" / "qa" / "qa_state.json").read_text(encoding="utf-8"))
    assert state["done"] and state["regenerate"] == [0]  # nothing fails: the worst segment is shown


# --- F1: the emotion-shift CI includes baseline uncertainty --------------------------------


def test_bootstrap_diff_ci(p4):
    est, lo, hi = p4.bootstrap_diff_ci([(np.full(10, 0.5), np.array([0.0, 1.0] * 5))])
    assert est == pytest.approx(0.0) and lo < 0 < hi  # baseline varies: the CI is not degenerate
    est, lo, hi = p4.bootstrap_diff_ci([(np.full(4, 1.0), np.full(4, 0.0)), (np.full(4, 0.0), np.full(4, 0.0))])
    assert est == pytest.approx(0.5) and lo == hi == pytest.approx(0.5)


def test_emotion_difference_ci_includes_baseline_uncertainty(p4, cfg, tmp_path, monkeypatch):
    pytest.importorskip("pandas")
    cfg.update(results_dir=str(tmp_path / "results"), report_dir=str(tmp_path / "report"))
    res = Path(cfg["results_dir"])
    embeddings = res / "embeddings"
    embeddings.mkdir(parents=True)
    for voice in cfg["voices"]:
        np.save(embeddings / f"S_{voice}.npy", [1.0, 0.0])
    for clip in p4.plan(cfg):
        row = {**p4.asdict(clip), "gen_time_s": 1.0, "audio_s": 1.0, "rtf": 1.0, "badcase_retries": 0}
        p4.append_jsonl(res / "clips.jsonl", row)
        # Treatment is constant but the measured baseline varies across repetitions.
        neutral = float(clip.meta["rep"] % 2) if clip.exp == "E2" and not clip.prefix else 0.5
        scores = dict.fromkeys(p4.EMOTION_LABELS, 0.0)
        scores.update(neutral=neutral, happy=1.0 - neutral)
        emo = {f"emo_{label}": value for label, value in scores.items()}
        p4.append_jsonl(res / "scores.jsonl", {"id": clip.id, "cer": 0.0, "speaker_sim": 1.0, "flags": [], **emo})
        np.save(embeddings / f"{clip.id}.npy", [1.0, 0.0])
    monkeypatch.setattr(p4, "plots", lambda *args: None)
    summary = p4.analyze(cfg)
    neutral = next(r for r in summary["E2"] if r["target"] == "neutral")
    assert neutral["ci_high"] - neutral["ci_low"] > 0.001, neutral
