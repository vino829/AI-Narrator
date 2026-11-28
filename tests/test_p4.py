"""experiments/p4.py: planning, prompt building, statistics and analysis (no GPU, no models)."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def p4():
    spec = importlib.util.spec_from_file_location("p4", ROOT / "experiments" / "p4.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["p4"] = mod  # dataclasses with postponed annotations need the module registered
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def cfg():
    return yaml.safe_load((ROOT / "experiments" / "p4_config.yaml").read_text(encoding="utf-8"))


def test_plan_sizes_and_unique_ids(p4, cfg):
    clips = p4.plan(cfg)
    ids = [c.id for c in clips]
    assert len(ids) == len(set(ids))
    n_voices = len(cfg["voices"])
    count = {e: sum(c.exp == e for c in clips) for e in ("E1", "E2", "E2b", "E3", "E4a", "E4b")}
    assert count["E1"] == n_voices * cfg["e1"]["reps"]
    assert count["E2"] == n_voices * len(cfg["e2"]["emotions"]) * len(cfg["e2"]["cfgs"]) * cfg["e2"]["reps"]
    assert count["E3"] == n_voices * len(cfg["e3"]["sentences"]) * cfg["e3"]["reps"] * 2
    assert count["E4a"] == n_voices * len(cfg["e4a"]["sentences"]) * cfg["e4a"]["reps"] * 2
    assert count["E4b"] == len(cfg["e4b"]["voices"]) * len(cfg["e4b"]["lengths"]) * cfg["e4b"]["reps"]


def test_seeds_are_deterministic_and_distinct(p4, cfg):
    a, b = p4.plan(cfg), p4.plan(cfg)
    assert [c.seed for c in a] == [c.seed for c in b]
    # one seed per generation unit: compared conditions (E3 mode, E4a script) form one unit
    units = {c.id.rsplit("_", 1)[0] if c.exp in ("E3", "E4a") else c.id for c in a}
    assert len({c.seed for c in a}) > 0.99 * len(units)


@pytest.mark.parametrize("experiment", ["E3", "E4a"])
def test_paired_conditions_use_same_sampling_seed(p4, cfg, experiment):
    """Review F2: the compared conditions must differ only in the condition, not the sampling seed."""
    pairs: dict[str, list[int]] = {}
    for c in p4.plan(cfg):
        if c.exp == experiment:
            pairs.setdefault(c.id.rsplit("_", 1)[0], []).append(c.seed)
    assert pairs and all(len(s) == 2 and len(set(s)) == 1 for s in pairs.values())


def test_build_kwargs_modes(p4, cfg, tmp_path):
    clips = {c.id: c for c in p4.plan(cfg)}
    design = p4.build_kwargs(clips["E2b_narrator_e2_r0"], cfg, tmp_path)  # 開心 in the description
    assert design["text"].startswith("(中年男性") and "，开心)" in design["text"] and "reference_wav_path" not in design

    base = p4.build_kwargs(clips["E2_narrator_e0_c1.5_r0"], cfg, tmp_path)  # no prefix
    assert not base["text"].startswith("(") and base["cfg_value"] == 1.5
    assert base["reference_wav_path"].endswith("narrator.wav")

    ctrl = p4.build_kwargs(clips["E3_young_f_s0_r0_controllable"], cfg, tmp_path)
    assert ctrl["text"].startswith("(语气平稳自然)")  # production neutral prefix, simplified
    ult = p4.build_kwargs(clips["E3_young_f_s0_r0_ultimate"], cfg, tmp_path)
    assert ult["prompt_wav_path"] == ult["reference_wav_path"] and ult["prompt_text"].startswith("这是")


def test_build_kwargs_script(p4, cfg, tmp_path):
    clips = {c.id: c for c in p4.plan(cfg)}
    orig = p4.build_kwargs(clips["E4a_narrator_s0_r0_original"], cfg, tmp_path)
    simp = p4.build_kwargs(clips["E4a_narrator_s0_r0_simplified"], cfg, tmp_path)
    assert "菸" in orig["text"] and "烟" in simp["text"]
    assert orig["prompt_text"] == cfg["audition_text"]


def test_cut_passage(p4):
    text = "一二三，四五六七。八九十！"
    assert p4.cut_passage(text, 2) == "一二三，"
    assert p4.cut_passage(text, 5) == "一二三，四五六七。"
    assert p4.cut_passage(text, 99) == text


def test_stats_helpers(p4):
    m, lo, hi = p4.bootstrap_ci([1.0, 1.0, 1.0])
    assert (m, lo, hi) == (1.0, 1.0, 1.0)
    m, lo, hi = p4.bootstrap_ci(np.arange(100))
    assert lo < m < hi
    e = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    assert sorted(np.round(p4.pairwise(e), 3)) == [0.0, 0.707, 0.707]
    assert p4.cross(e[:1], e[1:]).round(3).tolist() == [0.0, 0.707]


def test_parse_emotion_labels(p4):
    out = p4.parse_emotion(["生气/angry", "中立/neutral", "<unk>"], [0.2, 0.7, 0.1])
    assert out["angry"] == 0.2 and out["neutral"] == 0.7 and out["unknown"] == 0.1
    assert set(out) == set(p4.EMOTION_LABELS)


def test_badcase_counter(p4):
    with p4.BadcaseCounter() as bc:
        print("  Badcase detected, audio_text_ratio=7.1, retrying...", file=sys.stderr)
        print("other", file=sys.stderr)
    assert bc.count == 1 and sys.stderr is bc._stderr


def test_analyze_on_synthetic_results(p4, cfg, tmp_path, monkeypatch):
    """End to end on fake results: every table, plot and summary key is produced."""
    pytest.importorskip("pandas")
    pytest.importorskip("matplotlib")
    small = json.loads(json.dumps(cfg))
    small.update(results_dir=str(tmp_path / "res"), report_dir=str(tmp_path / "rep"))
    small["e2"]["reps"] = 2
    small["e3"]["sentences"] = small["e3"]["sentences"][:3]
    small["e4a"]["sentences"] = small["e4a"]["sentences"][:3]
    small["e4b"]["reps"] = 2
    monkeypatch.setattr(p4, "ROOT", Path("/"))  # paths in `small` are absolute
    res = Path(small["results_dir"])
    (res / "embeddings").mkdir(parents=True)
    rng = np.random.default_rng(0)
    for v in small["voices"]:
        np.save(res / "embeddings" / f"S_{v}.npy", rng.normal(size=8))
    clips, scores = [], []
    for c in p4.plan(small):
        clips.append({**p4.asdict(c), "gen_time_s": 1.0, "audio_s": 1.0, "rtf": 1.0, "badcase_retries": 0})
        emo = dict(zip(p4.EMOTION_LABELS, rng.dirichlet(np.ones(9)).tolist(), strict=True))
        metrics = {"cer": float(rng.uniform(0, 0.2)), "speaker_sim": float(rng.uniform(0.7, 0.9)), "flags": []}
        scores.append({"id": c.id, **metrics, **{f"emo_{k}": x for k, x in emo.items()}})
        np.save(res / "embeddings" / f"{c.id}.npy", rng.normal(size=8))
    for name, rows in (("clips.jsonl", clips), ("scores.jsonl", scores)):
        (res / name).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")

    summary = p4.analyze(small)
    rep = Path(small["report_dir"])
    for name in ("clips.csv", "e1_pairwise_similarity.csv", "e2_emotion_prefix.csv", "e2b_design_emotion.csv",
                 "e3_clone_mode_paired.csv", "e4a_script_paired.csv", "e4b_length.csv", "summary.json",
                 "e1_consistency.png", "e2_emotion_prefix.png", "e3_e4a_paired_cer.png", "e4b_length.png"):  # fmt: skip
        assert (rep / name).is_file(), name
    assert {"E1", "E2", "E2b", "E3", "E4a", "E4b", "all_clips"} <= set(summary)
    assert summary["E3"]["cer"]["n_pairs"] == len(small["voices"]) * 3 * small["e3"]["reps"]
