"""QA metrics, gate, retries, selective regeneration and reports (fake model / ASR / speaker)."""

import json
import re
from unittest.mock import MagicMock

import numpy as np
import pytest
import soundfile as sf

from ai_narrator import manifest as mf
from ai_narrator.config import Config, GenerationSettings, ModelSettings, QASettings, QAThresholds, SignalSettings
from ai_narrator.pipeline import synthesize
from ai_narrator.qa import QA_VERSION, Evaluator, badness, failures
from ai_narrator.qa.report import build_report
from ai_narrator.qa.runner import check_seeds, evaluate_chapter
from ai_narrator.qa.signals import signal_metrics
from ai_narrator.qa.text import cer, edit_distance, normalize

from conftest import SAMPLE_RATE, chapter_kwargs

# ---------------------------------------------------------------------------
# Text normalization and CER
# ---------------------------------------------------------------------------


class TestText:
    def test_normalize_traditional_punctuation_width(self):
        assert normalize("「這裡，說話！」ＡＢ１") == "这里说话ab1"

    def test_cer_ignores_script_and_punctuation(self):
        assert cer("他看著窗外的雨，嘆了口氣。", "他看着窗外的雨叹了口气") == 0.0

    def test_cer_counts_edits(self):
        assert edit_distance("abcd", "abxd") == 1
        assert cer("一二三四", "一二四") == pytest.approx(0.25)

    def test_cer_insertions_can_exceed_one(self):
        assert cer("好", "好好好") == pytest.approx(2.0)

    def test_cer_empty_reference(self):
        assert cer("……！", "什么") is None


# ---------------------------------------------------------------------------
# Signal checks
# ---------------------------------------------------------------------------

SR = 16000


def tone(seconds: float, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(SR * seconds), dtype=np.float32)


CFG = SignalSettings()


class TestSignals:
    def test_clean_segment_has_no_flags(self):
        wav = np.concatenate([silence(0.1), tone(2.0), silence(0.2)])
        m = signal_metrics(wav, SR, n_chars=10, cfg=CFG)
        assert m["flags"] == []
        assert m["speech_s"] == pytest.approx(2.0, abs=0.05)
        assert m["chars_per_s"] == pytest.approx(5.0, abs=0.2)

    def test_clipping(self):
        wav = np.concatenate([tone(1.0, amp=1.5).clip(-1, 1), silence(0.2)])
        assert "clipping" in signal_metrics(wav, SR, 5, CFG)["flags"]

    def test_long_gap(self):
        wav = np.concatenate([tone(0.5), silence(2.0), tone(0.5), silence(0.2)])
        m = signal_metrics(wav, SR, 5, CFG)
        assert "long_gap" in m["flags"] and m["max_gap_s"] == pytest.approx(2.0, abs=0.05)

    def test_truncated_tail(self):
        assert "truncated" in signal_metrics(tone(1.0), SR, 5, CFG)["flags"]

    def test_speech_rate(self):
        wav = np.concatenate([tone(1.0), silence(0.2)])
        assert "too_fast" in signal_metrics(wav, SR, 20, CFG)["flags"]
        assert "too_slow" in signal_metrics(np.concatenate([tone(5.0), silence(0.2)]), SR, 4, CFG)["flags"]
        assert signal_metrics(wav, SR, 3, CFG)["flags"] == []  # rate not judged under 4 characters

    def test_no_speech(self):
        assert "no_speech" in signal_metrics(silence(1.0), SR, 5, CFG)["flags"]
        # one-character interjections (嗯) are often shorter than 0.2 s: not flagged
        short = np.concatenate([silence(0.3), tone(0.1), silence(0.3)])
        assert "no_speech" not in signal_metrics(short, SR, 1, CFG)["flags"]


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

_PREFIX = re.compile(r"^\(.*?\)")


class Harness:
    """Fake TTS + ASR + speaker. Take n (1-based, global) is 'good' if good(n).

    A good take transcribes to the segment text; a bad one to garbage. The wav
    amplitude encodes the take number, so files can be traced to takes.
    """

    def __init__(self, good=lambda n: True):
        self.good = good
        self.takes = 0
        self.last_text = ""
        self.model = MagicMock()
        self.model.generate.side_effect = self._generate
        self.model.tts_model.sample_rate = SAMPLE_RATE
        self.asr = MagicMock()
        self.asr.name = "fake-asr"
        self.asr.transcribe.side_effect = self._transcribe
        self.speaker = MagicMock()
        self.speaker.name = "fake-spk"
        self.speaker.embed.side_effect = lambda wav, sr: np.array([1.0, 0.0])

    def _generate(self, **kw):
        self.takes += 1
        self.last_text = _PREFIX.sub("", kw["text"])
        n = SAMPLE_RATE // 2
        wav = np.full(n, 0.01 * self.takes, dtype=np.float32)
        wav[: n // 2] = 0.3 * np.sin(np.arange(n // 2) / 5)
        wav[-n // 10 :] = 0
        return wav

    def _transcribe(self, wav, sr):
        return self.last_text if self.good(self.takes) else "完全錯誤的轉寫內容"

    def evaluator(self, **qa_kw) -> Evaluator:
        return Evaluator(QASettings(**qa_kw), asr=self.asr, speaker=self.speaker)


def config(**qa_kw) -> Config:
    return Config(
        model=ModelSettings(path="no-such-model"),  # pyright: ignore[reportArgumentType]
        generation=GenerationSettings(clone_mode="controllable"),
        qa=QASettings(**qa_kw),
    )


def run(ws, h: Harness, qa_kw: dict | None = None, use_qa: bool = True, **kw):
    qa_kw = qa_kw or {}
    ev = h.evaluator(**qa_kw) if use_qa else None
    return synthesize(**chapter_kwargs(ws), config=config(**qa_kw), model=h.model, qa=ev, **kw)


ONE_TAKE = {"max_attempts": 1}  # isolate the previous-vs-new comparison from retries


def entries(man):
    return [e for e in man["segments"] if e["status"] == "ok"]


# ---------------------------------------------------------------------------
# Evaluator and gate
# ---------------------------------------------------------------------------


class TestEvaluator:
    def test_metrics_with_and_without_seed(self, tmp_workspace):
        h = Harness()
        ev = h.evaluator()
        h.last_text = "你好世界"
        wav = np.concatenate([silence(0.1), tone(1.0), silence(0.2)])
        seed = str(tmp_workspace / "voices" / "narrator.wav")
        m = ev.evaluate(wav, SR, "你好，世界！", seed)
        assert m["cer"] == 0.0 and m["speaker_sim"] == pytest.approx(1.0) and m["asr_text"] == "你好世界"
        assert m["asr_model"] == "fake-asr" and m["speaker_model"] == "fake-spk"
        assert ev.evaluate(wav, SR, "你好", None)["speaker_sim"] is None
        ev.evaluate(wav, SR, "你好", seed)
        # seed embedding computed once (cached), segment embedded twice
        assert h.speaker.embed.call_count == 3

    def test_failures_and_badness(self):
        m = {"cer": 0.3, "speaker_sim": 0.5, "flags": ["truncated"]}
        assert failures(m, QAThresholds(cer_max=None, speaker_sim_min=None, fail_flags=[])) == []
        th = QAThresholds(cer_max=0.1, speaker_sim_min=0.6, fail_flags=["truncated"])
        assert len(failures(m, th)) == 3
        good = {"cer": 0.0, "speaker_sim": 0.9, "flags": []}
        short = {"cer": 0.0, "speaker_sim": 0.3, "flags": [], "signal": {"duration_s": 1.1}}
        assert failures(short, th) == []  # similarity not gated under speaker_sim_min_duration_s
        assert failures({**short, "signal": {"duration_s": 2.5}}, th) == ["speaker_sim 0.300 < 0.6"]
        assert badness(m, th) > badness(good, th)
        off = QAThresholds(cer_max=None, speaker_sim_min=None, fail_flags=[])
        assert badness({"cer": 0.2}, off) > badness({"cer": 0.1}, off)


# ---------------------------------------------------------------------------
# Pipeline integration
# ---------------------------------------------------------------------------


class TestPipelineQA:
    def test_qa_off_records_single_take_without_metrics(self, tmp_workspace):
        man = run(tmp_workspace, Harness(), use_qa=False)
        for e in entries(man):
            assert e["metrics"] == {}
            assert [t["attempt"] for t in e["attempts"]] == [0] and e["attempts"][0]["chosen"]
        assert not (tmp_workspace / "output" / "qa_report.md").exists()

    def test_measure_only_without_thresholds(self, tmp_workspace):
        h = Harness(good=lambda n: False)  # every take "bad", but no thresholds -> no retry
        no_gate = {"cer_max": None, "speaker_sim_min": None, "fail_flags": []}
        man = run(tmp_workspace, h, {"max_attempts": 3, "thresholds": no_gate})
        assert h.model.generate.call_count == 4
        assert all(e["metrics"]["cer"] > 0 for e in entries(man))
        assert (tmp_workspace / "output" / "qa_report.md").is_file()
        assert (tmp_workspace / "output" / "qa_metrics.csv").is_file()

    def test_failed_take_is_retried_with_new_seed(self, tmp_workspace):
        h = Harness(good=lambda n: n != 1)  # only the very first take is bad
        man = run(tmp_workspace, h, {"max_attempts": 3, "thresholds": {"cer_max": 0.1}})
        assert h.model.generate.call_count == 5
        first = entries(man)[0]
        assert [t["attempt"] for t in first["attempts"]] == [0, 1]
        assert [t["chosen"] for t in first["attempts"]] == [False, True]
        base = mf.derive_seed(first["key"])
        assert first["seed"] == mf.attempt_seed(base, 1) != base
        assert first["metrics"]["cer"] == 0.0
        assert all(len(e["attempts"]) == 1 for e in entries(man)[1:])

    def test_all_takes_fail_keeps_best_and_stops(self, tmp_workspace):
        h = Harness(good=lambda n: False)
        man = run(tmp_workspace, h, {"max_attempts": 2, "thresholds": {"cer_max": 0.1}})
        assert h.model.generate.call_count == 8
        for e in entries(man):
            assert len(e["attempts"]) == 2 and sum(t["chosen"] for t in e["attempts"]) == 1
        report = (tmp_workspace / "output" / "qa_report.md").read_text(encoding="utf-8")
        assert "未通過 4 段" in report and "重試後仍未通過：4 段" in report

    def test_cached_segments_get_metrics_without_regeneration(self, tmp_workspace):
        h = Harness()
        run(tmp_workspace, h, use_qa=False)
        h.model.generate.reset_mock()
        man = run(tmp_workspace, h)
        assert h.model.generate.call_count == 0
        assert all(e["metrics"].get("qa_version") == QA_VERSION for e in entries(man))

    def test_regenerate_without_qa_uses_next_attempt_seed(self, tmp_workspace):
        h = Harness()
        man1 = run(tmp_workspace, h, use_qa=False)
        before = sf.read(str(tmp_workspace / "output" / "segments" / "002_角色A.wav"))[0]
        man2 = run(tmp_workspace, h, use_qa=False, regenerate={1})
        assert h.model.generate.call_count == 5
        e = man2["segments"][1]
        assert e["seed"] == mf.attempt_seed(man1["segments"][1]["seed"], 1)
        assert [t["attempt"] for t in e["attempts"]] == [0, 1] and e["attempts"][1]["chosen"]
        after = sf.read(str(tmp_workspace / "output" / "segments" / "002_角色A.wav"))[0]
        assert not np.allclose(before, after)

    def test_regenerate_with_qa_keeps_better_previous_take(self, tmp_workspace):
        h = Harness(good=lambda n: n <= 4)  # first run good, regenerated take bad
        run(tmp_workspace, h, ONE_TAKE)
        path = tmp_workspace / "output" / "segments" / "002_角色A.wav"
        before = sf.read(str(path))[0]
        man = run(tmp_workspace, h, ONE_TAKE, regenerate={1})
        assert h.model.generate.call_count == 5
        e = man["segments"][1]
        assert e["metrics"]["cer"] == 0.0
        assert [t["chosen"] for t in e["attempts"]] == [True, False]
        assert np.allclose(sf.read(str(path))[0], before, atol=1e-4)

    def test_regenerated_take_wins_when_better(self, tmp_workspace):
        h = Harness(good=lambda n: n > 4)  # first run bad, regenerated take good
        run(tmp_workspace, h, ONE_TAKE)
        man = run(tmp_workspace, h, ONE_TAKE, regenerate={1})
        e = man["segments"][1]
        assert e["metrics"]["cer"] == 0.0
        assert [t["chosen"] for t in e["attempts"]] == [False, True]


# ---------------------------------------------------------------------------
# Standalone runner, seed check, report
# ---------------------------------------------------------------------------


class TestRunner:
    def test_evaluate_chapter_read_only_by_default(self, tmp_workspace):
        h = Harness()
        run(tmp_workspace, h, use_qa=False)
        man_path = tmp_workspace / "output" / "manifest.json"
        before = man_path.read_text(encoding="utf-8")
        h.asr.transcribe.side_effect = lambda wav, sr: "旁白第一句"
        res = evaluate_chapter(**chapter_kwargs(tmp_workspace), config=config(), evaluator=h.evaluator())
        assert len(res["rows"]) == 4 and res["report_path"].is_file() and res["csv_path"].is_file()
        assert man_path.read_text(encoding="utf-8") == before

        evaluate_chapter(
            **chapter_kwargs(tmp_workspace), config=config(), evaluator=h.evaluator(), update_manifest=True
        )
        man = json.loads(man_path.read_text(encoding="utf-8"))
        assert entries(man)[0]["metrics"]["cer"] == 0.0

    def test_evaluate_chapter_needs_manifest(self, tmp_workspace):
        with pytest.raises(ValueError, match="manifest"):
            evaluate_chapter(**chapter_kwargs(tmp_workspace), config=config(), evaluator=Harness().evaluator())

    def test_check_seeds(self, tmp_workspace):
        voices_path = tmp_workspace / "voices" / "voices.json"
        voices = json.loads(voices_path.read_text(encoding="utf-8"))
        voices["narrator"]["prompt_text"] = "共用的逐字稿"
        voices["角色A"].update(seed_audio="voices/narrator.wav", prompt_text="共用的逐字稿")
        voices_path.write_text(json.dumps(voices, ensure_ascii=False), encoding="utf-8")
        h = Harness()
        h.asr.transcribe.side_effect = lambda wav, sr: "完全不同"
        rows = {r["role"]: r for r in check_seeds(voices_path, h.evaluator())}
        assert rows["narrator"]["cer"] == 1.0
        warnings = " ".join(rows["narrator"]["warnings"])
        assert "does not match" in warnings and "identical to: 角色A" in warnings

        # Same text in every seed and the audio matches: just a note
        h.asr.transcribe.side_effect = lambda wav, sr: "共用的逐字稿"
        rows = {r["role"]: r for r in check_seeds(voices_path, h.evaluator())}
        assert rows["narrator"]["warnings"] == [] and "identical to: 角色A" in rows["narrator"]["notes"][0]


def test_default_gate_matches_developer_decision():
    th = QAThresholds()
    assert (th.cer_max, th.speaker_sim_min, th.speaker_sim_min_duration_s) == (0.2, 0.8, 2.0)
    assert set(th.fail_flags) == {"truncated", "clipping", "no_speech", "long_gap"}
    assert QASettings().enabled and QASettings().max_attempts == 3


def test_report_sections_and_worst_order():
    th = QAThresholds(cer_max=0.1, speaker_sim_min=None, fail_flags=[])
    rows = [
        {
            "index": i,
            "role": "r",
            "text": f"句{i}",
            "metrics": {"cer": c, "speaker_sim": 0.8, "flags": f, "asr_text": "x"},
        }
        for i, (c, f) in enumerate([(0.0, []), (0.5, ["truncated"]), (0.05, [])], 1)
    ]
    rep = build_report("T", rows, th, worst_k=2)
    for heading in ("## 摘要", "## CER 分布", "## speaker_sim 分布", "## 訊號檢查旗標", "## 門檻", "## 最差的 2 段"):
        assert heading in rep
    worst = rep.split("## 最差的 2 段")[1]
    assert worst.index("| 002 |") < worst.index("| 003 |") and "| 001 |" not in worst
    assert "未通過 1 段" in rep


def test_normalize_taiwan_variants_match_asr_output():
    """Regression: t2s left 著 unconverted; Paraformer writes 着."""
    assert normalize("走著，穿著") == normalize("走着穿着")
    assert normalize("計程車") == normalize("计程车")  # no phrase substitution (tw2sp would give 出租车)


def test_cer_reference_is_written_text_even_with_lexicon(tmp_workspace):
    """ASR writes the real word for a homophone substitution, so CER is scored
    against the written text; the model still receives the substitute."""
    (tmp_workspace / "lexicon.json").write_text(json.dumps({"旁白": "旁拜"}, ensure_ascii=False), encoding="utf-8")
    h = Harness()
    h.asr.transcribe.side_effect = lambda wav, sr: h.last_text.replace("旁拜", "旁白")  # ASR "corrects" it
    man = run(tmp_workspace, h)
    narr = [e for e in entries(man) if e["role"] == "narrator"]
    assert narr and all(e["metrics"]["cer"] == 0.0 for e in narr)
    prompts = [c.kwargs["text"] for c in h.model.generate.call_args_list]
    assert any("旁拜" in t for t in prompts)  # the model got the substitute
    assert narr[0]["text"] == "旁白第一句。"
