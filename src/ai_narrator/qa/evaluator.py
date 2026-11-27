"""Per-segment quality metrics and the pass/fail gate.

Metrics (definitions and limits: docs/reference/qa_metrics.md):
  cer          ASR transcript vs segment text, after normalization (qa/text.py)
  speaker_sim  cosine similarity of speaker embeddings, segment vs role seed audio
               (None for roles without seed audio)
  signal       model-free checks and flags (qa/signals.py)
"""

import logging
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from ..config import QASettings, QAThresholds
from .backends import ASRBackend, FunASRSpeaker, FunASRTranscriber, SpeakerBackend, cosine
from .signals import signal_metrics
from .text import cer, normalize

log = logging.getLogger(__name__)

QA_VERSION = 2  # 2: CER reference is the written text even when a lexicon is used


def failures(metrics: dict | None, thresholds: QAThresholds) -> list[str]:
    """Reasons a segment fails the gate; empty list = pass (or nothing to check)."""
    if not metrics:
        return []
    reasons = []
    c = metrics.get("cer")
    if thresholds.cer_max is not None and c is not None and c > thresholds.cer_max:
        reasons.append(f"cer {c:.3f} > {thresholds.cer_max}")
    s = metrics.get("speaker_sim")
    duration = (metrics.get("signal") or {}).get("duration_s")
    long_enough = duration is None or duration >= thresholds.speaker_sim_min_duration_s
    if thresholds.speaker_sim_min is not None and s is not None and long_enough and s < thresholds.speaker_sim_min:
        reasons.append(f"speaker_sim {s:.3f} < {thresholds.speaker_sim_min}")
    for flag in metrics.get("flags", []):
        if flag in thresholds.fail_flags:
            reasons.append(f"flag {flag}")
    return reasons


def badness(metrics: dict | None, thresholds: QAThresholds) -> tuple:
    """Sort key, larger = worse: gate failures, then CER, then low similarity, then flags."""
    if not metrics:
        return (0, 0.0, 0.0, 0)
    c = metrics.get("cer")
    s = metrics.get("speaker_sim")
    return (
        len(failures(metrics, thresholds)),
        c if c is not None else 0.0,
        -(s if s is not None else 1.0),
        len(metrics.get("flags", [])),
    )


class Evaluator:
    """Computes metrics for one segment. Backends are created on first use
    (models load only when QA actually runs); tests inject fakes."""

    def __init__(
        self,
        settings: QASettings,
        asr: ASRBackend | None = None,
        speaker: SpeakerBackend | None = None,
    ):
        self.settings = settings
        self._asr = asr
        self._speaker = speaker
        self._seed_cache: dict[str, np.ndarray] = {}
        self.total_time_s = 0.0
        self.evaluated = 0

    @property
    def asr(self) -> ASRBackend:
        if self._asr is None:
            s = self.settings
            self._asr = FunASRTranscriber(s.asr_model, s.device, s.model_hub)
        return self._asr

    @property
    def speaker(self) -> SpeakerBackend:
        if self._speaker is None:
            s = self.settings
            self._speaker = FunASRSpeaker(s.speaker_model, s.device, s.model_hub)
        return self._speaker

    @property
    def measure_id(self) -> str:
        """Fingerprint of how metrics are measured (QA version, models, signal
        settings). Metrics with another measure_id are recomputed; thresholds
        are not part of it because pass/fail is re-judged on every run."""
        import hashlib
        import json

        s = self.settings
        material = {
            "qa_version": QA_VERSION,
            "asr_model": s.asr_model,
            "speaker_model": s.speaker_model,
            "signal": s.signal.model_dump(),
        }
        return hashlib.sha256(json.dumps(material, sort_keys=True).encode()).hexdigest()[:16]

    def seed_embedding(self, seed_audio: str) -> np.ndarray:
        from ..manifest import file_sha256

        h = file_sha256(seed_audio)
        if h not in self._seed_cache:
            wav, sr = sf.read(seed_audio, dtype="float32")
            self._seed_cache[h] = self.speaker.embed(wav, sr)
        return self._seed_cache[h]

    def transcribe(self, wav: np.ndarray, sample_rate: int) -> str:
        return self.asr.transcribe(wav, sample_rate)

    def evaluate(self, wav: np.ndarray, sample_rate: int, text: str, seed_audio: str | None) -> dict:
        t0 = time.time()
        hyp = self.asr.transcribe(wav, sample_rate)
        sim = None
        if seed_audio and Path(seed_audio).is_file():
            sim = round(cosine(self.speaker.embed(wav, sample_rate), self.seed_embedding(seed_audio)), 4)
        sig = signal_metrics(wav, sample_rate, len(normalize(text)), self.settings.signal)
        c = cer(text, hyp)
        elapsed = time.time() - t0
        self.total_time_s += elapsed
        self.evaluated += 1
        return {
            "qa_version": QA_VERSION,
            "measure_id": self.measure_id,
            "asr_model": self.asr.name,
            "speaker_model": self.speaker.name if sim is not None else None,
            "asr_text": hyp,
            "cer": round(c, 4) if c is not None else None,
            "speaker_sim": sim,
            "flags": sig.pop("flags"),
            "signal": sig,
            "eval_time_s": round(elapsed, 3),
        }

    def failures(self, metrics: dict | None) -> list[str]:
        return failures(metrics, self.settings.thresholds)

    def better(self, a: dict | None, b: dict | None) -> bool:
        """True if metrics `a` beat `b` (used to pick the best attempt)."""
        return badness(a, self.settings.thresholds) < badness(b, self.settings.thresholds)
