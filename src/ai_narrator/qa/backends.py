"""ASR and speaker-embedding backends.

The evaluator only depends on the two Protocols, so tests use fakes and a
second-opinion ASR (P3 follow-up) can be added without touching it. The funasr
implementations are imported lazily: funasr ships with the `tts` extra.
"""

import logging
from typing import Protocol

import numpy as np

log = logging.getLogger(__name__)

QA_SAMPLE_RATE = 16000  # both Paraformer-zh and CAM++ expect 16 kHz mono


class ASRBackend(Protocol):
    name: str

    def transcribe(self, wav: np.ndarray, sample_rate: int) -> str: ...


class SpeakerBackend(Protocol):
    name: str

    def embed(self, wav: np.ndarray, sample_rate: int) -> np.ndarray: ...


def to_16k(wav: np.ndarray, sample_rate: int) -> np.ndarray:
    """Mono float32 at 16 kHz (polyphase resampling; scipy comes with the tts extra)."""
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sample_rate == QA_SAMPLE_RATE:
        return wav
    from math import gcd

    from scipy.signal import resample_poly  # pyright: ignore[reportMissingImports]

    g = gcd(sample_rate, QA_SAMPLE_RATE)
    return resample_poly(wav, QA_SAMPLE_RATE // g, sample_rate // g).astype(np.float32)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denom) if denom > 0 else 0.0


def _load_funasr(model: str, device: str, hub: str):
    try:
        from funasr import AutoModel  # pyright: ignore[reportMissingImports]
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise RuntimeError("funasr is not installed. Install the TTS stack with: uv sync --extra tts") from e
    log.info("Loading QA model %s on %s ...", model, device)
    return AutoModel(model=model, hub=hub, device=device, disable_update=True, log_level="ERROR")


class FunASRTranscriber:
    def __init__(self, model: str = "paraformer-zh", device: str = "cpu", hub: str = "hf"):
        self.name = f"funasr:{model}"
        self._model = _load_funasr(model, device, hub)

    def transcribe(self, wav: np.ndarray, sample_rate: int) -> str:
        res = self._model.generate(input=to_16k(wav, sample_rate), disable_pbar=True)
        return res[0]["text"] if res else ""


class FunASRSpeaker:
    def __init__(self, model: str = "cam++", device: str = "cpu", hub: str = "hf"):
        self.name = f"funasr:{model}"
        self._model = _load_funasr(model, device, hub)

    def embed(self, wav: np.ndarray, sample_rate: int) -> np.ndarray:
        res = self._model.generate(input=to_16k(wav, sample_rate), disable_pbar=True)
        emb = res[0]["spk_embedding"]
        if hasattr(emb, "detach"):
            emb = emb.detach().cpu().numpy()
        return np.asarray(emb, dtype=np.float32).reshape(-1)
