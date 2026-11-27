"""Model-free signal checks on a generated segment.

Heuristics, not a quality score: they catch gross failures (clipping, audio
that stops mid-word, long dropouts, implausible speech rate). Thresholds live
in config `qa.signal`.
"""

import numpy as np

from ..config import SignalSettings

FRAME_S = 0.02
TAIL_S = 0.05


def _dbfs(x: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if x.size else 0.0
    return 20 * np.log10(rms) if rms > 0 else -120.0


def frame_dbfs(wav: np.ndarray, sample_rate: int, frame_s: float = FRAME_S) -> np.ndarray:
    n = max(1, int(sample_rate * frame_s))
    usable = (len(wav) // n) * n
    if usable == 0:
        return np.array([_dbfs(wav)])
    frames = wav[:usable].astype(np.float64).reshape(-1, n)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    with np.errstate(divide="ignore"):
        return np.where(rms > 0, 20 * np.log10(rms), -120.0)


def signal_metrics(wav: np.ndarray, sample_rate: int, n_chars: int, cfg: SignalSettings) -> dict:
    """Measurements plus a list of flags. `n_chars`: normalized reference length."""
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    duration = len(wav) / sample_rate if sample_rate else 0.0
    db = frame_dbfs(wav, sample_rate)
    voiced = db >= cfg.silence_dbfs

    if voiced.any():
        first = int(np.argmax(voiced))
        last = len(voiced) - 1 - int(np.argmax(voiced[::-1]))
        lead_s = first * FRAME_S
        trail_s = duration - (last + 1) * FRAME_S
        # longest run of silent frames strictly between first and last voiced frame
        max_gap = run = 0
        for v in voiced[first : last + 1]:
            run = 0 if v else run + 1
            max_gap = max(max_gap, run)
        max_gap_s = max_gap * FRAME_S
        speech_s = (last - first + 1) * FRAME_S
    else:
        lead_s, trail_s, max_gap_s, speech_s = duration, 0.0, 0.0, 0.0

    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    clip_ratio = float(np.mean(np.abs(wav) >= 0.999)) if wav.size else 0.0
    tail_db = _dbfs(wav[-int(sample_rate * TAIL_S) :]) if wav.size else -120.0
    chars_per_s = n_chars / speech_s if speech_s > 0 else None

    flags = []
    if speech_s < 0.2 and n_chars >= 2:  # a lone interjection (嗯) can be shorter than 0.2 s
        flags.append("no_speech")
    if clip_ratio > cfg.clip_ratio_max:
        flags.append("clipping")
    if max_gap_s > cfg.max_gap_s:
        flags.append("long_gap")
    if trail_s < FRAME_S and tail_db > cfg.tail_dbfs:
        flags.append("truncated")
    if chars_per_s is not None and n_chars >= 4:  # rate is meaningless for 1-3 characters
        if chars_per_s < cfg.min_chars_per_s:
            flags.append("too_slow")
        elif chars_per_s > cfg.max_chars_per_s:
            flags.append("too_fast")

    return {
        "duration_s": round(duration, 3),
        "speech_s": round(speech_s, 3),
        "lead_silence_s": round(lead_s, 3),
        "trail_silence_s": round(max(trail_s, 0.0), 3),
        "max_gap_s": round(max_gap_s, 3),
        "peak": round(peak, 4),
        "clip_ratio": round(clip_ratio, 6),
        "rms_dbfs": round(_dbfs(wav), 2),
        "tail_dbfs": round(tail_db, 2),
        "chars_per_s": round(chars_per_s, 2) if chars_per_s is not None else None,
        "flags": flags,
    }
