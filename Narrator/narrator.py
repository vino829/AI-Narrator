"""
AI Narrator - Core synthesis script.
Reads annotated JSON input and voice profiles, generates per-segment audio,
and concatenates them into a full chapter audiobook.
"""

import json
import logging
import os
import shutil
import time
from pathlib import Path

import numpy as np
import soundfile as sf

import manifest as mf

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# Defaults (overridden by config.yaml)
DEFAULT_CONFIG = {
    "generation": {
        "cfg_value": 2.0,
        "inference_timesteps": 10,
    },
    "silence": {
        "same_role": 300,
        "role_switch": 500,
        "narration_switch": 600,
        "paragraph_end": 800,
    },
    "output": {
        "sample_rate": 48000,
    },
}


def load_model(model_path: str):
    """Load VoxCPM2 model."""
    from voxcpm import VoxCPM

    log.info("Loading model from %s ...", model_path)
    t0 = time.time()
    model = VoxCPM.from_pretrained(model_path, load_denoiser=False)
    log.info("Model loaded in %.1fs", time.time() - t0)
    return model


def load_input(input_path: str) -> dict:
    """Load and validate novel input JSON."""
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if "segments" not in data:
        raise ValueError(f"Input JSON missing 'segments' key: {input_path}")

    for i, seg in enumerate(data["segments"]):
        if "role" not in seg:
            raise ValueError(f"Segment {i} missing 'role'")
        if "text" not in seg:
            raise ValueError(f"Segment {i} missing 'text'")
        # Optional pause fields (see reference/conversion_rules.md)
        if "paragraph_end" in seg and not isinstance(seg["paragraph_end"], bool):
            raise ValueError(f"Segment {i}: 'paragraph_end' must be true or false")
        pause = seg.get("pause_after")
        if pause is not None and (isinstance(pause, bool) or not isinstance(pause, int) or pause < 0):
            raise ValueError(f"Segment {i}: 'pause_after' must be a non-negative integer (ms)")

    log.info(
        "Loaded input: %s - %s (%d segments)",
        data.get("title", "untitled"),
        data.get("chapter", ""),
        len(data["segments"]),
    )
    return data


def load_voices(voices_path: str) -> dict:
    """Load voice profiles. Resolves relative seed_audio paths against
    the parent directory of the voices file (i.e. the project directory)."""
    voices_file = Path(voices_path)
    base_dir = voices_file.parent.parent  # voices.json is in voices/, base is project dir

    with open(voices_path, "r", encoding="utf-8") as f:
        voices = json.load(f)

    # Resolve relative seed_audio paths to absolute
    for role, profile in voices.items():
        seed = profile.get("seed_audio")
        if seed:
            seed_path = Path(seed)
            if not seed_path.is_absolute():
                profile["seed_audio"] = str((base_dir / seed_path).resolve())

    log.info("Loaded %d voice profiles", len(voices))
    return voices


def build_text(segment: dict, voice: dict | None, clone_mode: str = "controllable") -> str:
    """Build the text prompt for TTS generation.

    clone_mode controls how text is formatted when seed_audio is available:
    - "controllable": prepend style tag (default neutral if omitted)
    - "ultimate": no style tag, raw text only (maximum voice fidelity)

    Without seed_audio, Voice Design mode is always used (description + style).
    """
    text = segment["text"]
    style = segment.get("style", "")
    has_seed = voice and voice.get("seed_audio")

    if has_seed:
        if clone_mode == "ultimate":
            # Ultimate Cloning: raw text, no style prefix
            return text
        else:
            # Controllable Cloning: style prefix
            # Default to neutral delivery to prevent random emotional drift
            if not style:
                style = "語氣平穩自然"
            return f"({style}){text}"
    else:
        # Voice Design mode: description + style
        desc = voice["description"] if voice else ""
        if style:
            return f"({desc}，{style}){text}"
        if desc:
            return f"({desc}){text}"
        return text


def build_generate_kwargs(segment: dict, voice: dict | None, config: dict) -> dict:
    """Build the exact keyword arguments passed to model.generate().

    These kwargs (with audio paths replaced by content hashes) are also the
    input of the segment cache key, so anything that changes the output must
    appear here.
    """
    gen_cfg = config["generation"]
    clone_mode = gen_cfg.get("clone_mode", "controllable")
    prompt = build_text(segment, voice, clone_mode=clone_mode)
    seed_audio = voice.get("seed_audio") if voice else None
    prompt_text = voice.get("prompt_text") if voice else None
    cfg = voice.get("cfg_value", gen_cfg["cfg_value"]) if voice else gen_cfg["cfg_value"]

    kwargs = {
        "text": prompt,
        "cfg_value": cfg,
        "inference_timesteps": gen_cfg["inference_timesteps"],
    }
    if seed_audio:
        if clone_mode == "ultimate" and prompt_text:
            # Ultimate Cloning: prompt_wav + prompt_text + reference_wav
            kwargs["prompt_wav_path"] = seed_audio
            kwargs["prompt_text"] = prompt_text
            kwargs["reference_wav_path"] = seed_audio
        else:
            kwargs["reference_wav_path"] = seed_audio
    return kwargs


def set_seed(seed: int) -> None:
    """Seed every RNG the model may draw from.

    VoxCPM.generate() has no seed argument (checked 2026-11-15, upstream
    f3b6575); its sampling noise comes from torch.randn, so the global torch
    RNG is seeded here. This fixes the noise draw; bit-exact output on GPU is
    still not guaranteed (cuDNN / torch.compile kernels may be nondeterministic).
    """
    import random

    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def generate_segment(model, segment: dict, voice: dict | None, config: dict, seed: int | None = None) -> np.ndarray:
    """Generate audio for a single segment."""
    kwargs = build_generate_kwargs(segment, voice, config)
    if seed is not None:
        set_seed(seed)
    return model.generate(**kwargs)


def get_silence_duration(current: dict, next_seg: dict | None, config: dict) -> int:
    """Determine silence duration (ms) between current and next segment.

    Priority:
      1. `pause_after` (ms) on the current segment - explicit override.
      2. `paragraph_end` on the current segment - authoritative when present:
         true -> next is narration: paragraph pause; next is dialogue:
         role_switch (narration_switch if current is narration).
         false -> fall through to role rules.
      3. Heuristic when `paragraph_end` is absent: a line of dialogue ending
         in 。/./」 followed by narration is treated as a paragraph end.
         Same-role continuation is never a paragraph end by heuristic.
      4. Role rules: same role / narration<->dialogue / dialogue<->dialogue.
    """
    if next_seg is None:
        return 0

    if current.get("pause_after") is not None:
        return int(current["pause_after"])

    sil = config["silence"]
    curr_role = current["role"]
    next_role = next_seg["role"]
    curr_is_narrator = curr_role == "narrator"
    next_is_narrator = next_role == "narrator"

    if "paragraph_end" in current:
        if current["paragraph_end"]:
            if next_is_narrator:
                return sil["paragraph_end"]
            # Every dialogue turn is its own paragraph in a novel; a full
            # paragraph pause before each one makes conversations drag.
            # Narration -> dialogue keeps narration_switch so a paragraph
            # boundary is never shorter than the same switch inside one.
            return sil["narration_switch"] if curr_is_narrator else sil["role_switch"]
    elif curr_role != next_role and next_is_narrator:
        if current["text"].strip().endswith(("。", ".", "」")):
            return sil["paragraph_end"]

    # Same role continues
    if curr_role == next_role:
        return sil["same_role"]

    # Narration <-> dialogue switch
    if curr_is_narrator or next_is_narrator:
        return sil["narration_switch"]

    # Dialogue to dialogue (different roles)
    return sil["role_switch"]


def make_silence(duration_ms: int, sample_rate: int) -> np.ndarray:
    """Create a silence array of given duration."""
    num_samples = int(sample_rate * duration_ms / 1000)
    return np.zeros(num_samples, dtype=np.float32)


def model_sample_rate(model, config: dict) -> int:
    """Return the model's real output sample rate, falling back to config.

    Warns when config.yaml disagrees, because writing audio with the wrong
    rate silently changes pitch and speed.
    """
    configured = config["output"]["sample_rate"]
    actual = getattr(getattr(model, "tts_model", None), "sample_rate", None)
    if isinstance(actual, int) and actual > 0:
        if actual != configured:
            log.warning(
                "config output.sample_rate=%d but model outputs %d Hz; using %d",
                configured, actual, actual,
            )
        return actual
    log.warning("Could not read model sample rate; using config value %d", configured)
    return configured


def _seg_filename(index: int, role: str) -> str:
    """Build segment filename: 001_narrator.wav, etc."""
    return f"{index + 1:03d}_{role}.wav"


class LegacySegmentsError(RuntimeError):
    """segments/ holds audio from before manifests existed."""


# Fields carried over when a cached segment is reused
_CARRY_FIELDS = ("origin", "seed", "gen_time_s", "rtf", "metrics")


def synthesize(
    input_path: str,
    voices_path: str,
    output_dir: str,
    model_path: str = "./models/VoxCPM2",
    config: dict | None = None,
    force: bool = False,
    output_format: str = "both",
    seed: int | None = None,
):
    """Main synthesis pipeline.

    Segments are cached by content key (see manifest.py). On each run:
    unchanged segments are reused (and renamed if their position moved),
    new / edited / previously failed segments are generated, and failed
    segments are recorded in manifest.json without writing any audio file.

    Args:
        input_path: Path to novel input JSON.
        voices_path: Path to voices.json.
        output_dir: Output directory (one per chapter).
        model_path: Path to VoxCPM2 model.
        config: Config dict (from config.yaml). Uses DEFAULT_CONFIG if None.
        force: If True, regenerate all segments and ignore the cache.
        output_format: "wav" (full only), "segments" (segments only), "both".
        seed: Fixed seed for every segment. None = per-segment seed derived
            from the content key (reproducible and recorded in the manifest).

    Returns:
        The final manifest dict.
    """
    if config is None:
        config = DEFAULT_CONFIG

    output_dir = Path(output_dir)
    segments_dir = output_dir / "segments"
    staging_dir = segments_dir / mf.STAGING_DIR
    segments_dir.mkdir(parents=True, exist_ok=True)

    data = load_input(input_path)
    voices = load_voices(voices_path)
    segments = data["segments"]
    total = len(segments)

    existing_manifest = mf.load_manifest(output_dir)
    if existing_manifest is None and not force and any(segments_dir.glob("*.wav")):
        raise LegacySegmentsError(
            f"{segments_dir} has segment files but no {mf.MANIFEST_NAME}. "
            "Run `python cli.py migrate -p <project> -c <chapter>` to adopt them, "
            "or pass --force to regenerate everything."
        )

    model = load_model(model_path)
    sample_rate = model_sample_rate(model, config)
    model_id = mf.model_fingerprint(model_path)

    # -- Plan: content key and seed for every segment --
    plan: list[dict | None] = []
    for seg in segments:
        if not seg["text"].strip():
            plan.append(None)
            continue
        voice = voices.get(seg["role"])
        if voice is None:
            log.warning("Role '%s' not in voices.json, using text-only generation", seg["role"])
        item = {"voice": voice, "key": None, "seed": seed, "error": None}
        try:
            kwargs = build_generate_kwargs(seg, voice, config)
            item["key"] = mf.segment_key(kwargs, model_id, seed)
            if seed is None:
                item["seed"] = mf.derive_seed(item["key"])
        except OSError as e:  # e.g. seed audio file missing
            item["error"] = f"{type(e).__name__}: {e}"
        plan.append(item)

    # -- Reusable audio: previous manifest + staging leftovers from a crash --
    old_entries = existing_manifest["segments"] if existing_manifest else []
    old_meta = {e["key"]: e for e in old_entries if e.get("key") and e.get("origin")}
    reusable: dict[str, Path] = {}
    if not force:
        for e in old_entries:
            if e.get("status") == "ok" and e.get("file") and e.get("key"):
                p = segments_dir / e["file"]
                if p.is_file():
                    reusable.setdefault(e["key"], p)
        if staging_dir.is_dir():
            for p in staging_dir.glob("*.wav"):
                reusable.setdefault(p.stem, p)

    uses: dict[str, int] = {}
    for item in plan:
        if item and item["error"] is None and item["key"] in reusable:
            uses[item["key"]] = uses.get(item["key"], 0) + 1

    # Drop cached files whose sample rate no longer matches the model
    for key in list(uses):
        sr = sf.info(str(reusable[key])).samplerate
        if sr != sample_rate:
            log.warning("Cached %s is %d Hz (model: %d Hz); will regenerate", reusable[key].name, sr, sample_rate)
            del uses[key]

    # Move reused files aside so renumbering cannot overwrite them, then
    # delete every other file the old manifest owned (stale numbering).
    staging_dir.mkdir(exist_ok=True)
    for key in uses:
        dst = staging_dir / f"{key}.wav"
        if reusable[key] != dst:
            os.replace(reusable[key], dst)
            reusable[key] = dst
    for e in old_entries:
        if e.get("file"):
            stale = segments_dir / e["file"]
            if stale.is_file():
                stale.unlink()

    manifest = mf.new_manifest(input_path, data, sample_rate, model_id)
    for i, (seg, item) in enumerate(zip(segments, plan)):
        carry = {}
        if item and item["key"] in uses and item["key"] in old_meta:
            carry = {k: old_meta[item["key"]].get(k) for k in _CARRY_FIELDS}
        manifest["segments"].append(mf.make_entry(i + 1, seg, item["key"] if item else None, **carry))
    mf.save_manifest(output_dir, manifest)

    if uses:
        log.info("Reusing %d cached segment(s) (use --force to regenerate)", sum(uses.values()))

    generated = reused = skipped_empty = 0
    failures: list[dict] = []
    audio: dict[int, np.ndarray] = {}
    total_start = time.time()

    try:
        from tqdm import tqdm
        progress = tqdm(enumerate(segments), total=total, desc="Generating", unit="seg")
    except ImportError:
        log.warning("tqdm not installed, progress bar disabled (pip install tqdm)")
        progress = enumerate(segments)

    for i, seg in progress:
        role = seg["role"]
        item = plan[i]
        entry = manifest["segments"][i]
        idx = f"{i + 1:03d}"
        if hasattr(progress, "set_postfix_str"):
            progress.set_postfix_str(role, refresh=True)

        if item is None:
            log.warning("Segment %s (%s): empty text, skipping", idx, role)
            entry["status"] = "skipped_empty"
            skipped_empty += 1
            mf.save_manifest(output_dir, manifest)
            continue

        target = segments_dir / _seg_filename(i, role)
        key = item["key"]
        wav = None

        if uses.get(key, 0) > 0:
            try:
                uses[key] -= 1
                if uses[key] == 0:
                    os.replace(reusable[key], target)
                    reusable[key] = target
                else:
                    shutil.copy2(reusable[key], target)
                wav, _ = sf.read(str(target), dtype="float32")
                entry.update(status="ok", file=target.name, duration_s=round(len(wav) / sample_rate, 3))
                reused += 1
                log.info("Segment %s/%03d [%s]: cached", idx, total, role)
            except Exception:
                log.warning("Segment %s: cached file unusable, regenerating", idx, exc_info=True)
                wav = None

        if wav is None:
            t0 = time.time()
            if item["error"] is None:
                log.info("Segment %s/%03d [%s] seed=%d: %s", idx, total, role, item["seed"], seg["text"].strip()[:40])
                try:
                    wav = generate_segment(model, seg, item["voice"], config, seed=item["seed"])
                    wav = np.asarray(wav, dtype=np.float32)
                except Exception as e:
                    log.error("Segment %s (%s) generation failed:", idx, role, exc_info=True)
                    item["error"] = f"{type(e).__name__}: {e}"
                    wav = None
            if wav is None:
                if target.exists():
                    target.unlink()  # never leave a stale file under this name
                entry.update(status="failed", file=None, error=item["error"], origin=None)
                failures.append(entry)
            else:
                elapsed = time.time() - t0
                duration = len(wav) / sample_rate
                sf.write(str(target), wav, sample_rate)
                entry.update(
                    status="ok", file=target.name, origin="generated", seed=item["seed"],
                    duration_s=round(duration, 3), gen_time_s=round(elapsed, 3),
                    rtf=round(elapsed / duration, 3) if duration > 0 else None,
                    error=None, metrics={},
                )
                generated += 1
                log.info("  -> %.1fs audio, generated in %.1fs (RTF=%.2f)", duration, elapsed, entry["rtf"] or 0)

        if wav is not None:
            audio[i] = wav
        mf.save_manifest(output_dir, manifest)

    shutil.rmtree(staging_dir, ignore_errors=True)
    total_elapsed = time.time() - total_start

    # -- Concatenate successful segments with pauses --
    full_path = None
    total_duration = 0.0
    order = sorted(audio)
    chunks: list[np.ndarray] = []
    for n, i in enumerate(order):
        chunks.append(audio[i])
        if n + 1 < len(order):
            silence_ms = get_silence_duration(segments[i], segments[order[n + 1]], config)
            if silence_ms > 0:
                chunks.append(make_silence(silence_ms, sample_rate))
    if chunks:
        full_audio = np.concatenate(chunks)
        total_duration = len(full_audio) / sample_rate
        if output_format in ("wav", "both"):
            title = data.get("title", "output")
            chapter = data.get("chapter", "")
            full_filename = f"{title}_{chapter}.wav" if chapter else f"{title}.wav"
            full_path = output_dir / full_filename
            sf.write(str(full_path), full_audio, sample_rate)

    if output_format == "wav" and segments_dir.exists():
        shutil.rmtree(segments_dir)

    # -- Summary report --
    minutes, secs = divmod(total_duration, 60)
    e_min, e_sec = divmod(total_elapsed, 60)
    rtf = total_elapsed / total_duration if total_duration > 0 else 0

    log.info("=" * 50)
    log.info("生成完成" if not failures else "生成結束（有失敗段落）")
    log.info("  總段數         : %d", total)
    log.info("  新生成         : %d", generated)
    log.info("  沿用快取       : %d", reused)
    log.info("  失敗           : %d", len(failures))
    log.info("  跳過（空文本）  : %d", skipped_empty)
    log.info("  總音頻時長      : %d:%04.1f", minutes, secs)
    log.info("  總生成耗時      : %d:%04.1f", e_min, e_sec)
    log.info("  RTF            : %.2f", rtf)
    log.info("  輸出           : %s", full_path or segments_dir)
    log.info("  manifest       : %s", output_dir / mf.MANIFEST_NAME)
    if failures:
        log.warning("  失敗段落（完整音檔中缺少這些段落；重新執行同一指令會自動重試）:")
        for e in failures:
            log.warning("    #%03d [%s] %s -- %s", e["index"], e["role"], e["text"].strip()[:30], e["error"])
    log.info("=" * 50)
    return manifest


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 4:
        print("Usage: narrator.py <input.json> <voices.json> <output_dir> [model_path]")
        sys.exit(1)

    base = Path(__file__).resolve().parent.parent
    model_dir = sys.argv[4] if len(sys.argv) > 4 else str(base / "models" / "VoxCPM2")

    synthesize(sys.argv[1], sys.argv[2], sys.argv[3], model_dir)
