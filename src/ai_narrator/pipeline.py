"""Chapter synthesis pipeline.

Stages (each testable on its own):
  1. plan_segments  - cache key and seed for every segment (no model, no I/O
                      except hashing seed audio)
  2. match_cache    - which planned segments can reuse audio from the previous
                      run (manifest.json + crash leftovers in segments/.staging)
  3. synthesize     - stage reusable files, generate the rest, write manifest
  4. assemble       - concatenate segment audio with pauses
  5. format_report  - human-readable summary

`preview()` runs stages 1-2 only, so `narrator generate --dry-run` can show
what would be reused without loading the model.
"""

import logging
import os
import shutil
import time
from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from . import manifest as mf
from .config import Config
from .model import load_model, model_sample_rate, set_seed
from .schemas import load_input, load_voices

log = logging.getLogger(__name__)

NEUTRAL_STYLE = "語氣平穩自然"

# Fields carried over when a cached segment is reused
_CARRY_FIELDS = ("origin", "seed", "gen_time_s", "rtf", "metrics")


class LegacySegmentsError(RuntimeError):
    """segments/ holds audio from before manifests existed."""


# ---------------------------------------------------------------------------
# Prompt building
# ---------------------------------------------------------------------------


def build_text(segment: dict, voice: dict | None, clone_mode: str = "controllable") -> str:
    """Build the text prompt for TTS generation.

    With seed audio:
    - "controllable": prepend the style tag (neutral if omitted)
    - "ultimate": raw text only (maximum voice fidelity; style is ignored)
    Without seed audio, Voice Design is used (description + style).
    """
    text = segment["text"]
    style = segment.get("style") or ""
    if voice and voice.get("seed_audio"):
        if clone_mode == "ultimate":
            return text
        # Default to neutral delivery to prevent random emotional drift
        return f"({style or NEUTRAL_STYLE}){text}"
    desc = voice.get("description", "") if voice else ""
    if style:
        return f"({desc}，{style}){text}"
    if desc:
        return f"({desc}){text}"
    return text


def build_generate_kwargs(segment: dict, voice: dict | None, config: Config) -> dict:
    """Build the exact keyword arguments passed to model.generate().

    These kwargs (with audio paths replaced by content hashes) are also the
    input of the segment cache key, so anything that changes the output must
    appear here.
    """
    gen = config.generation
    prompt = build_text(segment, voice, clone_mode=gen.clone_mode)
    seed_audio = voice.get("seed_audio") if voice else None
    prompt_text = voice.get("prompt_text") if voice else None
    cfg = gen.cfg_value
    if voice and voice.get("cfg_value") is not None:
        cfg = voice["cfg_value"]

    kwargs = {
        "text": prompt,
        "cfg_value": cfg,
        "inference_timesteps": gen.inference_timesteps,
    }
    if seed_audio:
        if gen.clone_mode == "ultimate" and prompt_text:
            # Ultimate Cloning: prompt_wav + prompt_text + reference_wav
            kwargs["prompt_wav_path"] = seed_audio
            kwargs["prompt_text"] = prompt_text
            kwargs["reference_wav_path"] = seed_audio
        else:
            kwargs["reference_wav_path"] = seed_audio
    return kwargs


def generate_segment(model, segment: dict, voice: dict | None, config: Config, seed: int | None = None) -> np.ndarray:
    """Generate audio for a single segment."""
    kwargs = build_generate_kwargs(segment, voice, config)
    if seed is not None:
        set_seed(seed)
    return model.generate(**kwargs)


# ---------------------------------------------------------------------------
# Pauses and assembly
# ---------------------------------------------------------------------------


def get_silence_duration(current: dict, next_seg: dict | None, config: Config) -> int:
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

    sil = config.silence
    curr_role = current["role"]
    next_role = next_seg["role"]
    curr_is_narrator = curr_role == "narrator"
    next_is_narrator = next_role == "narrator"

    paragraph_end = current.get("paragraph_end")
    if paragraph_end is not None:
        if paragraph_end:
            if next_is_narrator:
                return sil.paragraph_end
            # Every dialogue turn is its own paragraph in a novel; a full
            # paragraph pause before each one makes conversations drag.
            # Narration -> dialogue keeps narration_switch so a paragraph
            # boundary is never shorter than the same switch inside one.
            return sil.narration_switch if curr_is_narrator else sil.role_switch
    elif curr_role != next_role and next_is_narrator:
        if current["text"].strip().endswith(("。", ".", "」")):
            return sil.paragraph_end

    if curr_role == next_role:
        return sil.same_role
    if curr_is_narrator or next_is_narrator:
        return sil.narration_switch
    return sil.role_switch


def make_silence(duration_ms: int, sample_rate: int) -> np.ndarray:
    """Create a silence array of given duration."""
    return np.zeros(int(sample_rate * duration_ms / 1000), dtype=np.float32)


def assemble(segments: list[dict], audio: dict[int, np.ndarray], config: Config, sample_rate: int) -> np.ndarray | None:
    """Concatenate available segment audio (by 0-based index) with pauses.

    Missing (failed / empty) segments are skipped; the pause is computed
    between the neighbours that are actually joined.
    """
    order = sorted(audio)
    chunks: list[np.ndarray] = []
    for n, i in enumerate(order):
        chunks.append(audio[i])
        if n + 1 < len(order):
            silence_ms = get_silence_duration(segments[i], segments[order[n + 1]], config)
            if silence_ms > 0:
                chunks.append(make_silence(silence_ms, sample_rate))
    return np.concatenate(chunks) if chunks else None


def full_audio_filename(data: dict) -> str:
    title = data.get("title") or "output"
    chapter = data.get("chapter") or ""
    return f"{title}_{chapter}.wav" if chapter else f"{title}.wav"


def seg_filename(index: int, role: str) -> str:
    """Segment file name from a 0-based index: 001_narrator.wav, etc."""
    return f"{index + 1:03d}_{role}.wav"


# ---------------------------------------------------------------------------
# Planning and cache matching
# ---------------------------------------------------------------------------


@dataclass
class PlanItem:
    voice: dict | None
    key: str | None
    seed: int | None
    error: str | None = None


def plan_segments(
    segments: list[dict], voices: dict, config: Config, model_id: str, seed: int | None = None
) -> list[PlanItem | None]:
    """Cache key and seed per segment; None for empty text."""
    plan: list[PlanItem | None] = []
    for seg in segments:
        if not seg["text"].strip():
            plan.append(None)
            continue
        voice = voices.get(seg["role"])
        if voice is None:
            log.warning("Role '%s' not in voices.json, using text-only generation", seg["role"])
        item = PlanItem(voice=voice, key=None, seed=seed)
        try:
            item.key = mf.segment_key(build_generate_kwargs(seg, voice, config), model_id, seed)
            if seed is None:
                item.seed = mf.derive_seed(item.key)
        except OSError as e:  # e.g. seed audio file missing
            item.error = f"{type(e).__name__}: {e}"
        plan.append(item)
    return plan


@dataclass
class CacheMatch:
    reusable: dict[str, Path] = field(default_factory=dict)  # key -> current file
    uses: dict[str, int] = field(default_factory=dict)  # key -> segments reusing it
    rejected_rate: list[str] = field(default_factory=list)  # files with wrong sample rate
    rejected_unreadable: list[str] = field(default_factory=list)  # files soundfile cannot open


def match_cache(
    plan: list[PlanItem | None],
    old_entries: list[dict],
    segments_dir: Path,
    sample_rate: int,
    force: bool = False,
    regenerate: Collection[int] = (),
) -> CacheMatch:
    """Find planned segments whose audio can be reused.

    `regenerate` holds 0-based indices that must not reuse audio (hook for
    selective regeneration; P3 adds seed variation on top of it).
    """
    m = CacheMatch()
    if force:
        return m
    staging_dir = segments_dir / mf.STAGING_DIR
    for e in old_entries:
        if e.get("status") == "ok" and e.get("file") and e.get("key"):
            p = segments_dir / e["file"]
            if p.is_file():
                m.reusable.setdefault(e["key"], p)
    if staging_dir.is_dir():
        for p in staging_dir.glob("*.wav"):
            m.reusable.setdefault(p.stem, p)

    for i, item in enumerate(plan):
        if item and item.error is None and item.key in m.reusable and i not in regenerate:
            m.uses[item.key] = m.uses.get(item.key, 0) + 1

    for key in list(m.uses):
        path = m.reusable[key]
        try:
            sr = sf.info(str(path)).samplerate
        except Exception as e:  # unreadable / truncated file: regenerate just this one
            log.warning("Cached %s is unreadable (%s); will regenerate", path.name, e)
            m.rejected_unreadable.append(path.name)
            del m.uses[key]
            del m.reusable[key]
            continue
        if sr != sample_rate:
            log.warning("Cached %s is %d Hz (model: %d Hz); will regenerate", path.name, sr, sample_rate)
            m.rejected_rate.append(path.name)
            del m.uses[key]
    return m


def _check_legacy(existing_manifest: dict | None, segments_dir: Path, force: bool) -> None:
    if existing_manifest is None and not force and any(segments_dir.glob("*.wav")):
        raise LegacySegmentsError(
            f"{segments_dir} has segment files but no {mf.MANIFEST_NAME}. "
            "Run `narrator migrate -p <project> -c <chapter>` to adopt them, "
            "or pass --force to regenerate everything."
        )


def preview(
    input_path: str | Path,
    voices_path: str | Path,
    output_dir: str | Path,
    config: Config,
    force: bool = False,
    seed: int | None = None,
) -> dict:
    """Dry run of synthesize(): what would be reused / generated. No model load.

    Uses config.output.sample_rate in place of the model's rate.
    """
    output_dir = Path(output_dir)
    segments_dir = output_dir / "segments"
    data = load_input(input_path)
    voices = load_voices(voices_path)
    existing = mf.load_manifest(output_dir)
    _check_legacy(existing, segments_dir, force)

    plan = plan_segments(data["segments"], voices, config, mf.model_fingerprint(config.model.path), seed)
    match = match_cache(plan, existing["segments"] if existing else [], segments_dir, config.output.sample_rate, force)
    remaining = dict(match.uses)
    reuse, generate, errors = [], [], []
    for i, item in enumerate(plan):
        if item is None:
            continue
        if item.error:
            errors.append((i + 1, item.error))
        elif item.key is not None and remaining.get(item.key, 0) > 0:
            remaining[item.key] -= 1
            reuse.append(i + 1)
        else:
            generate.append(i + 1)
    return {
        "total": len(plan),
        "reuse": reuse,
        "generate": generate,
        "errors": errors,
        "skipped_empty": sum(1 for p in plan if p is None),
        "has_manifest": existing is not None,
    }


def format_preview(p: dict) -> str:
    lines = [
        f"總段數       : {p['total']}",
        f"沿用快取     : {len(p['reuse'])}",
        f"需生成       : {len(p['generate'])}",
        f"無法生成     : {len(p['errors'])}",
        f"空文本略過   : {p['skipped_empty']}",
    ]
    if not p["has_manifest"]:
        lines.append("（尚無 manifest.json）")
    if p["generate"]:
        shown = ", ".join(f"#{i:03d}" for i in p["generate"][:30])
        more = f" …（另有 {len(p['generate']) - 30} 段）" if len(p["generate"]) > 30 else ""
        lines.append(f"  需生成: {shown}{more}")
    for i, err in p["errors"]:
        lines.append(f"  #{i:03d} {err}")
    lines.append("Dry run：未載入模型、未寫入任何檔案")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Synthesis
# ---------------------------------------------------------------------------


def _stage_cached(match: CacheMatch, old_entries: list[dict], segments_dir: Path) -> None:
    """Move reused files aside so renumbering cannot overwrite them, then
    delete every other file the old manifest owned (stale numbering)."""
    staging_dir = segments_dir / mf.STAGING_DIR
    staging_dir.mkdir(exist_ok=True)
    for key in match.uses:
        dst = staging_dir / f"{key}.wav"
        if match.reusable[key] != dst:
            os.replace(match.reusable[key], dst)
            match.reusable[key] = dst
    for e in old_entries:
        if e.get("file"):
            stale = segments_dir / e["file"]
            if stale.is_file():
                stale.unlink()


def _progress(iterable, total: int):
    try:
        from tqdm import tqdm
    except ImportError:
        return iterable
    return tqdm(iterable, total=total, desc="Generating", unit="seg")


def synthesize(
    input_path: str | Path,
    voices_path: str | Path,
    output_dir: str | Path,
    config: Config | None = None,
    model=None,
    force: bool = False,
    output_format: str | None = None,
    seed: int | None = None,
    regenerate: Collection[int] = (),
) -> dict:
    """Generate one chapter.

    Segments are cached by content key (see manifest.py). On each run:
    unchanged segments are reused (and renamed if their position moved),
    new / edited / previously failed segments are generated, and failed
    segments are recorded in manifest.json without writing any audio file.

    Args:
        config: Settings; defaults to Config().
        model: Preloaded VoxCPM model (batch runs share one). Loaded from
            config.model.path when None.
        output_format: "wav" | "segments" | "both"; defaults to config.output.format.
        seed: Fixed seed for every segment. None = per-segment seed derived
            from the content key (reproducible and recorded in the manifest).
        regenerate: 0-based indices to generate even if cached.

    Returns:
        The final manifest dict (as saved to manifest.json).
    """
    config = config or Config()
    output_format = output_format or config.output.format
    output_dir = Path(output_dir)
    segments_dir = output_dir / "segments"
    segments_dir.mkdir(parents=True, exist_ok=True)

    data = load_input(input_path)
    voices = load_voices(voices_path)
    segments = data["segments"]
    total = len(segments)

    existing = mf.load_manifest(output_dir)
    _check_legacy(existing, segments_dir, force)

    if model is None:
        model = load_model(str(config.model.path), config.model.load_denoiser)
    sample_rate = model_sample_rate(model, config.output.sample_rate)
    model_id = mf.model_fingerprint(config.model.path)

    # 1-2. plan and cache
    plan = plan_segments(segments, voices, config, model_id, seed)
    old_entries = existing["segments"] if existing else []
    old_meta = {e["key"]: e for e in old_entries if e.get("key") and e.get("origin")}
    match = match_cache(plan, old_entries, segments_dir, sample_rate, force, regenerate)
    _stage_cached(match, old_entries, segments_dir)

    manifest = mf.new_manifest(str(input_path), data, sample_rate, model_id)
    for i, (seg, item) in enumerate(zip(segments, plan, strict=True)):
        carry = {}
        if item and item.key in match.uses and item.key in old_meta:
            carry = {k: old_meta[item.key].get(k) for k in _CARRY_FIELDS}
        manifest["segments"].append(mf.make_entry(i + 1, seg, item.key if item else None, **carry))
    mf.save_manifest(output_dir, manifest)
    if match.uses:
        log.info("Reusing %d cached segment(s) (use --force to regenerate)", sum(match.uses.values()))

    # 3. generate
    stats: dict[str, Any] = {"total": total, "generated": 0, "reused": 0, "skipped_empty": 0}
    failures: list[dict] = []
    audio: dict[int, np.ndarray] = {}
    t_start = time.time()
    uses = match.uses
    reusable = match.reusable

    progress = _progress(enumerate(segments), total)
    for i, seg in progress:
        role = seg["role"]
        item = plan[i]
        entry = manifest["segments"][i]
        idx = f"{i + 1:03d}"
        if hasattr(progress, "set_postfix_str"):
            progress.set_postfix_str(role, refresh=True)  # type: ignore[attr-defined]

        if item is None:
            log.warning("Segment %s (%s): empty text, skipping", idx, role)
            entry["status"] = "skipped_empty"
            stats["skipped_empty"] += 1
            mf.save_manifest(output_dir, manifest)
            continue

        target = segments_dir / seg_filename(i, role)
        key = item.key
        wav = None

        # `regenerate` is checked per index: with duplicate content an earlier
        # line must not consume the cached copy reserved for a later one.
        if key is not None and i not in regenerate and uses.get(key, 0) > 0:
            try:
                uses[key] -= 1
                if uses[key] == 0:
                    os.replace(reusable[key], target)
                    reusable[key] = target
                else:
                    shutil.copy2(reusable[key], target)
                wav, _ = sf.read(str(target), dtype="float32")
                entry.update(status="ok", file=target.name, duration_s=round(len(wav) / sample_rate, 3))
                stats["reused"] += 1
                log.info("Segment %s/%03d [%s]: cached", idx, total, role)
            except Exception:
                log.warning("Segment %s: cached file unusable, regenerating", idx, exc_info=True)
                wav = None

        if wav is None:
            t0 = time.time()
            if item.error is None:
                log.info("Segment %s/%03d [%s] seed=%d: %s", idx, total, role, item.seed, seg["text"].strip()[:40])
                try:
                    wav = np.asarray(generate_segment(model, seg, item.voice, config, seed=item.seed), dtype=np.float32)
                except Exception as e:
                    log.error("Segment %s (%s) generation failed:", idx, role, exc_info=True)
                    item.error = f"{type(e).__name__}: {e}"
                    wav = None
            if wav is None:
                if target.exists():
                    target.unlink()  # never leave a stale file under this name
                entry.update(status="failed", file=None, error=item.error, origin=None)
                failures.append(entry)
            else:
                elapsed = time.time() - t0
                duration = len(wav) / sample_rate
                sf.write(str(target), wav, sample_rate)
                entry.update(
                    status="ok",
                    file=target.name,
                    origin="generated",
                    seed=item.seed,
                    duration_s=round(duration, 3),
                    gen_time_s=round(elapsed, 3),
                    rtf=round(elapsed / duration, 3) if duration > 0 else None,
                    error=None,
                    metrics={},
                )
                stats["generated"] += 1
                log.info("  -> %.1fs audio, generated in %.1fs (RTF=%.2f)", duration, elapsed, entry["rtf"] or 0)

        if wav is not None:
            audio[i] = wav
        mf.save_manifest(output_dir, manifest)

    shutil.rmtree(segments_dir / mf.STAGING_DIR, ignore_errors=True)
    stats["elapsed_s"] = time.time() - t_start

    # 4. assemble
    full_path = None
    full_audio = assemble(segments, audio, config, sample_rate)
    stats["duration_s"] = len(full_audio) / sample_rate if full_audio is not None else 0.0
    if full_audio is not None and output_format in ("wav", "both"):
        full_path = output_dir / full_audio_filename(data)
        sf.write(str(full_path), full_audio, sample_rate)
    if output_format == "wav" and segments_dir.exists():
        shutil.rmtree(segments_dir)

    # 5. report
    stats["output"] = str(full_path or segments_dir)
    stats["manifest"] = str(output_dir / mf.MANIFEST_NAME)
    for line in format_report(stats, failures).splitlines():
        (log.warning if line.startswith("  #") else log.info)(line)
    return manifest


def format_report(stats: dict, failures: list[dict]) -> str:
    minutes, secs = divmod(stats["duration_s"], 60)
    e_min, e_sec = divmod(stats["elapsed_s"], 60)
    rtf = stats["elapsed_s"] / stats["duration_s"] if stats["duration_s"] > 0 else 0
    lines = [
        "=" * 50,
        "生成完成" if not failures else "生成結束（有失敗段落）",
        f"  總段數         : {stats['total']}",
        f"  新生成         : {stats['generated']}",
        f"  沿用快取       : {stats['reused']}",
        f"  失敗           : {len(failures)}",
        f"  跳過（空文本）  : {stats['skipped_empty']}",
        f"  總音頻時長      : {int(minutes)}:{secs:04.1f}",
        f"  總生成耗時      : {int(e_min)}:{e_sec:04.1f}",
        f"  RTF            : {rtf:.2f}",
        f"  輸出           : {stats['output']}",
        f"  manifest       : {stats['manifest']}",
    ]
    if failures:
        lines.append("  失敗段落（完整音檔中缺少這些段落；重新執行同一指令會自動重試）:")
        for e in failures:
            lines.append(f"  #{e['index']:03d} [{e['role']}] {e['text'].strip()[:30]} -- {e['error']}")
    lines.append("=" * 50)
    return "\n".join(lines)
