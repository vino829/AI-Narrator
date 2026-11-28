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
from typing import TYPE_CHECKING, Any

import numpy as np
import soundfile as sf

from . import manifest as mf
from .audio_io import write_audio
from .config import Config
from .model import load_model, model_sample_rate, set_seed
from .schemas import load_input, load_voices
from .textnorm import apply_lexicon, load_lexicon, to_model_script

if TYPE_CHECKING:
    from .qa import Evaluator

log = logging.getLogger(__name__)

NEUTRAL_STYLE = "語氣平穩自然"

# Fields carried over when a cached segment is reused
_CARRY_FIELDS = ("origin", "seed", "gen_time_s", "rtf", "metrics", "attempts")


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


def spoken_text(segment: dict, lexicon: dict[str, str] | None = None) -> str:
    """The segment text with pronunciation overrides applied (before script
    conversion): what the model is asked to say.

    QA does not score against this but against the written text: ASR
    transcribes a homophone substitution back into the real word (柏油 read
    as bó is still written 柏油), so scoring the substitute (博油) would count
    false errors. Measured on ch01: ASR wrote 柏油 in all 4 lexicon segments."""
    return apply_lexicon(segment["text"], lexicon)


def build_generate_kwargs(
    segment: dict, voice: dict | None, config: Config, lexicon: dict[str, str] | None = None
) -> dict:
    """Build the exact keyword arguments passed to model.generate().

    These kwargs (with audio paths replaced by content hashes) are also the
    input of the segment cache key, so anything that changes the output must
    appear here. Text goes through the lexicon and the model script
    (textnorm.py); the input JSON itself is never modified.
    """
    gen = config.generation
    script = gen.text_script
    seg = {**segment, "text": spoken_text(segment, lexicon)}
    prompt = to_model_script(build_text(seg, voice, clone_mode=gen.clone_mode), script)
    seed_audio = voice.get("seed_audio") if voice else None
    prompt_text = voice.get("prompt_text") if voice else None
    if prompt_text:
        prompt_text = to_model_script(prompt_text, script)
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


def generate_segment(
    model,
    segment: dict,
    voice: dict | None,
    config: Config,
    seed: int | None = None,
    lexicon: dict[str, str] | None = None,
) -> np.ndarray:
    """Generate audio for a single segment."""
    kwargs = build_generate_kwargs(segment, voice, config, lexicon)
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
    segments: list[dict],
    voices: dict,
    config: Config,
    model_id: str,
    seed: int | None = None,
    lexicon: dict[str, str] | None = None,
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
            item.key = mf.segment_key(build_generate_kwargs(seg, voice, config, lexicon), model_id, seed)
            if seed is None:
                item.seed = mf.derive_seed(item.key)
        except OSError as e:  # e.g. seed audio file missing
            item.error = f"{type(e).__name__}: {e}"
        plan.append(item)
    return plan


@dataclass
class CachedTake:
    """An audio file from a previous run and the manifest entry it belongs to.

    meta is None for a crash leftover in segments/.staging whose record was lost.
    """

    path: Path
    meta: dict | None


@dataclass
class CacheMatch:
    # key -> cached takes, in previous-manifest order (duplicate lines keep one each)
    takes: dict[str, list[CachedTake]] = field(default_factory=dict)
    # 0-based index -> (take, own): own=True if this segment owns the file, False if
    # it shares a copy (more occurrences of the line than cached files).
    assigned: dict[int, tuple[CachedTake, bool]] = field(default_factory=dict)
    regenerate: frozenset[int] = frozenset()
    rejected_rate: list[str] = field(default_factory=list)  # files with wrong sample rate
    rejected_unreadable: list[str] = field(default_factory=list)  # files soundfile cannot open

    def reused(self, i: int) -> bool:
        return i in self.assigned and i not in self.regenerate

    @property
    def n_reused(self) -> int:
        return sum(1 for i in self.assigned if i not in self.regenerate)


def _record_for(key: str, old_entries: list[dict]) -> dict | None:
    return next((e for e in old_entries if e.get("key") == key and e.get("origin")), None)


def match_cache(
    plan: list[PlanItem | None],
    old_entries: list[dict],
    segments_dir: Path,
    sample_rate: int,
    force: bool = False,
    regenerate: Collection[int] = (),
) -> CacheMatch:
    """Assign cached audio to planned segments.

    Takes are matched by content key and occurrence: the k-th segment with a
    key gets the k-th cached file with that key, so repeated lines each keep
    their own (possibly regenerated) take. Indices in `regenerate` are still
    assigned their own take: it becomes the previous take that a new one must
    beat, and it stays on disk until the new take is saved.
    """
    m = CacheMatch(regenerate=frozenset(regenerate))
    if force:
        return m
    wanted = {item.key for item in plan if item and item.key and item.error is None}
    staging_dir = segments_dir / mf.STAGING_DIR
    candidates: list[tuple[str, CachedTake]] = []
    for e in old_entries:
        if e.get("status") == "ok" and e.get("file") and e.get("key") in wanted:
            path = segments_dir / e["file"]
            if path.is_file():
                candidates.append((e["key"], CachedTake(path, e)))
    if staging_dir.is_dir():
        for path in sorted(staging_dir.glob("*.wav")):
            key = path.name.split(".")[0]  # "<key>.wav" (P1/P2) or "<key>.<n>.wav"
            if key in wanted:
                candidates.append((key, CachedTake(path, _record_for(key, old_entries))))

    for key, take in candidates:
        try:
            sr = sf.info(str(take.path)).samplerate
        except Exception as e:  # unreadable / truncated file: regenerate just this one
            log.warning("Cached %s is unreadable (%s); will regenerate", take.path.name, e)
            m.rejected_unreadable.append(take.path.name)
            continue
        if sr != sample_rate:
            log.warning("Cached %s is %d Hz (model: %d Hz); will regenerate", take.path.name, sr, sample_rate)
            m.rejected_rate.append(take.path.name)
            continue
        m.takes.setdefault(key, []).append(take)

    occurrence: dict[str, int] = {}
    for i, item in enumerate(plan):
        if not item or item.error is not None or item.key not in m.takes:
            continue
        k = occurrence.get(item.key, 0)
        occurrence[item.key] = k + 1
        takes = m.takes[item.key]
        m.assigned[i] = (takes[k], True) if k < len(takes) else (takes[0], False)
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
    regenerate: Collection[int] = (),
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

    lexicon = load_lexicon(Path(voices_path).parent.parent)
    model_id = mf.model_fingerprint(config.model.path)
    plan = plan_segments(data["segments"], voices, config, model_id, seed, lexicon)
    old = existing["segments"] if existing else []
    match = match_cache(plan, old, segments_dir, config.output.sample_rate, force, regenerate)
    reuse, generate, errors = [], [], []
    for i, item in enumerate(plan):
        if item is None:
            continue
        if item.error:
            errors.append((i + 1, item.error))
        elif match.reused(i):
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
    """Move every assigned take (reused or kept as the previous take of a
    regenerated segment) into segments/.staging under a unique name, so
    renumbering cannot overwrite it; then delete the other files the old
    manifest owned (stale numbering). Staged files are removed only after
    the run succeeds, so a crash never loses a take."""
    staging_dir = segments_dir / mf.STAGING_DIR
    staging_dir.mkdir(exist_ok=True)
    needed = {id(take) for take, _ in match.assigned.values()}
    for key, takes in match.takes.items():
        for n, take in enumerate(takes):
            if id(take) not in needed:
                continue
            dst = staging_dir / f"{key}.{n}.wav"
            if take.path != dst:
                if dst.exists() and dst != take.path:
                    dst = staging_dir / f"{key}.{n}.{id(take)}.wav"
                os.replace(take.path, dst)
                take.path = dst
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
    qa: "Evaluator | None" = None,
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
        regenerate: 0-based indices to generate even if cached, with a new
            seed (attempt number continues from the manifest).
        qa: Evaluator for automatic quality checks. When given, every new
            take is scored; a take failing config.qa.thresholds is retried
            with a new seed up to config.qa.max_attempts takes, and the best
            take is kept. Cached segments without metrics are scored but not
            regenerated. None = no QA (behaviour identical to before P3).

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
    lexicon = load_lexicon(Path(voices_path).parent.parent)  # <project>/lexicon.json
    if lexicon:
        log.info("Pronunciation lexicon: %d entries", len(lexicon))
    plan = plan_segments(segments, voices, config, model_id, seed, lexicon)
    old_entries = existing["segments"] if existing else []
    match = match_cache(plan, old_entries, segments_dir, sample_rate, force, regenerate)
    _stage_cached(match, old_entries, segments_dir)

    manifest = mf.new_manifest(str(input_path), data, sample_rate, model_id)
    for i, (seg, item) in enumerate(zip(segments, plan, strict=True)):
        carry = {}
        take = match.assigned.get(i, (None, False))[0]
        if take is not None and take.meta:
            # Reused, or regenerated: keep the previous take's record until a
            # new take replaces it (a crash then still knows where audio came from).
            carry = {k: take.meta.get(k) for k in _CARRY_FIELDS}
        manifest["segments"].append(mf.make_entry(i + 1, seg, item.key if item else None, **carry))
    mf.save_manifest(output_dir, manifest)
    if match.n_reused:
        log.info("Reusing %d cached segment(s) (use --force to regenerate)", match.n_reused)

    # 3. generate
    stats: dict[str, Any] = {"total": total, "generated": 0, "reused": 0, "skipped_empty": 0, "retried": 0}
    failures: list[dict] = []
    audio: dict[int, np.ndarray] = {}
    t_start = time.time()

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
        wav = None

        seed_audio = (item.voice or {}).get("seed_audio")
        if match.reused(i):
            take, own = match.assigned[i]
            try:
                if own:
                    os.replace(take.path, target)
                    take.path = target  # a later copy of the same line reads it from here
                else:
                    shutil.copy2(take.path, target)
                wav, _ = sf.read(str(target), dtype="float32")
                entry.update(status="ok", file=target.name, duration_s=round(len(wav) / sample_rate, 3))
                stats["reused"] += 1
                log.info("Segment %s/%03d [%s]: cached", idx, total, role)
                if qa and _needs_metrics(entry.get("metrics"), qa):
                    entry["metrics"] = qa.evaluate(wav, sample_rate, seg["text"], seed_audio)
            except Exception:
                log.warning("Segment %s: cached file unusable, regenerating", idx, exc_info=True)
                wav = None

        if wav is None:
            prior = None
            if i in regenerate and i in match.assigned:
                prior = _load_prior(match.assigned[i][0], entry, seg["text"], seed_audio, sample_rate, qa)
            wav, takes = _generate_takes(
                model,
                seg,
                item,
                config,
                qa,
                sample_rate,
                first_attempt=_next_attempt(entry.get("attempts")) if i in regenerate else 0,
                prior=prior,
                label=f"{idx}/{total:03d} [{role}]",
                lexicon=lexicon,
            )
            previous = list(entry.get("attempts") or [])
            if prior is not None and not previous:
                # A take with no recorded history (migrated, or generated before P3):
                # record it so its metrics are kept and exactly one take is `chosen`.
                previous = [
                    {
                        "attempt": None,
                        "seed": prior[1].get("seed"),
                        "gen_time_s": entry.get("gen_time_s"),
                        "metrics": prior[1].get("metrics"),
                        "chosen": True,
                    }
                ]
            new_takes = [t for t in takes if not t.get("previous")]
            if wav is None:
                if target.exists():
                    target.unlink()  # never leave a stale file under this name
                entry.update(status="failed", file=None, error=item.error, origin=None, attempts=previous + new_takes)
                failures.append(entry)
            else:
                chosen = next(t for t in takes if t["chosen"])
                duration = len(wav) / sample_rate
                write_audio(target, wav, sample_rate)
                if chosen.get("previous"):
                    # The earlier take won: its provenance (origin, seed, timing,
                    # attempt history) was carried into the entry; keep it.
                    entry.update(status="ok", file=target.name, duration_s=round(duration, 3), error=None)
                    entry["metrics"] = chosen.get("metrics") or {}
                    entry["attempts"] = previous + new_takes
                else:
                    gen = chosen["gen_time_s"]
                    entry.update(
                        status="ok",
                        file=target.name,
                        origin="generated",
                        seed=chosen["seed"],
                        duration_s=round(duration, 3),
                        gen_time_s=gen,
                        rtf=round(gen / duration, 3) if duration > 0 else None,
                        error=None,
                        metrics=chosen.get("metrics") or {},
                    )
                    entry["attempts"] = [dict(t, chosen=False) for t in previous] + new_takes
                stats["generated"] += 1
                if len(new_takes) > 1:
                    stats["retried"] += 1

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
        write_audio(full_path, full_audio, sample_rate, title=full_path.stem)
    if output_format == "wav" and segments_dir.exists():
        shutil.rmtree(segments_dir)

    # 5. report
    stats["output"] = str(full_path or segments_dir)
    stats["manifest"] = str(output_dir / mf.MANIFEST_NAME)
    if qa is not None:
        from .qa.report import build_report, write_csv

        rows = [e for e in manifest["segments"] if e.get("status") == "ok"]
        title = f"{data.get('title') or ''} {data.get('chapter') or ''}".strip()
        timing = {"evaluated": qa.evaluated, "qa_time_s": qa.total_time_s, "audio_s": stats["duration_s"]}
        report = build_report(title, rows, config.qa.thresholds, config.qa.report_worst, timing)
        (output_dir / "qa_report.md").write_text(report, encoding="utf-8")
        write_csv(rows, output_dir / "qa_metrics.csv")
        stats["qa_failed"] = sum(1 for e in rows if qa.failures(e.get("metrics")))
        stats["qa_report"] = str(output_dir / "qa_report.md")
    for line in format_report(stats, failures).splitlines():
        (log.warning if line.startswith("  #") else log.info)(line)
    return manifest


def _needs_metrics(metrics: dict | None, qa: "Evaluator") -> bool:
    """True if metrics are missing or were measured with other QA settings
    (models, signal checks); thresholds alone do not invalidate them."""
    return not metrics or metrics.get("measure_id") != qa.measure_id


def _load_prior(
    take: CachedTake, entry: dict, text: str, seed_audio: str | None, sample_rate: int, qa: "Evaluator | None"
) -> tuple[np.ndarray, dict] | None:
    """The previous take of a segment being regenerated, with comparable metrics."""
    try:
        wav, _ = sf.read(str(take.path), dtype="float32")
    except Exception:
        log.warning("Segment %03d: previous take unreadable; not kept", entry["index"], exc_info=True)
        return None
    record = {"seed": entry.get("seed"), "metrics": entry.get("metrics") or None, "previous": True}
    if qa is not None and _needs_metrics(record["metrics"], qa):
        record["metrics"] = qa.evaluate(wav, sample_rate, text, seed_audio)  # same yardstick as the new takes
    return wav, record


def _next_attempt(attempts: list[dict] | None) -> int:
    nums = [t["attempt"] for t in attempts or [] if isinstance(t.get("attempt"), int)]
    return max(nums) + 1 if nums else 1


def _generate_takes(
    model,
    seg: dict,
    item: PlanItem,
    config: Config,
    qa: "Evaluator | None",
    sample_rate: int,
    first_attempt: int = 0,
    prior: tuple[np.ndarray, dict] | None = None,
    label: str = "",
    lexicon: dict[str, str] | None = None,
) -> tuple[np.ndarray | None, list[dict]]:
    """Generate up to qa.max_attempts takes (1 without QA) and pick the best.

    Returns (wav or None, take records). Each new take is recorded as
    {attempt, seed, gen_time_s, metrics, chosen}; exactly one record has
    chosen=True when a wav is returned. `prior` = (wav, record with
    previous=True) of a segment being regenerated: with QA it stays unless a
    new take beats it; without QA it stays only if every new take fails.
    """
    if item.error is not None or item.seed is None:
        return None, []

    max_takes = config.qa.max_attempts if qa else 1
    seed_audio = (item.voice or {}).get("seed_audio")
    candidates: list[tuple[np.ndarray, dict]] = [prior] if prior is not None else []

    records: list[dict] = []
    for k in range(max_takes):
        n = first_attempt + k
        seed = mf.attempt_seed(item.seed, n)
        note = f" (attempt {n})" if n else ""
        log.info("Segment %s seed=%d%s: %s", label, seed, note, seg["text"].strip()[:40])
        t0 = time.time()
        try:
            raw = generate_segment(model, seg, item.voice, config, seed=seed, lexicon=lexicon)
            wav = np.asarray(raw, dtype=np.float32)
        except Exception as e:
            log.error("Segment %s generation failed:", label, exc_info=True)
            item.error = f"{type(e).__name__}: {e}"
            records.append({"attempt": n, "seed": seed, "gen_time_s": None, "metrics": None, "chosen": False})
            continue
        gen = round(time.time() - t0, 3)
        duration = len(wav) / sample_rate
        log.info("  -> %.1fs audio, generated in %.1fs (RTF=%.2f)", duration, gen, gen / duration if duration else 0)
        metrics = qa.evaluate(wav, sample_rate, seg["text"], seed_audio) if qa else None
        rec = {"attempt": n, "seed": seed, "gen_time_s": gen, "metrics": metrics, "chosen": False}
        records.append(rec)
        candidates.append((wav, rec))
        reasons = qa.failures(metrics) if qa else []
        if not reasons:
            break
        log.warning("  QA failed (%s)%s", "; ".join(reasons), "; retrying" if k + 1 < max_takes else "")

    if not candidates:
        return None, records  # every new take failed and there is no previous take
    item.error = None
    if qa is None:
        best_wav, best = candidates[-1]  # no QA: a new take (if any succeeded) replaces the old
    else:
        best_wav, best = candidates[0]
        for wav, rec in candidates[1:]:
            if qa.better(rec.get("metrics"), best.get("metrics")):
                best_wav, best = wav, rec
    best["chosen"] = True
    if best.get("previous"):
        records.append(best)
    return best_wav, records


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
        *([f"  QA 重試段數     : {stats['retried']}"] if stats.get("retried") else []),
        *([f"  QA 未通過       : {stats['qa_failed']}（{stats['qa_report']}）"] if "qa_failed" in stats else []),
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
