"""
Adopt pre-manifest segment audio (named `NNN_role.wav`) into manifest.json,
so chapters generated before P1 do not need to be regenerated.

Assumption: the legacy files were generated from the *current* input JSON,
voices and generation settings. Safeguards:
  - a file is adopted only if it exists, has the expected sample rate, and is
    not all-zero (the old 1 s failure placeholder);
  - a file older than the input JSON is rejected by default, because the input
    may have been edited after generation (indices would then be misaligned).

Adopted entries get origin="migrated" and seed=null (the old pipeline did not
seed generation). Their cache key is computed from the current settings, so
any later change to text, voice or settings regenerates them as usual.
"""

import logging
from pathlib import Path

import numpy as np
import soundfile as sf

from . import manifest as mf
from .config import Config
from .pipeline import build_generate_kwargs, seg_filename
from .schemas import load_input, load_voices
from .textnorm import load_lexicon

log = logging.getLogger(__name__)


def migrate_legacy(
    input_path: str | Path,
    voices_path: str | Path,
    output_dir: str | Path,
    config: Config,
    apply: bool = False,
    ignore_mtime: bool = False,
) -> dict:
    """Plan (and with apply=True, write) a manifest adopting legacy segments.

    Returns a report: {"adopt": [...], "regenerate": [(index, reason)],
    "skipped_empty": n, "unmatched_files": [...], "written": bool}.
    """
    output_dir = Path(output_dir)
    segments_dir = output_dir / "segments"
    if mf.load_manifest(output_dir) is not None:
        raise ValueError(f"{output_dir / mf.MANIFEST_NAME} already exists; nothing to migrate")

    data = load_input(input_path)
    voices = load_voices(voices_path)
    lexicon = load_lexicon(Path(voices_path).parent.parent)
    # The model is not loaded here (8 GB VRAM); VoxCPM2 outputs at the
    # configured 48 kHz, and synthesize() re-checks against the real model.
    sample_rate = config.output.sample_rate
    model_id = mf.model_fingerprint(config.model.path)
    input_mtime = Path(input_path).stat().st_mtime

    manifest = mf.new_manifest(str(input_path), data, sample_rate, model_id)
    report = {"adopt": [], "regenerate": [], "skipped_empty": 0, "unmatched_files": [], "written": False}
    matched = set()

    for i, seg in enumerate(data["segments"]):
        if not seg["text"].strip():
            manifest["segments"].append(mf.make_entry(i + 1, seg, None, status="skipped_empty"))
            report["skipped_empty"] += 1
            continue

        try:
            kwargs = build_generate_kwargs(seg, voices.get(seg["role"]), config, lexicon)
            key = mf.segment_key(kwargs, model_id)
        except OSError as e:
            key, reason = None, f"cannot compute key: {e}"
        else:
            reason = None

        fname = seg_filename(i, seg["role"])
        path = segments_dir / fname
        if path.is_file():
            matched.add(fname)
        if reason is None:
            reason = _reject_reason(path, sample_rate, input_mtime, ignore_mtime)

        if reason:
            manifest["segments"].append(mf.make_entry(i + 1, seg, key))
            report["regenerate"].append((i + 1, reason))
            continue

        info = sf.info(str(path))
        manifest["segments"].append(
            mf.make_entry(
                i + 1,
                seg,
                key,
                status="ok",
                file=fname,
                origin="migrated",
                duration_s=round(info.frames / info.samplerate, 3),
            )
        )
        report["adopt"].append(i + 1)

    if segments_dir.is_dir():
        report["unmatched_files"] = sorted(p.name for p in segments_dir.glob("*.wav") if p.name not in matched)

    if apply:
        mf.save_manifest(output_dir, manifest)
        report["written"] = True
    return report


def _reject_reason(path: Path, sample_rate: int, input_mtime: float, ignore_mtime: bool) -> str | None:
    if not path.is_file():
        return "no legacy file"
    info = sf.info(str(path))
    if info.samplerate != sample_rate:
        return f"sample rate {info.samplerate} != {sample_rate}"
    if not ignore_mtime and path.stat().st_mtime < input_mtime:
        return "file older than input JSON (input edited after generation?)"
    wav, _ = sf.read(str(path), dtype="float32")
    if wav.size == 0 or not np.any(wav):
        return "silent placeholder from a failed generation"
    return None


def format_report(report: dict) -> str:
    lines = [
        f"可沿用（adopt）    : {len(report['adopt'])}",
        f"需重新生成         : {len(report['regenerate'])}",
        f"空文本略過         : {report['skipped_empty']}",
        f"未對應到段落的檔案 : {len(report['unmatched_files'])}",
    ]
    for idx, reason in report["regenerate"][:20]:
        lines.append(f"  #{idx:03d} {reason}")
    if len(report["regenerate"]) > 20:
        lines.append(f"  ...（另有 {len(report['regenerate']) - 20} 段）")
    for name in report["unmatched_files"][:20]:
        lines.append(f"  未對應: {name}")
    lines.append("已寫入 manifest.json" if report["written"] else "Dry run：未寫入任何檔案（加 --apply 寫入）")
    return "\n".join(lines)
