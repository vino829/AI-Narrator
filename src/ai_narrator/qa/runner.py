"""Evaluate an already generated chapter (`narrator qa`) and seed audio (`narrator check-seeds`).

Read-only on audio: segments are only read. Results go to qa_metrics.csv and
qa_report.md next to manifest.json; the manifest itself is updated only with
update_manifest=True.
"""

import logging
import time
from pathlib import Path

import soundfile as sf

from .. import manifest as mf
from ..config import Config
from ..schemas import load_input, load_voices
from .evaluator import Evaluator
from .report import build_report, write_csv
from .text import cer

log = logging.getLogger(__name__)

REPORT_NAME = "qa_report.md"
CSV_NAME = "qa_metrics.csv"


def evaluate_chapter(
    input_path: str | Path,
    voices_path: str | Path,
    output_dir: str | Path,
    config: Config,
    evaluator: Evaluator,
    update_manifest: bool = False,
    reuse_metrics: bool = False,
) -> dict:
    """Score every `ok` segment of a generated chapter.

    reuse_metrics=True keeps manifest metrics measured with the same settings (measure_id)
    instead of recomputing them. Returns {"rows", "report_path", "csv_path", "timing"}.
    """
    output_dir = Path(output_dir)
    man = mf.load_manifest(output_dir)
    if man is None:
        raise ValueError(f"no {mf.MANIFEST_NAME} in {output_dir}; generate the chapter first")
    data = load_input(input_path)
    voices = load_voices(voices_path)
    segments_dir = output_dir / "segments"

    t_load = time.time()
    _ = evaluator.asr, evaluator.speaker  # load models up front so timing excludes loading
    load_time = time.time() - t_load

    rows, audio_s = [], 0.0
    ok = [e for e in man["segments"] if e.get("status") == "ok" and e.get("file")]
    for n, e in enumerate(ok, 1):
        if reuse_metrics and (e.get("metrics") or {}).get("measure_id") == evaluator.measure_id:
            rows.append(e)
            continue
        wav, sr = sf.read(str(segments_dir / e["file"]), dtype="float32")
        audio_s += len(wav) / sr
        voice = voices.get(e["role"]) or {}
        e["metrics"] = evaluator.evaluate(wav, sr, e["text"], voice.get("seed_audio"))
        rows.append(e)
        if n % 25 == 0:
            log.info("QA %d/%d", n, len(ok))

    timing = {
        "evaluated": evaluator.evaluated,
        "qa_time_s": evaluator.total_time_s,
        "load_time_s": load_time,
        "audio_s": audio_s,
    }
    title = f"{data.get('title') or ''} {data.get('chapter') or ''}".strip() or Path(input_path).stem
    report_path = output_dir / REPORT_NAME
    report_path.write_text(
        build_report(title, rows, config.qa.thresholds, config.qa.report_worst, timing), encoding="utf-8"
    )
    csv_path = write_csv(rows, output_dir / CSV_NAME)
    if update_manifest:
        mf.save_manifest(output_dir, man)
    return {"rows": rows, "report_path": report_path, "csv_path": csv_path, "timing": timing}


def check_seeds(voices_path: str | Path, evaluator: Evaluator, warn_cer: float = 0.1) -> list[dict]:
    """Transcribe each role's seed audio and compare with its prompt_text.

    Ultimate cloning feeds prompt_text as the transcript of the seed audio, so a
    mismatch misleads the model. Also flags prompt_text shared by several roles.
    """
    voices = load_voices(voices_path)
    by_prompt: dict[str, list[str]] = {}
    for role, v in voices.items():
        if v.get("prompt_text"):
            by_prompt.setdefault(v["prompt_text"], []).append(role)

    rows = []
    for role, v in voices.items():
        seed = v.get("seed_audio")
        row = {
            "role": role,
            "seed_audio": seed,
            "prompt_text": v.get("prompt_text"),
            "asr_text": None,
            "cer": None,
            "warnings": [],
            "notes": [],
        }
        if not seed or not Path(seed).is_file():
            row["warnings"].append("no seed audio")
            rows.append(row)
            continue
        wav, sr = sf.read(seed, dtype="float32")
        row["asr_text"] = evaluator.transcribe(wav, sr)
        if row["prompt_text"]:
            row["cer"] = cer(row["prompt_text"], row["asr_text"])
            if row["cer"] is not None and row["cer"] > warn_cer:
                row["warnings"].append(f"prompt_text does not match the seed audio (CER {row['cer']:.2f} > {warn_cer})")
            shared = by_prompt.get(row["prompt_text"], [])
            if len(shared) > 1:
                # Legitimate when the seeds were recorded from the same audition text;
                # only a problem together with a transcript mismatch.
                msg = "prompt_text identical to: " + ", ".join(r for r in shared if r != role)
                (row["warnings"] if row["warnings"] else row["notes"]).append(msg)
        else:
            row["warnings"].append("no prompt_text (ultimate cloning falls back to reference-only)")
        rows.append(row)
    return rows


def format_seed_check(rows: list[dict]) -> str:
    lines = []
    for r in rows:
        c = f"{r['cer']:.3f}" if r["cer"] is not None else "–"
        lines.append(f"[{r['role']}] CER={c}")
        if r["asr_text"] is not None:
            lines.append(f"  ASR        : {r['asr_text']}")
        if r["prompt_text"]:
            lines.append(f"  prompt_text: {r['prompt_text']}")
        for w in r["warnings"]:
            lines.append(f"  WARNING: {w}")
        for n in r.get("notes", []):
            lines.append(f"  note: {n}")
    n_warn = sum(1 for r in rows if r["warnings"])
    lines.append(f"{len(rows)} 個角色，{n_warn} 個有警告")
    return "\n".join(lines)
