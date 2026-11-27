"""Chapter QA report (markdown) and per-segment CSV.

Rows are manifest entries (dicts with index, role, text, metrics, attempts).
The report is meant for choosing thresholds: it shows distributions, not just
pass/fail counts.
"""

import csv
import math
from collections import Counter
from pathlib import Path

from ..config import QAThresholds
from .evaluator import badness, failures

CER_BUCKETS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.5]
SIM_BUCKETS = [0.3, 0.5, 0.6, 0.7, 0.8, 0.9]

CSV_FIELDS = [
    "index", "role", "cer", "speaker_sim", "flags", "duration_s", "chars_per_s", "max_gap_s",
    "trail_silence_s", "clip_ratio", "attempts", "text", "asr_text",
]  # fmt: skip


def _quantile(values: list[float], q: float) -> float:
    s = sorted(values)
    pos = (len(s) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def _summary(values: list[float]) -> str:
    if not values:
        return "| – | – | – | – | – | – |"
    stats = [sum(values) / len(values), min(values), *(_quantile(values, q) for q in (0.1, 0.5, 0.9)), max(values)]
    return "| " + " | ".join(f"{v:.4f}" for v in stats) + " |"


def _histogram(values: list[float], edges: list[float], fmt: str) -> list[str]:
    """Rows 'range | count | cumulative %'; first bucket is `== edges[0]` for CER."""
    lines = ["| 範圍 | 段數 | 累計 |", "|------|------|------|"]
    n = len(values)
    bounds = [-math.inf, *edges, math.inf]
    cum = 0
    for lo, hi in zip(bounds, bounds[1:], strict=False):
        count = sum(1 for v in values if lo < v <= hi)
        cum += count
        lo_s = "−∞" if lo == -math.inf else fmt.format(lo)
        hi_s = "∞" if hi == math.inf else fmt.format(hi)
        lines.append(f"| ({lo_s}, {hi_s}] | {count} | {100 * cum / n:.1f}% |" if n else f"| ({lo_s}, {hi_s}] | 0 | – |")
    return lines


def _cell(text: str, limit: int = 40) -> str:
    text = text.replace("|", "｜").replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def write_csv(rows: list[dict], path: str | Path) -> Path:
    path = Path(path)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:  # BOM: opens correctly in Excel
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in rows:
            m = r.get("metrics") or {}
            sig = m.get("signal", {})
            w.writerow({
                "index": r["index"], "role": r["role"], "cer": m.get("cer"), "speaker_sim": m.get("speaker_sim"),
                "flags": " ".join(m.get("flags", [])), "duration_s": sig.get("duration_s"),
                "chars_per_s": sig.get("chars_per_s"), "max_gap_s": sig.get("max_gap_s"),
                "trail_silence_s": sig.get("trail_silence_s"), "clip_ratio": sig.get("clip_ratio"),
                "attempts": len(r.get("attempts") or []), "text": r["text"], "asr_text": m.get("asr_text"),
            })  # fmt: skip
    return path


def build_report(
    title: str, rows: list[dict], thresholds: QAThresholds, worst_k: int = 10, timing: dict | None = None
) -> str:
    scored = [r for r in rows if r.get("metrics")]
    cers = [r["metrics"]["cer"] for r in scored if r["metrics"].get("cer") is not None]
    sims = [r["metrics"]["speaker_sim"] for r in scored if r["metrics"].get("speaker_sim") is not None]
    out = [f"# QA report: {title}", ""]
    out.append(f"已評估 {len(scored)} / {len(rows)} 段。指標定義與限制見 `docs/reference/qa_metrics.md`。")
    if scored:
        m0 = scored[0]["metrics"]
        spk = next((r["metrics"]["speaker_model"] for r in scored if r["metrics"].get("speaker_model")), "–")
        out.append(f"ASR：`{m0.get('asr_model')}`；speaker：`{spk}`。")
    out += [
        "",
        "## 摘要",
        "",
        "| 指標 | 平均 | 最小 | P10 | 中位數 | P90 | 最大 |",
        "|------|------|------|-----|--------|-----|------|",
    ]
    out.append("| CER " + _summary(cers))
    out.append("| speaker_sim " + _summary(sims))
    if cers:
        out.append("")
        zero = sum(1 for c in cers if c == 0)
        out.append(f"CER = 0 的段落：{zero}（{100 * zero / len(cers):.1f}%）。")

    out += ["", "## CER 分布", "", *_histogram(cers, CER_BUCKETS, "{:.2f}")]
    out += ["", "## speaker_sim 分布", "", *_histogram(sims, SIM_BUCKETS, "{:.1f}")]

    flag_counts = Counter(f for r in scored for f in r["metrics"].get("flags", []))
    out += ["", "## 訊號檢查旗標", ""]
    if flag_counts:
        out += ["| 旗標 | 段數 |", "|------|------|", *[f"| {k} | {v} |" for k, v in flag_counts.most_common()]]
    else:
        out.append("沒有任何旗標。")

    gated = thresholds.cer_max is not None or thresholds.speaker_sim_min is not None or thresholds.fail_flags
    out += ["", "## 門檻", ""]
    if gated:
        failed = [r for r in scored if failures(r["metrics"], thresholds)]
        share = 100 * len(failed) / max(len(scored), 1)
        out.append(
            f"cer_max={thresholds.cer_max}、speaker_sim_min={thresholds.speaker_sim_min}、"
            f"fail_flags={thresholds.fail_flags}：未通過 {len(failed)} 段（{share:.1f}%）。"
        )
    else:
        out.append("尚未設定門檻（config `qa.thresholds`），只量測不攔截。")

    retried = [r for r in rows if len(r.get("attempts") or []) > 1]
    out += ["", "## 重試", ""]
    if retried:
        hist = Counter(len(r["attempts"]) for r in retried)
        out.append(
            f"重試過的段落：{len(retried)}；嘗試次數分布："
            + "、".join(f"{k} 次 {v} 段" for k, v in sorted(hist.items()))
        )
        still = [r for r in retried if failures(r.get("metrics"), thresholds)]
        out.append(f"重試後仍未通過：{len(still)} 段。")
    else:
        out.append("沒有段落重試。")

    if timing:
        out += ["", "## 耗時", ""]
        n = timing.get("evaluated", 0)
        per = timing["qa_time_s"] / n if n else 0
        load = timing.get("load_time_s", 0)
        out.append(
            f"QA 評估 {n} 段，共 {timing['qa_time_s']:.1f} s（平均每段 {per:.2f} s，不含模型載入 {load:.1f} s）。"
        )
        if timing.get("audio_s"):
            out.append(f"相對音訊長度：{timing['qa_time_s'] / timing['audio_s']:.3f} × 即時（RTF）。")

    worst = sorted(scored, key=lambda r: badness(r["metrics"], thresholds), reverse=True)[:worst_k]
    out += [
        "",
        f"## 最差的 {len(worst)} 段",
        "",
        "| # | 角色 | CER | sim | 旗標 | 原文 | ASR |",
        "|---|------|-----|-----|------|------|-----|",
    ]
    for r in worst:
        m = r["metrics"]
        sim = f"{m['speaker_sim']:.3f}" if m.get("speaker_sim") is not None else "–"
        c = f"{m['cer']:.3f}" if m.get("cer") is not None else "–"
        out.append(
            f"| {r['index']:03d} | {_cell(r['role'], 8)} | {c} | {sim} | {' '.join(m.get('flags', [])) or '–'} "
            f"| {_cell(r['text'])} | {_cell(m.get('asr_text') or '')} |"
        )
    return "\n".join(out) + "\n"
