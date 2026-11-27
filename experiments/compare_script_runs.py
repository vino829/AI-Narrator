"""
Compare two QA-scored runs of the same chapter (e.g. Traditional vs Simplified TTS input).

Pairs segments by index and text, and compares CER / speaker similarity of
each segment's *first take* (attempt 0) in the new run against the take in
the old run, so retries in the new run do not flatter the comparison. Segments
whose old take was itself a retry/regeneration are excluded from the pairing.

Usage (from the repo root):
    uv run python experiments/compare_script_runs.py OLD_DIR NEW_DIR [--chars 菸乾柏]

OLD_DIR / NEW_DIR are chapter output folders containing manifest.json with metrics.
Prints a markdown summary (contains no segment text unless --show-text is given).
"""

import argparse
import json
import statistics as st
import sys
from pathlib import Path


def load(d: Path) -> list[dict]:
    return json.loads((d / "manifest.json").read_text(encoding="utf-8"))["segments"]


def first_take_metrics(e: dict) -> dict | None:
    for t in e.get("attempts") or []:
        if t.get("attempt") == 0 and t.get("metrics"):
            return t["metrics"]
    return e.get("metrics") or None


def original_take_metrics(e: dict) -> dict | None:
    """Metrics of the old run's take, only if it was the original (not a retry)."""
    if any(isinstance(t.get("attempt"), int) and t["attempt"] > 0 for t in e.get("attempts") or []):
        return None
    return e.get("metrics") or None


def q(vals: list[float], p: float) -> float:
    s = sorted(vals)
    return s[min(len(s) - 1, int(round(p * (len(s) - 1))))]


def summary(name: str, vals: list[float]) -> str:
    return (
        f"| {name} | {len(vals)} | {st.mean(vals):.4f} | {st.median(vals):.4f} | {q(vals, 0.9):.4f} | "
        f"{max(vals):.4f} | {sum(v == 0 for v in vals) / len(vals):.1%} | {sum(v > 0.2 for v in vals)} |"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old_dir", type=Path)
    ap.add_argument("new_dir", type=Path)
    ap.add_argument("--chars", default="", help="Also compare segments whose text contains any of these characters")
    ap.add_argument("--show-text", action="store_true", help="Print texts of segments that changed most")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]

    old = {e["index"]: e for e in load(args.old_dir)}
    pairs = []
    for e in load(args.new_dir):
        o = old.get(e["index"])
        if not o or o["text"] != e["text"] or e.get("status") != "ok":
            continue
        a, b = original_take_metrics(o), first_take_metrics(e)
        if a and b and a.get("cer") is not None and b.get("cer") is not None:
            pairs.append((o, e, a, b))

    print(f"Paired segments: {len(pairs)}\n")
    print("| run | n | CER mean | median | P90 | max | CER=0 | CER>0.2 |")
    print("|-----|---|----------|--------|-----|-----|-------|---------|")
    print(summary("old", [a["cer"] for _, _, a, _ in pairs]))
    print(summary("new (first take)", [b["cer"] for _, _, _, b in pairs]))
    diffs = [b["cer"] - a["cer"] for _, _, a, b in pairs]
    print(
        f"\nPer-segment CER change (new − old): mean {st.mean(diffs):+.4f}; "
        f"better {sum(d < 0 for d in diffs)}, same {sum(d == 0 for d in diffs)}, worse {sum(d > 0 for d in diffs)}"
    )
    sims = [
        (a["speaker_sim"], b["speaker_sim"]) for _, _, a, b in pairs if a.get("speaker_sim") and b.get("speaker_sim")
    ]
    if sims:
        print(
            f"speaker_sim mean: old {st.mean(s for s, _ in sims):.4f}, new {st.mean(t for _, t in sims):.4f} "
            f"(n={len(sims)})"
        )

    for ch in args.chars:
        sub = [(o, e, a, b) for o, e, a, b in pairs if ch in o["text"]]
        if not sub:
            continue
        ca, cb = [a["cer"] for *_, a, _ in sub], [b["cer"] for *_, b in sub]
        print(f"\nSegments containing 「{ch}」: n={len(sub)}, CER mean old {st.mean(ca):.4f} → new {st.mean(cb):.4f}")
        if args.show_text:
            for o, _e, a, b in sub:
                print(f"  #{o['index']:03d} {a['cer']:.3f}→{b['cer']:.3f}  {a.get('asr_text')} → {b.get('asr_text')}")


if __name__ == "__main__":
    main()
