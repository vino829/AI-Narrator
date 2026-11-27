"""
Mark `paragraph_end` in an input JSON by aligning its segments to the raw
chapter text (raw/*.md).

Why alignment instead of exact matching: conversion removes quotes, may
rephrase punctuation, splits a paragraph into several segments or (against
the rules) merges several paragraphs into one. So both sides are reduced to
letters and digits only (NFKC, lower-case) and aligned character by character
with difflib. Each matched segment character inherits the raw paragraph it
came from; a segment ends a paragraph when the next segment starts in a later
paragraph.

Output per segment:
  paragraph_end = true   last segment of a raw paragraph
  paragraph_end = false  paragraph continues in the next segment
  (field left untouched) segment could not be aligned to the raw text
"""

import difflib
import json
import unicodedata
from pathlib import Path

# A segment whose matched characters span several raw paragraphs, with at
# least this many characters from each, is reported as "spanning".
SPAN_MIN_CHARS = 2
# Segments with less than this fraction of characters found in the raw text
# are reported as poorly aligned.
LOW_MATCH_RATIO = 0.8


def normalize(text: str) -> str:
    """Keep only letters and digits (NFKC, lower-case)."""
    text = unicodedata.normalize("NFKC", text).lower()
    return "".join(ch for ch in text if unicodedata.category(ch)[0] in "LN")


def split_paragraphs(raw: str) -> list[str]:
    """Every non-empty line is a paragraph (blank lines are separators).
    Lines with no letters/digits (scene breaks like ＊＊＊, ---) are dropped."""
    return [line.strip() for line in raw.splitlines() if normalize(line)]


def align(segments: list[dict], paragraphs: list[str]) -> list[dict]:
    """Return one alignment record per segment:
    {"paras": {para_index: matched_chars}, "chars": n, "matched": m}."""
    raw_chars, raw_para = [], []
    for p_idx, para in enumerate(paragraphs):
        norm = normalize(para)
        raw_chars.append(norm)
        raw_para.extend([p_idx] * len(norm))
    raw_stream = "".join(raw_chars)

    seg_norm = [normalize(s.get("text", "")) for s in segments]
    seg_owner = [i for i, n in enumerate(seg_norm) for _ in n]
    seg_stream = "".join(seg_norm)

    records = [{"paras": {}, "chars": len(n), "matched": 0, "relocated": False} for n in seg_norm]
    matcher = difflib.SequenceMatcher(None, raw_stream, seg_stream, autojunk=False)
    for a, b, size in matcher.get_matching_blocks():
        for k in range(size):
            rec = records[seg_owner[b + k]]
            p = raw_para[a + k]
            rec["paras"][p] = rec["paras"].get(p, 0) + 1
            rec["matched"] += 1

    # Second pass: monotonic alignment cannot follow reordering (e.g. a quote
    # moved before the narration it follows in the raw paragraph). Look for
    # poorly aligned segments verbatim in the paragraphs between their
    # aligned neighbours.
    for i, rec in enumerate(records):
        if not rec["chars"] or rec["matched"] / rec["chars"] >= LOW_MATCH_RATIO:
            continue
        lo = next((max(records[j]["paras"]) for j in range(i - 1, -1, -1) if records[j]["paras"]), 0)
        hi = next(
            (min(records[j]["paras"]) for j in range(i + 1, len(records)) if records[j]["paras"]), len(paragraphs) - 1
        )
        hits = [p for p in range(lo, hi + 1) if seg_norm[i] in raw_chars[p]]
        if len(hits) == 1:
            rec.update(paras={hits[0]: rec["chars"]}, matched=rec["chars"], relocated=True)
    return records


def plan_marks(segments: list[dict], paragraphs: list[str]) -> dict:
    """Compute paragraph_end for every segment plus a diagnostic report."""
    records = align(segments, paragraphs)
    first_para = [min(r["paras"]) if r["paras"] else None for r in records]
    last_para = [max(r["paras"]) if r["paras"] else None for r in records]

    marks: list[bool | None] = []
    for i in range(len(segments)):
        if last_para[i] is None:
            marks.append(None)
            continue
        nxt = next((first_para[j] for j in range(i + 1, len(segments)) if first_para[j] is not None), None)
        marks.append(nxt is None or nxt > last_para[i])

    spanning = [i for i, r in enumerate(records) if sum(1 for c in r["paras"].values() if c >= SPAN_MIN_CHARS) > 1]
    unaligned = [i for i, r in enumerate(records) if r["chars"] and not r["matched"]]
    low_match = [
        i for i, r in enumerate(records) if r["chars"] and r["matched"] and r["matched"] / r["chars"] < LOW_MATCH_RATIO
    ]
    covered = set().union(*(r["paras"] for r in records)) if records else set()
    seg_total = sum(r["chars"] for r in records)
    raw_total = sum(len(normalize(p)) for p in paragraphs)
    matched_total = sum(r["matched"] for r in records)

    return {
        "marks": marks,
        "paragraphs": len(paragraphs),
        "paragraphs_covered": len(covered),
        "missing_paragraphs": [p for p in range(len(paragraphs)) if p not in covered],
        "seg_chars": seg_total,
        "raw_chars": raw_total,
        "matched_chars": matched_total,
        "spanning": spanning,
        "unaligned": unaligned,
        "low_match": low_match,
        "relocated": [i for i, r in enumerate(records) if r["relocated"]],
        "records": records,
    }


def apply_marks(segments: list[dict], marks: list[bool | None]) -> int:
    """Set paragraph_end in place (right after "text"). Returns #segments changed."""
    changed = 0
    for i, (seg, mark) in enumerate(zip(segments, marks, strict=True)):
        if mark is None:
            continue
        if seg.get("paragraph_end") != mark:
            changed += 1
        items = [(k, v) for k, v in seg.items() if k != "paragraph_end"]
        pos = next((n + 1 for n, (k, _) in enumerate(items) if k == "text"), len(items))
        items.insert(pos, ("paragraph_end", mark))
        segments[i] = dict(items)
    return changed


def dump_input(data: dict) -> str:
    """Serialize input JSON in the project's style: top-level indented,
    one segment per line as `{ "role": ..., "text": ... }`."""
    head = {k: v for k, v in data.items() if k != "segments"}
    lines = ["{"]
    for k, v in head.items():
        lines.append(f"  {json.dumps(k, ensure_ascii=False)}: {json.dumps(v, ensure_ascii=False)},")
    lines.append('  "segments": [')
    segs = data.get("segments", [])
    for n, seg in enumerate(segs):
        body = json.dumps(seg, ensure_ascii=False)[1:-1]
        lines.append(f"    {{ {body} }}" + ("," if n + 1 < len(segs) else ""))
    lines.append("  ]")
    lines.append("}")
    return "\n".join(lines) + "\n"


def mark_paragraphs(input_path: str | Path, raw_path: str | Path, apply: bool = False) -> dict:
    """Align input JSON to raw text; with apply=True write paragraph_end back
    (the previous file is kept as <name>.bak)."""
    input_path = Path(input_path)
    original = input_path.read_text(encoding="utf-8")
    data = json.loads(original)
    paragraphs = split_paragraphs(Path(raw_path).read_text(encoding="utf-8"))

    report = plan_marks(data["segments"], paragraphs)
    report["changed"] = apply_marks(data["segments"], report["marks"])
    report["written"] = False
    report["segments"] = data["segments"]
    report["paragraph_texts"] = paragraphs

    if apply and report["changed"]:
        input_path.with_name(input_path.name + ".bak").write_text(original, encoding="utf-8")
        input_path.write_text(dump_input(data), encoding="utf-8")
        report["written"] = True
    return report


def format_report(report: dict, max_items: int = 15) -> str:
    segs, paras = report["segments"], report["paragraph_texts"]
    marks = report["marks"]

    def seg_line(i: int) -> str:
        return f"  #{i + 1:03d} [{segs[i]['role']}] {segs[i]['text'][:36]}"

    lines = [
        f"原文段落           : {report['paragraphs']}（對到 {report['paragraphs_covered']}）",
        f"segment 數         : {len(segs)}",
        f"字元對齊           : {report['matched_chars']}/{report['seg_chars']} 個 segment 字元在原文中找到"
        f"（{report['matched_chars'] / max(report['seg_chars'], 1):.1%}）；原文共 {report['raw_chars']} 字",
        f"paragraph_end=true : {sum(1 for m in marks if m is True)}",
        f"paragraph_end=false: {sum(1 for m in marks if m is False)}",
        f"無法對齊（未標）   : {len(report['unaligned'])}",
        f"與現有值不同       : {report['changed']}",
    ]
    if report["spanning"]:
        lines.append(f"跨原文段落的 segment（違反分段規則，段落停頓只會落在 segment 結尾）: {len(report['spanning'])}")
        lines += [seg_line(i) for i in report["spanning"][:max_items]]
    if report["relocated"]:
        lines.append("順序與原文不同、改用原文搜尋定位的 segment:")
        lines += [seg_line(i) for i in report["relocated"][:max_items]]
    if report["unaligned"]:
        lines.append("原文中找不到的 segment:")
        lines += [seg_line(i) for i in report["unaligned"][:max_items]]
    if report["low_match"]:
        lines.append(f"對齊率低於 {LOW_MATCH_RATIO:.0%} 的 segment（可能改寫過）:")
        lines += [seg_line(i) for i in report["low_match"][:max_items]]
    if report["missing_paragraphs"]:
        lines.append(f"沒有任何 segment 對到的原文段落: {len(report['missing_paragraphs'])}")
        lines += [f"  P{p + 1:03d} {paras[p][:36]}" for p in report["missing_paragraphs"][:max_items]]
    if report["written"]:
        lines.append("已寫入輸入 JSON（原檔備份為 .bak）")
    elif report["changed"]:
        lines.append("Dry run：未寫入（加 --apply 寫入）")
    else:
        lines.append("沒有需要變更的標記")
    return "\n".join(lines)
