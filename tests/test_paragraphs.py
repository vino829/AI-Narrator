"""
Tests for paragraphs.py (mark paragraph_end by aligning input JSON to raw text).

Usage:
    uv run pytest tests/test_paragraphs.py -v
"""

import json

from ai_narrator.paragraphs import (
    apply_marks,
    dump_input,
    mark_paragraphs,
    normalize,
    plan_marks,
    split_paragraphs,
)

RAW = """# 第一章

　　李明走到窗前，看著外面的雨。「今天又下雨了，」他嘆了口氣。

　　王芳從廚房走出來，手裡端著兩杯茶。「別想太多了，喝杯茶吧。」

＊＊＊

　　門鎖著。

　　窗也鎖著。
"""


def _segs(*pairs):
    return [{"role": r, "text": t} for r, t in pairs]


class TestNormalizeAndSplit:
    def test_normalize_drops_punctuation_and_quotes(self):
        assert normalize("「今天，又下雨了！」") == "今天又下雨了"

    def test_normalize_nfkc(self):
        assert normalize("ＡＢＣ１２３") == "abc123"

    def test_split_drops_blank_and_separator_lines(self):
        paras = split_paragraphs(RAW)
        # heading counts as a paragraph (has letters); ＊＊＊ does not
        assert len(paras) == 5
        assert paras[0] == "# 第一章"
        assert all("＊" not in p for p in paras)


class TestPlanMarks:
    def test_split_paragraph_marks_only_last_segment(self):
        segs = _segs(
            ("narrator", "李明走到窗前，看著外面的雨。"),
            ("李明", "今天又下雨了。"),  # punctuation changed, quotes removed
            ("narrator", "他嘆了口氣。"),
            ("narrator", "王芳從廚房走出來，手裡端著兩杯茶。"),
            ("王芳", "別想太多了，喝杯茶吧。"),
        )
        report = plan_marks(segs, split_paragraphs(RAW))
        assert report["marks"] == [False, False, True, False, True]
        assert report["spanning"] == [] and report["unaligned"] == []

    def test_spanning_segment_reported_and_marked_at_end(self):
        segs = _segs(
            ("narrator", "王芳從廚房走出來，手裡端著兩杯茶。"),
            ("王芳", "別想太多了，喝杯茶吧。"),
            ("narrator", "門鎖著。窗也鎖著。"),  # two raw paragraphs
        )
        report = plan_marks(segs, split_paragraphs(RAW))
        assert report["spanning"] == [2]
        assert report["marks"] == [False, True, True]

    def test_reordered_quote_relocated(self):
        raw = "「等一下。」他停下腳步。「我忘了帶鑰匙。」\n下一段旁白。"
        segs = _segs(
            ("A", "等一下。"),
            ("A", "我忘了帶鑰匙。"),  # moved before the narration
            ("narrator", "他停下腳步。"),
            ("narrator", "下一段旁白。"),
        )
        report = plan_marks(segs, split_paragraphs(raw))
        # Monotonic alignment keeps one of the two crossed segments; the other
        # is found by the verbatim search. Which one depends on lengths.
        assert len(report["relocated"]) == 1 and report["relocated"][0] in (1, 2)
        assert report["unaligned"] == []
        assert report["marks"] == [False, False, True, True]

    def test_unknown_segment_left_unmarked(self):
        segs = _segs(
            ("narrator", "門鎖著。"),
            ("narrator", "這句完全不在原文裡出現過的內容。"),
            ("narrator", "窗也鎖著。"),
        )
        report = plan_marks(segs, split_paragraphs(RAW))
        assert report["unaligned"] == [1]
        assert report["marks"][1] is None
        assert report["marks"][0] is True

    def test_missing_paragraphs_reported(self):
        segs = _segs(("narrator", "門鎖著。"))
        report = plan_marks(segs, split_paragraphs(RAW))
        assert report["paragraphs_covered"] == 1
        assert len(report["missing_paragraphs"]) == 4


class TestApplyAndWrite:
    def test_apply_marks_inserts_after_text_and_skips_none(self):
        segs = [
            {"role": "A", "text": "x", "style": "s"},
            {"role": "B", "text": "y", "paragraph_end": True},
        ]
        changed = apply_marks(segs, [True, None])
        assert changed == 1
        assert list(segs[0]) == ["role", "text", "paragraph_end", "style"]
        assert segs[1]["paragraph_end"] is True

    def test_dump_input_matches_project_style(self):
        data = {
            "title": "T",
            "chapter": "C",
            "segments": [
                {"role": "narrator", "text": "一。"},
                {"role": "A", "style": "快", "text": "二。", "paragraph_end": True},
            ],
        }
        expected = (
            '{\n  "title": "T",\n  "chapter": "C",\n  "segments": [\n'
            '    { "role": "narrator", "text": "一。" },\n'
            '    { "role": "A", "style": "快", "text": "二。", "paragraph_end": true }\n'
            "  ]\n}\n"
        )
        assert dump_input(data) == expected
        assert json.loads(dump_input(data)) == data

    def test_mark_paragraphs_dry_run_and_apply(self, tmp_path):
        raw = tmp_path / "ch.md"
        raw.write_text(RAW, encoding="utf-8")
        data = {
            "title": "T",
            "chapter": "C",
            "segments": _segs(
                ("narrator", "門鎖著。"),
                ("narrator", "窗也鎖著。"),
            ),
        }
        inp = tmp_path / "ch01.json"
        original = dump_input(data)
        inp.write_text(original, encoding="utf-8")

        report = mark_paragraphs(str(inp), str(raw))
        assert report["changed"] == 2 and not report["written"]
        assert inp.read_text(encoding="utf-8") == original

        report = mark_paragraphs(str(inp), str(raw), apply=True)
        assert report["written"]
        assert (tmp_path / "ch01.json.bak").read_text(encoding="utf-8") == original
        segs = json.loads(inp.read_text(encoding="utf-8"))["segments"]
        assert [s["paragraph_end"] for s in segs] == [True, True]

        # Idempotent: a second apply changes nothing and writes nothing
        report = mark_paragraphs(str(inp), str(raw), apply=True)
        assert report["changed"] == 0 and not report["written"]

    def test_marked_input_passes_validation(self, tmp_path):
        from ai_narrator.schemas import load_input

        raw = tmp_path / "ch.md"
        raw.write_text(RAW, encoding="utf-8")
        inp = tmp_path / "ch01.json"
        inp.write_text(dump_input({"title": "T", "segments": _segs(("narrator", "門鎖著。"))}), encoding="utf-8")
        mark_paragraphs(str(inp), str(raw), apply=True)
        assert load_input(str(inp))["segments"][0]["paragraph_end"] is True
