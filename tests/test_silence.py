import numpy as np

from ai_narrator.config import Config, SilenceSettings
from ai_narrator.pipeline import assemble, get_silence_duration, make_silence

CONFIG = Config()


def pause(seg, nxt, config=CONFIG):
    return get_silence_duration(seg, nxt, config)


class TestSilenceDuration:
    def test_no_next_segment(self):
        assert pause({"role": "narrator", "text": "句子。"}, None) == 0

    def test_same_role(self):
        assert pause({"role": "角色A", "text": "句子"}, {"role": "角色A", "text": "下一句"}) == 300

    def test_role_switch_dialogue(self):
        assert pause({"role": "角色A", "text": "句子"}, {"role": "角色B", "text": "句子"}) == 500

    def test_narration_switch(self):
        assert pause({"role": "narrator", "text": "句子"}, {"role": "角色A", "text": "句子"}) == 600

    def test_paragraph_end(self):
        assert pause({"role": "角色A", "text": "結尾。"}, {"role": "narrator", "text": "下一段"}) == 800

    def test_paragraph_end_with_quote(self):
        assert pause({"role": "角色A", "text": "說完了」"}, {"role": "narrator", "text": "下一段"}) == 800

    def test_narrator_continuation_uses_same_role(self):
        """Issue 2: narrator -> narrator inside a paragraph is not a paragraph end."""
        assert pause({"role": "narrator", "text": "第一句。"}, {"role": "narrator", "text": "第二句。"}) == 300

    def test_paragraph_end_flag_true(self):
        seg = {"role": "narrator", "text": "段落最後一句。", "paragraph_end": True}
        assert pause(seg, {"role": "narrator", "text": "下一段"}) == 800

    def test_paragraph_end_before_dialogue_uses_role_switch(self):
        """Dialogue turns are separate paragraphs; they get role_switch, not 800ms."""
        nxt = {"role": "角色B", "text": "回答。"}
        for curr_role in ("角色A", "角色B"):
            assert pause({"role": curr_role, "text": "說完了。", "paragraph_end": True}, nxt) == 500
        # Narration -> dialogue keeps narration_switch (never shorter than in-paragraph)
        assert pause({"role": "narrator", "text": "他轉過頭。", "paragraph_end": True}, nxt) == 600

    def test_paragraph_end_flag_false_overrides_heuristic(self):
        """Explicit false disables the dialogue->narrator punctuation heuristic."""
        seg = {"role": "角色A", "text": "說完了。", "paragraph_end": False}
        assert pause(seg, {"role": "narrator", "text": "他嘆了口氣。"}) == 600

    def test_paragraph_end_null_means_absent(self):
        seg = {"role": "角色A", "text": "說完了。", "paragraph_end": None}
        assert pause(seg, {"role": "narrator", "text": "他嘆了口氣。"}) == 800

    def test_pause_after_overrides_everything(self):
        seg = {"role": "narrator", "text": "句子。", "paragraph_end": True, "pause_after": 1500}
        assert pause(seg, {"role": "narrator", "text": "下一句"}) == 1500

    def test_pause_after_ignored_at_chapter_end(self):
        assert pause({"role": "narrator", "text": "完。", "pause_after": 1500}, None) == 0

    def test_custom_config_values(self):
        custom = Config(silence=SilenceSettings(same_role=999))
        assert pause({"role": "A", "text": "句子"}, {"role": "A", "text": "句子"}, custom) == 999


class TestMakeSilence:
    def test_duration_correct(self):
        wav = make_silence(500, 48000)
        assert len(wav) == 24000 and np.all(wav == 0)

    def test_zero_duration(self):
        assert len(make_silence(0, 48000)) == 0


class TestAssemble:
    SEGS = [
        {"role": "narrator", "text": "一。"},
        {"role": "角色A", "text": "二。"},
        {"role": "narrator", "text": "三。"},
    ]

    def test_pauses_between_joined_segments(self):
        sr = 1000
        audio = {i: np.ones(10, dtype=np.float32) for i in range(3)}
        out = assemble(self.SEGS, audio, CONFIG, sr)
        assert out is not None
        # 600 ms narration->dialogue, 800 ms dialogue ending in 。 -> narration
        assert len(out) == 30 + 600 + 800

    def test_missing_segment_skipped(self):
        sr = 1000
        audio = {0: np.ones(10, dtype=np.float32), 2: np.ones(10, dtype=np.float32)}
        out = assemble(self.SEGS, audio, CONFIG, sr)
        assert out is not None
        assert len(out) == 20 + 300  # narrator -> narrator

    def test_nothing_to_assemble(self):
        assert assemble(self.SEGS, {}, CONFIG, 1000) is None
