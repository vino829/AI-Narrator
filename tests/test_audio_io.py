import numpy as np
import pytest
import soundfile as sf

from ai_narrator.audio_io import COMMENT, SOFTWARE, read_label, write_audio


@pytest.mark.parametrize("suffix", [".wav", ".ogg", ".flac"])
def test_written_audio_is_labelled(tmp_path, suffix):
    wav = (0.1 * np.sin(np.arange(4800) / 10)).astype(np.float32)
    p = write_audio(tmp_path / f"a{suffix}", wav, 48000, title="孔乙己")
    label = read_label(p)
    assert label["software"].startswith(SOFTWARE) and label["comment"] == COMMENT and label["title"] == "孔乙己"
    data, sr = sf.read(str(p), dtype="float32")
    assert sr == 48000 and len(data) == len(wav)


def test_pipeline_outputs_are_labelled(fake_model, tmp_workspace):
    from ai_narrator.pipeline import synthesize

    from conftest import TEST_CONFIG, chapter_kwargs

    synthesize(**chapter_kwargs(tmp_workspace), config=TEST_CONFIG, model=fake_model)
    out = tmp_workspace / "output"
    assert read_label(out / "測試書_第一章.wav")["comment"] == COMMENT
    assert read_label(out / "segments" / "001_narrator.wav")["software"].startswith(SOFTWARE)
