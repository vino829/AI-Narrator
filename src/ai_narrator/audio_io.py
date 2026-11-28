"""Writing audio files with an "AI-generated" label.

Every file this tool writes carries metadata saying it is synthetic speech
(WAV: RIFF INFO chunk; OGG/Opus and MP3 where the format supports tags).
This is a disclosure label, not a watermark: it is lost if the audio is
re-recorded or the tags are stripped.
"""

from pathlib import Path

import numpy as np
import soundfile as sf

SOFTWARE = "AI Narrator (VoxCPM2)"
COMMENT = "AI-generated synthetic speech"


def write_audio(
    path: str | Path,
    wav: np.ndarray,
    sample_rate: int,
    title: str | None = None,
    format: str | None = None,
    subtype: str | None = None,
) -> Path:
    """Write mono audio with the AI-generated label (format inferred from the suffix)."""
    path = Path(path)
    data = np.asarray(wav, dtype=np.float32)
    with sf.SoundFile(str(path), "w", samplerate=sample_rate, channels=1, format=format, subtype=subtype) as f:
        f.software = SOFTWARE
        f.comment = COMMENT
        if title:
            f.title = title
        f.write(data)
    return path


def read_label(path: str | Path) -> dict[str, str]:
    """Metadata of a file written by write_audio (for checks and tests).

    libsndfile appends its own version to `software`, e.g. "AI Narrator (VoxCPM2) (libsndfile-1.2.2)".
    """
    with sf.SoundFile(str(path)) as f:
        return {k: v for k, v in f.copy_metadata().items() if v}
