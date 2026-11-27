"""AI Narrator: multi-character Chinese audiobook generator built on VoxCPM2."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("ai-narrator")
except PackageNotFoundError:  # running from a source tree without install
    __version__ = "0.0.0"
