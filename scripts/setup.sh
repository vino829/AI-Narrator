#!/usr/bin/env bash
# AI Narrator - environment setup (Linux / Git Bash)
# Usage: bash scripts/setup.sh [--no-tts]
#   --no-tts  install only what the unit tests need (no voxcpm / CUDA torch)
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v uv >/dev/null; then
    echo "uv not found. Install it first: https://docs.astral.sh/uv/getting-started/installation/" >&2
    exit 1
fi

# Python 3.12 is pinned in .python-version; uv downloads it if missing.
if [ "${1:-}" = "--no-tts" ]; then
    uv sync --locked
else
    uv sync --locked --extra tts
    if [ ! -f models/VoxCPM2/config.json ]; then
        echo "Downloading VoxCPM2 weights (~5 GB) to models/VoxCPM2 ..."
        uv run python -c "from huggingface_hub import snapshot_download; snapshot_download('openbmb/VoxCPM2', local_dir='models/VoxCPM2')"
    fi
fi

echo "Done. Try: uv run narrator --help"
