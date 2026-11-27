# AI Narrator - environment setup (Windows PowerShell)
# Usage: .\scripts\setup.ps1 [-NoTTS]
#   -NoTTS  install only what the unit tests need (no voxcpm / CUDA torch)
param([switch]$NoTTS)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "uv not found. Install it first: https://docs.astral.sh/uv/getting-started/installation/" -ForegroundColor Red
    exit 1
}

# Python 3.12 is pinned in .python-version; uv downloads it if missing.
if ($NoTTS) { uv sync --locked } else { uv sync --locked --extra tts }

if (-not $NoTTS -and -not (Test-Path "models/VoxCPM2/config.json")) {
    Write-Host "Downloading VoxCPM2 weights (~5 GB) to models/VoxCPM2 ..."
    uv run python -c "from huggingface_hub import snapshot_download; snapshot_download('openbmb/VoxCPM2', local_dir='models/VoxCPM2')"
}

Write-Host "Done. Try: uv run narrator --help" -ForegroundColor Green
