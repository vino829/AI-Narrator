# AI Narrator

基於 [VoxCPM2](https://github.com/openbmb/VoxCPM) 的中文小說多角色有聲書生成器。

將標註好角色的小說文本自動合成為多角色有聲書，每個角色擁有獨立且一致的聲音。

## Features

- 多角色語音合成，每個角色音色獨立
- 基於 Voice Design 生成種子音頻，再用 Controllable Cloning 保持一致性
- 情緒控制（開心、憤怒、悲傷等）
- 智能靜音間隔（角色切換、段落結束等場景）
- 斷點續傳，中斷後可繼續生成

## Requirements

- [uv](https://docs.astral.sh/uv/)（會依 `.python-version` 自動安裝 Python 3.12）
- NVIDIA GPU with ≥8GB VRAM (tested on RTX 5060 Laptop, Windows 11)
- ~5GB disk space for model weights

## Installation

```bash
git clone https://github.com/vino829/AI-Narrator.git
cd AI-Narrator

# One-step setup: dependencies (voxcpm 2.0.3 + CUDA 12.8 torch) and model weights (~5GB)
.\scripts\setup.ps1          # Windows PowerShell
# bash scripts/setup.sh       # Linux / Git Bash

uv run narrator --help
```

<details>
<summary>Manual installation</summary>

```bash
uv sync --extra tts           # full install (GPU)
uv sync                       # tests only: no voxcpm / torch
uv run python -c "from huggingface_hub import snapshot_download; snapshot_download('openbmb/VoxCPM2', local_dir='models/VoxCPM2')"
```
</details>

## Usage

```bash
uv run narrator init 作品名                          # create <workspace>/作品名/ from the template
uv run narrator seed -p 作品名                       # Voice Design seed candidates per role
uv run narrator seed -p 作品名 --select              # pick one per role
uv run narrator generate -p 作品名 -c ch01.json --dry-run   # what would be (re)generated
uv run narrator generate -p 作品名 --all             # every chapter, model loaded once
uv run narrator qa -p 作品名 -c ch01.json             # QA report: CER, speaker similarity, signal checks
uv run narrator generate -p 作品名 -c ch01.json --regenerate-worst 10   # regenerate only the worst segments
uv run narrator test -t "測試文本" -d "年輕女性"       # single-sentence test
```

Projects live in `workspace/` (git-ignored, configurable in `config.yaml`). A public sample project is in `examples/demo/`; try it with `uv run narrator --workspace examples generate -p demo -c ch01.json --dry-run`. Full CLI reference: [docs/reference/cli_usage.md](docs/reference/cli_usage.md).

## Input Format

小說輸入為 JSON 格式（schema：[docs/schemas/chapter.schema.json](docs/schemas/chapter.schema.json)）：

```json
{
  "title": "書名",
  "chapter": "第一章",
  "segments": [
    { "role": "narrator", "text": "他看著窗外的雨。", "paragraph_end": true },
    { "role": "李明", "style": "語速略慢，語氣低沉感慨", "text": "也許我不該來。" }
  ]
}
```

## Development

```bash
uv run pytest                 # all tests mock the model; no GPU needed
uv run ruff check . && uv run ruff format --check .
uv run pyright
```

CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs the same checks on CPU.

## Project Structure

```
src/ai_narrator/   # package: cli, config, schemas, pipeline, model, manifest, ...
tests/             # pytest, split by module
docs/              # reference docs, experiment notes, JSON Schemas
examples/demo/     # public sample project
experiments/       # experiment scripts
scripts/           # setup scripts
workspace/         # your projects (not in git)
models/            # model weights (not in git)
```

## License

MIT License. See [LICENSE](LICENSE).

VoxCPM2 is licensed under Apache-2.0.
