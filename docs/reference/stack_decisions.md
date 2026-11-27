# Stack decisions

選型紀錄：選了什麼、為什麼、查證日期與來源。廠商自報的數字會標示。

## 2026-11-27（P2 結構現代化）

### VoxCPM：PyPI `voxcpm==2.0.3` 取代 git submodule

- 查證：PyPI 最新版 2.0.3（2026-05-11 上傳，`requires_python >=3.10`，純 Python wheel `py3-none-any`）。原 submodule 指向 upstream `f3b6575`（`git describe`：`2.0.3-5-gf3b6575`）；`git diff 2.0.3 f3b6575` 只改了 `README*.md`、`app.py`（Gradio demo）、`tests/`、`.gitignore`，`src/` 完全相同，因此換成 PyPI 版不改變推論行為。
- PyPI classifier 只列 3.10／3.11；本專案在 3.12.10 上實測（Phase 0 至今的所有生成、2026-11-27 的 `narrator test` 冒煙測試）可用。
- 相容性驗證：私人作品 ch01 的 282 段 cache key 在切換前後全部一致（cache key 不含 voxcpm 版本，見 `manifest.py`）。
- 授權：Apache-2.0（上游 `pyproject.toml`）。

### 套件管理：uv

- 版本：uv 0.13.7（本機）。`pyproject.toml` + `uv.lock`；`requires-python = ">=3.12,<3.13"`，`.python-version` 固定 3.12，不跟最新版 Python。
- torch：`[tool.uv.sources]` 在 Windows／Linux 指向 `https://download.pytorch.org/whl/cu128`（`explicit = true`，只有 torch／torchaudio 從這裡裝），取代舊 `setup.sh` 的 `pip install --force-reinstall`。
- 鎖定版本以「當時能正常生成的 venv」為準（用 `pip freeze` 作為一次性 constraint 產生 lock），避免順手升級 transformers 等套件改變輸出；lock 只有 voxcpm（submodule→PyPI）與開發工具不同。
- `tool.uv.environments` 只解析 Windows 與 Linux：CUDA 版 torch 不支援 macOS，本專案也未在 macOS 測試。
- TTS 依賴（voxcpm、torch、torchaudio）放在 `tts` extra：單元測試與 CI 不需要它們（模型一律 mock），CI 安裝只需數秒。
- `fsspec<=2025.3.0`：沿用舊 setup 腳本的釘選（較新版與 `datasets<4` 不相容）；目前 lock 為 2025.3.0。

### Lint／格式／型別：ruff、pyright

- ruff 0.17.6（lint 規則 E/F/W/I/UP/B，並以 `ruff format` 統一格式）。
- pyright 1.1.414（PyPI 套件，首次執行會透過 nodeenv 下載 Node.js），`basic` 模式，檢查 `src/` 與 `tests/`。
- Astral 的 ty 仍為 beta，依任務規格不列為 CI 關卡。

### 設定與 schema：pydantic v2

- pydantic 2.13.4（voxcpm 原本就依賴它，不是新增的重依賴）。`config.yaml`、輸入 JSON、voices.json 都有 model，未知欄位一律報錯（`extra="forbid"`），並匯出 JSON Schema 到 `docs/schemas/`。

### Build backend：hatchling

- 選 hatchling 而非 uv_build：套件資料（`project_template/`）會依 `.gitignore` 自動打包，行為較好預測。
