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

## 2026-11-27（P3 品質閘：指標模型選型）

開發者決定：ASR 用 Paraformer-zh（第二意見之後補）、speaker 相似度用 CAM++、MOS 先不用模型只做訊號檢查、繁簡轉換用 OpenCC。

### ASR（CER）

| 候選 | 授權 | 大小 | 依賴 | 說明 |
|------|------|------|------|------|
| **Paraformer-zh**（`funasr/paraformer-zh`，220M，非自回歸）✅ | HF card：Apache-2.0（FunASR 另有 MODEL_LICENSE，ModelScope 頁面未直接查到全文） | 0.89 GB | funasr（voxcpm 既有依賴，無新增） | Seed-TTS-eval 中文 CER 的官方 ASR；2026 年的 TTS 論文（Luna-TTS、Confucius4-TTS、M5-TTS）仍沿用，數字可與論文大致對照 |
| FireRedASR2-AED（約 1.1B） | Apache-2.0 | 約 1 GB+ | 新套件 `fireredasr2s`（依賴未查） | 開源中文 ASR 中準確度前段；FireRedASR2-LLM（8B）在其論文中 4 個普通話集平均 CER 2.89%（自報），8 GB 跑不動 |
| Qwen3-ASR 0.6B／1.7B | Apache-2.0 | 1.9／4.7 GB | 官方 `qwen-asr` 釘 `transformers==4.57.6`；原生 `-hf` checkpoint 需 `transformers>=5.13`；主環境鎖 5.10.2（voxcpm） | 同論文表中 Qwen3-ASR 平均 3.76%（FireRed 團隊測） |
| Whisper-large-v3 | MIT | 3 GB | — | WenetSpeech Meeting CER 18.87%（FireRed 論文表），不採用 |

- 注意 LLM 型 ASR 的語言模型先驗可能把 TTS 念錯的字「訂正」回來（ASR error correction 研究中 LLM 在低錯誤率區間會 over-correct），用來抓 TTS 錯誤時可能漏報。因此主力用非自回歸的 Paraformer-zh；第二意見之後以不同架構的強 ASR（FireRedASR2-AED 或 Qwen3-ASR）在獨立環境補上，「兩個 ASR 都錯才算 TTS 的問題」。
- 本機實測（2026-11-27，CPU，funasr 1.3.9）：載入 5.2 s，一段約 5 s 音訊轉寫 0.92 s。輸出為簡體、無標點。

### Speaker 相似度

| 候選 | 授權 | 大小 | 說明 |
|------|------|------|------|
| **CAM++**（3D-Speaker `iic/speech_campplus_sv_zh-cn_16k-common`，HF `funasr/campplus`）✅ | Apache-2.0 | 約 30 MB | 中文 20 萬語者訓練；funasr 直接載入，無新依賴；CPU 一段 0.38 s；192 維 embedding |
| WavLM-large 微調（Seed-TTS-eval SIM） | k2-fsa 鏡像標 Apache-2.0 | 1.3 GB + WavLM 1.2 GB | 可與論文 SIM 對照，但需 vendor 模型程式碼、較慢 |

- 兩者數值不可互比；本專案固定 CAM++，數字**不能**和 Seed-TTS-eval 論文的 SIM 直接比較。

### MOS／音質

- UTMOSv2（MIT）：Audio Turing Test（中文 LLM-TTS）論文中對陷阱題的 F1 僅 0.14（該論文自身方法 0.92），中文缺陷辨識力證據不佳。
- Audiobox-Aesthetics（CC-BY-4.0）：未找到中文可靠度的證據。
- 決定：先不用 MOS 模型，只做不需模型的訊號檢查（截斷、削波、靜音、語速異常）；等開發者提供約 20 段好壞標註後再評估 MOS 模型的排序是否一致。

### 繁簡正規化：OpenCC

- `opencc` 1.4.2（PyPI，Apache-2.0，有 win_amd64 與 manylinux cp312 wheel），使用 `tw2s`（台灣正體→簡體，字級）：實測 `t2s` 不會把「看著」的「著」轉成「着」，而 Paraformer 輸出「着」；`tw2sp` 會做詞彙替換（計程車→出租车），反而製造語音中不存在的差異。新增為核心依賴（CER 正規化在 CI 也要測）。

來源：Seed-TTS-eval README（github.com/BytedanceSpeech/seed-tts-eval）、FireRedASR2S 技術報告（arXiv 2603.10420）、Qwen3-ASR 技術報告（arXiv 2601.21337）與 HF 模型卡、3D-Speaker repo、UTMOSv2 HF 模型卡、Audio Turing Test（arXiv 2505.11200）、facebook/audiobox-aesthetics 模型卡。

## 2026-11-28（P5 公開準備與 demo）

- **MP3 編碼**：用 libsndfile 1.2.2（soundfile 0.14 內建）直接寫 MP3（MPEG Layer III），不安裝 ffmpeg。10.3 分鐘的章節約 5.3 MB（約 69 kbps）。MP3 支援 `title`／`comment` 標籤，不支援 `software`。
- **AI 生成標示**：只做 metadata 標示加頁面與 README 文字標示（開發者決定）；不加浮水印（AudioSeal 評估後未採用：需新依賴，且轉碼後的可偵測性要另外驗證）。不聲稱符合任何法規。
- **Demo 頁面**：GitHub Pages，來源設為 `master` 分支的 `/docs` 資料夾。`docs/.nojekyll` 讓頁面照原樣發佈，頁面連到 GitHub 上的報告。
- **Demo 文本**：魯迅《孔乙己》（1919），作者 1936 年過世；Wikisource 標示在中國大陸、台灣、美國皆屬公有領域（查證 2026-11-28）。
- **git 歷史**：用 `git-filter-repo`（透過 `uvx` 執行，不加入專案依賴）把作者 email 改成 GitHub noreply、刪除路徑中的使用者名稱，並從所有 commit 移除內部工作筆記（不公開）。開發者決定。
