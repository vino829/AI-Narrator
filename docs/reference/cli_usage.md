# AI Narrator CLI 使用指南

## 快速開始

安裝（需要 [uv](https://docs.astral.sh/uv/)；Python 3.12 由 uv 依 `.python-version` 自動安裝）：

```bash
uv sync --extra tts      # 完整安裝：voxcpm 2.0.3 + CUDA 12.8 版 torch（Windows / Linux）
uv sync                  # 只裝測試所需（不含 voxcpm / torch，CI 用這個）
```

或執行 `scripts/setup.ps1`（Windows）／`scripts/setup.sh`，會一併下載模型權重到 `models/VoxCPM2`。

在 repo 根目錄執行 `uv run narrator <子命令>`；啟用 venv（PowerShell：`.\.venv\Scripts\Activate.ps1`）後也可以直接打 `narrator`，或用 `python -m ai_narrator`。

全域選項（放在子命令之前）：

| 參數 | 說明 | 預設值 |
|------|------|--------|
| `--config` | config.yaml 路徑 | 目前目錄的 `config.yaml`，沒有就用內建預設值 |
| `--workspace` | 作品資料夾所在目錄，覆寫 config 的 `workspace` | `./workspace` |
| `-v`, `--verbose` | 顯示 debug log | |

測試：`uv run pytest`（只收集 `tests/`）。Lint／型別：`uv run ruff check .`、`uv run ruff format --check .`、`uv run pyright`。CI（`.github/workflows/ci.yml`）跑同樣四項，不裝 TTS 依賴。

## 子命令

### `init` — 建立新作品

從模板建立新的作品資料夾。

```bash
narrator init 作品名
```

**參數：**

| 參數 | 說明 |
|------|------|
| `name` | 作品名稱（會建立 `<workspace>/<name>/`） |

---

### `generate` — 生成有聲書

從標註好的 JSON 輸入檔生成多角色有聲書。可一次處理多章（模型只載入一次）。

```bash
narrator generate -p 作品名 -c ch01.json
```

**參數：**

| 參數 | 縮寫 | 說明 | 預設值 |
|------|------|------|--------|
| `--project` | `-p` | 作品名稱（workspace 下的資料夾） | （必填） |
| `--chapter` | `-c` | 章節 JSON 檔名，可多個（如 `ch01.json ch02.json`） | 與 `--all` 擇一 |
| `--all` | | `input/*.json` 全部章節，依檔名排序 | |
| `--format` | `-f` | 輸出格式：`wav` / `segments` / `both` | `both`（config.yaml） |
| `--force` | | 強制重新生成所有段落（忽略快取） | `false` |
| `--seed` | | 所有段落使用同一個 seed | 每段由內容雜湊推導 |
| `--dry-run` | | 只顯示會沿用／生成哪些段落，不載入模型、不寫檔 | `false` |
| `--qa` / `--no-qa` | | 生成時做 QA（CER、speaker 相似度、訊號檢查），未通過門檻時重試 | config `qa.enabled`（`true`） |
| `--regenerate` | | 只重生指定段落（1 起算的編號，可多個），換新 seed | |
| `--regenerate-worst` | | 重生 manifest 中 QA 指標最差的 K 段（需要已有 metrics） | |

**輸出格式說明：**

- `both`：分段檔 + 完整檔（預設）
- `wav`：僅完整檔，不保留分段
- `segments`：僅分段檔，不拼接完整檔

**斷點續傳與快取：**

每段音檔以「內容雜湊」（cache key）判斷能否沿用：最終送進模型的文字（含 style 前綴）、角色 seed 音檔的內容雜湊、`prompt_text`、cfg、timesteps、clone_mode、模型指紋、seed 模式。紀錄寫在 `output/<chapter>/manifest.json`（格式見 `manifest_format.md`）。

- 中途插入、刪除、搬移句子：只生成新句；其他段落沿用，檔名會依新序號重新編號。
- 修改某句文字、更換 seed 音檔、改 cfg／timesteps：只重生受影響的段落。
- 只改停頓（`paragraph_end`、`pause_after`、config 的 `silence`）：不重生任何段落，只重新拼接。
- 生成失敗的段落不寫檔，章節結尾會列出失敗清單；重新執行同一指令會自動重試。
- 輸出取樣率以模型實際取樣率為準；與 config 不一致時會警告。快取中取樣率不符的段落會重生。
- `segments/` 有舊版（沒有 manifest）音檔時會拒絕執行，請先用 `migrate` 或加 `--force`。

**Seed：** VoxCPM2 的 `generate()` 沒有 seed 參數，程式在每段生成前設定 torch／numpy 的全域 seed。預設 seed 由該段 cache key 推導，記錄在 manifest。固定的是取樣雜訊；GPU 上不保證逐位元相同。

**範例：**

```bash
# 基本用法
narrator generate -p 作品名 -c ch01.json

# 指定輸出格式
narrator generate -p 作品名 -c ch01.json -f wav

# 強制重新生成
narrator generate -p 作品名 -c ch01.json --force

# 指定 seed（所有段落都會重生）
narrator generate -p 作品名 -c ch01.json --seed 42

# 先看會重用幾段（不需 GPU）
narrator generate -p 作品名 -c ch01.json --dry-run

# 多章批次
narrator generate -p 作品名 -c ch01.json ch02.json
narrator generate -p 作品名 --all
```

批次執行時每章各自寫自己的 manifest 與完整檔，最後列出各章失敗段數。尚未提供全書拼接（章節間停頓／提示音）。

**QA 與選擇性重生**（指標與門檻詳見 `qa_metrics.md`）：

```bash
narrator generate -p 作品名 -c ch01.json                         # 預設：評估每段並重試未過門檻的，寫 qa_report.md / qa_metrics.csv
narrator generate -p 作品名 -c ch01.json --no-qa                 # 不做 QA
narrator generate -p 作品名 -c ch01.json --regenerate 12 40      # 只重生第 12、40 段
narrator generate -p 作品名 -c ch01.json --regenerate-worst 10   # 重生最差 10 段，不比舊的好就保留舊的
narrator generate -p 作品名 -c ch01.json --regenerate 12 --dry-run   # 先確認會重生哪些
```

重生的段落改用下一個嘗試序號的 seed（`attempt_seed`），其他段落完全不動。選擇性重生一次只能處理一章。

---

### `qa` — 評估既有音檔

對已生成的章節逐段計算 CER（Paraformer-zh）、speaker 相似度（CAM++）與訊號檢查，在章節輸出資料夾寫 `qa_report.md`（分布、最差 K 段、耗時）與 `qa_metrics.csv`。音檔唯讀；manifest 預設不改。

```bash
narrator qa -p 作品名 -c ch01.json
narrator qa -p 作品名 --all --update-manifest
```

| 參數 | 說明 | 預設值 |
|------|------|--------|
| `--chapter` / `--all` | 章節（可多個）或全部 | 擇一必填 |
| `--update-manifest` | 把 metrics 寫進 manifest（之後 `--regenerate-worst` 用得到） | `false` |
| `--reuse-metrics` | manifest 已有同版本 metrics 的段落不重算 | `false` |

第一次執行會下載 Paraformer-zh（0.89 GB）與 CAM++（約 30 MB）。預設在 CPU 上跑（`qa.device`）。

---

### `check-seeds` — 檢查 seed 音檔與 prompt_text

```bash
narrator check-seeds -p 作品名
```

轉寫每個角色的 seed 音檔，與 voices.json 的 `prompt_text` 比對。CER > 0.1、沒有 `prompt_text`，或多個角色共用同一段 `prompt_text` 時會警告。ultimate cloning 會把 `prompt_text` 當成 seed 音檔的逐字稿，兩者不一致會誤導模型。

---

### `migrate` — 沿用舊版分段音檔

P1 以前生成的章節只有 `NNN_角色.wav`，沒有 `manifest.json`。`migrate` 依檔名把舊檔對回目前的輸入 JSON，寫出 manifest，之後 `generate` 就能沿用。預設是 dry run，只顯示統計。

```bash
# Dry run：顯示可沿用幾段、哪些要重生
narrator migrate -p 作品名 -c ch01.json

# 確認後寫入 manifest.json
narrator migrate -p 作品名 -c ch01.json --apply
```

| 參數 | 縮寫 | 說明 | 預設值 |
|------|------|------|--------|
| `--project` | `-p` | 作品名稱 | （必填） |
| `--chapter` | `-c` | 章節 JSON 檔名 | （必填） |
| `--apply` | | 寫入 manifest.json | `false`（dry run） |
| `--ignore-mtime` | | 音檔比輸入 JSON 舊也照樣沿用 | `false` |

前提：舊音檔是用**目前的**輸入 JSON、voices 與生成設定產生的。下列檔案不沿用：不存在、取樣率不符、全靜音（舊版失敗佔位檔）、比輸入 JSON 舊（輸入可能在生成後被改過，序號會錯位）。沿用的段落在 manifest 記為 `origin: "migrated"`、`seed: null`。請在修改輸入 JSON（例如加上 `paragraph_end`）**之前**執行。

---

### `mark-paragraphs` — 依原文自動標 `paragraph_end`

把輸入 JSON 的 segment 與 `raw/` 的原文逐字對齊，自動標記 `paragraph_end`（原文段落最後一段 `true`，段落內其他段 `false`）。預設是 dry run。

```bash
# Dry run：顯示對齊結果與問題清單
narrator mark-paragraphs -p 作品名 -c ch01.json

# 原文檔名與輸入 JSON 的 chapter 欄位不同時指定
narrator mark-paragraphs -p 作品名 -c ch02.json --raw 第二章.md

# 寫入（原檔備份為 ch01.json.bak）
narrator mark-paragraphs -p 作品名 -c ch01.json --apply
```

| 參數 | 縮寫 | 說明 | 預設值 |
|------|------|------|--------|
| `--project` | `-p` | 作品名稱 | （必填） |
| `--chapter` | `-c` | 章節 JSON 檔名 | （必填） |
| `--raw` | | `raw/` 下的原文檔名 | `<chapter 欄位>.md` |
| `--apply` | | 寫入輸入 JSON | `false`（dry run） |

**做法**：兩邊都只保留文字與數字（去掉標點、引號、空白），用 difflib 逐字對齊；每個 segment 字元繼承它在原文中所屬的段落。原文中每個非空行算一段，只有符號的行（如 `＊＊＊`）不算。順序和原文不同的 segment（例如把引號內的話移到旁白前面）會在前後段落中直接搜尋定位。

**報告項目**：

- 跨原文段落的 segment：違反分段規則，段落停頓只會落在該 segment 結尾，建議手動拆開。
- 原文中找不到的 segment：不標記（保留啟發式），通常是改寫過或來自別章。
- 對齊率低於 80% 的 segment：可能改寫或合併過，請抽查。
- 沒有任何 segment 對到的原文段落：可能漏轉。

只新增或修改 `paragraph_end`，其他內容和排版（一行一個 segment）維持原樣；重複執行結果相同。停頓欄位不影響音檔快取，標記後重跑 `generate` 只會重新拼接。

---

### `seed` — 生成種子音頻

為 `voices.json` 中的角色生成候選種子音頻。

```bash
# 生成所有缺少 seed_audio 的角色的候選
narrator seed -p 作品名

# 指定候選數量
narrator seed -p 作品名 -n 5

# 只生成特定角色
narrator seed -p 作品名 -r 角色A -n 5

# 同時生成多個角色
narrator seed -p 作品名 -r 角色A 角色B -n 5

# 進入選擇模式（互動式 CLI）
narrator seed -p 作品名 --select

# 只選擇特定角色
narrator seed -p 作品名 --select -r 角色A
```

**參數：**

| 參數 | 縮寫 | 說明 | 預設值 |
|------|------|------|--------|
| `--project` | `-p` | 作品名稱 | （必填） |
| `--role` | `-r` | 指定角色名稱（可多個） | 全部缺少 seed_audio 的角色 |
| `--candidates` | `-n` | 每個角色的候選數量 | `3`（config `seed.candidates`） |
| `--select` | | 進入互動選擇模式 | `false` |
| `--seed` | | 讓候選可重現：第 i 個候選用 seed N+i | 不固定 |

**備註：** 指定 `-r` 時會無視 `seed_audio` 是否已存在，強制重新生成，方便對已有 seed 的角色重跑。

**試聽文本**：角色在 `voices.json` 有 `audition_text` 就用它；否則旁白用 config 的 `seed.narrator_audition_text`，其他角色用 `seed.dialogue_audition_text`。生成參數（cfg、timesteps）取自 config 的 `generation`。

**工作流程：**

1. 執行 `narrator seed -p 作品名` 生成候選音頻
2. 手動試聽候選檔案（如 `voices/narrator_candidate_0.wav`）
3. 執行 `narrator seed -p 作品名 --select` 選擇最佳候選
4. 選定後 `voices.json` 會自動更新 `seed_audio` 路徑

---

### `test` — 單句快速測試

快速生成單句語音，用於測試模型或調整參數。與作品無關。

```bash
narrator test -t "你好，這是一段測試語音。"
```

**參數：**

| 參數 | 縮寫 | 說明 | 預設值 |
|------|------|------|--------|
| `--text` | `-t` | 要合成的文本 | （必填） |
| `--voice-desc` | `-d` | 聲音描述（Voice Design 模式） | 無 |
| `--reference` | `-r` | 參考音頻路徑（Cloning 模式） | 無 |
| `--output` | `-o` | 輸出檔路徑 | `test.wav` |

**範例：**

```bash
# Voice Design 模式
narrator test -t "今天天氣真好。" -d "年輕女性，溫柔甜美"

# Controllable Cloning 模式
narrator test -t "今天天氣真好。" -r voices/narrator.wav

# 指定輸出路徑
narrator test -t "測試" -o output/my_test.wav
```

---

### `schema` — 匯出 JSON Schema

```bash
narrator schema            # 寫到 docs/schemas/
```

輸出 `config.schema.json`、`chapter.schema.json`、`voices.schema.json`，由 `src/ai_narrator/config.py` 與 `schemas.py` 的 pydantic model 產生。測試會檢查 `docs/schemas/` 與程式碼一致。

---

## 設定檔 (`config.yaml`)

repo 根目錄的 `config.yaml`，所有欄位都可省略（預設值定義在 `src/ai_narrator/config.py`，只有一份）。相對路徑以設定檔所在目錄為基準。未知欄位或型別錯誤會直接報錯，不會默默忽略。CLI 參數會覆蓋設定檔中的值。

```yaml
workspace: ./workspace         # 作品資料夾所在目錄（不進 git）

model:
  path: ./models/VoxCPM2      # 模型路徑
  load_denoiser: false         # 是否載入降噪器

generation:
  cfg_value: 2.0               # CFG 值，越高越貼合 reference
  inference_timesteps: 10      # 擴散步數，越多品質越好但越慢
  clone_mode: ultimate         # controllable / ultimate
  text_script: simplified      # 送進模型前繁轉簡（OpenCC tw2s）；original = 原文照送（見 conversion_rules.md）

silence:                       # 段落間靜音時長（毫秒）
  same_role: 300               # 同角色連續句
  role_switch: 500             # 角色切換（對白↔對白）
  narration_switch: 600        # 旁白↔對白
  paragraph_end: 800           # 段落結束（規則見 conversion_rules.md「停頓」）

output:
  format: both                 # 預設輸出格式
  sample_rate: 48000           # 預期取樣率；實際以模型為準，不一致時警告

qa:                            # 品質檢查（可省略；說明見 qa_metrics.md）
  enabled: true                # generate 時是否做 QA（CLI --qa / --no-qa 覆寫）
  device: cpu                  # QA 模型的裝置；cpu 把 GPU 留給 TTS
  max_attempts: 3              # 每段最多生成幾次（含第一次）；1 = 不重試
  thresholds:                  # 依 ch01 分布報告決定；null = 只量測不攔截
    cer_max: 0.2
    speaker_sim_min: 0.8
    speaker_sim_min_duration_s: 2.0   # 比這短的段落不檢查相似度
    fail_flags: [truncated, clipping, no_speech, long_gap]
  signal: {...}                # 訊號檢查門檻（見 qa_metrics.md）

seed:                          # narrator seed（可省略）
  candidates: 3
  narrator_audition_text: ...  # 旁白試聽文本
  dialogue_audition_text: ...  # 其他角色試聽文本
```

---

## 輸入 JSON 格式

```json
{
  "title": "書名或章節標題",
  "chapter": "第一章",
  "segments": [
    {
      "role": "narrator",
      "text": "旁白文字。"
    },
    {
      "role": "角色名",
      "style": "語氣/語速描述（可選）",
      "text": "角色台詞。"
    }
  ]
}
```

**欄位說明：**

- `title`：標題，用於完整輸出檔命名
- `chapter`：章節名（可選）
- `segments[].role`：角色名，必須與 `voices.json` 中的 key 對應
- `segments[].text`：台詞或旁白文字
- `segments[].style`：語氣/語速描述（可選），如 `"語速略慢，語氣低沉沉重"`
- `segments[].paragraph_end`：`true`／`false`（可選），標記真正的段落結尾
- `segments[].pause_after`：整數毫秒（可選），覆寫這段之後的停頓

停頓規則的完整說明見 `conversion_rules.md`。未知欄位（例如拼錯的 `pargraph_end`）會在載入時報錯。完整 schema：`docs/schemas/chapter.schema.json`。

---

## 發音覆寫（`lexicon.json`，可選）

放在作品資料夾根目錄（與 `input/`、`voices/` 同層）：

```json
{ "柏油": "博油" }
```

只影響送給模型的文字，輸入 JSON 不變；改了會讓受影響的段落重生（cache key 包含實際送出的文字）。Schema：`docs/schemas/lexicon.schema.json`。

## AI 生成標示

本工具寫出的每個音檔（分段、完整章節、種子候選、`narrator test`）都帶 metadata：`comment = AI-generated synthetic speech`；WAV 另有 `software = AI Narrator (VoxCPM2)`（libsndfile 會在後面附上自己的版本號）。這是揭露標示，不是浮水印：重新編碼或錄音就會消失。程式碼：`src/ai_narrator/audio_io.py`。

## 輸出結構

```
<workspace>/<作品名>/output/<chapter>/
  manifest.json               # 每段的 cache key、狀態、seed、長度、耗時（見 manifest_format.md）
  segments/
    001_narrator.wav
    002_李明.wav
    003_narrator.wav
    ...
  <title>_<chapter>.wav       # 完整拼接檔
```
