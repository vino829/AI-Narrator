# AI Narrator CLI 使用指南

## 快速開始

所有指令都要在已啟用的 venv 中、從 `Narrator/` 目錄執行（系統 Python 沒有安裝依賴）：

```powershell
cd "AI Narrator"
.\.venv\Scripts\Activate.ps1
cd Narrator
```

測試：`python -m pytest -v`（範圍由 `pytest.ini` 限定為 `test_*.py`，不會收集 `experiments/` 的 GPU 腳本）。

## 子命令

### `init` — 建立新作品

從模板建立新的作品資料夾。

```bash
python cli.py init 作品名
```

**參數：**

| 參數 | 說明 |
|------|------|
| `name` | 作品名稱（會建立 `projects/<name>/`） |

---

### `generate` — 生成有聲書

從標註好的 JSON 輸入檔生成多角色有聲書。

```bash
python cli.py generate -p 作品名 -c ch01.json
```

**參數：**

| 參數 | 縮寫 | 說明 | 預設值 |
|------|------|------|--------|
| `--project` | `-p` | 作品名稱（`projects/` 下的資料夾） | （必填） |
| `--chapter` | `-c` | 章節 JSON 檔名（如 `ch01.json`） | （必填） |
| `--format` | `-f` | 輸出格式：`wav` / `segments` / `both` | `both`（config.yaml） |
| `--force` | | 強制重新生成所有段落（忽略快取） | `false` |
| `--seed` | | 所有段落使用同一個 seed | 每段由內容雜湊推導 |
| `--config` | | config.yaml 路徑 | `config.yaml` |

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
python cli.py generate -p 作品名 -c ch01.json

# 指定輸出格式
python cli.py generate -p 作品名 -c ch01.json -f wav

# 強制重新生成
python cli.py generate -p 作品名 -c ch01.json --force

# 指定 seed（所有段落都會重生）
python cli.py generate -p 作品名 -c ch01.json --seed 42
```

---

### `migrate` — 沿用舊版分段音檔

P1 以前生成的章節只有 `NNN_角色.wav`，沒有 `manifest.json`。`migrate` 依檔名把舊檔對回目前的輸入 JSON，寫出 manifest，之後 `generate` 就能沿用。預設是 dry run，只顯示統計。

```bash
# Dry run：顯示可沿用幾段、哪些要重生
python cli.py migrate -p 作品名 -c ch01.json

# 確認後寫入 manifest.json
python cli.py migrate -p 作品名 -c ch01.json --apply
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
python cli.py mark-paragraphs -p 作品名 -c ch01.json

# 原文檔名與輸入 JSON 的 chapter 欄位不同時指定
python cli.py mark-paragraphs -p 作品名 -c ch02.json --raw 第二章.md

# 寫入（原檔備份為 ch01.json.bak）
python cli.py mark-paragraphs -p 作品名 -c ch01.json --apply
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
python cli.py seed -p 作品名

# 指定候選數量
python cli.py seed -p 作品名 -n 5

# 只生成特定角色
python cli.py seed -p 作品名 -r 角色A -n 5

# 同時生成多個角色
python cli.py seed -p 作品名 -r 角色A 角色B -n 5

# 進入選擇模式（互動式 CLI）
python cli.py seed -p 作品名 --select

# 只選擇特定角色
python cli.py seed -p 作品名 --select -r 角色A
```

**參數：**

| 參數 | 縮寫 | 說明 | 預設值 |
|------|------|------|--------|
| `--project` | `-p` | 作品名稱 | （必填） |
| `--role` | `-r` | 指定角色名稱（可多個） | 全部缺少 seed_audio 的角色 |
| `--candidates` | `-n` | 每個角色的候選數量 | `3` |
| `--select` | | 進入互動選擇模式 | `false` |

**備註：** 指定 `-r` 時會無視 `seed_audio` 是否已存在，強制重新生成，方便對已有 seed 的角色重跑。

**工作流程：**

1. 執行 `python cli.py seed -p 作品名` 生成候選音頻
2. 手動試聽候選檔案（如 `voices/narrator_candidate_0.wav`）
3. 執行 `python cli.py seed -p 作品名 --select` 選擇最佳候選
4. 選定後 `voices.json` 會自動更新 `seed_audio` 路徑

---

### `test` — 單句快速測試

快速生成單句語音，用於測試模型或調整參數。與作品無關。

```bash
python cli.py test -t "你好，這是一段測試語音。"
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
python cli.py test -t "今天天氣真好。" -d "年輕女性，溫柔甜美"

# Controllable Cloning 模式
python cli.py test -t "今天天氣真好。" -r voices/narrator.wav

# 指定輸出路徑
python cli.py test -t "測試" -o output/my_test.wav
```

---

## 設定檔 (`config.yaml`)

全局設定檔位於 `Narrator/config.yaml`，CLI 參數會覆蓋設定檔中的值。

```yaml
model:
  path: ./models/VoxCPM2      # 模型路徑（相對於專案根目錄）
  load_denoiser: false         # 是否載入降噪器

generation:
  cfg_value: 2.0               # CFG 值，越高越貼合 reference
  inference_timesteps: 10      # 擴散步數，越多品質越好但越慢
  clone_mode: ultimate         # controllable / ultimate

silence:                       # 段落間靜音時長（毫秒）
  same_role: 300               # 同角色連續句
  role_switch: 500             # 角色切換（對白↔對白）
  narration_switch: 600        # 旁白↔對白
  paragraph_end: 800           # 段落結束（規則見 conversion_rules.md「停頓」）

output:
  format: both                 # 預設輸出格式
  sample_rate: 48000           # 預期取樣率；實際以模型為準，不一致時警告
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

停頓規則的完整說明見 `conversion_rules.md`。

---

## 輸出結構

```
projects/<作品名>/output/<chapter>/
  manifest.json               # 每段的 cache key、狀態、seed、長度、耗時（見 manifest_format.md）
  segments/
    001_narrator.wav
    002_李明.wav
    003_narrator.wav
    ...
  <title>_<chapter>.wav       # 完整拼接檔
```
