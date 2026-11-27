# manifest.json 格式

每章輸出資料夾（`<workspace>/<作品>/output/<chapter>/manifest.json`）一份，由 `generate` 每處理完一段就原子寫入一次（暫存檔 + replace），中途中斷也不會留下半份。程式碼：`src/ai_narrator/manifest.py`。

## 頂層

| 欄位 | 型別 | 說明 |
|------|------|------|
| `schema_version` | int | 目前為 `1` |
| `input` | str | 輸入 JSON 檔名，如 `ch01.json` |
| `title` / `chapter` | str | 取自輸入 JSON |
| `sample_rate` | int | 分段與完整檔的取樣率（模型實際值） |
| `model.id` | str | 模型指紋：`cfg-<config.json 的 sha256 前 16 碼>-w<model.safetensors 位元組數>`；不是模型目錄時為 `unknown` |
| `model.voxcpm_version` | str \| null | 已安裝的 voxcpm 套件版本（僅供紀錄，不進 cache key） |
| `updated_at` | str | 最後寫入時間（ISO 8601） |
| `segments` | list | 與輸入 JSON 的 segments 一一對應，順序相同 |

## `segments[]`

| 欄位 | 型別 | 說明 |
|------|------|------|
| `index` | int | 1 起算，與檔名前綴一致 |
| `role` / `text` | str | 取自輸入 JSON |
| `key` | str \| null | cache key（SHA-256 hex）；空文本為 `null` |
| `status` | str | `ok`、`failed`、`skipped_empty`；執行中尚未處理的為 `pending` |
| `file` | str \| null | `segments/` 下的檔名，如 `003_narrator.wav`；只有 `ok` 才有 |
| `origin` | str \| null | `generated`（本工具生成）或 `migrated`（由 `migrate` 沿用的舊檔） |
| `seed` | int \| null | 生成時設定的 seed；`migrated` 為 `null`（舊流程未設定 seed） |
| `duration_s` | float \| null | 音訊長度（秒） |
| `gen_time_s` | float \| null | 生成耗時（秒）；沿用時保留原始值 |
| `rtf` | float \| null | `gen_time_s / duration_s` |
| `error` | str \| null | `failed` 時的錯誤訊息 |
| `seed` 補充 | | 有重試或選擇性重生時，是**被選中那次**的 seed |
| `metrics` | object | 被選中那次的 QA 指標（定義見 `qa_metrics.md`）；沒跑 QA 時為 `{}` |
| `attempts` | list | 每一次生成：`attempt`（0 = 第一次，之後為重試／重生序號）、`seed`、`gen_time_s`、`metrics`（沒跑 QA 為 `null`）、`chosen`（恰好一筆為 `true`）。P3 之前的 manifest 沒有這個欄位，讀取時視為空清單 |

## cache key 的組成

`sha256(json({key_schema, generate, model, seed}))`：

- `generate`：實際傳給 `model.generate()` 的參數。包含最終文字（controllable 模式下含 style 前綴；ultimate 模式不含 style，所以改 style 不會重生）、`cfg_value`、`inference_timesteps`、`prompt_text`。`prompt_wav_path`／`reference_wav_path` 換成檔案內容的 SHA-256，所以只改檔名不會重生，改了音檔內容才會。
- `clone_mode` 不直接存，而是透過它決定的參數組合（有沒有 `prompt_wav_path`、文字有沒有 style 前綴）反映在 key 裡。
- `model`：上面的 `model.id`。
- `seed`：`"auto"`（預設，seed 由 key 推導：`int(key[:8], 16) & 0x7FFFFFFF`）或 CLI `--seed` 指定的整數。
- 重試用的 seed 不影響 key：第 n 次為 `attempt_seed(base, n)`，內容沒變時下次執行仍沿用被選中的那次。

不在 key 裡的：停頓相關欄位（`paragraph_end`、`pause_after`、config `silence`）、輸出格式、段落序號。

## 同一句出現多次

內容相同的段落 cache key 相同。沿用時依出現順序配對：第 k 個出現的段落拿上一輪第 k 個同 key 的檔案與紀錄，所以各自重生過的 take 會分別保留。目前的出現次數比快取檔案多時，多出來的段落複製第一個檔案。執行中沿用的檔案暫存在 `segments/.staging/<key>.<n>.wav`，整章完成才刪除。

## 範例

```json
{
  "schema_version": 1,
  "input": "ch01.json",
  "title": "測試書",
  "chapter": "第一章",
  "sample_rate": 48000,
  "model": {"id": "cfg-1a2b3c4d5e6f7a8b-w4581234567", "voxcpm_version": "2.0.1"},
  "updated_at": "2026-11-15T21:40:00+0800",
  "segments": [
    {
      "index": 1, "role": "narrator", "text": "旁白第一句。",
      "key": "9f2c…", "status": "ok", "file": "001_narrator.wav",
      "origin": "generated", "seed": 1932771340,
      "duration_s": 2.48, "gen_time_s": 3.1, "rtf": 1.25,
      "error": null, "metrics": {"cer": 0.0, "speaker_sim": 0.82, "flags": [], "asr_text": "旁白第一句", "…": "…"},
      "attempts": [
        {"attempt": 0, "seed": 1503342211, "gen_time_s": 3.0, "metrics": {"cer": 0.4, "…": "…"}, "chosen": false},
        {"attempt": 1, "seed": 1932771340, "gen_time_s": 3.1, "metrics": {"cer": 0.0, "…": "…"}, "chosen": true}
      ]
    },
    {
      "index": 2, "role": "角色A", "text": "角色A的台詞！",
      "key": "41d0…", "status": "failed", "file": null,
      "origin": null, "seed": null, "duration_s": null, "gen_time_s": null, "rtf": null,
      "error": "RuntimeError: CUDA out of memory", "metrics": {}, "attempts": []
    }
  ]
}
```
