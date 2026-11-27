# QA 指標（P3 品質閘）

每段生成音訊的自動品質檢查：定義、用法、限制。程式碼：`src/ai_narrator/qa/`。模型選型與查證：`stack_decisions.md`（2026-11-27 P3 段）。

## 指標

| 指標 | 定義 | 範圍 | 越好 |
|------|------|------|------|
| `cer` | ASR（Paraformer-zh）轉寫與該段 `text` 的字元錯誤率：編輯距離 ÷ 參考字數，兩邊先做相同正規化 | 0 以上（插入多時可 > 1） | 低 |
| `speaker_sim` | CAM++ speaker embedding 的 cosine 相似度：該段 vs 角色 seed 音檔 | −1～1 | 高 |
| `flags` | 不用模型的訊號檢查，見下表 | — | 無旗標 |

`metrics` 另外記錄 `asr_text`（轉寫原文）、`asr_model`、`speaker_model`、`qa_version`、`eval_time_s`，以及 `signal` 子項（`duration_s`、`speech_s`、`lead_silence_s`、`trail_silence_s`、`max_gap_s`、`peak`、`clip_ratio`、`rms_dbfs`、`tail_dbfs`、`chars_per_s`）。

### CER 的正規化

1. Unicode NFKC（全形英數 → 半形）。
2. OpenCC `tw2s`（台灣正體 → 簡體，字級）。Paraformer-zh 輸出簡體。不用 `t2s`：它不會把「看著」的「著」轉成「着」；不用 `tw2sp`：它的詞彙替換（計程車 → 出租车）會製造語音中不存在的差異。
3. 只保留字母與數字（Unicode 類別 L、N）：標點、引號、空白全部去掉，與 Seed-TTS-eval 做法一致。
4. 轉小寫。

CER 的參考文字一律是原文，即使有 `lexicon.json` 的發音覆寫也一樣：ASR 會把同音替代字轉寫回真正的詞（「柏油」念成 bó，ASR 仍寫「柏油」），以替代字（博油）計分反而會算出假錯誤。ch01 的 4 個「柏油」段落 ASR 全部寫成「柏油」。所以**發音覆寫是否生效，CER 驗證不了，需要人耳確認**。

### 訊號檢查旗標

以 20 ms 為一格算 RMS（dBFS），低於 `qa.signal.silence_dbfs`（預設 −45）算靜音。門檻都在 config `qa.signal`，是經驗值、未經調校。

| 旗標 | 條件（預設） | 想抓的問題 |
|------|--------------|------------|
| `no_speech` | 有聲部分 < 0.2 s（1 字的段落不判斷：ch01 的「嗯？」只有約 0.1 s 有聲） | 生成出空白 |
| `clipping` | \|x\| ≥ 0.999 的樣本比例 > 0.1% | 爆音 |
| `long_gap` | 句中最長靜音 > 1.5 s | 中途斷掉、異常停頓 |
| `truncated` | 結尾沒有靜音（< 20 ms）且最後 50 ms 仍 > −30 dBFS | 話沒說完就被切掉 |
| `too_fast`／`too_slow` | 每秒字數（正規化後字數 ÷ 有聲時長）> 8 或 < 2；4 字以下不判斷 | 吃字、拖長、重複 |

## 門檻與重試

- 預設值（開發者依 ch01 分布報告決定，2026-11-27）：`enabled: true`、`max_attempts: 3`、`cer_max: 0.2`、`speaker_sim_min: 0.8`（只套用在 ≥ 2 s 的段落）、`fail_flags: [truncated, clipping, no_speech, long_gap]`。
  - ch01 282 段：CER 中位數 0.038、P90 0.154；> 0.2 有 11 段（3.9%）。≥ 2 s 段落的 speaker_sim 最小 0.742，< 0.8 有 4 段。四個旗標都沒有觸發。
  - CER 最差的段落多半是 ASR 聽錯人名或同音字，不一定是 TTS 念錯，所以門檻設得寬。重試會和既有的那次比較，不會讓結果變差。
  - 換 TTS 模型或聲音後，請用 `narrator qa` 重看分布。
- 任何門檻設成 `null` 就只量測、不攔截。
- `qa.thresholds.speaker_sim_min_duration_s`（預設 2.0）：比這短的段落不套用 `speaker_sim_min`。ch01 中 speaker_sim < 0.75 的 14 段全部 ≤ 2.1 s，短音訊的 embedding 不可靠。
- `qa.thresholds.fail_flags`：列在這裡的旗標才算未通過，例如 `[truncated, no_speech]`；預設空清單。
- `qa.max_attempts`：每段最多生成幾次（含第一次，預設 3）。未通過時換 seed 重生，直到通過或用完次數，最後取最好的一次。比較順序：未通過項目數 → CER → speaker_sim → 旗標數。
- 第 n 次重試的 seed 為 `attempt_seed(base, n)`（`manifest.py`），可以重現。每次嘗試的 seed 與指標都記在 manifest 的 `attempts`。
- 只有「這次新生成」的段落會重試。沿用快取的段落如果還沒有指標，只做評估、不重生；要重生請用 `--regenerate` 或 `--regenerate-worst`。
- 選擇性重生的段落在 QA 開啟時會和舊的那次一起比較，新的沒有比較好（含平手）就保留舊的，所以重生不會讓結果變差；保留舊的時，原本的 `origin`、`seed`、耗時與嘗試紀錄都不變。不開 QA 時新的取代舊的，但新的全部生成失敗就保留舊的。
- 舊的那次在新的存檔前一直留在磁碟上（`segments/.staging/`），中途當掉或 QA 出錯都不會遺失，下次執行會自動撿回。
- `--regenerate-worst` 用內容（角色 + 文字，同一句出現多次時依出現順序）把舊 manifest 的最差段落對到目前的輸入；改過或刪掉的句子會略過並警告，不會改到別段。
- 指標附帶 `measure_id`（QA 版本、ASR／speaker 模型、`qa.signal` 設定的指紋）。這些設定改了，沿用快取的段落會重新評估（不重生音訊）；只改 `qa.thresholds` 不用重算，每次執行都會依新門檻重新判斷。

## 用法

```bash
uv run narrator qa -p 作品 -c ch01.json                 # 只評估既有音檔（唯讀）：寫 qa_report.md、qa_metrics.csv
uv run narrator qa -p 作品 -c ch01.json --update-manifest   # 一併把 metrics 寫進 manifest
uv run narrator generate -p 作品 -c ch01.json           # 生成時評估並重試（QA 預設開啟）
uv run narrator generate -p 作品 -c ch01.json --no-qa   # 不做 QA（行為與 P3 之前相同）
uv run narrator generate -p 作品 -c ch01.json --regenerate 12 40       # 只重生第 12、40 段
uv run narrator generate -p 作品 -c ch01.json --regenerate-worst 10    # 重生指標最差的 10 段
uv run narrator check-seeds -p 作品                     # seed 音檔轉寫 vs voices.json 的 prompt_text（不一致才警告；多角色共用同一段只是附註）
```

QA 模型預設跑在 CPU（`qa.device`），8 GB VRAM 留給 TTS。實測（ch01，CPU）：每段 0.61 s、RTF 0.114，約是 TTS 生成時間（RTF 約 1.1–1.3）的一成，另加一次約 28 s 的模型載入。重試每次多一段 TTS 生成（ch01 平均約 6–7 s）。第一次執行會從 Hugging Face 下載 Paraformer-zh（0.89 GB）與 CAM++（約 30 MB）。

## 限制

- **CER 包含 ASR 本身的錯誤。** CER > 0 不一定是 TTS 念錯：專有名詞、罕用字、同音字都可能是 ASR 聽錯。目前只有一個 ASR；規劃中的第二意見（不同架構的 ASR，兩者都錯才算）尚未實作。另外也沒有真人錄音可以量 ASR 本身的錯誤率下限。
- **數字未正規化。** 文本寫「3」、ASR 輸出「三」會算錯。
- **多音字與語氣不在 CER 內。** 念錯聲調但 ASR 仍轉寫出正確字時，CER 是 0。CER 量的是可懂度，不是發音正確性。
- **speaker_sim 只能和自己比較。** CAM++ 的數值不能與 Seed-TTS-eval 論文的 SIM（WavLM-large）互比。沒有 seed 音檔的角色（Voice Design）沒有這個值。
- **seed 音檔本身的品質會影響 speaker_sim**；`check-seeds` 只檢查轉寫內容。
- **訊號檢查是經驗法則**，門檻未經調校，會有誤報與漏報。音質（MOS）目前沒有可靠的中文自動指標，見 `stack_decisions.md`。
