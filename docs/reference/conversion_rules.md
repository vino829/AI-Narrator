# Raw Text to Input JSON Conversion Rules

將原始小說文本（raw/*.md）轉換為結構化 JSON（input/chXX.json）的標註規則。

---

## Output Format

```json
{
  "title": "作品名稱",
  "chapter": "第X章",
  "segments": [
    {
      "role": "narrator",
      "text": "旁白文字。"
    },
    {
      "role": "角色名",
      "style": "語速略慢，語氣低沉沉重",
      "text": "台詞內容"
    }
  ]
}
```

### Fields

| Field   | Required | Description                          |
|---------|----------|--------------------------------------|
| `title` | Yes      | 作品名稱（與作品資料夾同名）            |
| `chapter` | Yes    | 章節標識，如 `"第一章"` 或 `"CH01"`    |
| `role`  | Yes      | 角色識別名，旁白固定為 `"narrator"`     |
| `text`  | Yes      | 台詞或旁白文字                        |
| `style` | No       | 語氣/語速描述，見下方格式說明           |
| `paragraph_end` | No | `true`／`false`，這段是否為原文段落的最後一段，見下方「停頓」 |
| `pause_after` | No | 非負整數（毫秒），覆寫這段之後的停頓，僅用於刻意的戲劇性停頓 |

### `style` Field Format

`style` 是對該段台詞**說話方式**的描述，會被放入 VoxCPM2 的括號前綴 `(style)text`。

**格式要求**：
- 使用中文，以逗號分隔多個維度
- 描述維度：語速、語氣、情感、音量、特殊表現
- 無明顯特殊語氣時省略 `style` field（引擎會用自然語調）

**範例**：

| 語境 | style 值 |
|------|----------|
| 角色憤怒咆哮 | `"語速快，語氣暴躁，充滿憤怒"` |
| 角色輕聲安慰 | `"語速略慢，語氣溫柔輕聲"` |
| 角色緊張催促 | `"語速加快，語氣急切緊張"` |
| 角色冷靜陳述 | `"語氣平靜沉穩"` |
| 角色驚訝 | `"語氣驚訝，音調升高"` |
| 角色悲傷哽咽 | `"語速緩慢，語氣悲傷低沉"` |
| 角色堅定宣告 | `"語氣堅定有力，字字清晰"` |
| 角色嘲諷 | `"語氣輕佻帶有嘲諷"` |
| 角色自言自語 | `"音量略低，語氣喃喃自語"` |
| 普通對白 | （省略 style） |

> 注意：`config.yaml` 的 `clone_mode: ultimate`（目前設定）下，有 seed 音檔的角色**不使用** `style`（Phase 0 實驗顯示 Cloning 下情緒前綴幾乎無效）。是否繼續逐段標註 `style`，待 P4 量化實驗後決定；在那之前照常標註。

### 停頓（`paragraph_end`、`pause_after`）

段與段之間的停頓由下列規則依序決定（毫秒數在 `config.yaml` 的 `silence`）：

1. 有 `pause_after` → 用它的值。
2. 有 `paragraph_end` → `true` 時：下一段是旁白用 `paragraph_end`（800）；下一段是對白用 `role_switch`（500），但旁白接對白維持 `narration_switch`（600）。`false` 跳到第 4 條。
   （小說裡每句對白自成一段；若每次換人說話都停 800ms，對話節奏會拖慢。）
3. 沒有 `paragraph_end` → 啟發式：**角色改變**、且這段以 `。` `.` `」` 結尾、下一段是旁白，視為段落結尾。同角色連續（包括旁白接旁白）不會被判為段落結尾。
4. 角色規則：同角色 `same_role`（300）、旁白↔對白 `narration_switch`（600）、對白↔對白 `role_switch`（500）。

**標註規則**：

- 原文（raw .md）中一個段落被拆成多個 segment 時，只在**最後一個** segment 加 `"paragraph_end": true`；段落內其他 segment 不加。
- 一旦開始標 `paragraph_end`，建議整章都標，並在「對白後緊接同段旁白」（如 `「……」他嘆了口氣。`）的對白 segment 加 `"paragraph_end": false`，避免第 3 條啟發式誤判。
- `pause_after` 只用在原文明確需要長停頓的地方（場景轉換、`……` 後的沉默）；一般情況不寫。
- 停頓欄位不影響音檔快取：修改後只會重新拼接，不會重生段落。
- `paragraph_end` 不必手動標：轉換完成後執行 `narrator mark-paragraphs -p 作品名 -c chXX.json`，對照原文自動標記，並依報告修正「跨原文段落」的 segment（說明見 `cli_usage.md`）。

---

### 送進 TTS 的文字（繁轉簡與發音覆寫）

輸入 JSON 保留原文（繁體），**不要**手動改成簡體或同音字。生成時程式會從原文推導出送給模型的文字（`src/ai_narrator/textnorm.py`）：

1. **發音覆寫**：作品資料夾的 `lexicon.json`（可選），格式為 `{"原文寫法": "念法"}`，例如 `{"柏油": "博油"}`，讓「柏油」念台灣讀音 bó。最長的詞優先，替換結果不會再被替換。只影響送給模型的文字。
2. **繁轉簡**：config `generation.text_script: simplified`（預設）用 OpenCC `tw2s` 轉成簡體。VoxCPM2 主要用簡體資料訓練，會把簡體寫法不同的繁體字念錯，例如「乾脆」的「乾」念成 qián（乾坤）、「菸」念錯。`tw2s` 會看詞（「乾坤」「著名」不變），也不換用語（計程車 → 计程车，不會變成出租车）。設成 `original` 則原文照送。

VoxCPM2 以單字為 token、沒有拼音輸入，所以只能用改字的方式控制讀音：轉簡體後仍念錯的字（多半是兩岸讀音不同，如「柏」「垃圾」），請加進 `lexicon.json`，用念法相同的字替代。QA 的 CER 仍以原文計分（ASR 會把同音替代字寫回原詞），因此覆寫是否生效需人耳確認。

## Branch A: Third-Person Narration (第三人稱敘事)

旁白與角色對白使用不同的聲音。

### Rules

1. **旁白**：非對白的敘述文字，`role` 設為 `"narrator"`
2. **對白識別**：
   - 引號內文字（「」、""、''）為對白
   - 明確標示「XXX說」「XXX道」後的內容為對白
   - 省略引號但語境明確為某角色所說的文字，也標為對白
3. **說話者歸屬**：
   - 優先使用文本中明確標示的說話者
   - 連續對白未標示說話者時，根據上下文推斷
   - 無法確定說話者時，標為 `"narrator"`，並在輸出後告知用戶
4. **style 描述**：根據上下文語境判斷說話方式（見上方格式說明）
   - 無明顯特殊語氣時省略 `style` field
5. **分段原則**：
   - **原文段落是作者的節奏設計，一律保留**：不同原文段落的文字不可合併成同一個 segment，即使很短（如「門鎖著。窗也鎖著。」分成兩行的排比句）
   - 只有**同一原文段落內**的連續旁白可以合併為一段（避免過短的碎片段落）
   - 對白原則上一句一段
   - 旁白在角色切換處自然斷句
   - 一段台詞不得超過 60 字，且每一段皆應為完整的句子

### Example

原文：
```
李明走到窗前，看著外面的雨。「今天又下雨了，」他嘆了口氣。
王芳從廚房走出來，手裡端著兩杯茶。「別想太多了，喝杯茶吧。」
```

轉換結果：
```json
[
  { "role": "narrator", "text": "李明走到窗前，看著外面的雨。" },
  { "role": "李明", "style": "語速略慢，語氣低沉感慨", "text": "今天又下雨了。", "paragraph_end": false },
  { "role": "narrator", "text": "他嘆了口氣。", "paragraph_end": true },
  { "role": "narrator", "text": "王芳從廚房走出來，手裡端著兩杯茶。" },
  { "role": "王芳", "style": "語氣溫柔輕鬆", "text": "別想太多了，喝杯茶吧。", "paragraph_end": true }
]
```

（原文兩個段落分別以「他嘆了口氣。」和王芳的台詞結尾，所以這兩段標 `true`；「他嘆了口氣。」與下一段旁白分開，是為了讓段落停頓落在正確位置。）

---

## Branch B: First-Person Narration (第一人稱敘事)

旁白即主角的內心獨白/敘述，與主角台詞共用同一個 seed audio。

### Rules

1. **旁白 = 主角聲音**：`voices.json` 中 `narrator` 的 `seed_audio` 指向主角的 wav 檔
2. **對白識別**：同 Branch A
3. **主角台詞 vs 旁白的區分**：
   - 主角對其他角色說的話（有明確對話對象）→ 角色台詞，`role` 設為主角名
   - 主角的內心獨白、敘述 → `role` 設為 `"narrator"`
   - 兩者使用同一個 seed audio，差異只在 style 描述
4. **style 描述**：同 Branch A，旁白段落也可視需要加上 `style`
5. **分段原則**：同 Branch A

### Example

原文（第一人稱）：
```
我站在門口猶豫了很久。這扇門的背後，到底藏著什麼？
「你到底要不要進去？」身後傳來小張不耐煩的聲音。
「等一下，讓我想想。」我深吸了一口氣。
```

轉換結果：
```json
[
  { "role": "narrator", "text": "我站在門口猶豫了很久。這扇門的背後，到底藏著什麼？" },
  { "role": "小張", "style": "語氣不耐煩，帶有催促", "text": "你到底要不要進去？" },
  { "role": "narrator", "text": "身後傳來小張不耐煩的聲音。" },
  { "role": "主角名", "style": "語速略慢，語氣猶豫緊張", "text": "等一下，讓我想想。" },
  { "role": "narrator", "text": "我深吸了一口氣。" }
]
```

### voices.json Setup (First-Person)

```json
{
  "narrator": {
    "description": "主角描述",
    "seed_audio": "voices/主角名.wav"
  },
  "主角名": {
    "description": "主角描述",
    "seed_audio": "voices/主角名.wav"
  }
}
```

---

## General Notes

- 標點符號清理：移除對白中的引號（「」、""），TTS 引擎不需要
- 空白文本段落應跳過
- 保持原文語序，不重新排列
- 一個 raw markdown 檔對應一個 input JSON 檔（按章節）
