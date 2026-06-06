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
      "emotion": "emotional_tag",
      "text": "台詞內容"
    }
  ]
}
```

### Fields

| Field     | Required | Description                          |
|-----------|----------|--------------------------------------|
| `title`   | Yes      | 作品名稱（與作品資料夾同名）            |
| `chapter` | Yes      | 章節標識，如 `"第一章"` 或 `"CH01"`    |
| `role`    | Yes      | 角色識別名，旁白固定為 `"narrator"`     |
| `text`    | Yes      | 台詞或旁白文字                        |
| `emotion` | No       | 情緒標籤，僅角色台詞需要               |

---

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
   - 無法確定說話者時，標為 `"narrator"`
4. **情緒標籤**：根據上下文語境判斷，常用標籤：
   - `calm`, `happy`, `angry`, `sad`, `surprised`
   - `nervous`, `fearful`, `determined`, `melancholic`, `serious`
   - `urgent`, `shocked`, `resolved`, `anxious`
   - 無明顯情緒時省略 `emotion` field
5. **分段原則**：
   - 同一角色的連續旁白可合併為一段（避免過短的碎片段落）
   - 對白原則上一句一段
   - 旁白在角色切換處自然斷句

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
  { "role": "李明", "emotion": "melancholic", "text": "今天又下雨了。" },
  { "role": "narrator", "text": "他嘆了口氣。王芳從廚房走出來，手裡端著兩杯茶。" },
  { "role": "王芳", "emotion": "calm", "text": "別想太多了，喝杯茶吧。" }
]
```

---

## Branch B: First-Person Narration (第一人稱敘事)

旁白即主角的內心獨白/敘述，與主角台詞共用同一個 seed audio。

### Rules

1. **旁白 = 主角聲音**：`voices.json` 中 `narrator` 的 `seed_audio` 指向主角的 wav 檔
2. **對白識別**：同 Branch A
3. **主角台詞 vs 旁白的區分**：
   - 主角對其他角色說的話（有明確對話對象）→ 角色台詞，`role` 設為主角名
   - 主角的內心獨白、敘述 → `role` 設為 `"narrator"`
   - 兩者使用同一個 seed audio，差異只在情緒標籤
4. **情緒標籤**：同 Branch A，但旁白段落也可視需要加上 `emotion`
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
  { "role": "小張", "emotion": "angry", "text": "你到底要不要進去？" },
  { "role": "narrator", "text": "身後傳來小張不耐煩的聲音。" },
  { "role": "主角名", "emotion": "nervous", "text": "等一下，讓我想想。" },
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
