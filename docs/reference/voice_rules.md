# voices.json Convention Rules

根據小說文本中出現的角色，生成作品的 `voices/voices.json`。

---

## Output Format

```json
{
  "narrator": {
    "description": "性別，年齡，音色特徵，語速，語氣風格",
    "seed_audio": null
  },
  "角色名": {
    "description": "性別，年齡，音色特徵，語速，語氣風格",
    "seed_audio": null
  }
}
```

### Fields

| Field        | Required | Description                                        |
|--------------|----------|----------------------------------------------------|
| `description`| Yes      | 角色聲音的完整描述，用於 Voice Design 生成 seed audio |
| `seed_audio` | No       | seed 音頻路徑，初始為 `null`，由 `narrator seed` 填入  |
| `prompt_text`| No       | seed 音頻的逐字稿（`clone_mode: ultimate` 使用）     |
| `cfg_value`  | No       | 覆寫 config 的 `generation.cfg_value`（只對此角色）   |
| `audition_text` | No    | `narrator seed` 生成候選時使用的試聽文本；省略則用 config 的預設文本 |

其他欄位會在載入時報錯。完整 schema：`docs/schemas/voices.schema.json`。

---

## `description` Format

`description` 是 VoxCPM2 Voice Design 模式的輸入，決定生成的聲音特徵。

**描述維度**（以逗號分隔，按重要性排列）：

1. **性別**（必填）：男性 / 女性
2. **年齡段**（必填）：年輕 / 中年 / 中老年 / 老年，或具體如「二十多歲」
3. **音色特徵**（必填）：聲音的基本質感
   - 低沉渾厚 / 清脆明亮 / 溫和柔軟 / 沙啞粗獷 / 尖銳刺耳 / 沉穩有磁性
4. **語速**（選填）：語速偏慢 / 語速適中 / 語速偏快
5. **語氣風格**（選填）：整體說話風格
   - 播音腔 / 敘事風格 / 溫柔甜美 / 冷靜理性 / 活潑開朗 / 深沉內斂

**範例**：

| 角色類型 | description |
|---------|-------------|
| 沉穩男性旁白 | `"成熟男性，沉穩有磁性的播音腔，語速適中"` |
| 年輕男主角 | `"二十多歲的年輕男性，聲音溫和清朗"` |
| 年輕女性 | `"二十多歲的年輕女性，聲音清脆明亮，活潑開朗"` |
| 中年大叔 | `"五十多歲的中年男性，聲音低沉渾厚，語速偏慢"` |
| 冷酷反派 | `"中年男性，聲音低沉陰冷，語速緩慢而有力"` |
| 溫柔母親 | `"中年女性，聲音溫柔柔和，語氣慈祥"` |
| 老年智者 | `"老年男性，聲音蒼老沙啞，語速緩慢沉穩"` |

---

## Rules

1. **narrator 角色**：每個作品必須包含 `narrator`
   - 第三人稱敘事：narrator 使用獨立的旁白聲音描述
   - 第一人稱敘事：narrator 的 `description` 和 `seed_audio` 與主角相同
2. **角色名稱**：使用小說中的原始稱呼（如「李明」而非 "Li Ming"）
3. **description 語言**：使用中文描述
4. **seed_audio**：初始一律設為 `null`，後續由 `narrator seed` 流程填入
5. **角色數量**：只列出有台詞的角色，無台詞的路人不需要條目
6. **聲音區分**：不同角色的 description 應有明顯差異（性別、年齡、音色至少一項不同），以確保生成的 seed audio 可區分

---

## Branch B: First-Person Setup

第一人稱敘事時，narrator 與主角共用聲音：

```json
{
  "narrator": {
    "description": "二十多歲的年輕男性，聲音溫和略帶憂鬱",
    "seed_audio": null
  },
  "主角名": {
    "description": "二十多歲的年輕男性，聲音溫和略帶憂鬱",
    "seed_audio": null
  }
}
```

`narrator seed` 完成後，兩者的 `seed_audio` 都應指向同一個 wav 檔。

---

## Automation

此文件用於自動化生成 `voices.json`：

1. 輸入：小說原文（raw/*.md）
2. 分析所有出現的角色及其特徵描述
3. 根據上述規則生成 `voices.json`
4. 輸出至作品的 `voices/voices.json`
