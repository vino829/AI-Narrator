# Example project: 《孔乙己》 (Lu Xun, 1919)

The public demo project. It is generated into the [demo page](https://vino829.github.io/AI-Narrator/) by `scripts/build_demo.py`.

| Path | What it is |
|---|---|
| `raw/孔乙己.md` | Source text, one paragraph per block |
| `input/ch01.json` | Full story annotated per `docs/reference/conversion_rules.md` (first-person narration): 80 segments, roles `narrator`, `夥計`, `孔乙己`, `掌櫃`, `酒客` |
| `input/excerpt.json` | Segments 8–17 (about 1 minute, 3 voices), for a quick first run |
| `voices/voices.json` | Voice Design descriptions and audition texts; `夥計` (the narrator as a boy) shares the narrator's voice |
| `voices/*.wav` | Seed audio: Voice Design output with fixed seeds (`narrator seed --seed 7`, 3 candidates per role). The candidate with the lowest ASR error on its audition text was kept (`voices/selection.json`). It was not picked by ear, and no real person's voice is used |

```bash
uv run narrator --workspace examples generate -p kongyiji -c excerpt.json
uv run python scripts/build_demo.py all      # the whole demo: seeds (if missing), 3 runs, page
```

## Source and changes

- Text: 《孔乙己》, first published in 新青年 (1919), collected in 《吶喊》. The author died in 1936, so the work is in the public domain (Wikisource lists it as public domain in mainland China, Taiwan and the US). Taken from [Wikisource](https://zh.wikisource.org/wiki/%E5%AD%94%E4%B9%99%E5%B7%B1), which uses the 1938 《魯迅全集》 edition.
- Orthography modernised to Taiwan standard with OpenCC `t2tw`, plus these variant replacements that OpenCC leaves alone: 偸→偷, 汚→汙, 嬾→懶, 儍→傻, 煑→煮, 豫備→預備, 鎭→鎮, 麽→麼, 眞→真. Direct speech uses 「」; words quoted inside narration keep 『』. Nothing else was edited; the closing date line is omitted.
- The recording is AI-generated (VoxCPM2) and every file is tagged as such.
