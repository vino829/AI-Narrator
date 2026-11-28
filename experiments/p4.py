"""
P4: quantitative redo of the Phase 0 listening experiments.

Stages (each resumable; see experiments/p4_config.yaml):
  generate  GPU  seed voices (Voice Design, fixed seeds) and every experiment clip -> wav + clips.jsonl
  score     CPU  ASR (Paraformer-zh) CER, CAM++ embeddings, emotion2vec+ scores, signal checks -> scores.jsonl
  profile   GPU  E5 timing: first-call warm-up, per-mode RTF, prompt-cache cost, VRAM peak -> profile.json
  threads   GPU  E5b: TTS speed vs torch CPU thread count -> threads.json
  analyze   CPU  tables (CSV) and plots (PNG) for the report -> docs/notes/p4/

Usage:
    uv run python experiments/p4.py all [--config experiments/p4_config.yaml]
    uv run python experiments/p4.py generate --only E1,E3
    uv run python experiments/p4.py analyze

Experiments:
  E1  Voice Design consistency: same description x N seeds -> pairwise speaker similarity
  E2  emotion prefix in controllable cloning: emotion x cfg x voice x reps -> emotion2vec shift vs no prefix
  E2b emotion in the Voice Design description -> emotion shift and loss of speaker identity
  E3  controllable vs ultimate cloning -> CER, similarity to seed (paired)
  E4a Traditional vs Simplified input -> CER (paired)
  E4b generation length vs CER / similarity / RTF
  E5  RTF profiling
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
log = logging.getLogger("p4")

NEUTRAL_STYLE = "語氣平穩自然"  # production default prefix of controllable cloning
EMOTION_LABELS = ["angry", "disgusted", "fearful", "happy", "neutral", "other", "sad", "surprised", "unknown"]


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------


@dataclass
class Clip:
    id: str
    exp: str
    voice: str
    mode: str  # design | controllable | ultimate
    text: str  # written text (CER reference)
    prefix: str = ""  # style / emotion; for design it is appended to the description
    cfg: float = 2.0
    script: str = "simplified"
    seed: int = 0
    meta: dict = field(default_factory=dict)


def clip_seed(clip_id: str) -> int:
    return int(hashlib.sha256(clip_id.encode()).hexdigest()[:8], 16) & 0x7FFFFFFF


def cut_passage(passage: str, n: int) -> str:
    """Shortest prefix with >= n characters (ignoring whitespace) that ends at punctuation."""
    text = re.sub(r"\s+", "", passage)
    ends = [i + 1 for i, ch in enumerate(text) if ch in "，。！？；"]
    for e in ends:
        if len(re.sub(r"[，。！？；、]", "", text[:e])) >= n:
            return text[:e]
    return text


def seed_clips(cfg: dict) -> list[Clip]:
    return [
        Clip(id=f"S_{v}", exp="S", voice=v, mode="design", text=cfg["audition_text"], cfg=cfg["cfg_value"],
             seed=spec["seed"])
        for v, spec in cfg["voices"].items()
    ]  # fmt: skip


def plan(cfg: dict) -> list[Clip]:
    c = cfg["cfg_value"]
    clips: list[Clip] = []

    def add(pair: str | None = None, **kw):
        """`pair`: clips with the same pair id (one per compared condition) share a seed."""
        clip = Clip(**kw)
        clip.seed = clip_seed(pair or clip.id)
        clips.append(clip)

    for v in cfg["voices"]:
        for r in range(cfg["e1"]["reps"]):
            add(id=f"E1_{v}_r{r}", exp="E1", voice=v, mode="design", text=cfg["e1"]["sentence"], cfg=c, meta={"rep": r})

    e2 = cfg["e2"]
    for v in cfg["voices"]:
        for k, (emo, target) in enumerate(e2["emotions"].items()):
            for g in e2["cfgs"]:
                for r in range(e2["reps"]):
                    add(id=f"E2_{v}_e{k}_c{g}_r{r}", exp="E2", voice=v, mode="controllable", text=e2["sentence"],
                        prefix=emo, cfg=g, meta={"emotion": emo or "none", "target": target, "rep": r})  # fmt: skip
            for r in range(e2["design_reps"]):
                add(id=f"E2b_{v}_e{k}_r{r}", exp="E2b", voice=v, mode="design", text=e2["sentence"], prefix=emo,
                    cfg=c, meta={"emotion": emo or "none", "target": target, "rep": r})  # fmt: skip

    for v in cfg["voices"]:
        for s, sent in enumerate(cfg["e3"]["sentences"]):
            for r in range(cfg["e3"]["reps"]):
                for mode in ("controllable", "ultimate"):
                    add(pair=f"E3_{v}_s{s}_r{r}", id=f"E3_{v}_s{s}_r{r}_{mode}", exp="E3", voice=v, mode=mode,
                        text=sent, prefix=NEUTRAL_STYLE if mode == "controllable" else "", cfg=c,
                        meta={"sentence": s, "rep": r})  # fmt: skip

    for v in cfg["voices"]:
        for s, sent in enumerate(cfg["e4a"]["sentences"]):
            for r in range(cfg["e4a"]["reps"]):
                for script in ("original", "simplified"):
                    add(pair=f"E4a_{v}_s{s}_r{r}", id=f"E4a_{v}_s{s}_r{r}_{script}", exp="E4a", voice=v,
                        mode="ultimate", text=sent, cfg=c, script=script, meta={"sentence": s, "rep": r})  # fmt: skip

    e4b = cfg["e4b"]
    for v in e4b["voices"]:
        for n in e4b["lengths"]:
            text = cut_passage(e4b["passage"], n)
            for r in range(e4b["reps"]):
                add(id=f"E4b_{v}_n{n}_r{r}", exp="E4b", voice=v, mode="ultimate", text=text, cfg=c,
                    meta={"target_len": n, "rep": r})  # fmt: skip
    return clips


def build_kwargs(clip: Clip, cfg: dict, seeds_dir: Path) -> dict:
    from ai_narrator.textnorm import to_model_script

    if clip.mode == "design":
        desc = cfg["voices"][clip.voice]["description"]
        text = f"({desc}，{clip.prefix}){clip.text}" if clip.prefix else f"({desc}){clip.text}"
        kw = {"text": text}
    elif clip.mode == "controllable":
        kw = {"text": f"({clip.prefix}){clip.text}" if clip.prefix else clip.text,
              "reference_wav_path": str(seeds_dir / f"{clip.voice}.wav")}  # fmt: skip
    elif clip.mode == "ultimate":
        seed_wav = str(seeds_dir / f"{clip.voice}.wav")
        kw = {"text": clip.text, "prompt_wav_path": seed_wav, "reference_wav_path": seed_wav,
              "prompt_text": to_model_script(cfg["audition_text"], clip.script)}  # fmt: skip
    else:
        raise ValueError(clip.mode)
    kw["text"] = to_model_script(kw["text"], clip.script)
    kw["cfg_value"] = clip.cfg
    kw["inference_timesteps"] = cfg["inference_timesteps"]
    return kw


# ---------------------------------------------------------------------------
# Generate / score (results are append-only JSONL, keyed by clip id)
# ---------------------------------------------------------------------------


def read_jsonl(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {r["id"]: r for r in rows}


def append_jsonl(path: Path, row: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


class BadcaseCounter:
    """Counts VoxCPM's internal 'Badcase detected' retries (printed to stderr)."""

    def __init__(self):
        self.count = 0
        self._stderr = sys.stderr

    def write(self, s):
        self.count += s.count("Badcase detected")
        return self._stderr.write(s)

    def flush(self):
        self._stderr.flush()

    def __enter__(self):
        sys.stderr = self
        return self

    def __exit__(self, *exc):
        sys.stderr = self._stderr


def fingerprint(kwargs: dict, seed: int) -> str:
    """Identity of a generation: the exact generate() kwargs (seed audio by content hash) and the seed."""
    from ai_narrator.manifest import file_sha256

    material = {k: ("sha256:" + file_sha256(v) if k.endswith("_path") and Path(v).is_file() else v)
                for k, v in sorted(kwargs.items())}  # fmt: skip
    blob = json.dumps({"kwargs": material, "seed": seed}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def is_current(row: dict | None, clip: Clip, kw: dict, fp: str) -> bool:
    """Does an existing result row still match the planned clip?

    Rows from before fingerprints were recorded are checked on the fields they
    have (prompt, seed, cfg); any mismatch means the settings changed."""
    if row is None:
        return False
    if "fp" in row:
        return row["fp"] == fp
    return row.get("prompt") == kw["text"] and row.get("seed") == clip.seed and row.get("cfg") == clip.cfg


def clip_version(row: dict) -> str:
    return row.get("fp") or f"legacy:{row.get('seed')}:{row.get('prompt')}"


def generate(cfg: dict, model, only: set[str] | None = None) -> None:
    """Generate missing or stale clips. A clip whose settings changed since it was
    generated (text, voice, cfg, seed, seed audio, timesteps) is regenerated; its
    score is invalidated through the new fingerprint (see score())."""
    import soundfile as sf

    from ai_narrator.model import model_sample_rate, set_seed

    res = ROOT / cfg["results_dir"]
    wav_dir, seeds_dir = res / "wav", res / "seeds"
    wav_dir.mkdir(parents=True, exist_ok=True)
    seeds_dir.mkdir(parents=True, exist_ok=True)
    sr = model_sample_rate(model, 48000)

    def todo_for(clips: list[Clip], rows: dict[str, dict], seeds: bool) -> list[Clip]:
        out = []
        for c in clips:
            if only and not seeds and c.exp not in only:
                continue
            kw = build_kwargs(c, cfg, seeds_dir)
            exists = (seeds_dir / f"{c.voice}.wav").is_file() if seeds else (wav_dir / f"{c.id}.wav").is_file()
            if not (exists and is_current(rows.get(c.id), c, kw, fingerprint(kw, c.seed))):
                out.append(c)
        return out

    # Seed voices first: every cloning clip's fingerprint depends on the seed audio content
    seed_todo = todo_for(seed_clips(cfg), read_jsonl(res / "seeds.jsonl"), seeds=True)
    clip_todo = []
    for phase, todo in (("seed", seed_todo), ("clip", None)):
        if todo is None:
            done = read_jsonl(res / "clips.jsonl")
            todo = todo_for(plan(cfg), done, seeds=False)
            stale = sum(1 for c in todo if c.id in done)
            log.info("Clips to generate: %d (%d stale: settings changed since generation)", len(todo), stale)
            clip_todo = todo
        elif todo:
            log.info("Seed voices to generate: %d", len(todo))
        for n, clip in enumerate(todo, 1):
            kw = build_kwargs(clip, cfg, seeds_dir)
            set_seed(clip.seed)
            with BadcaseCounter() as bc:
                t0 = time.time()
                wav = np.asarray(model.generate(**kw), dtype=np.float32)
                gen = time.time() - t0
            out = seeds_dir / f"{clip.voice}.wav" if phase == "seed" else wav_dir / f"{clip.id}.wav"
            sf.write(str(out), wav, sr)
            row = {**asdict(clip), "prompt": kw["text"], "fp": fingerprint(kw, clip.seed), "gen_time_s": round(gen, 3),
                   "audio_s": round(len(wav) / sr, 3), "badcase_retries": bc.count}  # fmt: skip
            row["rtf"] = round(gen / row["audio_s"], 3) if row["audio_s"] else None
            append_jsonl(res / ("seeds.jsonl" if phase == "seed" else "clips.jsonl"), row)
            if n % 20 == 0 or n == len(todo):
                log.info("generated %d/%d %ss (%s)", n, len(todo), phase, clip.id)
    del clip_todo


class EmotionClassifier:
    def __init__(self, model: str = "emotion2vec/emotion2vec_plus_large", device: str = "cpu", hub: str = "hf"):
        from ai_narrator.qa.backends import _load_funasr

        self._model = _load_funasr(model, device, hub)

    def scores(self, wav: np.ndarray, sample_rate: int) -> dict[str, float]:
        from ai_narrator.qa.backends import to_16k

        res = self._model.generate(input=to_16k(wav, sample_rate), granularity="utterance",
                                   extract_embedding=False, disable_pbar=True)  # fmt: skip
        return parse_emotion(res[0]["labels"], res[0]["scores"])


def parse_emotion(labels: list[str], scores: list[float]) -> dict[str, float]:
    """emotion2vec+ labels look like "生气/angry"; the 9th is "<unk>"."""
    out = dict.fromkeys(EMOTION_LABELS, 0.0)
    for label, sc in zip(labels, scores, strict=True):
        name = label.split("/")[-1]
        out[name if name in out else "unknown"] += float(sc)
    return out


def score(cfg: dict) -> None:
    import soundfile as sf

    from ai_narrator.config import QASettings
    from ai_narrator.qa import Evaluator

    res = ROOT / cfg["results_dir"]
    clips = read_jsonl(res / "clips.jsonl")
    done = read_jsonl(res / "scores.jsonl")
    ev = Evaluator(QASettings())

    def fresh(c: dict) -> bool:
        """A score is reusable only for the same generated audio and the same measurement settings."""
        sc = done.get(c["id"])
        if sc is None:
            return False
        if "clip_ver" not in sc:  # scored before versions were recorded: valid only for legacy clips
            return "fp" not in c
        return sc["clip_ver"] == clip_version(c) and sc.get("measure_id") == ev.measure_id

    todo = [c for c in clips.values() if not fresh(c)]
    log.info("Clips to score: %d", len(todo))
    if not todo:
        return
    emo = EmotionClassifier() if any(c["exp"] in ("E2", "E2b") for c in todo) else None
    emb_path = res / "embeddings"
    emb_path.mkdir(exist_ok=True)
    for n, c in enumerate(todo, 1):
        wav, sr = sf.read(str(res / "wav" / f"{c['id']}.wav"), dtype="float32")
        seed = None if c["mode"] == "design" else str(res / "seeds" / f"{c['voice']}.wav")
        m = ev.evaluate(wav, sr, c["text"], seed)
        np.save(emb_path / f"{c['id']}.npy", ev.speaker.embed(wav, sr))
        row = {"id": c["id"], "clip_ver": clip_version(c), "measure_id": ev.measure_id, "cer": m["cer"],
               "speaker_sim": m["speaker_sim"], "asr_text": m["asr_text"], "flags": m["flags"],
               **{f"sig_{k}": v for k, v in m["signal"].items()}}  # fmt: skip
        if emo and c["exp"] in ("E2", "E2b"):
            row.update({f"emo_{k}": v for k, v in emo.scores(wav, sr).items()})
        append_jsonl(res / "scores.jsonl", row)
        if n % 50 == 0 or n == len(todo):
            log.info("scored %d/%d", n, len(todo))
    for s in (res / "seeds").glob("*.wav"):  # seed embeddings for E1/E2b identity comparisons
        wav, sr = sf.read(str(s), dtype="float32")
        np.save(emb_path / f"S_{s.stem}.npy", ev.speaker.embed(wav, sr))


# ---------------------------------------------------------------------------
# E5 profiling
# ---------------------------------------------------------------------------


def profile(cfg: dict, model, load_time_s: float) -> None:
    import torch  # pyright: ignore[reportMissingImports]

    from ai_narrator.model import model_sample_rate, set_seed
    from ai_narrator.textnorm import to_model_script

    res = ROOT / cfg["results_dir"]
    seeds_dir = res / "seeds"
    sr = model_sample_rate(model, 48000)
    e5 = cfg["e5"]
    text = to_model_script(e5["sentence"], "simplified")
    seed_wav = str(seeds_dir / "narrator.wav")
    prompt_text = to_model_script(cfg["audition_text"], "simplified")
    base = {"cfg_value": cfg["cfg_value"], "inference_timesteps": cfg["inference_timesteps"]}
    desc = cfg["voices"]["narrator"]["description"]
    modes = {
        "plain": {"text": text},
        "design": {"text": f"({to_model_script(desc, 'simplified')}){text}"},
        "controllable": {"text": f"({to_model_script(NEUTRAL_STYLE, 'simplified')}){text}",
                         "reference_wav_path": seed_wav},
        "ultimate": {"text": text, "prompt_wav_path": seed_wav, "reference_wav_path": seed_wav,
                     "prompt_text": prompt_text},
    }  # fmt: skip

    def timed(kw, seed=1234):
        set_seed(seed)
        torch.cuda.synchronize()
        with BadcaseCounter() as bc:
            t0 = time.time()
            wav = model.generate(**base, **kw)
            torch.cuda.synchronize()
            gen = time.time() - t0
        audio = len(wav) / sr
        return {"gen_time_s": round(gen, 3), "audio_s": round(audio, 3), "rtf": round(gen / audio, 3),
                "badcase_retries": bc.count}  # fmt: skip

    out: dict = {"load_time_s": round(load_time_s, 1), "device": torch.cuda.get_device_name(0)}
    # First calls of a freshly loaded model (this function must run before any other generation)
    out["warmup"] = [timed(modes["controllable"]) for _ in range(e5["warmup_calls"])]
    out["modes"] = {}
    for name, kw in modes.items():
        torch.cuda.reset_peak_memory_stats()
        runs = [timed(kw, seed=1000 + i) for i in range(e5["calls_per_mode"])]
        out["modes"][name] = {"runs": runs, "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
    # Cost of the reference prompt cache that generate() rebuilds on every call
    tm = model.tts_model
    cache = {}
    for name, kw in (("controllable", {"reference_wav_path": seed_wav}),
                     ("ultimate", {"prompt_text": prompt_text, "prompt_wav_path": seed_wav,
                                   "reference_wav_path": seed_wav})):  # fmt: skip
        times = []
        for _ in range(e5["calls_per_mode"]):
            torch.cuda.synchronize()
            t0 = time.time()
            tm.build_prompt_cache(**kw)
            torch.cuda.synchronize()
            times.append(round(time.time() - t0, 4))
        cache[name] = times
    out["prompt_cache_s"] = cache
    (res / "profile.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    log.info("profile written")


def profile_threads(cfg: dict, model) -> None:
    """E5b: TTS speed vs torch CPU threads. funasr's AutoModel calls
    torch.set_num_threads(4) when a QA model loads in the same process."""
    import torch  # pyright: ignore[reportMissingImports]

    from ai_narrator.model import model_sample_rate, set_seed
    from ai_narrator.textnorm import to_model_script

    res = ROOT / cfg["results_dir"]
    seed_wav = str(res / "seeds" / "narrator.wav")
    sr = model_sample_rate(model, 48000)
    kw = {"text": to_model_script(cfg["e5"]["sentence"], "simplified"), "prompt_wav_path": seed_wav,
          "reference_wav_path": seed_wav, "prompt_text": to_model_script(cfg["audition_text"], "simplified"),
          "cfg_value": cfg["cfg_value"], "inference_timesteps": cfg["inference_timesteps"]}  # fmt: skip
    default = torch.get_num_threads()
    model.generate(**kw)  # warm-up
    out = {"default_threads": default, "runs": {}}
    for n in sorted({default, 4, 1}, reverse=True):
        torch.set_num_threads(n)
        rtfs = []
        for i in range(cfg["e5"]["calls_per_mode"] + 3):
            set_seed(2000 + i)
            torch.cuda.synchronize()
            t0 = time.time()
            wav = model.generate(**kw)
            torch.cuda.synchronize()
            rtfs.append(round((time.time() - t0) / (len(wav) / sr), 3))
        out["runs"][str(n)] = rtfs
    torch.set_num_threads(default)
    (res / "threads.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    log.info("threads profile written: %s", {k: float(np.median(v)) for k, v in out["runs"].items()})


# ---------------------------------------------------------------------------
# Analysis helpers (pure; unit-tested)
# ---------------------------------------------------------------------------


def bootstrap_ci(values, n: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Mean and percentile bootstrap CI."""
    v = np.asarray(list(values), dtype=float)
    if v.size == 0:
        return (float("nan"),) * 3  # type: ignore[return-value]
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n, v.size), replace=True).mean(axis=1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def bootstrap_diff_ci(
    strata: list[tuple[np.ndarray, np.ndarray]], n: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """Difference of means (treatment - baseline), pooled over strata weighted by
    treatment size, with a percentile bootstrap that resamples BOTH groups within
    each stratum (e.g. voice x cfg), so baseline sampling noise is included."""
    strata = [(np.asarray(t, float), np.asarray(b, float)) for t, b in strata if len(t) and len(b)]
    if not strata:
        return (float("nan"),) * 3  # type: ignore[return-value]
    w = np.array([len(t) for t, _ in strata], float)
    w /= w.sum()
    est = float(sum(wi * (t.mean() - b.mean()) for wi, (t, b) in zip(w, strata, strict=True)))
    rng = np.random.default_rng(seed)
    boots = np.zeros(n)
    for wi, (t, b) in zip(w, strata, strict=True):
        tm = rng.choice(t, size=(n, t.size), replace=True).mean(axis=1)
        bm = rng.choice(b, size=(n, b.size), replace=True).mean(axis=1)
        boots += wi * (tm - bm)
    return est, float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def cosine_matrix(embs: np.ndarray) -> np.ndarray:
    e = embs / np.linalg.norm(embs, axis=1, keepdims=True)
    return e @ e.T


def pairwise(embs: np.ndarray) -> np.ndarray:
    """Upper-triangle pairwise cosine similarities."""
    m = cosine_matrix(embs)
    return m[np.triu_indices(len(m), k=1)]


def cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return (a @ b.T).ravel()


# ---------------------------------------------------------------------------
# Analyze
# ---------------------------------------------------------------------------


def load_table(res: Path):
    import pandas as pd  # pyright: ignore[reportMissingImports]

    clips = read_jsonl(res / "clips.jsonl")
    scores = read_jsonl(res / "scores.jsonl")
    rows = []
    for cid, c in clips.items():
        r = {**{k: v for k, v in c.items() if k != "meta"}, **c["meta"], **scores.get(cid, {})}
        rows.append(r)
    return pd.DataFrame(rows)


def analyze(cfg: dict) -> dict:
    import pandas as pd  # pyright: ignore[reportMissingImports]

    res = ROOT / cfg["results_dir"]
    rep = ROOT / cfg["report_dir"]
    rep.mkdir(parents=True, exist_ok=True)
    df = load_table(res)
    emb_dir = res / "embeddings"

    def emb(ids):
        return np.stack([np.load(emb_dir / f"{i}.npy") for i in ids])

    summary: dict = {}
    keep = ["id", "exp", "voice", "mode", "prefix", "cfg", "script", "seed", "gen_time_s", "audio_s", "rtf",
            "badcase_retries", "cer", "speaker_sim", "flags"]  # fmt: skip
    df[[c for c in keep if c in df] + [c for c in df if c.startswith("emo_")]].to_csv(
        rep / "clips.csv", index=False, encoding="utf-8"
    )

    # E1: Voice Design consistency vs cloning
    e1 = df[df.exp == "E1"]
    rows = []
    voices = list(cfg["voices"])
    for v in voices:
        ids = e1[e1.voice == v].id
        for s in pairwise(emb(ids)):
            rows.append({"group": "design: same description", "voice": v, "sim": s})
    for i, v in enumerate(voices):
        for w in voices[i + 1 :]:
            for s in cross(emb(e1[e1.voice == v].id), emb(e1[e1.voice == w].id)):
                rows.append({"group": "design: different descriptions", "voice": f"{v}|{w}", "sim": s})
    e3 = df[df.exp == "E3"]
    for v in voices:
        for mode in ("controllable", "ultimate"):
            d = e3[(e3.voice == v) & (e3["mode"] == mode)]
            # same text, different random seed: the like-for-like comparison with E1
            for _, grp in d.groupby("sentence"):
                for s in pairwise(emb(grp.id)):
                    rows.append({"group": f"cloning ({mode}): same sentence", "voice": v, "sim": s})
            # different sentences: identity across content
            for s in pairwise(emb(d[d.rep == 0].id)):
                rows.append({"group": f"cloning ({mode}): different sentences", "voice": v, "sim": s})
    e1t = pd.DataFrame(rows)
    e1t.to_csv(rep / "e1_pairwise_similarity.csv", index=False)
    summary["E1"] = {
        g: dict(zip(("mean", "ci_low", "ci_high"), bootstrap_ci(d.sim), strict=True)) | {"n_pairs": len(d)}
        for g, d in e1t.groupby("group")
    }

    # E2: emotion shift in controllable cloning (target probability vs the no-prefix baseline)
    e2 = df[df.exp == "E2"]
    rows = []
    for emo, target in cfg["e2"]["emotions"].items():
        if not target:
            continue
        for g in cfg["e2"]["cfgs"]:
            for v in voices:
                cur = e2[(e2.prefix == emo) & (e2.cfg == g) & (e2.voice == v)]
                ref = e2[(e2.prefix == "") & (e2.cfg == g) & (e2.voice == v)]
                m, lo, hi = bootstrap_diff_ci([(cur[f"emo_{target}"].to_numpy(), ref[f"emo_{target}"].to_numpy())])
                rows.append({"emotion": emo, "target": target, "cfg": g, "voice": v, "n": len(cur),
                             "p_target": cur[f"emo_{target}"].mean(), "p_target_baseline": ref[f"emo_{target}"].mean(),
                             "shift": m, "ci_low": lo, "ci_high": hi,
                             "top1_match": float((cur[[f"emo_{k}" for k in EMOTION_LABELS]].idxmax(axis=1)
                                                  == f"emo_{target}").mean()),
                             "cer": cur.cer.mean(), "speaker_sim": cur.speaker_sim.mean()})  # fmt: skip
    e2t = pd.DataFrame(rows)
    e2t.to_csv(rep / "e2_emotion_prefix.csv", index=False)

    def strata(emo: str, target: str, cfgs) -> list:
        return [(e2[(e2.prefix == emo) & (e2.cfg == g) & (e2.voice == v)][f"emo_{target}"].to_numpy(),
                 e2[(e2.prefix == "") & (e2.cfg == g) & (e2.voice == v)][f"emo_{target}"].to_numpy())
                for g in cfgs for v in voices]  # fmt: skip

    pooled, by_cfg = [], []
    for (emo, target), d in e2t.groupby(["emotion", "target"]):
        m, lo, hi = bootstrap_diff_ci(strata(emo, target, cfg["e2"]["cfgs"]))
        pooled.append({"emotion": emo, "target": target, "shift": m, "ci_low": lo, "ci_high": hi,
                       "n": int(d.n.sum()), "top1_match": d.top1_match.mean()})  # fmt: skip
        for g in cfg["e2"]["cfgs"]:
            m, lo, hi = bootstrap_diff_ci(strata(emo, target, [g]))
            by_cfg.append({"emotion": emo, "target": target, "cfg": g, "shift": m, "ci_low": lo, "ci_high": hi})
    summary["E2"] = pooled
    e2c = pd.DataFrame(by_cfg)
    e2c.to_csv(rep / "e2_emotion_prefix_by_cfg.csv", index=False)
    summary["E2_baseline_top1"] = (
        e2[e2.prefix == ""][[f"emo_{k}" for k in EMOTION_LABELS]].idxmax(axis=1).value_counts().to_dict()
    )

    # E2b: emotion in the Voice Design description
    e2b = df[df.exp == "E2b"]
    rows = []
    for emo, target in cfg["e2"]["emotions"].items():
        for v in voices:
            cur = e2b[(e2b.prefix == emo) & (e2b.voice == v)]
            ref = e2b[(e2b.prefix == "") & (e2b.voice == v)]
            row = {"emotion": emo or "none", "voice": v, "n": len(cur),
                   "sim_to_seed": float(cross(emb(cur.id), emb([f"S_{v}"])).mean()),
                   # for the no-emotion group itself, exclude each clip paired with itself
                   "sim_to_no_emotion": float(pairwise(emb(ref.id)).mean() if not emo
                                              else cross(emb(cur.id), emb(ref.id)).mean())}  # fmt: skip
            if target:
                row["shift"] = cur[f"emo_{target}"].mean() - ref[f"emo_{target}"].mean()
            rows.append(row)
    e2bt = pd.DataFrame(rows)
    e2bt.to_csv(rep / "e2b_design_emotion.csv", index=False)
    summary["E2b"] = e2bt.groupby("emotion")[["shift", "sim_to_seed", "sim_to_no_emotion"]].mean().to_dict("index")

    # E3 / E4a: paired comparisons
    def paired(d: pd.DataFrame, col: str, a: str, b: str, key=("voice", "sentence", "rep")):
        p = d.pivot_table(index=list(key), columns=col, values=["cer", "speaker_sim"])
        out = {}
        for metric in ("cer", "speaker_sim"):
            diff = (p[(metric, b)] - p[(metric, a)]).dropna()
            m, lo, hi = bootstrap_ci(diff)
            out[metric] = {a: float(p[(metric, a)].mean()), b: float(p[(metric, b)].mean()), "diff": m,
                           "ci_low": lo, "ci_high": hi, "n_pairs": len(diff),
                           "better": int((diff < 0).sum() if metric == "cer" else (diff > 0).sum()),
                           "worse": int((diff > 0).sum() if metric == "cer" else (diff < 0).sum())}  # fmt: skip
        return p, out

    p3, summary["E3"] = paired(e3, "mode", "controllable", "ultimate")
    p3.to_csv(rep / "e3_clone_mode_paired.csv")
    e4a = df[df.exp == "E4a"]
    p4a, summary["E4a"] = paired(e4a, "script", "original", "simplified")
    p4a.to_csv(rep / "e4a_script_paired.csv")
    summary["E4a"]["cer_zero_share"] = e4a.groupby("script").cer.apply(lambda s: float((s == 0).mean())).to_dict()

    # E4b: length
    e4b = df[df.exp == "E4b"].copy()
    e4b["chars"] = e4b.text.str.replace(r"[，。！？；、]", "", regex=True).str.len()
    g = e4b.groupby("target_len").agg(chars=("chars", "first"), n=("id", "count"), audio_s=("audio_s", "mean"),
                                      cer=("cer", "mean"), cer_max=("cer", "max"), speaker_sim=("speaker_sim", "mean"),
                                      rtf=("rtf", "mean"), badcase_retries=("badcase_retries", "sum"))  # fmt: skip
    g.to_csv(rep / "e4b_length.csv")
    summary["E4b"] = g.reset_index().to_dict("records")

    # E5: profile
    prof_path = res / "profile.json"
    if prof_path.is_file():
        prof = json.loads(prof_path.read_text(encoding="utf-8"))
        rows = [{"stage": "warmup", "call": i + 1, **r} for i, r in enumerate(prof["warmup"])]
        for mode, d in prof["modes"].items():
            rows += [
                {"stage": mode, "call": i + 1, **r, "vram_peak_gb": d["vram_peak_gb"]} for i, r in enumerate(d["runs"])
            ]
        e5t = pd.DataFrame(rows)
        e5t.to_csv(rep / "e5_profile.csv", index=False)
        summary["E5"] = {
            "load_time_s": prof["load_time_s"],
            "device": prof["device"],
            "warmup_rtf": [r["rtf"] for r in prof["warmup"]],
            "modes": {
                m: {"rtf_median": float(np.median([r["rtf"] for r in d["runs"]])), "vram_peak_gb": d["vram_peak_gb"]}
                for m, d in prof["modes"].items()
            },  # fmt: skip
            "prompt_cache_s_median": {k: float(np.median(v)) for k, v in prof["prompt_cache_s"].items()},
        }
    thr_path = res / "threads.json"
    if thr_path.is_file():
        thr = json.loads(thr_path.read_text(encoding="utf-8"))
        rows = [{"threads": int(n), "call": i + 1, "rtf": r} for n, rs in thr["runs"].items() for i, r in enumerate(rs)]
        pd.DataFrame(rows).to_csv(rep / "e5b_threads.csv", index=False)
        summary["E5b"] = {"default_threads": thr["default_threads"],
                          "rtf_median": {n: float(np.median(rs)) for n, rs in thr["runs"].items()}}  # fmt: skip
    summary["all_clips"] = {"n": len(df), "badcase_retries": int(df.badcase_retries.sum()),
                            "rtf_median": float(df.rtf.median())}  # fmt: skip

    (rep / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float), encoding="utf-8"
    )
    plots(rep, e1t, e2c, e2bt, p3, p4a, g, prof_path)
    return summary


def plots(rep: Path, e1t, e2t, e2bt, p3, p4a, g, prof_path: Path) -> None:
    import matplotlib  # pyright: ignore[reportMissingImports]

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # pyright: ignore[reportMissingImports]

    plt.rcParams["font.family"] = ["Microsoft JhengHei", "Noto Sans CJK TC", "DejaVu Sans"]

    fig, ax = plt.subplots(figsize=(7, 3.5))
    groups = list(e1t.group.unique())
    ax.boxplot([e1t[e1t.group == x].sim for x in groups], orientation="horizontal", tick_labels=groups)
    ax.set_xlabel("pairwise speaker similarity (CAM++ cosine)")
    ax.set_title("E1 voice consistency")
    fig.tight_layout()
    fig.savefig(rep / "e1_consistency.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    labels = sorted(e2t.emotion.unique())
    for k, cfg_v in enumerate(sorted(e2t.cfg.unique())):
        # one estimate per emotion x cfg, pooled over voices with the stratified bootstrap (not averaged CIs)
        d = e2t[e2t.cfg == cfg_v].set_index("emotion").rename(columns={"ci_low": "lo", "ci_high": "hi"}).reindex(labels)
        x = np.arange(len(labels)) + (k - 1) * 0.25
        ax.bar(x, d["shift"], width=0.25, label=f"cfg {cfg_v}")
        ax.errorbar(x, d["shift"], yerr=[d["shift"] - d.lo, d.hi - d["shift"]], fmt="none", color="k", lw=0.8)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(np.arange(len(labels)), [f"{e}→{t}" for e, t in
                  e2t.groupby("emotion").target.first().reindex(labels).items()])  # fmt: skip
    ax.set_ylabel("Δ P(target emotion) vs no prefix")
    ax.set_title("E2 emotion prefix, controllable cloning (pooled over voices, 95% CI)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(rep / "e2_emotion_prefix.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    panels = ((p3, "controllable", "ultimate", "E3 clone mode"), (p4a, "original", "simplified", "E4a input script"))
    for ax, (p, a, b, title) in zip(axes, panels, strict=True):
        ax.scatter(p[("cer", a)], p[("cer", b)], s=12, alpha=0.6)
        lim = max(p[("cer", a)].max(), p[("cer", b)].max(), 0.05) * 1.05
        ax.plot([0, lim], [0, lim], "k--", lw=0.6)
        ax.set_xlabel(f"CER {a}")
        ax.set_ylabel(f"CER {b}")
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(rep / "e3_e4a_paired_cer.png", dpi=150)
    plt.close(fig)

    fig, ax1 = plt.subplots(figsize=(6, 3.2))
    ax1.plot(g.chars, g.cer, "o-", label="CER")
    ax1.set_xlabel("characters per generation")
    ax1.set_ylabel("CER")
    ax2 = ax1.twinx()
    ax2.plot(g.chars, g.speaker_sim, "s--", color="tab:orange", label="speaker sim")
    ax2.set_ylabel("speaker similarity")
    ax1.set_title("E4b generation length")
    fig.tight_layout()
    fig.savefig(rep / "e4b_length.png", dpi=150)
    plt.close(fig)

    if prof_path.is_file():
        prof = json.loads(prof_path.read_text(encoding="utf-8"))
        fig, ax = plt.subplots(figsize=(6, 3.2))
        ax.plot(range(1, len(prof["warmup"]) + 1), [r["rtf"] for r in prof["warmup"]], "o-", label="first calls")
        for m, d in prof["modes"].items():
            ax.axhline(np.median([r["rtf"] for r in d["runs"]]), lw=0.8, ls="--", label=f"{m} (median)")
        ax.set_xlabel("call # after model load")
        ax.set_ylabel("RTF")
        ax.set_yscale("log")
        ax.legend(fontsize=7)
        ax.set_title("E5 RTF")
        fig.tight_layout()
        fig.savefig(rep / "e5_rtf.png", dpi=150)
        plt.close(fig)


# ---------------------------------------------------------------------------


def _free_gpu() -> None:
    try:
        import torch  # pyright: ignore[reportMissingImports]

        torch.cuda.empty_cache()
    except ImportError:
        pass


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["generate", "score", "profile", "threads", "analyze", "all"])
    ap.add_argument("--config", default=str(ROOT / "experiments" / "p4_config.yaml"))
    ap.add_argument("--only", default=None, help="Comma-separated experiments for generate (E1,E2,E2b,E3,E4a,E4b)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure") and not s.isatty():
            s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    only = set(args.only.split(",")) if args.only else None

    if args.stage in ("profile", "generate", "threads", "all"):
        from ai_narrator.config import load_config
        from ai_narrator.model import load_model

        mc = load_config(None).model
        seeds_dir = ROOT / cfg["results_dir"] / "seeds"

        def have_seeds() -> bool:
            return all((seeds_dir / f"{v}.wav").is_file() for v in cfg["voices"])

        def fresh_model():
            t0 = time.time()
            m = load_model(str(mc.path), mc.load_denoiser)
            return m, time.time() - t0

        model, load_time = fresh_model()
        profiled = False
        if args.stage in ("profile", "all") and have_seeds():
            profile(cfg, model, load_time)  # needs a fresh model: run before any generation
            profiled = True
        if args.stage in ("generate", "all"):
            generate(cfg, model, only)
        if args.stage == "all" and not profiled and have_seeds():
            # the seed voices were created in this run: reload so E5 measures a freshly loaded model
            del model
            _free_gpu()
            model, load_time = fresh_model()
            profile(cfg, model, load_time)
        if args.stage in ("threads", "all"):
            profile_threads(cfg, model)
        del model
        _free_gpu()
    if args.stage in ("score", "all"):
        score(cfg)
    if args.stage in ("analyze", "all"):
        print(json.dumps(analyze(cfg), indent=2, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
