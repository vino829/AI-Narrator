"""
Build the public demo (examples/kongyiji -> docs/index.html + docs/audio/).

Stages (resumable; GPU stages print their progress):
  seeds     Voice Design candidates per role with fixed seeds (narrator seed --seed);
            the voice of each role is the candidate with the lowest ASR CER on its
            audition text (chosen automatically, not by ear); 夥計 shares the narrator's voice
  generate  three runs of the chapter:
              simplified   Simplified TTS input, no QA        (baseline)
              qa           same, then QA + regeneration of the segments failing the gate
              original     Traditional TTS input, no QA       (for the script comparison)
  site      pick the A/B excerpts from the data, encode MP3 (labelled AI-generated), write docs/index.html

Usage:
    uv run python scripts/build_demo.py all
    uv run python scripts/build_demo.py site     # rebuild the page from existing runs
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import logging
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
PROJECT = ROOT / "examples" / "kongyiji"
RUNS = PROJECT / "output"
DOCS = ROOT / "docs"
REPO_URL = "https://github.com/vino829/AI-Narrator"
SEED_BASE = 7
CANDIDATES = 3
AB_TARGET_S = 30.0
log = logging.getLogger("demo")


def config(script: str = "simplified"):
    from ai_narrator.config import load_config

    cfg = load_config(ROOT / "config.yaml")
    return cfg.model_copy(update={"generation": cfg.generation.model_copy(update={"text_script": script})})


# ---------------------------------------------------------------------------
# seeds
# ---------------------------------------------------------------------------


def stage_seeds(model) -> None:
    from ai_narrator.qa import Evaluator
    from ai_narrator.qa.text import cer
    from ai_narrator.seeds import generate_candidates

    cfg = config()
    voices_path = PROJECT / "voices" / "voices.json"
    voices = json.loads(voices_path.read_text(encoding="utf-8"))
    own = [r for r, v in voices.items() if v.get("audition_text")]  # roles with their own voice
    if all((PROJECT / "voices" / f"{r}.wav").is_file() for r in own):
        log.info("seed audio already selected")
        return
    generate_candidates(model, voices_path, PROJECT / "voices", cfg, num_candidates=CANDIDATES, roles=own,
                        seed=SEED_BASE)  # fmt: skip
    ev = Evaluator(cfg.qa)
    choice = {}
    for role in own:
        scores = []
        for i in range(CANDIDATES):
            wav, sr = sf.read(str(PROJECT / "voices" / f"{role}_candidate_{i}.wav"), dtype="float32")
            c = cer(voices[role]["audition_text"], ev.transcribe(wav, sr))
            scores.append((c if c is not None else 9.0, i))
        best = min(scores)[1]
        choice[role] = {"candidate": best, "cer": [round(s, 3) for s, _ in scores]}
        shutil.copy2(PROJECT / "voices" / f"{role}_candidate_{best}.wav", PROJECT / "voices" / f"{role}.wav")
        voices[role]["seed_audio"] = f"voices/{role}.wav"
        voices[role]["prompt_text"] = voices[role]["audition_text"]
    voices["夥計"].update(seed_audio=voices["narrator"]["seed_audio"], prompt_text=voices["narrator"]["prompt_text"])
    voices_path.write_text(json.dumps(voices, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (PROJECT / "voices" / "selection.json").write_text(json.dumps(choice, ensure_ascii=False, indent=2) + "\n",
                                                       encoding="utf-8")  # fmt: skip
    log.info("selected seeds: %s", choice)


# ---------------------------------------------------------------------------
# generate
# ---------------------------------------------------------------------------


def run_dir(name: str) -> Path:
    return RUNS / name


def run_complete(name: str, script: str) -> bool:
    """Complete = nothing left to generate for the current input (a crash or an
    edited line resumes it) and every segment has QA metrics."""
    from ai_narrator.pipeline import preview

    path = run_dir(name) / "manifest.json"
    if not path.is_file():
        return False
    p = preview(PROJECT / "input" / "ch01.json", PROJECT / "voices" / "voices.json", run_dir(name), config(script))
    man = json.loads(path.read_text(encoding="utf-8"))
    return not p["generate"] and all(e.get("metrics") for e in man["segments"] if e["status"] == "ok")


def stage_generate(model) -> None:
    from ai_narrator.pipeline import synthesize
    from ai_narrator.qa import Evaluator, badness, failures
    from ai_narrator.qa.runner import evaluate_chapter

    inp, voices = PROJECT / "input" / "ch01.json", PROJECT / "voices" / "voices.json"
    for name, script in (("simplified", "simplified"), ("original", "original")):
        if run_complete(name, script):
            log.info("run %s complete", name)
            continue
        cfg = config(script)
        synthesize(inp, voices, run_dir(name), config=cfg, model=model)
        evaluate_chapter(inp, voices, run_dir(name), cfg, Evaluator(cfg.qa), update_manifest=True)

    # QA run: a copy of the baseline in which the segments failing the gate are regenerated.
    # qa_state.json records which baseline it was made from, the segments to regenerate
    # and whether that finished, so an interrupted run resumes and a changed baseline rebuilds it.
    cfg = config()
    qa_dir, state_path = run_dir("qa"), run_dir("qa") / "qa_state.json"
    base_hash = hashlib.sha256((run_dir("simplified") / "manifest.json").read_bytes()).hexdigest()[:16]
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}
    if state.get("done") and state.get("baseline") == base_hash:
        log.info("run qa complete")
        return
    if state.get("baseline") != base_hash or "regenerate" not in state:  # new, partial copy, or stale baseline
        if qa_dir.exists():
            shutil.rmtree(qa_dir)
        shutil.copytree(run_dir("simplified"), qa_dir)
        man = json.loads((qa_dir / "manifest.json").read_text(encoding="utf-8"))
        th = cfg.qa.thresholds
        flagged = [e["index"] - 1 for e in man["segments"] if e["status"] == "ok" and failures(e["metrics"], th)]
        if not flagged:  # nothing fails the gate: still show what QA does on the 3 worst segments
            ok = [e for e in man["segments"] if e["status"] == "ok"]
            flagged = [e["index"] - 1 for e in sorted(ok, key=lambda e: badness(e["metrics"], th), reverse=True)[:3]]
        state = {"baseline": base_hash, "regenerate": flagged, "done": False}
        state_path.write_text(json.dumps(state) + "\n", encoding="utf-8")
    log.info("QA run regenerates %d segment(s): %s", len(state["regenerate"]), [i + 1 for i in state["regenerate"]])
    # resumable: segments already regenerated before an interruption are kept by the content cache
    synthesize(inp, voices, qa_dir, config=cfg, model=model, regenerate=set(state["regenerate"]),
               qa=Evaluator(cfg.qa))  # fmt: skip
    state["done"] = True
    state_path.write_text(json.dumps(state) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# site
# ---------------------------------------------------------------------------


def load_run(name: str) -> tuple[dict, dict[int, np.ndarray], int]:
    d = run_dir(name)
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    audio = {}
    for e in man["segments"]:
        if e["status"] == "ok":
            audio[e["index"] - 1], sr = sf.read(str(d / "segments" / e["file"]), dtype="float32")
    return man, audio, man["sample_rate"]


def span_audio(segments: list[dict], audio: dict, idx: list[int], sr: int) -> np.ndarray:
    from ai_narrator.config import Config
    from ai_narrator.pipeline import assemble

    out = assemble(segments, {i: audio[i] for i in idx}, Config(), sr)
    assert out is not None
    return out


def pick_script_span(man_s: dict, man_o: dict, segments: list[dict]) -> list[int]:
    """Contiguous ~30 s span where Traditional input adds the most character errors
    (errors, not CER, so a misheard one-character interjection cannot dominate)."""
    from ai_narrator.qa.text import normalize

    def errors(e: dict, i: int) -> float:
        return (e["metrics"].get("cer") or 0) * len(normalize(segments[i]["text"]))

    n = len(segments)
    best, best_gain = [0], -1.0
    for a in range(n):
        dur, gain, idx = 0.0, 0.0, []
        for b in range(a, n):
            es, eo = man_s["segments"][b], man_o["segments"][b]
            if es["status"] != "ok" or eo["status"] != "ok":
                break
            idx.append(b)
            dur += eo["duration_s"]
            gain += errors(eo, b) - errors(es, b)
            if dur >= AB_TARGET_S:
                break
        if dur >= AB_TARGET_S * 0.6 and gain > best_gain:
            best, best_gain = idx, gain
    return best


def encode_mp3(path: Path, wav: np.ndarray, sr: int, title: str) -> Path:
    from ai_narrator.audio_io import write_audio

    path.parent.mkdir(parents=True, exist_ok=True)
    return write_audio(path, wav, sr, title=title, format="MP3", subtype="MPEG_LAYER_III")


def fmt(x, nd=3):
    return "–" if x is None else f"{x:.{nd}f}"


def stage_site() -> None:
    from ai_narrator.config import Config
    from ai_narrator.pipeline import assemble

    data = json.loads((PROJECT / "input" / "ch01.json").read_text(encoding="utf-8"))
    segments = data["segments"]
    man_s, aud_s, sr = load_run("simplified")
    man_o, aud_o, _ = load_run("original")
    man_q, aud_q, _ = load_run("qa")
    audio_dir = DOCS / "audio"
    if audio_dir.exists():
        shutil.rmtree(audio_dir)

    # A/B 1: Traditional vs Simplified input
    span = pick_script_span(man_s, man_o, segments)
    encode_mp3(
        audio_dir / "ab_script_traditional.mp3", span_audio(segments, aud_o, span, sr), sr, "孔乙己 – Traditional input"
    )
    encode_mp3(
        audio_dir / "ab_script_simplified.mp3", span_audio(segments, aud_s, span, sr), sr, "孔乙己 – Simplified input"
    )

    # A/B 2: before / after QA regeneration (segments the QA run regenerated)
    regen = [e["index"] - 1 for e in man_q["segments"] if any(isinstance(t.get("attempt"), int) and t["attempt"] > 0
                                                              for t in e.get("attempts") or [])]  # fmt: skip
    changed = [i for i in regen if man_q["segments"][i]["seed"] != man_s["segments"][i]["seed"]]
    gap = np.zeros(int(sr * 0.8), dtype=np.float32)

    def chain(audio, idx):
        parts = []
        for i in idx:
            parts += [audio[i], gap]
        return np.concatenate(parts) if parts else np.zeros(1, dtype=np.float32)

    if changed:
        encode_mp3(audio_dir / "ab_qa_before.mp3", chain(aud_s, changed), sr, "孔乙己 – before QA")
        encode_mp3(audio_dir / "ab_qa_after.mp3", chain(aud_q, changed), sr, "孔乙己 – after QA")

    # Full chapter (QA version)
    full = assemble(segments, aud_q, Config(), sr)
    assert full is not None
    encode_mp3(audio_dir / "kongyiji_full.mp3", full, sr, "孔乙己 (Lu Xun, 1919) – AI-generated audiobook")

    def chapter_stats(man):
        ok = [e for e in man["segments"] if e["status"] == "ok" and e["metrics"]]
        cers = [e["metrics"]["cer"] for e in ok if e["metrics"].get("cer") is not None]
        sims = [e["metrics"]["speaker_sim"] for e in ok if e["metrics"].get("speaker_sim") is not None]
        return {"n": len(ok), "cer_mean": float(np.mean(cers)), "cer_zero": float(np.mean([c == 0 for c in cers])),
                "sim_mean": float(np.mean(sims))}  # fmt: skip

    stats = {"simplified": chapter_stats(man_s), "original": chapter_stats(man_o), "qa": chapter_stats(man_q),
             "duration_s": len(full) / sr, "segments": len(segments),
             "script_span": [i + 1 for i in span], "qa_regenerated": [i + 1 for i in regen],
             "qa_changed": [i + 1 for i in changed]}  # fmt: skip
    (DOCS / "demo_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    rows_script = "".join(
        f"<tr><td>{i + 1}</td><td>{html.escape(segments[i]['role'])}</td><td>{html.escape(segments[i]['text'])}</td>"
        f"<td>{fmt(man_o['segments'][i]['metrics'].get('cer'))}</td><td>{fmt(man_s['segments'][i]['metrics'].get('cer'))}</td></tr>"
        for i in span
    )
    rows_qa = "".join(
        f"<tr><td>{i + 1}</td><td>{html.escape(segments[i]['role'])}</td><td>{html.escape(segments[i]['text'])}</td>"
        f"<td>{fmt(man_s['segments'][i]['metrics'].get('cer'))} / {fmt(man_s['segments'][i]['metrics'].get('speaker_sim'))}</td>"
        f"<td>{fmt(man_q['segments'][i]['metrics'].get('cer'))} / {fmt(man_q['segments'][i]['metrics'].get('speaker_sim'))}</td></tr>"
        for i in changed
    )
    p4 = json.loads((DOCS / "notes" / "p4" / "summary.json").read_text(encoding="utf-8"))
    page = TEMPLATE.format(
        repo=REPO_URL,
        minutes=f"{stats['duration_s'] / 60:.1f}",
        n_segments=stats["segments"],
        cer_o=fmt(stats["original"]["cer_mean"]),
        cer_s=fmt(stats["simplified"]["cer_mean"]),
        cer_q=fmt(stats["qa"]["cer_mean"]),
        zero_o=f"{stats['original']['cer_zero']:.0%}",
        zero_s=f"{stats['simplified']['cer_zero']:.0%}",
        zero_q=f"{stats['qa']['cer_zero']:.0%}",
        sim_o=fmt(stats["original"]["sim_mean"]),
        sim_s=fmt(stats["simplified"]["sim_mean"]),
        sim_q=fmt(stats["qa"]["sim_mean"]),
        rows_script=rows_script,
        qa_section=(QA_SECTION.format(n=len(changed), rows_qa=rows_qa) if changed else QA_NONE),
        e3_c=fmt(p4["E3"]["speaker_sim"]["controllable"]),
        e3_u=fmt(p4["E3"]["speaker_sim"]["ultimate"]),
        e4a_o=fmt(p4["E4a"]["cer"]["original"]),
        e4a_s=fmt(p4["E4a"]["cer"]["simplified"]),
        e1_same=fmt(p4["E1"]["design: same description"]["mean"], 2),
        e1_clone=fmt(p4["E1"]["cloning (ultimate): same sentence"]["mean"], 2),
    )
    (DOCS / "index.html").write_text(page, encoding="utf-8")
    (DOCS / ".nojekyll").write_text("", encoding="utf-8")
    log.info("site written: %s", stats)


QA_SECTION = """<h3>2. Before / after the QA gate</h3>
<p>The QA gate scored every segment of the baseline run and regenerated the {n} segment(s) it changed below
(new seed, kept only if the metrics improved). CER / speaker similarity per segment:</p>
<div class="ab"><figure><figcaption>Before</figcaption><audio controls preload="none" src="audio/ab_qa_before.mp3"></audio></figure>
<figure><figcaption>After</figcaption><audio controls preload="none" src="audio/ab_qa_after.mp3"></audio></figure></div>
<table><tr><th>#</th><th>role</th><th>text</th><th>before</th><th>after</th></tr>{rows_qa}</table>"""

QA_NONE = """<h3>2. Before / after the QA gate</h3>
<p>In this chapter no regenerated segment beat its first take, so there is no before/after pair to play.</p>"""

TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI Narrator demo – 孔乙己</title>
<style>
body{{font-family:system-ui,-apple-system,"Segoe UI","Microsoft JhengHei",sans-serif;max-width:900px;margin:2rem auto;padding:0 1rem;line-height:1.55;color:#222}}
h1{{margin-bottom:.2rem}} .sub{{color:#555;margin-top:0}} .note{{background:#fff7e0;border-left:4px solid #e0a800;padding:.6rem .9rem}}
table{{border-collapse:collapse;width:100%;font-size:.92rem;margin:.6rem 0 1.4rem}} th,td{{border:1px solid #ddd;padding:.35rem .5rem;vertical-align:top}} th{{background:#f4f4f4}}
.ab{{display:flex;gap:1rem;flex-wrap:wrap}} figure{{margin:0;flex:1;min-width:260px}} audio{{width:100%}}
</style></head><body>
<h1>AI Narrator</h1>
<p class="sub">Multi-character Chinese audiobooks with VoxCPM2: voice cloning per character, an automatic QA gate, and reproducible experiments. <a href="{repo}">Source on GitHub</a></p>
<p class="note"><strong>All audio on this page is AI-generated</strong> (synthetic voices created with Voice Design; no real person's voice is cloned). Files carry an "AI-generated synthetic speech" metadata tag.</p>

<h2>Full chapter: 孔乙己 (Lu Xun, 1919)</h2>
<p>{minutes} minutes, {n_segments} segments, 4 voices (narrator, 孔乙己, the shopkeeper, the customers), generated end to end by <code>narrator generate</code> with the QA gate on.</p>
<audio controls preload="none" src="audio/kongyiji_full.mp3" style="width:100%"></audio>
<p><small>Text: 《孔乙己》 by Lu Xun, first published 1919, public domain (author died 1936); taken from <a href="https://zh.wikisource.org/wiki/%E5%AD%94%E4%B9%99%E5%B7%B1">Wikisource</a> (1938 edition), orthography modernised to Taiwan standard. Voices were chosen automatically (lowest ASR error on an audition text), not by ear.</small></p>

<h2>Comparisons</h2>
<h3>1. Traditional vs Simplified text sent to the model</h3>
<p>VoxCPM2 is trained mostly on Simplified Chinese and misreads some Traditional characters. The input text stays Traditional; the pipeline converts it (OpenCC <code>tw2s</code>) just before synthesis. Same passage, same voices:</p>
<div class="ab"><figure><figcaption>Traditional input</figcaption><audio controls preload="none" src="audio/ab_script_traditional.mp3"></audio></figure>
<figure><figcaption>Simplified input (default)</figcaption><audio controls preload="none" src="audio/ab_script_simplified.mp3"></audio></figure></div>
<table><tr><th>#</th><th>role</th><th>text</th><th>CER Traditional</th><th>CER Simplified</th></tr>{rows_script}</table>
{qa_section}

<h2>Results</h2>
<table>
<tr><th>This chapter (Paraformer-zh CER, CAM++ speaker similarity)</th><th>CER mean</th><th>segments with CER 0</th><th>speaker sim.</th></tr>
<tr><td>Traditional input, no QA</td><td>{cer_o}</td><td>{zero_o}</td><td>{sim_o}</td></tr>
<tr><td>Simplified input, no QA</td><td>{cer_s}</td><td>{zero_s}</td><td>{sim_s}</td></tr>
<tr><td>Simplified input + QA gate</td><td>{cer_q}</td><td>{zero_q}</td><td>{sim_q}</td></tr>
</table>
<p>Controlled experiments (644 clips, <a href="{repo}/blob/master/docs/notes/p4_findings.md">full report</a>):</p>
<ul>
<li>Voice Design gives a different speaker each run (pairwise similarity {e1_same}); cloning from one seed keeps it ({e1_clone}).</li>
<li>Ultimate cloning beats controllable cloning on speaker similarity ({e3_u} vs {e3_c}) at equal CER.</li>
<li>Simplified input lowers CER from {e4a_o} to {e4a_s} on sentences with ambiguous Traditional characters.</li>
<li>Emotion prefixes such as (憤怒) have no reliable effect in cloning mode.</li>
</ul>
<p><small>Metrics are automatic: CER includes the ASR's own errors, and the speaker-similarity values (CAM++) are not comparable with published Seed-TTS-eval numbers. See the report's limitations.</small></p>

<h2>Responsible use</h2>
<p>Only voices created with Voice Design are used; the project does not clone real people. Upstream VoxCPM forbids using it for impersonation, fraud or disinformation and recommends marking AI-generated content; this project tags every file it writes and labels this page.</p>
</body></html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["seeds", "generate", "site", "all"])
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure") and not s.isatty():
            s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    if args.stage in ("seeds", "generate", "all"):
        from ai_narrator.model import load_model

        cfg = config()
        model = load_model(str(cfg.model.path), cfg.model.load_denoiser)
        if args.stage in ("seeds", "all"):
            stage_seeds(model)
        if args.stage in ("generate", "all"):
            stage_generate(model)
    if args.stage in ("site", "all"):
        stage_site()


if __name__ == "__main__":
    main()
