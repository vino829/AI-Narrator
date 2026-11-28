"""Seed audio candidates (Voice Design) and interactive selection.

`narrator seed` generates candidates for every role without seed audio;
`narrator seed --select` copies the chosen candidate to voices/<role>.wav and
registers it in voices.json.
"""

import json
import logging
import shutil
import time
from pathlib import Path

from .audio_io import write_audio
from .config import Config
from .model import model_sample_rate, set_seed
from .textnorm import to_model_script

log = logging.getLogger(__name__)


def audition_text(role: str, profile: dict, config: Config) -> str:
    """Text for a role's candidates: its own `audition_text`, else a default.

    Narrators get a descriptive passage; dialogue roles a mix of statement,
    question and exclamation (~15-30 s of audio).
    """
    if profile.get("audition_text"):
        return profile["audition_text"]
    if role == "narrator":
        return config.seed.narrator_audition_text
    return config.seed.dialogue_audition_text


def _read_voices(voices_path: Path) -> dict:
    with open(voices_path, encoding="utf-8") as f:
        return json.load(f)


def generate_candidates(
    model,
    voices_path: str | Path,
    output_dir: str | Path,
    config: Config,
    num_candidates: int | None = None,
    roles: list[str] | None = None,
    seed: int | None = None,
) -> list[Path]:
    """Generate candidate seed audios. Returns the files written.

    Without `roles`, only roles missing seed_audio are processed; with
    `roles`, exactly those (even if they already have a seed). With `seed`,
    candidate i of every role uses seed + i, so candidates are reproducible.
    """
    voices_path = Path(voices_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    num_candidates = num_candidates or config.seed.candidates
    voices = _read_voices(voices_path)

    if roles:
        missing = [r for r in roles if r not in voices]
        if missing:
            log.warning("Role(s) not found in voices.json: %s", ", ".join(missing))
        todo = [(r, voices[r]) for r in roles if r in voices]
    else:
        todo = [(r, p) for r, p in voices.items() if not p.get("seed_audio")]

    if not todo:
        log.info("All roles already have seed_audio. Nothing to generate.")
        return []

    log.info("Generating candidates for %d role(s): %s", len(todo), ", ".join(r for r, _ in todo))
    sample_rate = model_sample_rate(model, config.output.sample_rate)
    written = []
    for role, profile in todo:
        desc = profile.get("description", "")
        body = audition_text(role, profile, config)
        prompt = to_model_script(f"({desc}){body}" if desc else body, config.generation.text_script)
        log.info("--- Role: %s --- description: %s", role, desc)

        for i in range(num_candidates):
            if seed is not None:
                set_seed(seed + i)
            t0 = time.time()
            wav = model.generate(
                text=prompt,
                cfg_value=config.generation.cfg_value,
                inference_timesteps=config.generation.inference_timesteps,
            )
            elapsed = time.time() - t0
            duration = len(wav) / sample_rate
            out_path = output_dir / f"{role}_candidate_{i}.wav"
            write_audio(out_path, wav, sample_rate)
            written.append(out_path)
            log.info(
                "  [%d/%d] %s (%.1fs audio, %.1fs gen, RTF=%.2f)",
                i + 1,
                num_candidates,
                out_path.name,
                duration,
                elapsed,
                elapsed / duration if duration > 0 else 0,
            )

    print()
    print("Candidate generation complete. Listen to the files in", output_dir)
    print("then choose with: narrator seed -p <project> --select")
    return written


def select_seeds(voices_path: str | Path, candidates_dir: str | Path, roles: list[str] | None = None) -> bool:
    """Interactive selection of the best candidate per role. Returns True if voices.json changed."""
    voices_path = Path(voices_path)
    candidates_dir = Path(candidates_dir)
    voices = _read_voices(voices_path)

    if roles:
        to_select = [r for r in roles if r in voices]
    else:
        to_select = [r for r, p in voices.items() if not p.get("seed_audio")]
    if not to_select:
        print("All roles already have seed_audio assigned.")
        return False

    print("\n" + "=" * 50 + "\nSeed Audio Selection\n" + "=" * 50)
    updated = False
    for role in to_select:
        candidates = sorted(candidates_dir.glob(f"{role}_candidate_*.wav"))
        if not candidates:
            print(f"\n[{role}] No candidate files found, skipping.")
            continue

        print(f"\n--- {role} ---")
        print(f"  Description: {voices[role].get('description', 'N/A')}")
        for j, c in enumerate(candidates):
            print(f"    {j}: {c.name} ({c.stat().st_size / 1024:.0f} KB)")

        last = len(candidates) - 1
        while True:
            choice = input(f"  Select best candidate for [{role}] (0-{last}), or 's' to skip: ").strip()
            if choice.lower() == "s":
                print(f"  Skipped {role}.")
                break
            if choice.isdigit() and 0 <= int(choice) <= last:
                idx = int(choice)
                seed_path = candidates_dir / f"{role}.wav"
                shutil.copy2(candidates[idx], seed_path)
                rel_path = f"voices/{role}.wav"
                voices[role]["seed_audio"] = rel_path
                print(f'  Selected candidate {idx} -> {seed_path.name}; seed_audio = "{rel_path}"')
                updated = True
                break
            print(f"  Invalid input. Enter 0-{last} or 's'.")

    if updated:
        with open(voices_path, "w", encoding="utf-8") as f:
            json.dump(voices, f, ensure_ascii=False, indent=2)
            f.write("\n")
        print(f"\nvoices.json updated: {voices_path}")
    else:
        print("\nNo changes made.")
    return updated
