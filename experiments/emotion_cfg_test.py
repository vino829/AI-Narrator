"""
Phase 2.3 - Emotion prefix x cfg_value listening experiment (controllable cloning).

Generates one wav per (role, cfg, emotion) plus a no-prefix baseline, for
roles that have seed audio. Results are for listening; the quantitative
redo of this experiment is task P4.

Usage (from the repo root, GPU required, ~8 GB VRAM):
    uv run python experiments/emotion_cfg_test.py -p <project> [-r ROLE] [--cfg 1.5,2.0,2.5]

Output: experiments/emotion_cfg_results/ (git-ignored).
"""

import argparse
import time
from pathlib import Path

import soundfile as sf

from ai_narrator.config import load_config
from ai_narrator.model import load_model, model_sample_rate
from ai_narrator.schemas import load_voices

EMOTIONS = ["平靜", "開心", "憤怒", "悲傷", "驚訝"]
DEFAULT_CFG_VALUES = "1.5,2.0,2.5"
TEST_TEXT = "這句話用來測試不同情緒和參數下的語音效果，希望能找到最佳的設定。"
OUTPUT_DIR = Path(__file__).resolve().parent / "emotion_cfg_results"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-p", "--project", required=True, help="Project name in the workspace")
    ap.add_argument("-r", "--role", default=None, help="Only this role (default: every role with seed audio)")
    ap.add_argument(
        "--cfg", default=DEFAULT_CFG_VALUES, help=f"Comma-separated cfg values (default {DEFAULT_CFG_VALUES})"
    )
    ap.add_argument("--config", default=None, help="config.yaml (default: ./config.yaml)")
    args = ap.parse_args()

    config = load_config(args.config)
    cfg_values = [float(x) for x in args.cfg.split(",")]
    voices = load_voices(config.workspace / args.project / "voices" / "voices.json")

    roles = []
    for role, profile in voices.items():
        seed = profile.get("seed_audio")
        if not seed or (args.role and role != args.role):
            continue
        if not Path(seed).exists():
            print(f"[WARN] Seed audio not found for {role}: {seed}")
            continue
        roles.append((role, seed))
    if not roles:
        print("No roles with seed_audio found. Run `narrator seed` first.")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model = load_model(str(config.model.path), config.model.load_denoiser)
    sample_rate = model_sample_rate(model, config.output.sample_rate)

    def generate(label: str, text: str, seed_path: str, cfg: float) -> None:
        print(f"  [{label}] generating ...", end="", flush=True)
        t0 = time.time()
        wav = model.generate(
            text=text,
            reference_wav_path=seed_path,
            cfg_value=cfg,
            inference_timesteps=config.generation.inference_timesteps,
        )
        elapsed = time.time() - t0
        sf.write(str(OUTPUT_DIR / f"{label}.wav"), wav, sample_rate)
        print(f" {len(wav) / sample_rate:.1f}s audio, {elapsed:.1f}s gen")

    for role, seed_path in roles:
        print(f"{'=' * 50}\nRole: {role}\nSeed: {seed_path}\n{'=' * 50}")
        for cfg in cfg_values:
            for emotion in EMOTIONS:
                generate(f"{role}_cfg{cfg}_{emotion}", f"({emotion}){TEST_TEXT}", seed_path, cfg)
        for cfg in cfg_values:  # neutral baseline without prefix
            generate(f"{role}_cfg{cfg}_neutral_no_prefix", TEST_TEXT, seed_path, cfg)

    print(f"\nAll results saved to: {OUTPUT_DIR} ({len(list(OUTPUT_DIR.glob('*.wav')))} files)")


if __name__ == "__main__":
    main()
