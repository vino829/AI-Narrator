"""
AI Narrator - CLI entry point.
Provides subcommands: init, generate, migrate, mark-paragraphs, seed, test.
"""

import argparse
import shutil
import sys
from pathlib import Path

import yaml


def load_config(config_path: str | None = None) -> dict:
    """Load config.yaml and return as dict. Falls back to defaults if not found."""
    from narrator import DEFAULT_CONFIG

    if config_path is None:
        config_path = str(Path(__file__).parent / "config.yaml")

    path = Path(config_path)
    if not path.exists():
        return DEFAULT_CONFIG

    with open(path, "r", encoding="utf-8") as f:
        user_cfg = yaml.safe_load(f) or {}

    # Deep-merge user config over defaults
    merged = {}
    for section, defaults in DEFAULT_CONFIG.items():
        merged[section] = {**defaults, **user_cfg.get(section, {})}

    # Carry over top-level keys not in DEFAULT_CONFIG (e.g. "model")
    for key in user_cfg:
        if key not in merged:
            merged[key] = user_cfg[key]

    return merged


def resolve_project_dir(project_name: str) -> Path:
    """Resolve a project name to its directory under projects/."""
    narrator_dir = Path(__file__).resolve().parent
    project_dir = narrator_dir / "projects" / project_name
    if not project_dir.exists():
        print(f"Error: project '{project_name}' not found at {project_dir}")
        sys.exit(1)
    return project_dir


def resolve_model_path(config: dict) -> str:
    """Resolve model path from config, relative to repo root."""
    base_dir = Path(__file__).resolve().parent.parent
    model_path = config.get("model", {}).get("path", "./models/VoxCPM2")
    if not Path(model_path).is_absolute():
        model_path = str((base_dir / model_path).resolve())
    return model_path


# -- Subcommand handlers --

def cmd_init(args):
    """Handle the 'init' subcommand: create a new project from template."""
    narrator_dir = Path(__file__).resolve().parent
    template_dir = narrator_dir / "projects" / ".template"
    project_dir = narrator_dir / "projects" / args.name

    if project_dir.exists():
        print(f"Error: project '{args.name}' already exists at {project_dir}")
        sys.exit(1)

    shutil.copytree(template_dir, project_dir)
    print(f"Created project: {project_dir}")
    print(f"  raw/      - place raw novel text (one .md per chapter)")
    print(f"  input/    - annotated JSON (one .json per chapter)")
    print(f"  output/   - generated audio output")
    print(f"  voices/   - character seed audios + voices.json")


def cmd_generate(args):
    """Handle the 'generate' subcommand."""
    config = load_config(args.config)
    model_path = resolve_model_path(config)
    project_dir = resolve_project_dir(args.project)

    # Resolve paths from project directory
    input_path = str(project_dir / "input" / args.chapter)
    voices_path = str(project_dir / "voices" / "voices.json")
    chapter_stem = Path(args.chapter).stem  # e.g. "ch01"
    output_dir = str(project_dir / "output" / chapter_stem)

    # CLI overrides
    if args.format:
        config.setdefault("output", {})["format"] = args.format
    output_format = config.get("output", {}).get("format", "both")

    from narrator import LegacySegmentsError, synthesize

    try:
        synthesize(
            input_path=input_path,
            voices_path=voices_path,
            output_dir=output_dir,
            model_path=model_path,
            config=config,
            force=args.force,
            output_format=output_format,
            seed=args.seed,
        )
    except LegacySegmentsError as e:
        print(f"Error: {e}")
        sys.exit(1)


def cmd_migrate(args):
    """Handle the 'migrate' subcommand: adopt pre-manifest segments."""
    config = load_config(args.config)
    project_dir = resolve_project_dir(args.project)
    chapter_stem = Path(args.chapter).stem

    from migrate import format_report, migrate_legacy

    try:
        report = migrate_legacy(
            input_path=str(project_dir / "input" / args.chapter),
            voices_path=str(project_dir / "voices" / "voices.json"),
            output_dir=str(project_dir / "output" / chapter_stem),
            config=config,
            model_path=resolve_model_path(config),
            apply=args.apply,
            ignore_mtime=args.ignore_mtime,
        )
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)
    print(format_report(report))


def cmd_mark_paragraphs(args):
    """Handle 'mark-paragraphs': set paragraph_end by aligning to raw text."""
    import json

    project_dir = resolve_project_dir(args.project)
    input_path = project_dir / "input" / args.chapter
    if args.raw:
        raw_path = project_dir / "raw" / args.raw
    else:
        chapter = json.loads(input_path.read_text(encoding="utf-8")).get("chapter", "")
        raw_path = project_dir / "raw" / f"{chapter}.md"
    if not raw_path.is_file():
        print(f"Error: raw file not found: {raw_path} (use --raw <file.md>)")
        sys.exit(1)

    from paragraphs import format_report, mark_paragraphs

    print(f"Raw: {raw_path.name}")
    print(format_report(mark_paragraphs(str(input_path), str(raw_path), apply=args.apply)))


def cmd_seed(args):
    """Handle the 'seed' subcommand."""
    config = load_config(args.config)
    model_path = resolve_model_path(config)
    project_dir = resolve_project_dir(args.project)

    voices_path = str(project_dir / "voices" / "voices.json")
    output_dir = str(project_dir / "voices")

    from seed_generator import generate_candidates, select_seeds, load_model

    roles = args.role if args.role else None

    if args.select:
        select_seeds(voices_path, output_dir, roles=roles)
    else:
        model = load_model(model_path)
        generate_candidates(
            model,
            voices_path=voices_path,
            output_dir=output_dir,
            model_path=model_path,
            num_candidates=args.candidates,
            roles=roles,
        )


def cmd_test(args):
    """Handle the 'test' subcommand."""
    config = load_config(args.config)
    model_path = resolve_model_path(config)

    from narrator import load_model, model_sample_rate

    model = load_model(model_path)

    # Build text prompt
    text = args.text
    if args.voice_desc:
        text = f"({args.voice_desc}){text}"

    kwargs = {
        "text": text,
        "cfg_value": config["generation"]["cfg_value"],
        "inference_timesteps": config["generation"]["inference_timesteps"],
    }
    if args.reference:
        kwargs["reference_wav_path"] = args.reference

    import time
    import soundfile as sf

    print(f"Generating: {text[:60]}...")
    t0 = time.time()
    wav = model.generate(**kwargs)
    elapsed = time.time() - t0

    sample_rate = model_sample_rate(model, config)
    duration = len(wav) / sample_rate

    output_path = args.output or "test.wav"
    sf.write(output_path, wav, sample_rate)
    print(f"Saved: {output_path} ({duration:.1f}s audio, {elapsed:.1f}s gen, RTF={elapsed/duration:.2f})")


# -- Argument parser --

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cli.py",
        description="AI Narrator - VoxCPM2-based multi-character audiobook generator",
    )
    parser.add_argument("--config", default=None, help="Path to config.yaml")

    sub = parser.add_subparsers(dest="command", required=True)

    # -- init --
    p_init = sub.add_parser("init", help="Create a new project from template")
    p_init.add_argument("name", help="Project name (will create projects/<name>/)")
    p_init.set_defaults(func=cmd_init)

    # -- generate --
    p_gen = sub.add_parser("generate", help="Generate audiobook from annotated JSON")
    p_gen.add_argument("-p", "--project", required=True, help="Project name under projects/")
    p_gen.add_argument("-c", "--chapter", required=True, help="Chapter JSON filename (e.g. ch01.json)")
    p_gen.add_argument(
        "-f", "--format",
        choices=["wav", "segments", "both"],
        default=None,
        help="Output format (default: from config.yaml)",
    )
    p_gen.add_argument("--force", action="store_true", help="Force regenerate all segments")
    p_gen.add_argument(
        "--seed", type=int, default=None,
        help="Use this seed for every segment (default: per-segment seed derived from content)",
    )
    p_gen.set_defaults(func=cmd_generate)

    # -- migrate --
    p_mig = sub.add_parser("migrate", help="Adopt segments generated before manifest.json existed")
    p_mig.add_argument("-p", "--project", required=True, help="Project name under projects/")
    p_mig.add_argument("-c", "--chapter", required=True, help="Chapter JSON filename (e.g. ch01.json)")
    p_mig.add_argument("--apply", action="store_true", help="Write manifest.json (default: dry run)")
    p_mig.add_argument(
        "--ignore-mtime", action="store_true",
        help="Adopt files even if they are older than the input JSON",
    )
    p_mig.set_defaults(func=cmd_migrate)

    # -- mark-paragraphs --
    p_par = sub.add_parser("mark-paragraphs", help="Set paragraph_end by aligning input JSON to raw text")
    p_par.add_argument("-p", "--project", required=True, help="Project name under projects/")
    p_par.add_argument("-c", "--chapter", required=True, help="Chapter JSON filename (e.g. ch01.json)")
    p_par.add_argument("--raw", default=None, help="Raw .md filename under raw/ (default: <chapter field>.md)")
    p_par.add_argument("--apply", action="store_true", help="Write paragraph_end into the input JSON (default: dry run)")
    p_par.set_defaults(func=cmd_mark_paragraphs)

    # -- seed --
    p_seed = sub.add_parser("seed", help="Generate or select seed audios for characters")
    p_seed.add_argument("-p", "--project", required=True, help="Project name under projects/")
    p_seed.add_argument("-r", "--role", nargs="+", help="Only process specific role(s) (e.g. -r 角色A 角色B)")
    p_seed.add_argument("-n", "--candidates", type=int, default=3, help="Number of candidates per role (default: 3)")
    p_seed.add_argument("--select", action="store_true", help="Enter interactive selection mode")
    p_seed.set_defaults(func=cmd_seed)

    # -- test --
    p_test = sub.add_parser("test", help="Quick single-sentence TTS test")
    p_test.add_argument("-t", "--text", required=True, help="Text to synthesize")
    p_test.add_argument("-d", "--voice-desc", default=None, help="Voice description, e.g. '年輕女性'")
    p_test.add_argument("-r", "--reference", default=None, help="Reference audio path for cloning")
    p_test.add_argument("-o", "--output", default=None, help="Output file path (default: test.wav)")
    p_test.set_defaults(func=cmd_test)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
