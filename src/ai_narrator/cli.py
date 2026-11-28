"""`narrator` command-line interface.

Subcommands: init, generate, qa, check-seeds, migrate, mark-paragraphs, seed, test, schema.
Projects live under the configured workspace (default ./workspace).
"""

import argparse
import json
import logging
import shutil
import sys
import time
from importlib import resources
from pathlib import Path
from typing import TypedDict

from .config import Config, load_config

log = logging.getLogger("ai_narrator")


class CLIError(Exception):
    """User-facing error: printed without a traceback, exit code 1."""


def _utf8_streams() -> None:
    """Piped output on Windows defaults to the ANSI code page (e.g. cp932),
    which cannot encode Traditional Chinese. Consoles already use UTF-16."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and not stream.isatty():
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]


def setup_logging(verbose: bool = False) -> None:
    _utf8_streams()
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


# -- Paths --


def project_dir(config: Config, name: str) -> Path:
    path = config.workspace / name
    if not path.is_dir():
        raise CLIError(f"project '{name}' not found at {path} (workspace: {config.workspace})")
    return path


def chapter_files(proj: Path, chapters: list[str] | None, all_chapters: bool) -> list[str]:
    if all_chapters:
        names = sorted(p.name for p in (proj / "input").glob("*.json"))
        if not names:
            raise CLIError(f"no chapter JSON files in {proj / 'input'}")
        return names
    if not chapters:
        raise CLIError("give -c/--chapter or --all")
    return chapters


class ChapterPaths(TypedDict):
    input_path: Path
    voices_path: Path
    output_dir: Path


def chapter_paths(proj: Path, chapter: str) -> ChapterPaths:
    return {
        "input_path": proj / "input" / chapter,
        "voices_path": proj / "voices" / "voices.json",
        "output_dir": proj / "output" / Path(chapter).stem,
    }


# -- Subcommand handlers --


def cmd_init(args, config: Config) -> None:
    target = config.workspace / args.name
    if target.exists():
        raise CLIError(f"project '{args.name}' already exists at {target}")
    template = resources.files("ai_narrator") / "project_template"
    with resources.as_file(template) as tpl:
        shutil.copytree(tpl, target)
    (target / "output").mkdir(exist_ok=True)
    print(f"Created project: {target}")
    print("  raw/      - raw novel text (one .md per chapter)")
    print("  input/    - annotated JSON (one .json per chapter)")
    print("  output/   - generated audio")
    print("  voices/   - character seed audio + voices.json")


def map_to_current(old_entries: list[dict], segments: list[dict]) -> dict[int, int | None]:
    """Map old manifest entries (by 1-based index) to 0-based indices of the current input.

    Matched by (role, text) and occurrence: the k-th old entry with a given
    line maps to the k-th current segment with that line. Lines that were
    edited or deleted map to None. Unchanged input maps every index to itself.
    """
    positions: dict[tuple[str, str], list[int]] = {}
    for i, seg in enumerate(segments):
        positions.setdefault((seg["role"], seg["text"]), []).append(i)
    seen: dict[tuple[str, str], int] = {}
    mapping: dict[int, int | None] = {}
    for e in old_entries:
        line = (e["role"], e["text"])
        k = seen.get(line, 0)
        seen[line] = k + 1
        found = positions.get(line, [])
        mapping[e["index"]] = found[k] if k < len(found) else None
    return mapping


def regenerate_indices(args, config: Config, output_dir: Path, input_path: Path) -> set[int]:
    """0-based indices of the current input from --regenerate (1-based numbers
    of the current input) and --regenerate-worst K (worst by manifest metrics,
    mapped onto the current input by content, so edits since the last run
    cannot redirect the regeneration to the wrong line)."""
    from . import manifest as mf
    from .qa import badness
    from .schemas import load_input

    segments = load_input(input_path)["segments"]
    picked = set()
    for n in args.regenerate or []:
        if not 1 <= n <= len(segments):
            raise CLIError(f"--regenerate {n}: the chapter has {len(segments)} segments")
        picked.add(n - 1)
    if args.regenerate_worst:
        man = mf.load_manifest(output_dir)
        entries = (man or {}).get("segments", [])
        scored = [e for e in entries if e.get("status") == "ok" and e.get("metrics")]
        if not scored:
            raise CLIError(
                f"--regenerate-worst needs QA metrics in {output_dir / mf.MANIFEST_NAME}; "
                "run `narrator qa ... --update-manifest` or generate with QA first"
            )
        mapping = map_to_current(entries, segments)
        worst = sorted(scored, key=lambda e: badness(e["metrics"], config.qa.thresholds), reverse=True)
        for e in worst[: args.regenerate_worst]:
            cur = mapping.get(e["index"])
            if cur is None:
                log.warning("Worst segment #%03d is no longer in the input (edited or deleted); skipped", e["index"])
            else:
                if cur != e["index"] - 1:
                    log.info("Worst segment #%03d is now #%03d (input changed)", e["index"], cur + 1)
                picked.add(cur)
    return picked


def make_evaluator(config: Config):
    from .qa import Evaluator

    return Evaluator(config.qa)


def cmd_generate(args, config: Config) -> None:
    from . import pipeline

    proj = project_dir(config, args.project)
    chapters = chapter_files(proj, args.chapter, args.all)
    for ch in chapters:
        if not (proj / "input" / ch).is_file():
            raise CLIError(f"chapter not found: {proj / 'input' / ch}")
    selective = bool(args.regenerate or args.regenerate_worst)
    if selective and len(chapters) != 1:
        raise CLIError("--regenerate / --regenerate-worst work on exactly one chapter")
    regen = {}
    for ch in chapters:
        paths = chapter_paths(proj, ch)
        regen[ch] = regenerate_indices(args, config, paths["output_dir"], paths["input_path"]) if selective else set()
    if selective:
        log.info("Regenerating segment(s): %s", ", ".join(f"#{i + 1:03d}" for i in sorted(regen[chapters[0]])))
    use_qa = config.qa.enabled if args.qa is None else args.qa

    if args.dry_run:
        for ch in chapters:
            print(f"== {ch} ==")
            try:
                p = pipeline.preview(
                    **chapter_paths(proj, ch), config=config, force=args.force, seed=args.seed, regenerate=regen[ch]
                )
            except pipeline.LegacySegmentsError as e:
                raise CLIError(str(e)) from None
            print(pipeline.format_preview(p))
        return

    from .model import load_model

    model = load_model(str(config.model.path), config.model.load_denoiser)  # loaded once for all chapters
    evaluator = make_evaluator(config) if use_qa else None  # QA models load lazily, on CPU by default
    summary = []
    for ch in chapters:
        log.info("== Chapter %s ==", ch)
        try:
            manifest = pipeline.synthesize(
                **chapter_paths(proj, ch),
                config=config,
                model=model,
                force=args.force,
                output_format=args.format,
                seed=args.seed,
                regenerate=regen[ch],
                qa=evaluator,
            )
        except pipeline.LegacySegmentsError as e:
            raise CLIError(str(e)) from None
        failed = [e["index"] for e in manifest["segments"] if e["status"] == "failed"]
        summary.append((ch, len(manifest["segments"]), failed))

    if len(summary) > 1:
        log.info("== Batch summary ==")
        for ch, n, failed in summary:
            log.info("  %s: %d segments, %d failed%s", ch, n, len(failed), f" {failed}" if failed else "")


def cmd_migrate(args, config: Config) -> None:
    from .migrate import format_report, migrate_legacy

    proj = project_dir(config, args.project)
    try:
        report = migrate_legacy(
            **chapter_paths(proj, args.chapter), config=config, apply=args.apply, ignore_mtime=args.ignore_mtime
        )
    except ValueError as e:
        raise CLIError(str(e)) from None
    print(format_report(report))


def cmd_mark_paragraphs(args, config: Config) -> None:
    from .paragraphs import format_report, mark_paragraphs

    proj = project_dir(config, args.project)
    input_path = proj / "input" / args.chapter
    if args.raw:
        raw_path = proj / "raw" / args.raw
    else:
        chapter = json.loads(input_path.read_text(encoding="utf-8")).get("chapter", "")
        raw_path = proj / "raw" / f"{chapter}.md"
    if not raw_path.is_file():
        raise CLIError(f"raw file not found: {raw_path} (use --raw <file.md>)")
    print(f"Raw: {raw_path.name}")
    print(format_report(mark_paragraphs(str(input_path), str(raw_path), apply=args.apply)))


def cmd_seed(args, config: Config) -> None:
    from .seeds import generate_candidates, select_seeds

    proj = project_dir(config, args.project)
    voices_path = proj / "voices" / "voices.json"
    if args.select:
        select_seeds(voices_path, proj / "voices", roles=args.role)
        return
    from .model import load_model

    model = load_model(str(config.model.path), config.model.load_denoiser)
    generate_candidates(
        model, voices_path, proj / "voices", config, num_candidates=args.candidates, roles=args.role, seed=args.seed
    )


def cmd_test(args, config: Config) -> None:
    from .audio_io import write_audio
    from .model import load_model, model_sample_rate

    model = load_model(str(config.model.path), config.model.load_denoiser)
    from .textnorm import to_model_script

    text = to_model_script(
        f"({args.voice_desc}){args.text}" if args.voice_desc else args.text, config.generation.text_script
    )
    kwargs = {
        "text": text,
        "cfg_value": config.generation.cfg_value,
        "inference_timesteps": config.generation.inference_timesteps,
    }
    if args.reference:
        kwargs["reference_wav_path"] = args.reference

    print(f"Generating: {text[:60]}...")
    t0 = time.time()
    wav = model.generate(**kwargs)
    elapsed = time.time() - t0
    sample_rate = model_sample_rate(model, config.output.sample_rate)
    duration = len(wav) / sample_rate
    output_path = args.output or "test.wav"
    write_audio(output_path, wav, sample_rate)
    print(f"Saved: {output_path} ({duration:.1f}s audio, {elapsed:.1f}s gen, RTF={elapsed / duration:.2f})")


def cmd_qa(args, config: Config) -> None:
    from .qa.runner import evaluate_chapter

    proj = project_dir(config, args.project)
    for ch in chapter_files(proj, args.chapter, args.all):
        paths = chapter_paths(proj, ch)
        try:
            res = evaluate_chapter(
                **paths,
                config=config,
                evaluator=make_evaluator(config),
                update_manifest=args.update_manifest,
                reuse_metrics=args.reuse_metrics,
            )
        except ValueError as e:
            raise CLIError(str(e)) from None
        t = res["timing"]
        print(f"== {ch} ==")
        print(f"評估 {t['evaluated']} 段：{t['qa_time_s']:.1f} s（模型載入 {t['load_time_s']:.1f} s）")
        print(f"報告：{res['report_path']}")
        print(f"CSV ：{res['csv_path']}")
        print("manifest 已更新 metrics" if args.update_manifest else "manifest 未修改（加 --update-manifest 寫入）")


def cmd_check_seeds(args, config: Config) -> None:
    from .qa.runner import check_seeds, format_seed_check

    proj = project_dir(config, args.project)
    print(format_seed_check(check_seeds(proj / "voices" / "voices.json", make_evaluator(config))))


def cmd_schema(args, config: Config) -> None:
    from .schemas import write_json_schemas

    for p in write_json_schemas(args.output):
        print(f"Wrote {p}")


# -- Argument parser --


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="narrator",
        description="AI Narrator - VoxCPM2-based multi-character audiobook generator",
    )
    parser.add_argument("--config", default=None, help="Path to config.yaml (default: ./config.yaml if present)")
    parser.add_argument("--workspace", default=None, help="Override the workspace directory from config")
    parser.add_argument("-v", "--verbose", action="store_true", help="Debug logging")

    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Create a new project from the template")
    p_init.add_argument("name", help="Project name (creates <workspace>/<name>/)")
    p_init.set_defaults(func=cmd_init)

    p_gen = sub.add_parser("generate", help="Generate audiobook chapter(s) from annotated JSON")
    p_gen.add_argument("-p", "--project", required=True, help="Project name in the workspace")
    chap = p_gen.add_mutually_exclusive_group(required=True)
    chap.add_argument("-c", "--chapter", nargs="+", help="Chapter JSON file name(s), e.g. ch01.json ch02.json")
    chap.add_argument("--all", action="store_true", help="Every input/*.json of the project, in name order")
    p_gen.add_argument(
        "-f", "--format", choices=["wav", "segments", "both"], default=None, help="Output format (default: from config)"
    )
    p_gen.add_argument("--force", action="store_true", help="Force regenerate all segments")
    p_gen.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Use this seed for every segment (default: per-segment seed derived from content)",
    )
    qa_group = p_gen.add_mutually_exclusive_group()
    qa_group.add_argument(
        "--qa", dest="qa", action="store_true", default=None, help="Run QA (default: config qa.enabled)"
    )
    qa_group.add_argument("--no-qa", dest="qa", action="store_false", help="Disable QA even if enabled in config")
    p_gen.add_argument(
        "--regenerate",
        type=int,
        nargs="+",
        metavar="N",
        help="Regenerate these segments (1-based numbers) with a new seed; others untouched",
    )
    p_gen.add_argument(
        "--regenerate-worst",
        type=int,
        metavar="K",
        help="Regenerate the K worst segments by QA metrics in the manifest",
    )
    p_gen.add_argument(
        "--dry-run", action="store_true", help="Show what would be reused / generated without loading the model"
    )
    p_gen.set_defaults(func=cmd_generate)

    p_mig = sub.add_parser("migrate", help="Adopt segments generated before manifest.json existed")
    p_mig.add_argument("-p", "--project", required=True, help="Project name in the workspace")
    p_mig.add_argument("-c", "--chapter", required=True, help="Chapter JSON file name (e.g. ch01.json)")
    p_mig.add_argument("--apply", action="store_true", help="Write manifest.json (default: dry run)")
    p_mig.add_argument(
        "--ignore-mtime", action="store_true", help="Adopt files even if they are older than the input JSON"
    )
    p_mig.set_defaults(func=cmd_migrate)

    p_par = sub.add_parser("mark-paragraphs", help="Set paragraph_end by aligning input JSON to raw text")
    p_par.add_argument("-p", "--project", required=True, help="Project name in the workspace")
    p_par.add_argument("-c", "--chapter", required=True, help="Chapter JSON file name (e.g. ch01.json)")
    p_par.add_argument("--raw", default=None, help="Raw .md file name under raw/ (default: <chapter field>.md)")
    p_par.add_argument(
        "--apply", action="store_true", help="Write paragraph_end into the input JSON (default: dry run)"
    )
    p_par.set_defaults(func=cmd_mark_paragraphs)

    p_seed = sub.add_parser("seed", help="Generate or select seed audios for characters")
    p_seed.add_argument("-p", "--project", required=True, help="Project name in the workspace")
    p_seed.add_argument("-r", "--role", nargs="+", help="Only process specific role(s) (e.g. -r 角色A 角色B)")
    p_seed.add_argument(
        "-n", "--candidates", type=int, default=None, help="Candidates per role (default: seed.candidates in config, 3)"
    )
    p_seed.add_argument("--select", action="store_true", help="Enter interactive selection mode")
    p_seed.add_argument(
        "--seed", type=int, default=None, help="Make candidates reproducible: candidate i uses seed N+i"
    )
    p_seed.set_defaults(func=cmd_seed)

    p_test = sub.add_parser("test", help="Quick single-sentence TTS test")
    p_test.add_argument("-t", "--text", required=True, help="Text to synthesize")
    p_test.add_argument("-d", "--voice-desc", default=None, help="Voice description, e.g. '年輕女性'")
    p_test.add_argument("-r", "--reference", default=None, help="Reference audio path for cloning")
    p_test.add_argument("-o", "--output", default=None, help="Output file path (default: test.wav)")
    p_test.set_defaults(func=cmd_test)

    p_qa = sub.add_parser("qa", help="Score generated segments (CER, speaker similarity, signal checks)")
    p_qa.add_argument("-p", "--project", required=True, help="Project name in the workspace")
    qa_chap = p_qa.add_mutually_exclusive_group(required=True)
    qa_chap.add_argument("-c", "--chapter", nargs="+", help="Chapter JSON file name(s)")
    qa_chap.add_argument("--all", action="store_true", help="Every input/*.json of the project")
    p_qa.add_argument("--update-manifest", action="store_true", help="Write metrics into manifest.json")
    p_qa.add_argument("--reuse-metrics", action="store_true", help="Keep metrics already in the manifest")
    p_qa.set_defaults(func=cmd_qa)

    p_cs = sub.add_parser("check-seeds", help="Transcribe seed audio and compare with prompt_text")
    p_cs.add_argument("-p", "--project", required=True, help="Project name in the workspace")
    p_cs.set_defaults(func=cmd_check_seeds)

    p_schema = sub.add_parser("schema", help="Export JSON Schemas of config / chapter / voices files")
    p_schema.add_argument("-o", "--output", default="docs/schemas", help="Output directory (default: docs/schemas)")
    p_schema.set_defaults(func=cmd_schema)

    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    setup_logging(args.verbose)
    try:
        config = load_config(args.config)
        if args.workspace:
            config = config.model_copy(update={"workspace": Path(args.workspace).resolve()})
        args.func(args, config)
    except (CLIError, FileNotFoundError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except ValueError as e:  # config / input validation
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
