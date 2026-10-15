import argparse
from pathlib import Path

from clean_mp3.analyze import analyze_many
from clean_mp3.cues import cue_path
from clean_mp3.models import BatchResult
from clean_mp3.render import render_many
from clean_mp3.terms import load_terms
from clean_mp3.transcriber import DEFAULT_MODEL


def _add_analyze_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("analyze", help="transcribe lyrics and create review cues")
    parser.add_argument("sources", type=Path, nargs="+", help="one or more input MP3 files")
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="recursively find MP3 files inside any source directories",
    )
    parser.add_argument("--cues-dir", type=Path, required=True, help="directory for cue JSON files")
    parser.add_argument("--terms-file", type=Path, help="optional file of extra explicit terms")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="local MLX Whisper model name")


def _add_render_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("render", help="render reviewed clean MP3 edits")
    parser.add_argument("sources", type=Path, nargs="+", help="one or more input MP3 files")
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="recursively find MP3 files inside any source directories",
    )
    cue_source = parser.add_mutually_exclusive_group(required=True)
    cue_source.add_argument("--cues-dir", type=Path, help="directory containing analyzed cue JSON")
    cue_source.add_argument("--cues", type=Path, help="cue JSON for a single input MP3")
    parser.add_argument("--output-dir", type=Path, required=True, help="directory for clean MP3 files")
    parser.add_argument(
        "--mode", choices=("vocals", "mix"), default="vocals",
        help="mute only vocals (default) or mute the full mix",
    )


def _add_clean_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "clean", help="analyze tracks and immediately render clean MP3s"
    )
    parser.add_argument("sources", type=Path, nargs="+", help="one or more input MP3 files")
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="recursively find MP3 files inside any source directories",
    )
    parser.add_argument("--cues-dir", type=Path, required=True, help="directory for cue JSON files")
    parser.add_argument("--output-dir", type=Path, required=True, help="directory for clean MP3 files")
    parser.add_argument("--terms-file", type=Path, help="optional file of extra explicit terms")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="local MLX Whisper model name")
    parser.add_argument(
        "--mode", choices=("vocals", "mix"), default="vocals",
        help="mute only vocals (default) or mute the full mix",
    )


def _expand_sources(sources: list[Path], recursive: bool) -> list[Path]:
    if not recursive:
        return sources

    candidates: list[Path] = []
    for source in sources:
        if source.is_dir():
            matches = sorted(
                path
                for path in source.rglob("*")
                if path.is_file() and path.suffix.casefold() == ".mp3"
            )
            candidates.extend(matches or [source])
        else:
            candidates.append(source)

    unique: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate.expanduser().resolve()).casefold()
        if key not in seen:
            seen.add(key)
            unique.append(candidate)
    return unique


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="clean-mp3")
    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_analyze_parser(subparsers)
    _add_render_parser(subparsers)
    _add_clean_parser(subparsers)
    return parser


def _print_result(result: BatchResult) -> None:
    for path in result.successes:
        print(f"Cues: {path}")
    for source, message in result.failures:
        print(f"Error: {source}: {message}")
    print(f"Analysis complete: {len(result.successes)} succeeded, {len(result.failures)} failed")


def _print_render_result(result: BatchResult) -> None:
    for path in result.successes:
        print(f"Clean MP3: {path}")
    for source, message in result.failures:
        print(f"Error: {source}: {message}")
    print(f"Rendering complete: {len(result.successes)} succeeded, {len(result.failures)} failed")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    sources = _expand_sources(args.sources, args.recursive)
    if args.command == "render":
        cues_dir = args.cues_dir or args.cues.parent
        result = render_many(
            sources,
            cues_dir,
            args.output_dir,
            mode=args.mode,
            cue_override=args.cues,
        )
        _print_render_result(result)
        return result.exit_code
    try:
        terms = load_terms(args.terms_file)
    except OSError as exc:
        parser.error(f"could not read terms file: {exc}")

    analysis_result = analyze_many(sources, args.cues_dir, terms, args.model)
    _print_result(analysis_result)
    if args.command == "analyze":
        return analysis_result.exit_code

    succeeded_cues = {path.resolve() for path in analysis_result.successes}
    render_sources = [
        source
        for source in sources
        if cue_path(source, args.cues_dir).resolve() in succeeded_cues
    ]
    render_result = render_many(
        render_sources,
        args.cues_dir,
        args.output_dir,
        mode=args.mode,
    )
    _print_render_result(render_result)
    return int(bool(analysis_result.failures or render_result.failures))
