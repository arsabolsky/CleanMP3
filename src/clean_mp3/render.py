import hashlib
import shutil
from pathlib import Path
from typing import Callable, Literal

import numpy as np

from clean_mp3.audio_io import decode_mp3, encode_mp3
from clean_mp3.cues import cue_path, load_cue_document, validate_cue_document
from clean_mp3.edit import merge_intervals, silence_intervals
from clean_mp3.models import BatchResult, CueDocument
from clean_mp3.separator import separate_stems

RenderMode = Literal["vocals", "mix"]
StemSeparator = Callable[[Path], tuple[np.ndarray, np.ndarray, int]]


def _source_digest(source: Path) -> str:
    return hashlib.sha256(str(source.resolve()).encode("utf-8")).hexdigest()


def _output_path(source: Path, output_dir: Path, disambiguate: bool = False) -> Path:
    suffix = f"-{_source_digest(source)[:8]}" if disambiguate else ""
    return output_dir / f"{source.stem}{suffix}.clean.mp3"


def _plan_output_paths(sources: list[Path], output_dir: Path) -> dict[Path, Path]:
    resolved_sources = [source.expanduser().resolve() for source in sources]
    protected = {str(source).casefold() for source in resolved_sources}
    counts: dict[str, int] = {}
    for source in resolved_sources:
        counts[source.stem.casefold()] = counts.get(source.stem.casefold(), 0) + 1

    destinations: dict[Path, Path] = {}
    claimed: dict[str, Path] = {}
    for source in resolved_sources:
        if source in destinations:
            continue
        disambiguate = counts[source.stem.casefold()] > 1
        destination = _output_path(source, output_dir, disambiguate)
        key = str(destination.resolve()).casefold()
        if key in protected or (key in claimed and claimed[key] != source):
            path_hash = _source_digest(source)
            destination = output_dir / f"{source.stem}-{path_hash}.clean.mp3"
            key = str(destination.resolve()).casefold()
            suffix = 1
            while key in protected or (key in claimed and claimed[key] != source):
                destination = output_dir / f"{source.stem}-{path_hash}-{suffix}.clean.mp3"
                key = str(destination.resolve()).casefold()
                suffix += 1
        destinations[source] = destination
        claimed[key] = source
    return destinations


def _validate_selected_cues(cues, duration: float) -> None:
    tolerance = 0.1  # MP3 padding and decoder delay can differ by a few milliseconds.
    for cue in cues:
        if cue.start >= duration or cue.end > duration + tolerance:
            raise ValueError(
                f"selected cue interval {cue.start:g}..{cue.end:g} is outside decoded "
                f"audio duration {duration:g}s"
            )


def render_file(
    source: Path,
    cue_document: CueDocument,
    output_dir: Path,
    mode: RenderMode = "vocals",
    separator: StemSeparator | None = None,
) -> Path:
    source = source.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = _output_path(source, output_dir)
    return _render_to_file(source, cue_document, destination, mode, separator)


def _render_to_file(
    source: Path,
    cue_document: CueDocument,
    destination: Path,
    mode: RenderMode,
    separator: StemSeparator | None,
) -> Path:
    if not source.is_file():
        raise FileNotFoundError(f"input MP3 is not a file or does not exist: {source}")
    if mode not in ("vocals", "mix"):
        raise ValueError(f"unknown render mode {mode!r}; choose 'vocals' or 'mix'")
    if cue_document.source_path != str(source):
        raise ValueError(
            f"cue source {cue_document.source_path!r} does not match input source {str(source)!r}"
        )
    if cue_document.source_sha256 != _source_digest(source):
        raise ValueError("cue source hash does not match input source path")
    validate_cue_document(cue_document)
    if destination.parent.resolve() == source.parent.resolve():
        raise ValueError("output directory must be separate from the source directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.resolve() == source:
        raise ValueError("output path must not overwrite source audio")

    selected = [cue for cue in cue_document.words if cue.selected]
    if not selected:
        shutil.copy2(source, destination)
        print(f"No selected cues for {source.name}; copied unchanged to {destination}")
        return destination
    if mode == "mix":
        samples, sample_rate = decode_mp3(source)
        if sample_rate <= 0:
            raise ValueError("audio decoder returned an invalid sample rate")
        duration = len(samples) / sample_rate
        _validate_selected_cues(selected, duration)
        edited = silence_intervals(
            samples, sample_rate, merge_intervals(selected, duration)
        )
    else:
        run_separator = separator or separate_stems
        vocals, accompaniment, sample_rate = run_separator(source)
        vocals = np.asarray(vocals, dtype=np.float32)
        accompaniment = np.asarray(accompaniment, dtype=np.float32)
        if vocals.shape != accompaniment.shape:
            raise ValueError(
                f"vocal and accompaniment shapes differ: {vocals.shape} vs {accompaniment.shape}"
            )
        if sample_rate <= 0:
            raise ValueError("separator returned an invalid sample rate")
        duration = len(vocals) / sample_rate
        _validate_selected_cues(selected, duration)
        intervals = merge_intervals(selected, duration)
        edited = silence_intervals(vocals, sample_rate, intervals) + accompaniment
    encode_mp3(edited, sample_rate, source, destination)
    return destination


def render_many(
    sources: list[Path],
    cues_dir: Path,
    output_dir: Path,
    mode: RenderMode = "vocals",
    cue_override: Path | None = None,
    separator: StemSeparator | None = None,
) -> BatchResult:
    result = BatchResult()
    if cue_override is not None and len(sources) != 1:
        return BatchResult(
            failures=[(source, "--cues can only be used with exactly one input MP3") for source in sources]
        )
    destination_paths = _plan_output_paths(sources, output_dir)

    for index, source in enumerate(sources, start=1):
        print(f"[{index}/{len(sources)}] Rendering: {source}", flush=True)
        try:
            if not source.is_file():
                raise FileNotFoundError(
                    f"input MP3 is not a file or does not exist: {source}"
                )
            cue_file = cue_override if cue_override is not None else cue_path(source, cues_dir)
            cue_document = load_cue_document(cue_file, expected_source=source)
            destination = destination_paths[source.expanduser().resolve()]
            result.successes.append(
                _render_to_file(source.resolve(), cue_document, destination, mode, separator)
            )
        except Exception as exc:
            result.failures.append((source, str(exc)))
    return result
