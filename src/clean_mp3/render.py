import hashlib
import shutil
from pathlib import Path
from typing import Callable, Literal

import numpy as np

from clean_mp3.audio_io import decode_mp3, encode_mp3
from clean_mp3.cues import cue_path, load_cue_document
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
        raise FileNotFoundError(f"input MP3 does not exist: {source}")
    if mode not in ("vocals", "mix"):
        raise ValueError(f"unknown render mode {mode!r}; choose 'vocals' or 'mix'")
    if cue_document.source_path != str(source):
        raise ValueError(
            f"cue source {cue_document.source_path!r} does not match input source {str(source)!r}"
        )
    if cue_document.source_sha256 != _source_digest(source):
        raise ValueError("cue source hash does not match input source path")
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
        edited = silence_intervals(
            samples, sample_rate, merge_intervals(selected, len(samples) / sample_rate)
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
        intervals = merge_intervals(selected, len(vocals) / sample_rate)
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
    collision_names: dict[str, int] = {}
    for source in sources:
        collision_names[source.stem.casefold()] = collision_names.get(source.stem.casefold(), 0) + 1

    for source in sources:
        try:
            cue_file = cue_override if cue_override is not None else cue_path(source, cues_dir)
            cue_document = load_cue_document(cue_file, expected_source=source)
            disambiguate = collision_names.get(source.stem.casefold(), 0) > 1
            destination = _output_path(source.resolve(), output_dir, disambiguate)
            result.successes.append(
                _render_to_file(source.resolve(), cue_document, destination, mode, separator)
            )
        except Exception as exc:
            result.failures.append((source, str(exc)))
    return result
