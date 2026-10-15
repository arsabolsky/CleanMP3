from pathlib import Path
from typing import Callable

from clean_mp3.cues import cue_path, save_cue_document
from clean_mp3.models import BatchResult, CueDocument, RecognizedWord
from clean_mp3.terms import select_explicit_words
from clean_mp3.transcriber import DEFAULT_MODEL, transcribe_words

WordTranscriber = Callable[[Path, str], tuple[list[RecognizedWord], float]]


def analyze_file(
    source: Path,
    cues_dir: Path,
    terms: set[str],
    model_name: str = DEFAULT_MODEL,
    transcriber: WordTranscriber | None = None,
) -> Path:
    resolved_source = source.resolve()
    if not resolved_source.is_file():
        raise FileNotFoundError(
            f"input MP3 is not a file or does not exist: {resolved_source}"
        )

    run_transcriber = transcriber or transcribe_words
    words, duration = run_transcriber(resolved_source, model_name)
    cues = select_explicit_words(words, terms)
    cue_file = cue_path(resolved_source, cues_dir)
    document = CueDocument(
        source_path=str(resolved_source),
        source_sha256=cue_file.stem,
        duration=duration,
        model=model_name,
        words=cues,
    )
    save_cue_document(document, cue_file)
    return cue_file


def analyze_many(
    sources: list[Path],
    cues_dir: Path,
    terms: set[str],
    model_name: str = DEFAULT_MODEL,
    transcriber: WordTranscriber | None = None,
) -> BatchResult:
    result = BatchResult()
    for index, source in enumerate(sources, start=1):
        print(f"[{index}/{len(sources)}] Analyzing: {source}", flush=True)
        try:
            result.successes.append(
                analyze_file(source, cues_dir, terms, model_name, transcriber)
            )
        except Exception as exc:
            result.failures.append((source, str(exc)))
    return result
