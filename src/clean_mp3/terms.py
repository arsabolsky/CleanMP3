import unicodedata
from importlib.resources import files
from pathlib import Path

from clean_mp3.models import RecognizedWord, WordCue


def normalize_token(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold().strip()
    start = 0
    end = len(normalized)
    while start < end and unicodedata.category(normalized[start])[0] in {"P", "S"}:
        start += 1
    while end > start and unicodedata.category(normalized[end - 1])[0] in {"P", "S"}:
        end -= 1
    return normalized[start:end]


def load_terms(path: Path | None = None) -> set[str]:
    built_in = files("clean_mp3.data").joinpath("explicit_terms.txt").read_text(
        encoding="utf-8"
    )
    entries = built_in.splitlines()
    if path is not None:
        entries.extend(path.read_text(encoding="utf-8").splitlines())
    return {
        normalized
        for entry in entries
        if (normalized := normalize_token(entry.strip())) and not entry.lstrip().startswith("#")
    }


def select_explicit_words(
    words: list[RecognizedWord], terms: set[str]
) -> list[WordCue]:
    normalized_terms = {normalize_token(term) for term in terms}
    cues: list[WordCue] = []
    for word in words:
        confidence = word.confidence
        cues.append(
            WordCue(
                text=word.text,
                start=word.start,
                end=word.end,
                confidence=confidence,
                selected=normalize_token(word.text) in normalized_terms,
                needs_review=word.needs_review or confidence is None or confidence < 0.5,
            )
        )
    return cues
