import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

from clean_mp3.models import CueDocument, WordCue

SCHEMA_VERSION = 1
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _path_digest(source: Path) -> str:
    return hashlib.sha256(str(source.resolve()).encode("utf-8")).hexdigest()


def cue_path(source: Path, cues_dir: Path) -> Path:
    return cues_dir / f"{_path_digest(source)}.json"


def _validate_document(document: CueDocument) -> None:
    if not document.source_path:
        raise ValueError("cue document source path is empty")
    if not _SHA256_RE.fullmatch(document.source_sha256):
        raise ValueError("cue document source hash must be a 64-character SHA-256")
    if not math.isfinite(document.duration) or document.duration < 0:
        raise ValueError("cue document duration must be finite and non-negative")

    for cue in document.words:
        if not math.isfinite(cue.start) or not math.isfinite(cue.end):
            raise ValueError("cue interval timestamps must be finite")
        if cue.start < 0 or cue.end <= cue.start or cue.end > document.duration:
            raise ValueError(
                f"invalid cue interval {cue.start:g}..{cue.end:g} for "
                f"duration {document.duration:g}"
            )
        if cue.confidence is not None and (
            not math.isfinite(cue.confidence) or not 0 <= cue.confidence <= 1
        ):
            raise ValueError("cue confidence must be between 0 and 1")


def _document_to_json(document: CueDocument) -> dict[str, Any]:
    _validate_document(document)
    return {
        "schema_version": SCHEMA_VERSION,
        "source_path": document.source_path,
        "source_sha256": document.source_sha256,
        "duration": document.duration,
        "model": document.model,
        "words": [
            {
                "text": cue.text,
                "start": cue.start,
                "end": cue.end,
                "confidence": cue.confidence,
                "selected": cue.selected,
                "needs_review": cue.needs_review,
            }
            for cue in document.words
        ],
    }


def save_cue_document(document: CueDocument, path: Path) -> None:
    payload = json.dumps(_document_to_json(document), ensure_ascii=False, indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8")


def _parse_document(payload: Any) -> CueDocument:
    if not isinstance(payload, dict):
        raise ValueError("cue document must contain a JSON object")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported cue schema version: {payload.get('schema_version')!r}")
    words = payload.get("words")
    if not isinstance(words, list):
        raise ValueError("cue document words must be a JSON array")

    try:
        document = CueDocument(
            source_path=str(payload["source_path"]),
            source_sha256=str(payload["source_sha256"]),
            duration=float(payload["duration"]),
            model=str(payload["model"]),
            words=[
                WordCue(
                    text=str(word["text"]),
                    start=float(word["start"]),
                    end=float(word["end"]),
                    confidence=(
                        None if word.get("confidence") is None else float(word["confidence"])
                    ),
                    selected=bool(word["selected"]),
                    needs_review=bool(word["needs_review"]),
                )
                for word in words
            ],
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid cue document: {exc}") from exc

    _validate_document(document)
    return document


def load_cue_document(path: Path, expected_source: Path | None = None) -> CueDocument:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read cue file {path}: {exc}") from exc
    document = _parse_document(payload)
    if expected_source is not None and document.source_path != str(expected_source.resolve()):
        raise ValueError(
            f"cue source {document.source_path!r} does not match "
            f"input source {str(expected_source.resolve())!r}"
        )
    return document
