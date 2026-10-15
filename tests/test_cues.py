from pathlib import Path
import json

import pytest

from clean_mp3.cues import cue_path, load_cue_document, save_cue_document
from clean_mp3.models import BatchResult, CueDocument, WordCue


def document_for(source: Path, *, duration: float = 3.0) -> CueDocument:
    return CueDocument(
        source_path=str(source.resolve()),
        source_sha256="a" * 64,
        duration=duration,
        model="test-model",
        words=[WordCue("shit", 0.5, 0.8, 0.9, True, False)],
    )


def test_batch_result_exit_code_reflects_per_file_failures(tmp_path: Path):
    result = BatchResult(successes=[tmp_path / "ok.mp3"], failures=[])
    assert result.exit_code == 0

    failed = BatchResult(successes=[], failures=[(tmp_path / "bad.mp3", "decode failed")])
    assert failed.exit_code == 1


def test_cue_paths_are_stable_and_distinct_for_equal_basenames(tmp_path: Path):
    first = tmp_path / "album-a" / "track.mp3"
    second = tmp_path / "album-b" / "track.mp3"
    cues_dir = tmp_path / "cues"

    assert cue_path(first, cues_dir) == cue_path(first, cues_dir)
    assert cue_path(first, cues_dir) != cue_path(second, cues_dir)


def test_cue_document_round_trips_json_and_checks_source_path(tmp_path: Path):
    source = tmp_path / "track.mp3"
    cues_file = cue_path(source, tmp_path / "cues")
    document = document_for(source)

    save_cue_document(document, cues_file)
    loaded = load_cue_document(cues_file, expected_source=source)

    assert loaded == document
    assert cues_file.exists()


@pytest.mark.parametrize(
    ("start", "end", "duration"),
    [(-0.1, 0.2, 1.0), (0.5, 0.4, 1.0), (0.8, 1.1, 1.0)],
)
def test_rejects_invalid_word_intervals(tmp_path: Path, start: float, end: float, duration: float):
    source = tmp_path / "track.mp3"
    invalid = CueDocument(
        source_path=str(source.resolve()),
        source_sha256="a" * 64,
        duration=duration,
        model="test-model",
        words=[WordCue("shit", start, end, 0.9, True, False)],
    )

    with pytest.raises(ValueError, match="interval"):
        save_cue_document(invalid, tmp_path / "invalid.json")


def test_rejects_cue_document_for_different_resolved_source(tmp_path: Path):
    source = tmp_path / "track.mp3"
    other = tmp_path / "other.mp3"
    cues_file = cue_path(source, tmp_path / "cues")
    save_cue_document(document_for(source), cues_file)

    with pytest.raises(ValueError, match="source"):
        load_cue_document(cues_file, expected_source=other)


@pytest.mark.parametrize("field", ["selected", "needs_review"])
def test_rejects_non_boolean_cue_flags(tmp_path: Path, field: str):
    source = tmp_path / "track.mp3"
    cues_file = cue_path(source, tmp_path / "cues")
    save_cue_document(document_for(source), cues_file)
    payload = json.loads(cues_file.read_text(encoding="utf-8"))
    payload["words"][0][field] = "false"
    cues_file.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=f"{field}.*boolean"):
        load_cue_document(cues_file)
