from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from clean_mp3.analyze import analyze_file, analyze_many
from clean_mp3.cli import main
from clean_mp3.cues import cue_path, load_cue_document
from clean_mp3.models import BatchResult, RecognizedWord
from clean_mp3.transcriber import transcribe_words


def test_analyze_writes_all_words_and_selects_explicit_terms(tmp_path: Path):
    source = tmp_path / "song.mp3"
    source.write_bytes(b"sample")
    cues_dir = tmp_path / "cues"

    def transcriber(path: Path, model: str):
        assert path == source
        assert model == "test-model"
        return [
            RecognizedWord("hello", 0.0, 0.2, 0.98),
            RecognizedWord("SHIT!", 0.3, 0.6, 0.4),
        ], 1.0

    output = analyze_file(source, cues_dir, {"shit"}, "test-model", transcriber)
    document = load_cue_document(output, expected_source=source)

    assert output == cue_path(source, cues_dir)
    assert [word.text for word in document.words] == ["hello", "SHIT!"]
    assert [word.selected for word in document.words] == [False, True]
    assert document.words[1].confidence == 0.4
    assert document.words[1].needs_review is True


def test_analyze_many_continues_after_one_transcriber_failure(tmp_path: Path):
    first = tmp_path / "first.mp3"
    second = tmp_path / "second.mp3"
    first.write_bytes(b"first")
    second.write_bytes(b"second")

    def transcriber(source: Path, _model: str):
        if source == first:
            raise RuntimeError("model failed")
        return [RecognizedWord("hello", 0.1, 0.3, 0.9)], 0.5

    result = analyze_many(
        [first, second], tmp_path / "cues", {"shit"}, "test-model", transcriber
    )

    assert isinstance(result, BatchResult)
    assert result.successes == [cue_path(second, tmp_path / "cues")]
    assert result.failures == [(first, "model failed")]
    assert result.exit_code == 1


def test_analyze_command_requires_at_least_one_input(capsys: pytest.CaptureFixture[str]):
    with pytest.raises(SystemExit) as error:
        main(["analyze", "--cues-dir", "cues"])

    assert error.value.code == 2
    assert "the following arguments are required: sources" in capsys.readouterr().err


def test_transcriber_requests_english_word_timestamps_and_maps_confidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    source = tmp_path / "song.mp3"
    source.write_bytes(b"sample")
    calls: dict[str, object] = {}
    separation_calls: list[Path] = []
    mlx_whisper = ModuleType("mlx_whisper")

    def separate(path: Path):
        separation_calls.append(path)
        vocals = np.zeros((22_050, 2), dtype=np.float32)
        return vocals, vocals.copy(), 22_050

    def transcribe(path: str, **kwargs: object) -> dict[str, object]:
        calls["path"] = Path(path)
        calls["audio_exists"] = Path(path).is_file()
        calls.update(kwargs)
        return {
            "segments": [
                {
                    "start": 0.1,
                    "end": 0.5,
                    "words": [
                        {"word": " hello", "start": 0.1, "end": 0.5, "probability": 0.87},
                        {"word": "niggas,", "start": 0.5, "end": 0.5, "probability": 0.32},
                    ],
                }
            ]
        }

    mlx_whisper.transcribe = transcribe  # type: ignore[attr-defined]
    monkeypatch.setitem(__import__("sys").modules, "mlx_whisper", mlx_whisper)
    monkeypatch.setattr("clean_mp3.transcriber.separate_stems", separate)

    result, duration = transcribe_words(source, "test-model")

    assert calls["path"].suffix == ".wav"
    assert calls["audio_exists"] is True
    assert separation_calls == [source]
    assert calls["path_or_hf_repo"] == "test-model"
    assert calls["language"] == "en"
    assert calls["word_timestamps"] is True
    assert calls["condition_on_previous_text"] is False
    assert result == [
        RecognizedWord("hello", 0.1, 0.5, 0.87),
        RecognizedWord("niggas,", 0.42, 0.5, 0.32, needs_review=True),
    ]
    assert duration == 0.5

