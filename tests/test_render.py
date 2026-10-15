import hashlib
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from clean_mp3.cli import build_parser
from clean_mp3.cues import cue_path, save_cue_document
from clean_mp3.models import CueDocument, WordCue
from clean_mp3.render import render_file, render_many
from clean_mp3.separator import separate_stems


def document(source: Path, *, selected: bool = True) -> CueDocument:
    return CueDocument(
        str(source.resolve()),
        hashlib.sha256(str(source.resolve()).encode()).hexdigest(),
        1.0,
        "test",
        [WordCue("word", 0.2, 0.4, 0.9, selected, False)],
    )


def test_mix_mode_silences_selected_intervals_without_modifying_source(tmp_path, monkeypatch):
    source = tmp_path / "song.mp3"
    source.write_bytes(b"original")
    original_bytes = source.read_bytes()
    samples = np.ones((1000, 2), dtype=np.float32)
    calls = {}

    monkeypatch.setattr("clean_mp3.render.decode_mp3", lambda _source: (samples, 1000))
    monkeypatch.setattr(
        "clean_mp3.render.encode_mp3",
        lambda audio, rate, src, dst: calls.update(audio=audio, rate=rate, src=src, dst=dst),
    )

    output = render_file(source, document(source), tmp_path / "out", mode="mix")

    assert output == tmp_path / "out" / "song.clean.mp3"
    assert calls["rate"] == 1000
    assert np.all(calls["audio"][185:415] == 0)
    assert np.all(calls["audio"][:150] == 1)
    assert source.read_bytes() == original_bytes


def test_vocals_mode_silences_only_vocals_and_recombines_accompaniment(tmp_path, monkeypatch):
    source = tmp_path / "song.mp3"
    source.write_bytes(b"original")
    vocals = np.full((1000, 2), 0.5, dtype=np.float32)
    accompaniment = np.full((1000, 2), 0.2, dtype=np.float32)
    captured = {}

    monkeypatch.setattr(
        "clean_mp3.render.separate_stems", lambda _source: (vocals, accompaniment, 1000)
    )
    monkeypatch.setattr(
        "clean_mp3.render.encode_mp3",
        lambda audio, rate, src, dst: captured.update(audio=audio, rate=rate),
    )

    render_file(source, document(source), tmp_path / "out")

    assert np.allclose(captured["audio"][:150], 0.7)
    assert np.allclose(captured["audio"][185:415], 0.2)
    assert captured["rate"] == 1000


def test_no_selected_cues_copies_unchanged_and_reports_noop(tmp_path, capsys):
    source = tmp_path / "quiet.mp3"
    source.write_bytes(b"unchanged-bytes")
    output = render_file(source, document(source, selected=False), tmp_path / "out")

    assert output.read_bytes() == source.read_bytes()
    assert "No selected cues" in capsys.readouterr().out


def test_render_many_uses_path_tied_cues_and_continues_after_invalid_cue(tmp_path, monkeypatch):
    first = tmp_path / "one" / "same.mp3"
    second = tmp_path / "two" / "same.mp3"
    first.parent.mkdir()
    second.parent.mkdir()
    first.write_bytes(b"one")
    second.write_bytes(b"two")
    cues_dir = tmp_path / "cues"
    save_cue_document(document(first), cue_path(first, cues_dir))
    wrong = document(first)
    save_cue_document(wrong, cue_path(second, cues_dir))
    monkeypatch.setattr("clean_mp3.render.decode_mp3", lambda _source: (np.ones((100, 1)), 100))
    monkeypatch.setattr("clean_mp3.render.encode_mp3", lambda *_args: None)

    result = render_many([first, second], cues_dir, tmp_path / "out", mode="mix")

    assert len(result.successes) == 1
    assert result.successes[0].name.startswith("same-")
    assert result.failures[0][0] == second
    assert "does not match" in result.failures[0][1]
    assert first.read_bytes() == b"one"
    assert second.read_bytes() == b"two"


def test_render_cli_defaults_to_vocals_and_requires_one_cue_source():
    parser = build_parser()
    args = parser.parse_args(
        ["render", "song.mp3", "--cues-dir", "cues", "--output-dir", "out"]
    )
    assert args.mode == "vocals"

    with pytest.raises(SystemExit) as error:
        parser.parse_args(["render", "song.mp3", "--output-dir", "out"])
    assert error.value.code == 2


def test_render_cue_override_rejects_multiple_inputs(tmp_path):
    source = tmp_path / "song.mp3"
    source.write_bytes(b"source")
    cue_file = tmp_path / "one.json"
    save_cue_document(document(source), cue_file)
    other = tmp_path / "other.mp3"
    other.write_bytes(b"other")

    result = render_many([source, other], tmp_path / "cues", tmp_path / "out", cue_override=cue_file)

    assert not result.successes
    assert len(result.failures) == 2


def test_render_rejects_output_directory_containing_input_files(tmp_path):
    source = tmp_path / "song.mp3"
    colliding_source = tmp_path / "song.clean.mp3"
    source.write_bytes(b"source")
    colliding_source.write_bytes(b"must-survive")
    cues_dir = tmp_path / "cues"
    save_cue_document(document(source, selected=False), cue_path(source, cues_dir))
    save_cue_document(
        document(colliding_source, selected=False), cue_path(colliding_source, cues_dir)
    )

    result = render_many([source, colliding_source], cues_dir, tmp_path)

    assert result.exit_code == 1
    assert colliding_source.read_bytes() == b"must-survive"
    assert source.read_bytes() == b"source"
    assert not result.successes
    assert len(result.failures) == 2
    assert all("separate from the source directory" in message for _, message in result.failures)


def test_render_rejects_selected_cue_beyond_decoded_track_duration(tmp_path, monkeypatch):
    source = tmp_path / "song.mp3"
    source.write_bytes(b"source")
    long_document = CueDocument(
        str(source.resolve()),
        hashlib.sha256(str(source.resolve()).encode()).hexdigest(),
        2.0,
        "test",
        [WordCue("late", 1.5, 1.8, 0.9, True, False)],
    )
    monkeypatch.setattr(
        "clean_mp3.render.decode_mp3",
        lambda _source: (np.ones((100, 1), dtype=np.float32), 100),
    )
    monkeypatch.setattr(
        "clean_mp3.render.encode_mp3",
        lambda *_args: pytest.fail("invalid cue must not be rendered"),
    )

    with pytest.raises(ValueError, match="outside decoded audio duration"):
        render_file(source, long_document, tmp_path / "out", mode="mix")


def test_separator_uses_local_demucs_api_and_returns_frames_by_channels(monkeypatch, tmp_path):
    module = ModuleType("demucs_mlx")

    class FakeSeparator:
        samplerate = 44100

        def __init__(self, model):
            assert model == "htdemucs"

        def separate_audio_file(self, source):
            assert source == str(tmp_path / "song.mp3")
            stems = {
                "vocals": np.ones((2, 10), dtype=np.float32),
                "drums": np.full((2, 10), 0.1, dtype=np.float32),
                "bass": np.full((2, 10), 0.2, dtype=np.float32),
                "other": np.full((2, 10), 0.3, dtype=np.float32),
            }
            return np.zeros((2, 10)), stems

    module.Separator = FakeSeparator  # type: ignore[attr-defined]
    monkeypatch.setitem(__import__("sys").modules, "demucs_mlx", module)

    vocals, accompaniment, sample_rate = separate_stems(tmp_path / "song.mp3")

    assert vocals.shape == (10, 2)
    assert np.allclose(vocals, 1.0)
    assert np.allclose(accompaniment, 0.6)
    assert sample_rate == 44100
