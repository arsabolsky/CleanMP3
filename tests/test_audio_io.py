from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from clean_mp3.audio_io import decode_mp3, encode_mp3


def test_decode_uses_ffmpeg_to_create_float_audio(tmp_path: Path):
    source = tmp_path / "source.mp3"
    source.write_bytes(b"source")
    expected = np.zeros((12, 2), dtype=np.float32)

    def run(args, **kwargs):
        output = Path(args[-1])
        import soundfile

        soundfile.write(output, expected, 44100, subtype="FLOAT")
        return type("Result", (), {"returncode": 0, "stderr": ""})()

    with patch("clean_mp3.audio_io.subprocess.run", side_effect=run):
        samples, sample_rate = decode_mp3(source)

    assert sample_rate == 44100
    assert samples.dtype == np.float32
    np.testing.assert_allclose(samples, expected)


def test_encode_maps_source_metadata_and_commits_output_atomically(tmp_path: Path):
    source = tmp_path / "source.mp3"
    destination = tmp_path / "out.mp3"
    source.write_bytes(b"source")
    commands: list[list[str]] = []

    def run(args, **kwargs):
        args = list(args)
        commands.append(args)
        if Path(args[0]).name == "ffprobe":
            return type(
                "Result",
                (),
                {"returncode": 0, "stdout": '{"format":{"tags":{"title":"Song"}}}', "stderr": ""},
            )()
        Path(args[-1]).write_bytes(b"encoded")
        return type("Result", (), {"returncode": 0, "stderr": ""})()

    with patch("clean_mp3.audio_io.subprocess.run", side_effect=run):
        encode_mp3(np.zeros((10, 2), dtype=np.float32), 44100, source, destination)

    assert destination.read_bytes() == b"encoded"
    ffmpeg = next(command for command in commands if Path(command[0]).name == "ffmpeg")
    assert "-map_metadata" in ffmpeg
    assert str(source) in ffmpeg
    assert ffmpeg[-1] != str(destination)  # temporary output is renamed after success
    assert Path(ffmpeg[-1]).parent.parent == destination.parent


def test_missing_ffmpeg_has_actionable_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("clean_mp3.audio_io.shutil.which", lambda _name: None)

    with pytest.raises(RuntimeError, match="FFmpeg.*install"):
        decode_mp3(tmp_path / "song.mp3")


def test_encode_ffmpeg_failure_does_not_leave_destination(tmp_path: Path):
    source = tmp_path / "source.mp3"
    destination = tmp_path / "out.mp3"
    source.write_bytes(b"source")

    def run(args, **kwargs):
        if Path(args[0]).name == "ffprobe":
            return type("Result", (), {"returncode": 0, "stdout": "{}", "stderr": ""})()
        return type("Result", (), {"returncode": 1, "stderr": "encode failed"})()

    with patch("clean_mp3.audio_io.subprocess.run", side_effect=run):
        with pytest.raises(RuntimeError, match="FFmpeg.*encode failed"):
            encode_mp3(np.zeros((10, 2), dtype=np.float32), 44100, source, destination)

    assert not destination.exists()
