import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf


def _require_tools() -> tuple[str, str]:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError(
            "FFmpeg and ffprobe are required. Install them with `brew install ffmpeg`."
        )
    return ffmpeg, ffprobe


def _run(command: list[str], action: str) -> subprocess.CompletedProcess[str]:
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
    except OSError as exc:
        raise RuntimeError(f"FFmpeg could not {action}: {exc}") from exc
    if result.returncode:
        detail = result.stderr.strip() or "no details from FFmpeg"
        raise RuntimeError(f"FFmpeg could not {action}: {detail}")
    return result


def decode_mp3(source: Path) -> tuple[np.ndarray, int]:
    ffmpeg, _ = _require_tools()
    source = source.expanduser().resolve()
    if not source.is_file():
        raise RuntimeError(f"input audio does not exist: {source}")
    with tempfile.TemporaryDirectory(prefix="clean-mp3-decode-") as temp_dir:
        wav_path = Path(temp_dir) / "decoded.wav"
        _run(
            [
                ffmpeg,
                "-v",
                "error",
                "-y",
                "-i",
                str(source),
                "-map",
                "0:a:0",
                "-c:a",
                "pcm_f32le",
                str(wav_path),
            ],
            f"decode {source}",
        )
        try:
            samples, sample_rate = sf.read(wav_path, dtype="float32", always_2d=True)
        except (OSError, RuntimeError) as exc:
            raise RuntimeError(f"could not read decoded audio for {source}: {exc}") from exc
    return np.asarray(samples, dtype=np.float32), int(sample_rate)


def encode_mp3(
    samples: np.ndarray,
    sample_rate: int,
    source: Path,
    destination: Path,
    bitrate: str = "320k",
) -> None:
    ffmpeg, ffprobe = _require_tools()
    source = source.expanduser().resolve()
    destination = destination.expanduser().resolve()
    if source == destination:
        raise ValueError("output path must not overwrite the source audio")
    if sample_rate <= 0:
        raise ValueError("sample rate must be positive")
    if samples.ndim not in (1, 2) or samples.shape[0] == 0:
        raise ValueError("audio samples must be a non-empty mono or multichannel array")
    destination.parent.mkdir(parents=True, exist_ok=True)

    _run(
        [ffprobe, "-v", "error", "-show_entries", "format=tags", "-of", "json", str(source)],
        f"read metadata from {source}",
    )

    with tempfile.TemporaryDirectory(
        prefix=".clean-mp3-encode-", dir=destination.parent
    ) as temp_dir:
        temp_dir_path = Path(temp_dir)
        wav_path = temp_dir_path / "edited.wav"
        temp_mp3 = temp_dir_path / "encoded.mp3"
        try:
            sf.write(wav_path, np.asarray(samples, dtype=np.float32), sample_rate, subtype="FLOAT")
        except (OSError, RuntimeError) as exc:
            raise RuntimeError(f"could not write temporary audio: {exc}") from exc
        _run(
            [
                ffmpeg,
                "-v",
                "error",
                "-y",
                "-i",
                str(wav_path),
                "-i",
                str(source),
                "-map",
                "0:a:0",
                "-map",
                "1:v?",
                "-map_metadata",
                "1",
                "-c:a",
                "libmp3lame",
                "-b:a",
                bitrate,
                "-c:v",
                "copy",
                "-id3v2_version",
                "3",
                str(temp_mp3),
            ],
            f"encode {destination.name}",
        )
        os.replace(temp_mp3, destination)
