from pathlib import Path

import numpy as np


def separate_stems(source: Path) -> tuple[np.ndarray, np.ndarray, int]:
    """Separate vocals and accompaniment with the local Demucs MLX model."""
    try:
        from demucs_mlx import Separator
    except ImportError as exc:
        raise RuntimeError(
            "Demucs MLX is unavailable. Install the project dependencies with `uv sync --dev`."
        ) from exc

    try:
        separator = Separator(model="htdemucs")
        _, stems = separator.separate_audio_file(str(source))
        vocal = np.asarray(stems["vocals"], dtype=np.float32).T
        accompaniment = sum(
            np.asarray(stems[name], dtype=np.float32).T
            for name in ("drums", "bass", "other")
        )
        sample_rate = int(separator.samplerate)
    except Exception as exc:
        raise RuntimeError(f"local vocal separation failed for {source}: {exc}") from exc
    if vocal.shape != accompaniment.shape:
        raise RuntimeError(
            f"Demucs returned mismatched vocal and accompaniment shapes: "
            f"{vocal.shape} vs {accompaniment.shape}"
        )
    return vocal, accompaniment, sample_rate
