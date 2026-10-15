from collections.abc import Sequence

import numpy as np

from clean_mp3.models import WordCue


def merge_intervals(
    cues: Sequence[WordCue], duration: float, padding_ms: int = 25
) -> list[tuple[float, float]]:
    """Return padded, clamped, merged intervals for selected cues."""
    padding = max(0, padding_ms) / 1000
    intervals = sorted(
        (max(0.0, cue.start - padding), min(duration, cue.end + padding))
        for cue in cues
        if cue.selected and cue.end > cue.start and cue.end > 0 and cue.start < duration
    )
    merged: list[tuple[float, float]] = []
    for start, end in intervals:
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def silence_intervals(
    samples: np.ndarray,
    sample_rate: int,
    intervals: Sequence[tuple[float, float]],
    fade_ms: int = 10,
) -> np.ndarray:
    """Silence intervals with short linear fades, preserving frame count."""
    if sample_rate <= 0:
        raise ValueError("sample rate must be positive")
    result = np.asarray(samples, dtype=np.float32).copy()
    frame_count = result.shape[0]
    fade_frames = max(0, round(fade_ms * sample_rate / 1000))

    for start, end in intervals:
        first = max(0, min(frame_count, round(start * sample_rate)))
        last = max(0, min(frame_count, round(end * sample_rate)))
        if last <= first:
            continue
        length = last - first
        fade = min(fade_frames, length // 2)
        result[first:last] = 0
        if fade:
            shape = (fade,) + (1,) * (result.ndim - 1)
            ramp_down = np.linspace(1.0, 0.0, fade, endpoint=False, dtype=np.float32).reshape(shape)
            ramp_up = np.linspace(0.0, 1.0, fade, endpoint=False, dtype=np.float32).reshape(shape)
            result[first : first + fade] = samples[first : first + fade] * ramp_down
            result[last - fade : last] = samples[last - fade : last] * ramp_up
    return result
