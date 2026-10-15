import numpy as np
import pytest

from clean_mp3.edit import merge_intervals, silence_intervals
from clean_mp3.models import WordCue


def cue(start: float, end: float, selected: bool = True) -> WordCue:
    return WordCue("word", start, end, 0.9, selected, False)


def test_merge_intervals_clamps_pads_and_merges_overlaps():
    intervals = merge_intervals(
        [cue(0.01, 0.10), cue(0.09, 0.18), cue(0.95, 1.0), cue(0.4, 0.5, False)],
        duration=1.0,
        padding_ms=25,
    )

    assert len(intervals) == 2
    assert intervals[0] == pytest.approx((0.0, 0.205))
    assert intervals[1] == pytest.approx((0.925, 1.0))


def test_silence_keeps_frame_count_fades_and_leaves_other_samples_unchanged():
    samples = np.ones((100, 2), dtype=np.float32)
    edited = silence_intervals(samples, sample_rate=100, intervals=[(0.2, 0.6)], fade_ms=10)

    assert edited.shape == samples.shape
    assert np.all(samples == 1)  # input is not mutated
    assert np.all(edited[30:50] == 0)
    assert np.all(edited[80:] == 1)
    assert np.all(np.diff(edited[20:30, 0]) <= 0)
    assert np.all(np.diff(edited[50:60, 0]) >= 0)
    assert edited[0, 0] == 1


def test_silence_clamps_intervals_to_track_bounds():
    samples = np.ones((20, 1), dtype=np.float32)
    edited = silence_intervals(samples, 10, [(-2.0, 0.5), (1.5, 5.0)])

    assert edited.shape == samples.shape
    assert np.all(edited[:5] == 0)
    assert np.all(edited[15:] == 0)
