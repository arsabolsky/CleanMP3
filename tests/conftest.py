import numpy as np
import pytest


@pytest.fixture
def stereo_audio() -> np.ndarray:
    """A short deterministic stereo signal for sample-accurate tests."""
    return np.ones((100, 2), dtype=np.float32)
