"""
Tests for TrimmedImageSequence, the view that trims or reorders an image sequence.
"""

import numpy as np

from leman import plotting


class _FakeImageScan:
    def __init__(self, frames, laser_ref=None):
        self._frames = frames
        self.laser_ref = laser_ref

    @property
    def n_frames(self):
        return len(self._frames)

    def load_frame(self, idx):
        return self._frames[idx]


# ---------------------------------------------------------------------------
# TrimmedImageSequence
# ---------------------------------------------------------------------------


def test_trimmed_image_sequence_subsets_a_contiguous_range():
    base = _FakeImageScan([np.full((2, 2), i) for i in range(5)])
    trimmed = plotting.TrimmedImageSequence(base, range(3))
    assert trimmed.n_frames == 3
    assert [trimmed.load_frame(i)[0, 0] for i in range(3)] == [0, 1, 2]


def test_trimmed_image_sequence_reorders_by_arbitrary_permutation():
    base = _FakeImageScan([np.full((2, 2), i) for i in range(4)])
    reordered = plotting.TrimmedImageSequence(base, [3, 1, 0, 2])
    assert [reordered.load_frame(i)[0, 0] for i in range(4)] == [3, 1, 0, 2]


def test_trimmed_image_sequence_carries_laser_ref_through():
    base = _FakeImageScan([np.zeros((2, 2))], laser_ref="a laser ref")
    trimmed = plotting.TrimmedImageSequence(base, [0])
    assert trimmed.laser_ref == "a laser ref"


def test_trimmed_image_sequence_defaults_laser_ref_to_none_if_absent():
    class _NoLaserRef:
        def load_frame(self, idx):
            return np.zeros((2, 2))
    trimmed = plotting.TrimmedImageSequence(_NoLaserRef(), [0])
    assert trimmed.laser_ref is None


def test_trimmed_image_sequence_carries_the_background_through():
    class _Corrected(_FakeImageScan):
        bg_region = (slice(0, 1), slice(0, 1))

        def load_frame_bg(self, idx):
            return self._frames[idx] - 100

    base    = _Corrected([np.full((2, 2), 100 + i) for i in range(4)])
    trimmed = plotting.TrimmedImageSequence(base, [2, 0])
    assert trimmed.bg_region == base.bg_region
    assert [trimmed.load_frame_bg(i)[0, 0] for i in range(2)] == [2, 0]
    assert [trimmed.load_frame(i)[0, 0] for i in range(2)] == [102, 100]
