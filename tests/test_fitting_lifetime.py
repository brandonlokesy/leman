"""
Tests for the IRF-convolved lifetime model in ``fitting``.

The model has to be lined up with the data before any lifetime it returns means
anything: a shift between the two is absorbed into the lifetimes, and the fit still
looks reasonable. So the alignment is tested on its own, against curves worked out
without the package, and then end to end on decays whose lifetime is known.

The kernel is always lopsided here, as a measured one is — a short rise and a long tail.
With equal sides the middle sample is the peak and a misplaced zero cannot show.
"""

import numpy as np
import pytest

from leman import fitting

DT = 0.004                                            # ns, the instrument's bin


def _irf(dt=DT, before=0.3, after=2.0):
    """A response like the measured one: ~44 ps wide, with a tail past the peak."""
    t      = np.arange(-1.0, 4.0, dt)
    counts = 1000.0 * np.exp(-0.5 * (t / 0.019) ** 2)
    counts += np.where(t > 0, 60.0 * np.exp(-t / 0.4), 0.0)
    return fitting.build_irf_kernel(t + 7.0, counts, dt=dt,
                                    window_before=before, window_after=after)


def _measured(t, tau, kernel):
    """
    The decay a detector with *kernel* records, summed delay by delay.

    Written out as the definition — every photon arrives late by the delay of one kernel
    sample — so it shares no indexing with the convolution being tested.
    """
    peak = int(np.argmax(kernel))
    y    = np.zeros_like(t)
    for k, weight in enumerate(kernel):
        delay = (k - peak) * DT
        late  = t - delay
        y    += weight * np.where(late > -DT / 2, np.exp(-np.clip(late, 0, None) / tau), 0.0)
    return y


T = np.arange(-50, 326) * DT                          # -0.2 to 1.3 ns, zero on a sample


@pytest.mark.parametrize("before, after", [(0.3, 2.0), (2.0, 0.3), (0.5, 0.5)])
def test_a_perfect_detector_leaves_the_exponential_alone(before, after):
    # All the weight at zero delay: nothing may move, whatever the kernel's shape.
    kernel = np.zeros(int(round(before / DT)) + int(round(after / DT)) + 1)
    kernel[int(round(before / DT))] = 1.0
    taus = np.array([0.05, 0.5, 5.0])
    X    = fitting._build_lifetime_dictionary(T, taus, kernel)
    expected = np.where(T[:, None] >= 0, np.exp(-np.clip(T, 0, None)[:, None] / taus), 0.0)
    assert np.allclose(X, expected)


@pytest.mark.parametrize("t", [T, T + 100 * DT], ids=["from before the pulse", "from after it"])
@pytest.mark.parametrize("tau", [0.05, 0.5, 5.0])
def test_each_column_is_the_decay_the_detector_records(t, tau):
    # Up to and including both edges of the window, which is where a convolution that
    # stops at the data goes wrong.
    kernel = _irf()
    column = fitting._build_lifetime_dictionary(t, np.array([tau]), kernel)[:, 0]
    y      = _measured(t, tau, kernel)
    assert np.allclose(column, y / y.max(), atol=1e-9)


@pytest.mark.parametrize("tau", [0.1, 0.5, 1.0])
def test_a_known_lifetime_is_recovered(tau):
    kernel = _irf()
    y      = _measured(T, tau, kernel)
    result = fitting.fit_sparse_lifetime(T, y / y.max(), kernel, alpha=1e-5)
    assert result.tau_decay == pytest.approx(tau, rel=0.1)
    assert result.residual_std < 5e-3
