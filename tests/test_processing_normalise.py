"""
Tests for ``processing.normalise_area``.

The area is only the emitted intensity when it is taken along the axis the spectrum is
plotted on, and both of the package's axes are in play: wavelength ascends and photon
energy, converted from it, descends.
"""

import numpy as np
import pytest

from leman import processing

# Unevenly spaced, so a sum over pixels and an integral along x are different numbers.
X       = np.array([0.0, 1.0, 3.0, 4.0, 8.0])
SPECTRA = np.array([[0.0, 1.0], [2.0, 1.0], [2.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
AREAS   = np.array([1.0 + 4.0 + 1.0, 8.0])              # trapezoids, by hand


@pytest.mark.parametrize("direction", [1, -1], ids=["ascending", "descending"])
def test_each_spectrum_is_divided_by_its_area_along_x(direction):
    x, spectra = X[::direction], SPECTRA[::direction]
    result = processing.normalise_area(spectra, x=x)
    assert np.allclose(result, spectra / AREAS)
    # The same spectra laid out with the sweeps along the rows, and one on its own.
    assert np.allclose(processing.normalise_area(spectra.T, x=x, axis=1), result.T)
    assert np.allclose(processing.normalise_area(spectra[:, 0], x=x), result[:, 0])


def test_a_dip_stays_a_dip():
    # The sign that is corrected for is the axis's; the spectrum's own is data, and
    # dividing by a negative area gives an integral of 1 either way round.
    up   = processing.normalise_area(-SPECTRA, x=X)
    down = processing.normalise_area(-SPECTRA[::-1], x=X[::-1])
    assert np.allclose(up, down[::-1])


def test_without_an_axis_the_area_is_the_sum():
    assert np.allclose(processing.normalise_area(SPECTRA), SPECTRA / SPECTRA.sum(axis=0))


@pytest.mark.parametrize("x", [None, X])
def test_a_spectrum_without_a_known_area(x):
    spectra       = SPECTRA.copy()
    spectra[2, 1] = np.nan
    spectra[:, 0] = 0.0
    result = processing.normalise_area(spectra, x=x)
    assert (result[:, 0] == 0.0).all()
    assert np.isnan(result[:, 1]).all()
