"""
``fit_scan_peak``'s spectral window — what it selects, and what it refuses.

The window is resolved by the same helper ``pixel_slice`` uses, so a window that
holds no pixel is refused before any fit runs and a bound past the end of the axis
warns rather than being clipped in silence. Two consequences are pinned here
because they are contracts rather than incidentals: the fitted ``x_fit`` is a
**view** into the scan's axis, and a reversed pair of bounds is the same window.

The fixture carries a synthetic Lorentzian rather than the suite's default counts.
The default ``roi1`` is a monotone ramp, so ``argmax`` lands on the last pixel and
nothing converges; every assertion here would then be about a failed fit. A little
deterministic noise is added on purpose — an exact fit gives a vanishing covariance,
and those σ are the WLS weights inside ``extract_dipole_length``.
"""

import itertools
import warnings

import numpy as np
import pytest

from leman import fitting
from leman.loaders import (
    ACSpectralSweep,
    DeviceGeometry,
    StackLayer,
)

from test_loaders import make_spectral_csv

# 40 pixels at 1 nm steps: wide enough that a sub-window still holds ~10 points,
# and the arithmetic stays countable by hand.  780-819 nm is ~1.514-1.590 eV.
N_PX          = 40
WAVELENGTH_NM = 780.0 + np.arange(N_PX)
CENTRES_NM    = np.array([800.0, 800.5, 801.0])      # one small shift per sweep
AMPLITUDES    = np.array([1000.0, 1100.0, 1200.0])
FWHM_NM       = 5.0
PEDESTAL      = 50.0

# A window around the peak, in eV — 1.54-1.56 eV is ~795-805 nm.
WINDOW_EV = (1.54, 1.56)
GATES     = {"top": "V_A", "bottom": "V_B"}


def _lorentzian_sweeps() -> np.ndarray:
    """``(n_pixels, n_sweeps)`` counts: one Lorentzian per sweep point."""
    # (n_pixels, 1) detector axis broadcast against (1, n_sweeps) centres and
    # amplitudes: every sweep sits on the same axis with its own peak.
    half   = 0.5 * FWHM_NM
    prof   = 1.0 / (1.0 + ((WAVELENGTH_NM[:, None] - CENTRES_NM[None, :]) / half) ** 2)
    counts = PEDESTAL + AMPLITUDES[None, :] * prof
    return counts + np.random.default_rng(0).normal(0.0, 5.0, counts.shape)


@pytest.fixture
def scan(tmp_path):
    path = tmp_path / "peak.csv"
    make_spectral_csv(path, roi1=_lorentzian_sweeps(), wavelength=WAVELENGTH_NM)
    return ACSpectralSweep(str(path), spectra_type="PL")


@pytest.fixture
def field_scan(tmp_path):
    """The same spectra with a field axis, for the extract_dipole_length chain."""
    path = tmp_path / "peak_field.csv"
    make_spectral_csv(path, roi1=_lorentzian_sweeps(), wavelength=WAVELENGTH_NM)
    geometry = DeviceGeometry(
        tmdc_stack=[StackLayer("MoSe2"), StackLayer("WSe2")],
        d_hbn_top=50.0, d_hbn_bottom=50.0,
    )
    return ACSpectralSweep(str(path), spectra_type="PL",
                                 geometry=geometry, gates=GATES,
                                 sweep="electric_field")


def _clipping_warnings(records) -> list:
    """The window warnings among *records* — convergence ones can share the list."""
    return [r for r in records if "clipped" in str(r.message)]


# ---------------------------------------------------------------------------
# What the window selects
# ---------------------------------------------------------------------------


def test_a_window_fits_exactly_the_pixels_inside_it(scan):
    results = fitting.fit_scan_peak(scan, x_range=WINDOW_EV)
    inside  = (scan.energy >= WINDOW_EV[0]) & (scan.energy <= WINDOW_EV[1])

    for i, result in enumerate(results):
        assert np.array_equal(result.x_fit, scan.energy[inside])
        # The invariant the mask spelling used to provide: the same numbers as
        # fitting the hand-cut arrays.
        expected = fitting.fit_lorentzian(
            scan.energy[inside],
            scan.best_energy_spectra[inside, i].astype(float),
        )
        assert result.params == pytest.approx(expected.params, rel=1e-12)


def test_no_window_fits_the_whole_axis(scan):
    whole = fitting.fit_scan_peak(scan)
    assert whole[0].x_fit.shape == (scan.n_pixels,)

    spanned = fitting.fit_scan_peak(
        scan, x_range=(scan.energy.min(), scan.energy.max()))
    assert np.array_equal(whole[0].x_fit, spanned[0].x_fit)
    assert whole[0].params == pytest.approx(spanned[0].params, rel=1e-12)


def test_the_window_views_the_axis_rather_than_copying_it(scan):
    # The test that catches a regression to boolean masking, which copies.
    results = fitting.fit_scan_peak(scan, x_range=WINDOW_EV)
    assert np.shares_memory(results[0].x_fit, scan.energy)


def test_a_reversed_pair_is_the_same_window(scan):
    forward  = fitting.fit_scan_peak(scan, x_range=WINDOW_EV)
    backward = fitting.fit_scan_peak(scan, x_range=WINDOW_EV[::-1])
    assert np.array_equal(forward[0].x_fit, backward[0].x_fit)
    assert forward[0].params == pytest.approx(backward[0].params, rel=1e-12)


def test_a_window_is_read_on_the_axis_it_was_given_for(scan):
    window_nm = (795.0, 805.0)
    fitted    = fitting.fit_scan_peak(scan, x_axis="wavelength",
                                      x_range=window_nm)
    inside    = ((scan.wavelength >= window_nm[0])
                 & (scan.wavelength <= window_nm[1]))
    assert np.array_equal(fitted[0].x_fit, scan.wavelength[inside])

    # The same numbers as an energy window are nowhere near the energy axis, so
    # the units are not silently reinterpreted.
    with pytest.raises(ValueError, match="no point of the energy axis"):
        fitting.fit_scan_peak(scan, x_axis="energy", x_range=window_nm)


def test_placeholders_carry_the_window(scan):
    mask    = np.array([True, False, True])
    results = fitting.fit_scan_peak(scan, x_range=WINDOW_EV, sweep_mask=mask)

    assert len(results) == scan.n_sweeps
    skipped = results[1]
    assert not skipped.converged
    n_window = results[0].x_fit.size
    assert skipped.x_fit.size == n_window
    assert skipped.y_fit.size == n_window
    assert skipped.residuals.size == n_window


# ---------------------------------------------------------------------------
# Refusals and the warning
# ---------------------------------------------------------------------------


def test_an_empty_window_is_refused_and_names_the_axis(scan):
    # Previously this reached numpy as `y.max()` on a zero-size array, naming
    # neither x_range nor the axis, on the first sweep of the loop.
    with pytest.raises(ValueError) as excinfo:
        fitting.fit_scan_peak(scan, x_range=(1.0, 1.1))
    message = str(excinfo.value)
    assert "fit_scan_peak()" in message
    assert "no point of the energy axis" in message
    assert "spans" in message


def test_a_window_narrower_than_the_model_is_refused(scan):
    # Non-empty, so the window helper is satisfied; three points cannot carry the
    # four free parameters of a Lorentzian with a constant baseline. curve_fit
    # reports this as a TypeError, which the RuntimeError handler misses.
    with pytest.raises(ValueError) as excinfo:
        fitting.fit_scan_peak(scan, x_range=(scan.energy[0], scan.energy[2]))
    message = str(excinfo.value)
    assert "covers 3 points" in message
    assert "4 free parameters" in message


def test_the_minimum_follows_the_model_not_the_axis(scan):
    # The same three points are enough without the baseline term, which is what
    # makes this the model's minimum rather than a constant.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = fitting.fit_scan_peak(
            scan, x_range=(scan.energy[0], scan.energy[2]), baseline="none")
    assert results[0].x_fit.size == 3


@pytest.mark.parametrize("model", ["voigt", "Lorentzian", "lorentz", None, ["gaussian"]])
def test_a_line_shape_it_does_not_know_is_refused(scan, model):
    # A Gaussian fitted in its place returns a width and an area that look right.
    with pytest.raises(ValueError, match="model=.*lorentzian.*gaussian"):
        fitting.fit_scan_peak(scan, x_range=WINDOW_EV, model=model)
    with pytest.raises(ValueError, match="model=.*lorentzian.*gaussian"):
        fitting.track_peak_energies(scan, method="fit", x_range=WINDOW_EV, model=model)


@pytest.mark.parametrize("model, area", [("lorentzian", fitting.lorentzian_area),
                                         ("gaussian",   fitting.gaussian_area)])
def test_each_line_shape_gets_its_own_area(scan, model, area):
    fits  = fitting.fit_scan_peak(scan, x_range=WINDOW_EV, model=model)
    track = fitting.track_peak_energies(scan, method="fit", x_range=WINDOW_EV, model=model)
    assert track.method == f"{model}+constant"
    assert track.peak_areas == pytest.approx(
        [area(f.params["amplitude"], f.params["fwhm"]) for f in fits])


def test_a_bound_beyond_the_axis_warns_and_still_fits(scan):
    with pytest.warns(UserWarning, match=r"fit_scan_peak\(\): lower bound"):
        results = fitting.fit_scan_peak(scan, x_range=(1.0, 1.56))
    # Clipped to the axis, not refused: the fit ran on what was there.
    assert results[0].x_fit[0] == pytest.approx(scan.energy.min())
    assert results[0].converged


def test_the_window_warning_points_at_the_caller(scan):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fitting.fit_scan_peak(scan, x_range=(1.0, 1.56))
    clipping = _clipping_warnings(caught)
    assert len(clipping) == 1
    assert clipping[0].filename == __file__


def test_the_window_warning_points_at_the_caller_through_the_dipole_chain(field_scan):
    # Two frames deeper than the call above, which is why the depth is an argument
    # of the implementation rather than a constant.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fitting.extract_dipole_length(field_scan, x_range=(1.0, 1.56))
    clipping = _clipping_warnings(caught)
    assert len(clipping) == 1
    assert clipping[0].filename == __file__


# ---------------------------------------------------------------------------
# Fits that fail, and the field they are fitted against
# ---------------------------------------------------------------------------


def _patch_line_shape_fits(monkeypatch, change):
    """
    Let *change(i, popt, pcov)* stand in for the outcome of the i-th line-shape fit.

    The straight-line fits go through the same SciPy call and are left alone.
    """
    real, count = fitting.curve_fit, itertools.count()

    def curve_fit(fn, *args, **kwargs):
        if fn is fitting._linear:
            return real(fn, *args, **kwargs)
        return change(next(count), *real(fn, *args, **kwargs))

    monkeypatch.setattr(fitting, "curve_fit", curve_fit)


def _fail(*sweeps):
    def change(i, popt, pcov):
        if i in sweeps:
            raise RuntimeError("Optimal parameters not found")
        return popt, pcov
    return change


@pytest.mark.filterwarnings("ignore:.*did not converge")
def test_a_failed_fit_leaves_no_values_in_the_track(scan, monkeypatch):
    _patch_line_shape_fits(monkeypatch, _fail(1))
    track = fitting.track_peak_energies(scan, method="fit", x_range=WINDOW_EV)
    assert track.converged.tolist() == [True, False, True]
    for values in (track.peak_energies, track.peak_amplitudes,
                   track.peak_errors, track.peak_areas):
        assert np.isfinite(values).tolist() == [True, False, True]


@pytest.mark.filterwarnings("ignore:.*did not converge")
def test_a_dipole_is_not_made_out_of_failed_fits(field_scan, monkeypatch):
    _patch_line_shape_fits(monkeypatch, _fail(0, 1, 2))
    with pytest.raises(ValueError, match="converged at 0 of the 3"):
        fitting.extract_dipole_length(field_scan, x_range=WINDOW_EV)


@pytest.mark.filterwarnings("ignore:.*did not converge")
def test_the_dipole_reports_which_points_it_used(field_scan, monkeypatch):
    _patch_line_shape_fits(monkeypatch, _fail(1))
    with pytest.warns(UserWarning, match=r"1 of the 3 .* No peak energy: 1 \(") as caught:
        result = fitting.extract_dipole_length(field_scan, x_range=WINDOW_EV)
    # Raised at the caller's line, not inside the package.
    assert [w.filename for w in caught if "left out" in str(w.message)] == [__file__]
    assert result.converged_mask.tolist() == [True, False, True]
    assert "2 of 3 used" in repr(result)


def test_the_area_does_not_take_the_sign_of_the_width(scan, monkeypatch):
    expected = fitting.track_peak_energies(scan, method="fit", x_range=WINDOW_EV).peak_areas

    def flip_width(i, popt, pcov):          # the same curve: only its square is used
        popt = popt.copy()
        popt[2] = -popt[2]
        return popt, pcov

    _patch_line_shape_fits(monkeypatch, flip_width)
    track = fitting.track_peak_energies(scan, method="fit", x_range=WINDOW_EV)
    assert (expected > 0).all()
    assert track.peak_areas == pytest.approx(expected)


def test_a_gate_voltage_sweep_gives_the_dipole_its_field_gives(field_scan):
    by_voltage = ACSpectralSweep(field_scan.path, spectra_type="PL",
                                 geometry=field_scan.geometry, gates=GATES,
                                 sweep="top_voltage")
    expected = fitting.extract_dipole_length(field_scan, x_range=WINDOW_EV)
    result   = fitting.extract_dipole_length(by_voltage, x_range=WINDOW_EV)
    assert result.dipole_length == pytest.approx(expected.dipole_length)
    assert np.array_equal(result.ef, field_scan.ef)


def test_a_dipole_needs_a_field(scan):
    with pytest.raises(ValueError, match="DeviceGeometry"):
        fitting.extract_dipole_length(scan, x_range=WINDOW_EV)


# ---------------------------------------------------------------------------
# A nest: two quantities change, and a line can only be about one
# ---------------------------------------------------------------------------

N_POWER, N_VOLT = 5, 3
POWERS          = np.array([1.0, 2.0, 4.0, 8.0, 16.0])              # µW
EXPONENT        = 1.5
SHIFT_NM        = np.array([0.0, 2.0, 4.0])                         # one per voltage


def _nest(tmp_path, sweep):
    """
    Power run inside gate voltage: 5 powers at each of 3 voltages.

    Along power the height follows P**1.5 and the peak stays put; each voltage step
    doubles the height and moves the peak by 2 nm.
    """
    power  = np.tile(POWERS, N_VOLT)
    height = 200.0 * power ** EXPONENT * np.repeat([1.0, 2.0, 4.0], N_POWER)
    centre = 799.0 + np.repeat(SHIFT_NM, N_POWER)
    # (n_pixels, 1) axis against (1, n_sweeps) peaks, as in _lorentzian_sweeps.
    counts = PEDESTAL + height[None, :] / (
        1.0 + ((WAVELENGTH_NM[:, None] - centre[None, :]) / (0.5 * FWHM_NM)) ** 2)
    path   = tmp_path / "nest.csv"
    make_spectral_csv(
        path, roi1=counts, wavelength=WAVELENGTH_NM,
        params={"V_A": np.repeat([0.0, 0.5, 1.0], N_POWER),
                "V_B": np.repeat([0.0, -0.5, -1.0], N_POWER),
                "Excitation Power": power / 0.303e6})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")               # the axis repeats, by construction
        return ACSpectralSweep(
            str(path), spectra_type="PL", gates=GATES, sweep=sweep,
            fast_sweep="power", slow_sweep="top_voltage",
            geometry=DeviceGeometry(tmdc_stack=[StackLayer("WSe2")],
                                    d_hbn_top=50.0, d_hbn_bottom=50.0))


@pytest.mark.parametrize("extract, sweep", [
    (fitting.extract_amplitude_scaling, "power"),
    (fitting.extract_energy_shift,      "power"),
    (fitting.extract_energy_shift,      None),
    (fitting.extract_dipole_lengths,    "electric_field"),
])
@pytest.mark.parametrize("of", ["scan", "track"])
def test_a_line_across_a_nest_is_refused(tmp_path, extract, sweep, of):
    source = _nest(tmp_path, sweep)
    if of == "track":
        source = fitting.track_peak_energies(source)
    with pytest.raises(ValueError, match="both quantities change"):
        extract(source, index_ranges=[(0, N_POWER * N_VOLT - 1)])


def test_a_dipole_across_a_nest_is_refused(tmp_path):
    with pytest.raises(ValueError, match="both quantities change"):
        fitting.extract_dipole_length(_nest(tmp_path, None))


def test_one_line_of_a_nest_can_be_fitted(tmp_path):
    # Every power at one voltage, once per voltage.
    lines  = [(i * N_POWER, (i + 1) * N_POWER - 1) for i in range(N_VOLT)]
    result = fitting.extract_amplitude_scaling(
        _nest(tmp_path, "power"), index_ranges=lines, track_method="fit")
    assert [s.exponent for s in result.segments] == pytest.approx([EXPONENT] * N_VOLT)

    # And the other way: every voltage at one power, which is every fifth point.
    across = [(i * N_POWER, i * N_POWER) for i in range(N_VOLT)]
    shift  = fitting.extract_energy_shift(
        _nest(tmp_path, "top_voltage"), index_ranges=[across], track_method="fit")
    energy = 1239.84198 / (799.0 + SHIFT_NM)
    assert shift.segments[0].slope == pytest.approx(
        np.polyfit([0.0, 0.5, 1.0], energy, 1)[0], rel=1e-3)


@pytest.mark.parametrize("nested", [True, False])
def test_a_power_law_against_the_point_number_is_refused(tmp_path, scan, nested):
    source = _nest(tmp_path, None) if nested else scan
    with pytest.raises(ValueError, match="point number"):
        fitting.extract_amplitude_scaling(source, index_ranges=[(0, 2)])
