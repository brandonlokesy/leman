# tests/test_multi_dipole.py
"""Tests for multi-dipole peak tracking and extraction."""

import warnings
from dataclasses import dataclass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from leman import plotting
from leman.fitting import (
    AmplitudeScalingResult,
    AmplitudeScalingSegment,
    DipoleResult,
    EnergyShiftResult,
    EnergyShiftSegment,
    MultiDipoleResult,
    PeakTrack,
    _dipole_bootstrap,
    _dipole_wls,
    _resolve_sweep_ranges,
    extract_amplitude_scaling,
    extract_dipole_lengths,
    extract_energy_shift,
    gaussian,
    gaussian_area,
    lorentzian,
    lorentzian_area,
    track_multi_peak_energies,
    voigt_approx,
    voigt_area,
    track_peak_energies,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _lorentzian(x, amp, center, fwhm):
    gamma = fwhm / 2
    return amp * gamma**2 / ((x - center)**2 + gamma**2)


@dataclass
class _MockScan:
    """Lightweight scan stand-in for testing peak tracking."""
    energy              : np.ndarray
    best_energy_spectra : np.ndarray
    ef                  : np.ndarray

    @property
    def n_sweeps(self):
        return self.best_energy_spectra.shape[1]

    @property
    def sweep_axis(self):
        if self.ef is not None:
            return self.ef
        return np.arange(self.n_sweeps, dtype=float)

    @property
    def sweep_label(self):
        return r"$E_F$" if self.ef is not None else "Sweep index"

    @property
    def sweep_unit(self):
        return "mV/nm" if self.ef is not None else ""


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_piecewise_scan(
    n_pixels=200,
    n_sweeps=60,
    energy_range=(1.40, 1.60),
    ef_range=(-30.0, 30.0),
    amp=100.0,
    fwhm=0.01,
):
    """
    Build a mock scan with 3 piecewise-linear Stark-shift regimes.

    Segment A : ef in [-30, -5)  slope = -3.0e-4 eV/(mV/nm)  d = 0.30 nm
    Segment B : ef in [-5, +5]   slope = -6.5e-4 eV/(mV/nm)  d = 0.65 nm
    Segment C : ef in (+5, +30]  slope = -3.0e-4 eV/(mV/nm)  d = 0.30 nm

    Intercept chosen so the peak is centred around 1.50 eV.
    """
    energy = np.linspace(*energy_range, n_pixels)
    ef     = np.linspace(*ef_range, n_sweeps)

    # Piecewise peak centres: E(F) = slope * F + intercept.
    slope_a, slope_c = -3.0e-4, -3.0e-4
    slope_b          = -6.5e-4

    # Continuity at the boundaries: match at ef = -5 and ef = +5.
    # Choose intercept_b so peak is ~1.50 eV at ef=0.
    intercept_b = 1.50
    intercept_a = intercept_b + (slope_b - slope_a) * (-5.0)
    intercept_c = intercept_b + (slope_b - slope_c) * 5.0

    centres = np.empty(n_sweeps)
    for k, f in enumerate(ef):
        if f <= -5.0:
            centres[k] = slope_a * f + intercept_a
        elif f <= 5.0:
            centres[k] = slope_b * f + intercept_b
        else:
            centres[k] = slope_c * f + intercept_c

    # Build spectra: one Lorentzian per sweep column.
    spectra = np.empty((n_pixels, n_sweeps))
    for k in range(n_sweeps):
        spectra[:, k] = _lorentzian(energy, amp, centres[k], fwhm)

    return _MockScan(energy=energy, best_energy_spectra=spectra, ef=ef), centres


@pytest.fixture
def piecewise_scan():
    scan, centres = _make_piecewise_scan()
    return scan, centres


# ---------------------------------------------------------------------------
# track_peak_energies
# ---------------------------------------------------------------------------

class TestTrackPeakEnergies:

    def test_argmax_recovers_peaks(self, piecewise_scan):
        scan, centres = piecewise_scan
        track = track_peak_energies(scan)

        pixel_step = float(np.median(np.diff(scan.energy)))
        assert track.peak_energies == pytest.approx(centres, abs=pixel_step)
        assert track.method == "argmax"
        assert track.converged.all()
        assert track.sweep_values is not None
        assert track.sweep_label == r"$E_F$"
        assert track.sweep_unit == "mV/nm"

    def test_argmax_with_x_range(self, piecewise_scan):
        scan, centres = piecewise_scan
        track = track_peak_energies(scan, x_range=(1.45, 1.55))

        pixel_step = float(np.median(np.diff(scan.energy)))
        assert track.peak_energies == pytest.approx(centres, abs=pixel_step)

    def test_x_range_empty_raises(self, piecewise_scan):
        scan, _ = piecewise_scan
        with pytest.raises(ValueError, match="selects no pixel"):
            track_peak_energies(scan, x_range=(2.0, 2.5))

    def test_unknown_method_raises(self, piecewise_scan):
        scan, _ = piecewise_scan
        with pytest.raises(ValueError, match="not recognised"):
            track_peak_energies(scan, method="magic")

    def test_fit_recovers_peaks(self, piecewise_scan):
        scan, centres = piecewise_scan
        track = track_peak_energies(scan, method="fit", x_range=(1.45, 1.55))

        assert isinstance(track, PeakTrack)
        assert len(track.peak_energies) == scan.n_sweeps
        # Lineshape fit is not quantised to the pixel grid, so tolerance
        # is tighter than the argmax test.
        pixel_step = float(np.median(np.diff(scan.energy)))
        assert track.peak_energies == pytest.approx(
            centres, abs=pixel_step / 2,
        )

    def test_fit_has_finite_errors(self, piecewise_scan):
        scan, _ = piecewise_scan
        track = track_peak_energies(scan, method="fit", x_range=(1.45, 1.55))

        # Most errors should be finite and positive.  A few may be inf
        # when the peak sits near the edge of the fitting window and
        # curve_fit cannot estimate the covariance.
        finite = np.isfinite(track.peak_errors)
        assert finite.sum() > 0.9 * len(track.peak_errors)
        assert np.all(track.peak_errors[finite] > 0)

    def test_fit_converged_all_true(self, piecewise_scan):
        scan, _ = piecewise_scan
        track = track_peak_energies(scan, method="fit", x_range=(1.45, 1.55))

        assert track.converged.all()

    def test_fit_method_stores_model_label(self, piecewise_scan):
        scan, _ = piecewise_scan
        track = track_peak_energies(scan, method="fit", x_range=(1.45, 1.55))
        assert track.method == "lorentzian+constant"

        track_g = track_peak_energies(
            scan, method="fit", x_range=(1.45, 1.55), model="gaussian",
        )
        assert track_g.method == "gaussian+constant"

    def test_fit_amplitudes_are_finite(self, piecewise_scan):
        scan, _ = piecewise_scan
        track = track_peak_energies(scan, method="fit", x_range=(1.45, 1.55))

        assert np.all(np.isfinite(track.peak_amplitudes))
        # The piecewise scan uses amplitude=100.0.
        assert track.peak_amplitudes == pytest.approx(
            np.full(scan.n_sweeps, 100.0), rel=0.1,
        )

    def test_scan_without_ef(self):
        energy = np.linspace(1.4, 1.6, 50)
        spectra = np.random.default_rng(0).random((50, 10))
        scan = _MockScan(energy=energy, best_energy_spectra=spectra, ef=None)
        track = track_peak_energies(scan)
        assert len(track.peak_energies) == 10
        assert len(track.sweep_values) == 10
        assert track.sweep_unit == ""

    def test_missing_attribute_raises(self):
        with pytest.raises(ValueError, match="no .* attribute"):
            track_peak_energies("not a scan")

    def test_peak_amplitudes_match_spectra(self, piecewise_scan):
        scan, _ = piecewise_scan
        track = track_peak_energies(scan)
        spectra = scan.best_energy_spectra
        idx = np.argmax(spectra, axis=0)
        expected = spectra[idx, np.arange(spectra.shape[1])]
        np.testing.assert_array_equal(track.peak_amplitudes, expected)


# ---------------------------------------------------------------------------
# _resolve_sweep_ranges
# ---------------------------------------------------------------------------

class TestResolveSweepRanges:

    def test_coord_ranges(self):
        sv = np.linspace(-30, 30, 60)
        masks = _resolve_sweep_ranges(
            sv, coord_ranges=[(-30, -5), (5, 30)],
            index_ranges=None, n_sweeps=60,
        )
        assert len(masks) == 2
        assert all(m.dtype == bool for m in masks)
        for m in masks:
            assert m.sum() >= 2

    def test_index_ranges(self):
        sv = np.linspace(-30, 30, 60)
        masks = _resolve_sweep_ranges(
            sv, coord_ranges=None,
            index_ranges=[(0, 20), (40, 59)], n_sweeps=60,
        )
        assert len(masks) == 2
        assert masks[0].sum() == 21
        assert masks[1].sum() == 20

    def test_empty_range_raises(self):
        sv = np.linspace(-30, 30, 60)
        with pytest.raises(ValueError, match="selects no sweep point"):
            _resolve_sweep_ranges(
                sv, coord_ranges=[(100, 200)],
                index_ranges=None, n_sweeps=60,
            )

    def test_too_few_points_raises(self):
        sv = np.array([0.0, 10.0, 20.0])
        with pytest.raises(ValueError, match="only 1 point"):
            _resolve_sweep_ranges(
                sv, coord_ranges=[(9.5, 10.5)],
                index_ranges=None, n_sweeps=3,
            )

    def test_mutual_exclusion_both(self):
        sv = np.linspace(-10, 10, 20)
        with pytest.raises(ValueError, match="exactly one"):
            _resolve_sweep_ranges(
                sv, coord_ranges=[(-5, 5)],
                index_ranges=[(0, 10)], n_sweeps=20,
            )

    def test_mutual_exclusion_neither(self):
        sv = np.linspace(-10, 10, 20)
        with pytest.raises(ValueError, match="exactly one"):
            _resolve_sweep_ranges(
                sv, coord_ranges=None,
                index_ranges=None, n_sweeps=20,
            )

    def test_overlap_warns(self):
        sv = np.linspace(-30, 30, 60)
        with pytest.warns(UserWarning, match="overlap"):
            _resolve_sweep_ranges(
                sv, coord_ranges=[(-10, 5), (0, 10)],
                index_ranges=None, n_sweeps=60,
            )

    def test_boundary_snap_warns(self):
        # Steps of 10, travel 100.  Threshold = max(0.5 * 10, 0.001 * 100) = 5.
        # Asking for 50 as a lower bound when the nearest inside is 90 → 40 away.
        sv = np.array([0.0, 10.0, 90.0, 100.0])
        with pytest.warns(UserWarning, match="away"):
            _resolve_sweep_ranges(
                sv, coord_ranges=[(50.0, 100.0)],
                index_ranges=None, n_sweeps=4,
            )

    def test_compound_index_range(self):
        sv = np.linspace(-30, 30, 60)
        # Second element is a compound range: two sub-ranges OR'd together.
        masks = _resolve_sweep_ranges(
            sv, coord_ranges=None,
            index_ranges=[(0, 10), [(20, 25), (30, 35)], (50, 59)],
            n_sweeps=60,
        )
        assert len(masks) == 3
        assert masks[0].sum() == 11
        # Compound: 6 + 6 = 12 points, with index 26-29 excluded.
        assert masks[1].sum() == 12
        assert not masks[1][26]
        assert masks[1][20] and masks[1][25] and masks[1][30] and masks[1][35]

    def test_compound_coord_range(self):
        sv = np.linspace(-30, 30, 61)  # step = 1
        masks = _resolve_sweep_ranges(
            sv, coord_ranges=[(-30, -20), [(-10, -5), (5, 10)]],
            index_ranges=None, n_sweeps=61,
        )
        assert len(masks) == 2
        # Compound: points at -10...-5 and 5...10, skipping -4...4.
        assert not masks[1][30]  # sv=0 is excluded

    def test_index_out_of_bounds_raises(self):
        sv = np.linspace(-10, 10, 20)
        with pytest.raises(ValueError, match="out of bounds"):
            _resolve_sweep_ranges(
                sv, coord_ranges=None,
                index_ranges=[(0, 25)], n_sweeps=20,
            )

    def test_unit_appears_in_snap_warning(self):
        sv = np.array([0.0, 10.0, 90.0, 100.0])
        with pytest.warns(UserWarning, match="mV/nm"):
            _resolve_sweep_ranges(
                sv, coord_ranges=[(50.0, 100.0)],
                index_ranges=None, n_sweeps=4,
                unit="mV/nm", param_name="ef_ranges",
            )

    def test_param_name_appears_in_error(self):
        sv = np.linspace(-30, 30, 60)
        with pytest.raises(ValueError, match="ef_ranges"):
            _resolve_sweep_ranges(
                sv, coord_ranges=[(100, 200)],
                index_ranges=None, n_sweeps=60,
                param_name="ef_ranges",
            )


# ---------------------------------------------------------------------------
# All-NaN sigma handling in fitters
# ---------------------------------------------------------------------------

class TestAllNanSigma:

    def test_wls_all_nan_gives_finite_errors(self):
        rng = np.random.default_rng(42)
        ef  = np.linspace(-20, 20, 30)
        E   = -3e-4 * ef + 1.5 + rng.normal(0, 1e-4, 30)
        sig = np.full(30, np.nan)

        slope, slope_err, intercept, intercept_err, chi2 = _dipole_wls(ef, E, sig)
        assert np.isfinite(slope)
        assert np.isfinite(slope_err)
        assert slope_err > 0
        assert np.isfinite(intercept)
        assert np.isfinite(intercept_err)
        assert np.isnan(chi2)             # nothing to compare the scatter with

    def test_bootstrap_all_nan_gives_finite_errors(self):
        rng_data = np.random.default_rng(42)
        ef  = np.linspace(-20, 20, 30)
        E   = -3e-4 * ef + 1.5 + rng_data.normal(0, 1e-4, 30)
        sig = np.full(30, np.nan)

        slope, slope_err, intercept, intercept_err, chi2 = _dipole_bootstrap(
            ef, E, sig, n_bootstrap=500, rng=np.random.default_rng(0),
        )
        assert np.isfinite(slope)
        assert np.isfinite(slope_err)
        assert slope_err > 0


# ---------------------------------------------------------------------------
# extract_dipole_lengths
# ---------------------------------------------------------------------------

class TestExtractDipoleLengths:

    def test_recovers_known_slopes(self, piecewise_scan):
        scan, _ = piecewise_scan
        result = extract_dipole_lengths(
            scan,
            ef_ranges=[(-30, -5), (-5, 5), (5, 30)],
        )

        assert isinstance(result, MultiDipoleResult)
        assert len(result.segments) == 3

        # Segment A and C: d ≈ 0.30 nm.
        assert result.segments[0].dipole_length == pytest.approx(0.30, rel=0.1)
        assert result.segments[2].dipole_length == pytest.approx(0.30, rel=0.1)
        # Segment B: d ≈ 0.65 nm.
        assert result.segments[1].dipole_length == pytest.approx(0.65, rel=0.1)

    def test_from_peak_track(self, piecewise_scan):
        scan, _ = piecewise_scan
        track = track_peak_energies(scan)
        result = extract_dipole_lengths(
            track,
            ef_ranges=[(-30, -5), (-5, 5), (5, 30)],
        )
        assert isinstance(result, MultiDipoleResult)
        assert result.track is track

    def test_index_ranges_work(self, piecewise_scan):
        scan, _ = piecewise_scan
        result = extract_dipole_lengths(
            scan,
            index_ranges=[(0, 24), (25, 34), (35, 59)],
        )
        assert len(result.segments) == 3
        assert result.index_ranges is not None
        assert result.ef_ranges is None

    def test_non_ef_sweep_raises(self):
        track = PeakTrack(
            sweep_values=np.linspace(0, 100, 10),
            sweep_label="Power",
            sweep_unit="µW",
            peak_energies=np.linspace(1.5, 1.6, 10),
            peak_amplitudes=np.ones(10),
            peak_errors=np.full(10, np.nan),
            converged=np.ones(10, dtype=bool),
            method="argmax",
        )
        with pytest.raises(ValueError, match="electric-field sweep"):
            extract_dipole_lengths(track, ef_ranges=[(0, 50)])

    def test_partial_failure_warns(self):
        # NaN peak energies in the first segment cause curve_fit to fail.
        track = PeakTrack(
            sweep_values=np.array([1.0, 2.0, 5.0, 10.0, 15.0]),
            sweep_label=r"$E_F$",
            sweep_unit="mV/nm",
            peak_energies=np.array([np.nan, np.nan, 1.51, 1.52, 1.53]),
            peak_amplitudes=np.array([np.nan, np.nan, 100.0, 110.0, 120.0]),
            peak_errors=np.full(5, np.nan),
            converged=np.ones(5, dtype=bool),
            method="argmax",
        )
        with pytest.warns(UserWarning, match="finite point"):
            result = extract_dipole_lengths(
                track,
                index_ranges=[(0, 1), (2, 4)],
            )
        assert np.isnan(result.segments[0].dipole_length)
        assert np.isfinite(result.segments[1].dipole_length)

    def test_bad_fit_method_raises(self, piecewise_scan):
        scan, _ = piecewise_scan
        with pytest.raises(ValueError, match="not recognised"):
            extract_dipole_lengths(
                scan, ef_ranges=[(-10, 10)], fit_method="magic",
            )

    def test_each_segment_is_dipole_result(self, piecewise_scan):
        scan, _ = piecewise_scan
        result = extract_dipole_lengths(
            scan, ef_ranges=[(-30, -5), (5, 30)],
        )
        for seg in result.segments:
            assert isinstance(seg, DipoleResult)
            assert len(seg.ef) == scan.n_sweeps
            assert len(seg.converged_mask) == scan.n_sweeps


# ---------------------------------------------------------------------------
# __repr__
# ---------------------------------------------------------------------------

class TestRepr:

    def test_peak_track_repr(self, piecewise_scan):
        scan, _ = piecewise_scan
        track = track_peak_energies(scan)
        r = repr(track)
        assert "argmax" in r
        assert "60" in r  # sweep count
        assert "eV" in r
        assert "mV/nm" in r

    def test_multi_dipole_result_repr(self, piecewise_scan):
        scan, _ = piecewise_scan
        result = extract_dipole_lengths(
            scan, ef_ranges=[(-30, -5), (5, 30)],
        )
        r = repr(result)
        assert "2 segments" in r
        assert "nm" in r


# ---------------------------------------------------------------------------
# extract_amplitude_scaling
# ---------------------------------------------------------------------------

class TestExtractAmplitudeScaling:

    def test_recovers_known_exponent(self):
        alpha = 1.5
        sweep = np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
        amplitudes = 50.0 * sweep ** alpha

        track = PeakTrack(
            sweep_values=sweep,
            sweep_label="Power",
            sweep_unit="µW",
            peak_energies=np.full(6, 1.5),
            peak_amplitudes=amplitudes,
            peak_errors=np.full(6, np.nan),
            converged=np.ones(6, dtype=bool),
            method="argmax",
        )
        result = extract_amplitude_scaling(
            track, index_ranges=[(0, 5)], intensity="height",
        )
        assert isinstance(result, AmplitudeScalingResult)
        assert len(result.segments) == 1
        assert result.segments[0].exponent == pytest.approx(alpha, abs=0.01)
        assert result.segments[0].r_squared > 0.999

    def test_multiple_ranges_different_exponents(self):
        sweep = np.arange(1.0, 21.0)
        # First 10 points: exponent 1.0, last 10: exponent 2.0.
        amp = np.empty(20)
        amp[:10] = 10.0 * sweep[:10] ** 1.0
        amp[10:] = 10.0 * sweep[10:] ** 2.0

        track = PeakTrack(
            sweep_values=sweep,
            sweep_label="Power",
            sweep_unit="µW",
            peak_energies=np.full(20, 1.5),
            peak_amplitudes=amp,
            peak_errors=np.full(20, np.nan),
            converged=np.ones(20, dtype=bool),
            method="argmax",
        )
        result = extract_amplitude_scaling(
            track, index_ranges=[(0, 9), (10, 19)], intensity="height",
        )
        assert len(result.segments) == 2
        assert result.segments[0].exponent == pytest.approx(1.0, abs=0.05)
        assert result.segments[1].exponent == pytest.approx(2.0, abs=0.05)

    def test_from_scan(self, piecewise_scan):
        scan, _ = piecewise_scan
        result = extract_amplitude_scaling(
            scan, index_ranges=[(0, 29), (30, 59)], intensity="height",
        )
        assert isinstance(result, AmplitudeScalingResult)
        assert result.track is not None
        assert len(result.segments) == 2

    def test_zero_amplitude_warns(self):
        sweep = np.arange(1.0, 11.0)
        amp = sweep ** 1.5
        amp[0] = 0.0  # one non-positive value

        track = PeakTrack(
            sweep_values=sweep,
            sweep_label="Power",
            sweep_unit="µW",
            peak_energies=np.full(10, 1.5),
            peak_amplitudes=amp,
            peak_errors=np.full(10, np.nan),
            converged=np.ones(10, dtype=bool),
            method="argmax",
        )
        with pytest.warns(UserWarning, match="non-positive amplitude"):
            result = extract_amplitude_scaling(
                track, index_ranges=[(0, 9)], intensity="height",
            )
        assert isinstance(result, AmplitudeScalingResult)


# ---------------------------------------------------------------------------
# extract_energy_shift
# ---------------------------------------------------------------------------

class TestExtractEnergyShift:

    def test_recovers_known_slope(self):
        slope = 2.5e-4
        sweep = np.linspace(0, 100, 50)
        energies = slope * sweep + 1.50

        track = PeakTrack(
            sweep_values=sweep,
            sweep_label="Power",
            sweep_unit="µW",
            peak_energies=energies,
            peak_amplitudes=np.full(50, 100.0),
            peak_errors=np.full(50, np.nan),
            converged=np.ones(50, dtype=bool),
            method="argmax",
        )
        result = extract_energy_shift(
            track, index_ranges=[(0, 49)],
        )
        assert isinstance(result, EnergyShiftResult)
        assert len(result.segments) == 1
        assert result.segments[0].slope == pytest.approx(slope, rel=1e-6)
        assert result.segments[0].r_squared > 0.9999

    def test_matches_dipole_raw_slope(self, piecewise_scan):
        scan, _ = piecewise_scan
        ranges = [(0, 24), (25, 34), (35, 59)]

        dipole = extract_dipole_lengths(scan, index_ranges=ranges)
        shift  = extract_energy_shift(scan, index_ranges=ranges)

        for d_seg, s_seg in zip(dipole.segments, shift.segments):
            assert s_seg.slope == pytest.approx(d_seg.slope, rel=1e-10)

    def test_from_scan(self, piecewise_scan):
        scan, _ = piecewise_scan
        result = extract_energy_shift(
            scan, index_ranges=[(0, 29), (30, 59)],
        )
        assert isinstance(result, EnergyShiftResult)
        assert len(result.segments) == 2


# ---------------------------------------------------------------------------
# track_multi_peak_energies
# ---------------------------------------------------------------------------

def _make_two_peak_scan(
    n_pixels=300,
    n_sweeps=30,
    energy_range=(1.60, 1.80),
    sweep_range=(0.0, 100.0),
    center_a=1.72,
    center_b=1.68,
    drift_a=2e-4,
    drift_b=-1e-4,
    amp_a=80.0,
    amp_b=50.0,
    fwhm=0.01,
):
    """
    Build a mock scan with two Lorentzian peaks that drift with the sweep.

    Species A starts at center_a and shifts by drift_a per sweep unit.
    Species B starts at center_b and shifts by drift_b per sweep unit.
    """
    energy = np.linspace(*energy_range, n_pixels)
    sweep  = np.linspace(*sweep_range, n_sweeps)

    centres_a = center_a + drift_a * sweep
    centres_b = center_b + drift_b * sweep

    spectra = np.empty((n_pixels, n_sweeps))
    for k in range(n_sweeps):
        spectra[:, k] = (
            _lorentzian(energy, amp_a, centres_a[k], fwhm)
            + _lorentzian(energy, amp_b, centres_b[k], fwhm)
        )

    scan = _MockScan(energy=energy, best_energy_spectra=spectra, ef=sweep)
    return scan, centres_a, centres_b


@pytest.fixture
def two_peak_scan():
    return _make_two_peak_scan()


class TestTrackMultiPeakEnergies:

    def test_recovers_two_species(self, two_peak_scan):
        scan, centres_a, centres_b = two_peak_scan
        tracks = track_multi_peak_energies(
            scan, seeds=[1.72, 1.68], x_range=(1.60, 1.80),
        )
        assert len(tracks) == 2
        assert tracks[0].peak_energies == pytest.approx(centres_a, abs=0.005)
        assert tracks[1].peak_energies == pytest.approx(centres_b, abs=0.005)

    def test_from_windows(self, two_peak_scan):
        scan, centres_a, centres_b = two_peak_scan
        tracks = track_multi_peak_energies(
            scan, peak_windows=[(1.70, 1.74), (1.66, 1.70)],
            x_range=(1.60, 1.80),
        )
        assert len(tracks) == 2
        assert tracks[0].peak_energies == pytest.approx(centres_a, abs=0.005)
        assert tracks[1].peak_energies == pytest.approx(centres_b, abs=0.005)

    def test_both_seeds_and_windows_raises(self, two_peak_scan):
        scan, _, _ = two_peak_scan
        with pytest.raises(ValueError, match="exactly one"):
            track_multi_peak_energies(
                scan, seeds=[1.72, 1.68],
                peak_windows=[(1.70, 1.74), (1.66, 1.70)],
            )

    def test_converged_on_clean_data(self, two_peak_scan):
        scan, _, _ = two_peak_scan
        tracks = track_multi_peak_energies(
            scan, seeds=[1.72, 1.68], x_range=(1.60, 1.80),
        )
        for t in tracks:
            assert t.converged.all()

    def test_method_label(self, two_peak_scan):
        scan, _, _ = two_peak_scan
        tracks = track_multi_peak_energies(
            scan, seeds=[1.72, 1.68], x_range=(1.60, 1.80),
        )
        for t in tracks:
            assert "multi_voigt" in t.method

    def test_tracks_work_with_extract_energy_shift(self, two_peak_scan):
        scan, _, _ = two_peak_scan
        tracks = track_multi_peak_energies(
            scan, seeds=[1.72, 1.68], x_range=(1.60, 1.80),
        )
        for t in tracks:
            result = extract_energy_shift(t, index_ranges=[(0, 29)])
            assert len(result.segments) == 1
            assert np.isfinite(result.segments[0].slope)

    def test_single_peak_raises(self, two_peak_scan):
        scan, _, _ = two_peak_scan
        with pytest.raises(ValueError, match="at least 2"):
            track_multi_peak_energies(
                scan, seeds=[1.72], x_range=(1.60, 1.80),
            )


# ---------------------------------------------------------------------------
# Integrated peak areas
# ---------------------------------------------------------------------------

class TestPeakAreas:

    @staticmethod
    def _integrate(fn):
        from scipy.integrate import quad
        return quad(fn, -np.inf, np.inf, limit=500)[0]

    def test_lorentzian_area(self):
        num = self._integrate(lambda x: lorentzian(x, 3.0, 0.0, 0.01))
        assert lorentzian_area(3.0, 0.01) == pytest.approx(num, rel=1e-6)

    def test_gaussian_area(self):
        num = self._integrate(lambda x: gaussian(x, 3.0, 0.0, 0.01))
        assert gaussian_area(3.0, 0.01) == pytest.approx(num, rel=1e-6)

    @pytest.mark.parametrize("fwhm_g, fwhm_l", [
        (0.01, 1e-6), (1e-6, 0.01), (0.004, 0.003), (0.002, 0.008),
    ])
    def test_voigt_area(self, fwhm_g, fwhm_l):
        num = self._integrate(
            lambda x: voigt_approx(x, 3.0, 0.0, fwhm_g, fwhm_l))
        assert voigt_area(3.0, fwhm_g, fwhm_l) == pytest.approx(num, rel=1e-4)


def _power_law_track(sweep, areas, heights):
    n = len(sweep)
    return PeakTrack(
        sweep_values=sweep, sweep_label="Power", sweep_unit="uW",
        peak_energies=np.full(n, 1.7), peak_amplitudes=heights,
        peak_errors=np.full(n, np.nan), converged=np.ones(n, dtype=bool),
        method="multi_voigt+constant", peak_areas=areas,
    )


class TestAmplitudeScalingRangesAndIntensity:

    def test_coord_ranges_in_sweep_units(self):
        # Regression: coord_ranges used to be matched against log(P).
        sweep = np.unique(np.concatenate([np.logspace(-1, 2, 30), [3.0, 30.0]]))
        area = np.where(sweep < 3, sweep**1.0 * 3.0,
               np.where(sweep <= 30, sweep**2.0, sweep**1.0 * 30.0))
        track = _power_law_track(sweep, area, area)
        seg = extract_amplitude_scaling(
            track, coord_ranges=[(3, 30)]).segments[0]
        inside = (sweep >= 3) & (sweep <= 30)
        assert np.array_equal(seg.mask, inside)
        assert seg.exponent == pytest.approx(2.0, abs=1e-6)

    def test_area_vs_height_with_broadening(self):
        sweep = np.logspace(0, 2, 20)
        area  = 10.0 * sweep**1.5
        width = 0.004 * sweep**0.3            # power broadening
        height = area / width                 # height ~ area / width
        track = _power_law_track(sweep, area, height)
        ranges = [(0, 19)]
        a = extract_amplitude_scaling(track, index_ranges=ranges)
        h = extract_amplitude_scaling(track, index_ranges=ranges,
                                      intensity="height")
        assert a.intensity == "area" and h.intensity == "height"
        assert a.segments[0].exponent == pytest.approx(1.5, abs=1e-6)
        assert h.segments[0].exponent == pytest.approx(1.2, abs=1e-6)
        assert "intensity: area" in repr(a)

    def test_area_falls_back_to_height_with_warning(self):
        sweep = np.arange(1.0, 11.0)
        track = PeakTrack(
            sweep_values=sweep, sweep_label="Power", sweep_unit="uW",
            peak_energies=np.full(10, 1.5), peak_amplitudes=sweep**1.5,
            peak_errors=np.full(10, np.nan), converged=np.ones(10, bool),
            method="argmax",
        )
        with pytest.warns(UserWarning, match="no peak areas"):
            result = extract_amplitude_scaling(track, index_ranges=[(0, 9)])
        assert result.intensity == "height"
        assert result.segments[0].exponent == pytest.approx(1.5, abs=1e-6)

    def test_bad_intensity_raises(self):
        sweep = np.arange(1.0, 6.0)
        track = _power_law_track(sweep, sweep, sweep)
        with pytest.raises(ValueError, match="intensity"):
            extract_amplitude_scaling(track, index_ranges=[(0, 4)],
                                      intensity="peak")

    def test_fit_track_has_areas(self, piecewise_scan):
        scan, _ = piecewise_scan
        track = track_peak_energies(scan, method="fit")
        assert track.peak_areas is not None
        expected = lorentzian_area(track.peak_amplitudes[0], 0.01)
        assert track.peak_areas[0] == pytest.approx(expected, rel=0.05)


# ---------------------------------------------------------------------------
# track_multi_peak_energies: fixed vs moving center windows
# ---------------------------------------------------------------------------

def _make_drift_trap_scan(n_sweeps=20):
    """
    Two modelled peaks (1.72, 1.68 eV) plus a strong UNMODELLED peak at
    1.655 eV.  Peak B is absent for the first 10 points, so its component
    has nothing to hold on to and gets pulled towards the 1.655 eV peak.
    """
    energy = np.linspace(1.60, 1.80, 300)
    spectra = np.empty((300, n_sweeps))
    for k in range(n_sweeps):
        b_amp = 0.0 if k < 10 else 50.0
        spectra[:, k] = (_lorentzian(energy, 80, 1.72, 0.008)
                         + _lorentzian(energy, b_amp, 1.68, 0.008)
                         + _lorentzian(energy, 100, 1.655, 0.010))
    return _MockScan(energy=energy, best_energy_spectra=spectra,
                     ef=np.arange(1.0, n_sweeps + 1))


class TestCenterMode:

    def test_moving_drifts_fixed_does_not(self):
        scan = _make_drift_trap_scan()
        kw = dict(seeds=[1.72, 1.68], x_range=(1.60, 1.80), center_tol=0.005)
        with pytest.warns(UserWarning, match="edge of its"):
            moving = track_multi_peak_energies(scan, center_mode="moving", **kw)
        with pytest.warns(UserWarning, match="edge of its"):
            fixed = track_multi_peak_energies(scan, center_mode="fixed", **kw)
        # moving walks onto the unmodelled peak; fixed cannot leave its window
        assert np.nanmin(moving[1].peak_energies) < 1.665
        assert np.all(np.abs(fixed[1].peak_energies - 1.68) <= 0.005 + 1e-9)

    def test_default_is_moving(self, two_peak_scan):
        scan, centres_a, _ = two_peak_scan
        tracks = track_multi_peak_energies(
            scan, seeds=[1.72, 1.68], x_range=(1.60, 1.80))
        assert tracks[0].peak_energies == pytest.approx(centres_a, abs=0.005)

    def test_fixed_recovers_clean_peaks_and_areas(self, two_peak_scan):
        scan, centres_a, centres_b = two_peak_scan
        tracks = track_multi_peak_energies(
            scan, seeds=[1.72, 1.68], x_range=(1.60, 1.80),
            center_mode="fixed", center_tol=[0.025, 0.012])
        # A drifts +20 meV, B -10 meV; windows wide enough, not overlapping
        assert tracks[0].peak_energies == pytest.approx(centres_a, abs=0.005)
        assert tracks[1].peak_energies == pytest.approx(centres_b, abs=0.005)
        # two_peak_scan: Lorentzians, amp 80 / 50, fwhm 0.01
        assert tracks[0].peak_areas == pytest.approx(
            lorentzian_area(80.0, 0.01), rel=0.02)
        assert tracks[1].peak_areas == pytest.approx(
            lorentzian_area(50.0, 0.01), rel=0.02)

    def test_per_peak_center_tol(self, two_peak_scan):
        scan, _, _ = two_peak_scan
        tracks = track_multi_peak_energies(
            scan, seeds=[1.72, 1.68], x_range=(1.60, 1.80),
            center_mode="fixed", center_tol=[0.025, 0.012])
        assert all(t.converged.all() for t in tracks)
        assert len(tracks) == 2

    def test_center_tol_wrong_length_raises(self, two_peak_scan):
        scan, _, _ = two_peak_scan
        with pytest.raises(ValueError, match="one per peak"):
            track_multi_peak_energies(
                scan, seeds=[1.72, 1.68], center_tol=[0.01, 0.01, 0.01])

    def test_bad_center_mode_raises(self, two_peak_scan):
        scan, _, _ = two_peak_scan
        with pytest.raises(ValueError, match="center_mode"):
            track_multi_peak_energies(
                scan, seeds=[1.72, 1.68], center_mode="anchored")

    def test_overlapping_fixed_windows_warn(self, two_peak_scan):
        scan, _, _ = two_peak_scan
        with pytest.warns(UserWarning, match="overlap"):
            track_multi_peak_energies(
                scan, seeds=[1.72, 1.68], x_range=(1.60, 1.80),
                center_mode="fixed", center_tol=0.025)

    def test_offset_seed_hits_edge_warning(self, two_peak_scan):
        scan, _, _ = two_peak_scan
        with pytest.warns(UserWarning, match="Peak 0 .*edge of its"):
            track_multi_peak_energies(
                scan, seeds=[1.71, 1.68], x_range=(1.60, 1.80),
                center_mode="fixed", center_tol=0.004)


@pytest.mark.parametrize("extract", [
    extract_dipole_lengths, extract_energy_shift, extract_amplitude_scaling,
])
def test_only_the_two_line_fits_that_give_an_uncertainty_are_offered(extract):
    # The third way of drawing the line that is taught beside these two, extreme lines
    # through every error bar, has no solution once a point misses the line by more.
    sweep = np.arange(1.0, 6.0)
    track = PeakTrack(
        sweep_values=sweep, sweep_label=r"$E_F$", sweep_unit="mV/nm",
        peak_energies=1.5 + 1e-3 * sweep, peak_amplitudes=sweep, peak_errors=np.full(5, 1e-4),
        converged=np.ones(5, bool), method="fit", peak_areas=sweep,
    )
    with pytest.raises(ValueError, match=r"'minmax'.*\('wls', 'bootstrap'\)"):
        extract(track, index_ranges=[(0, 4)], fit_method="minmax")


# ---------------------------------------------------------------------------
# The uncertainty of a line, when the points scatter by more than their error bars
# ---------------------------------------------------------------------------

_EF    = np.linspace(-75.0, 75.0, 16)
_SIGMA = 1e-4                                             # eV, on every peak energy


def _line_track(scatter, sigma=_SIGMA, seed=0):
    noise = np.random.default_rng(seed).normal(0.0, 1.0, _EF.size) * scatter
    n     = _EF.size
    return PeakTrack(
        sweep_values=_EF, sweep_label=r"$E_F$", sweep_unit="mV/nm",
        peak_energies=1.33 - 5e-4 * _EF + noise, peak_amplitudes=np.ones(n),
        peak_errors=np.broadcast_to(np.asarray(sigma, float), (n,)).copy(),
        converged=np.ones(n, bool), method="lorentzian+constant",
    )


def _segment(track, **kwargs):
    return extract_dipole_lengths(track, index_ranges=[(0, _EF.size - 1)],
                                  **kwargs).segments[0]


_METHODS = [dict(fit_method="wls"),
            dict(fit_method="bootstrap", n_bootstrap=400)]


@pytest.mark.parametrize("method", _METHODS, ids=["wls", "bootstrap"])
def test_the_quoted_uncertainty_is_the_spread_of_repeated_measurements(method):
    # The definition of an error bar: repeat the measurement and see how far the answer
    # moves. The points scatter five times further than the error bars they carry.
    many   = 40 if method["fit_method"] == "bootstrap" else 400
    if "n_bootstrap" in method:
        method = dict(method, n_bootstrap=60, rng=np.random.default_rng(1))
    fits   = [_segment(_line_track(5 * _SIGMA, seed=s), **method) for s in range(many)]
    spread = np.std([f.dipole_length for f in fits])
    quoted = np.sqrt(np.mean([f.dipole_length_err ** 2 for f in fits]))
    assert quoted == pytest.approx(spread, rel=0.3)
    assert np.mean([f.reduced_chi2 for f in fits]) == pytest.approx(25.0, rel=0.2)


@pytest.mark.parametrize("scatter", [0.2, 1.0, 5.0])
def test_the_uncertainty_is_the_default_one_of_a_weighted_fit(scatter):
    # np.polyfit scales by the reduced chi-squared too, in both directions, and
    # shares no code with curve_fit.
    sigma = _SIGMA * np.linspace(0.5, 2.0, _EF.size)
    track = _line_track(scatter * sigma, sigma)
    coef, cov = np.polyfit(_EF, track.peak_energies, 1, w=1 / sigma, cov=True)
    result = _segment(track)
    assert result.slope         == pytest.approx(coef[0])
    assert result.slope_err     == pytest.approx(np.sqrt(cov[0, 0]), rel=1e-4)
    assert result.intercept_err == pytest.approx(np.sqrt(cov[1, 1]), rel=1e-4)


@pytest.mark.filterwarnings("ignore:Covariance of the parameters")
@pytest.mark.parametrize("method", _METHODS, ids=["wls", "bootstrap"])
def test_two_points_give_a_slope_and_no_uncertainty(method):
    result = extract_dipole_lengths(_line_track(_SIGMA), index_ranges=[(0, 1)],
                                    **method).segments[0]
    assert np.isfinite(result.dipole_length)
    assert np.isnan([result.slope_err, result.intercept_err,
                     result.dipole_length_err, result.reduced_chi2]).all()


def test_the_length_itself_does_not_depend_on_the_scatter_rule():
    track = _line_track(5 * _SIGMA)
    slope = np.polyfit(_EF, track.peak_energies, 1)[0]    # equal weights here
    assert _segment(track).dipole_length == pytest.approx(1000.0 * abs(slope))


def test_points_without_an_error_bar_are_not_counted():
    sigma     = np.full(_EF.size, _SIGMA)
    sigma[3:] = np.nan                                    # three points, one to spare
    track     = _line_track(_SIGMA, sigma)
    track.peak_energies[5] += 0.03                        # far from the line
    result    = _segment(track)
    coef, cov = np.polyfit(_EF[:3], track.peak_energies[:3], 1, cov=True)
    assert result.slope_err == pytest.approx(np.sqrt(cov[0, 0]), rel=1e-4)

    # The count and R² are those of the three points behind the line.
    assert np.flatnonzero(result.converged_mask).tolist() == [0, 1, 2]
    left_over = track.peak_energies[:3] - np.polyval(coef, _EF[:3])
    assert result.r_squared == pytest.approx(
        1 - np.sum(left_over ** 2) / (3 * np.var(track.peak_energies[:3])))

    # A view of nothing but points left out draws, without a line.
    ax = plotting.plot_stark_shift(result, ef_range=(_EF[6], _EF[9]))[1]
    assert all(line.get_xdata().size == 0 for line in ax.lines)
    plt.close(ax.figure)



def test_both_numbers_are_printed():
    track = _line_track(5 * _SIGMA)
    dipole = extract_dipole_lengths(track, index_ranges=[(0, _EF.size - 1)])
    shift  = extract_energy_shift(track, index_ranges=[(0, _EF.size - 1)])
    chi2   = f"{dipole.segments[0].reduced_chi2:.3g}"
    assert f"Reduced χ²    : {chi2} (uncertainties ×" in repr(dipole.segments[0])
    assert f"χ²ᵣ = {chi2}" in repr(dipole) and f"χ²ᵣ = {chi2}" in repr(shift)
    assert f"χ²ᵣ={chi2}" in repr(shift.segments[0])
    assert shift.segments[0].slope_err == dipole.segments[0].slope_err


@pytest.mark.parametrize("method", _METHODS, ids=["wls", "bootstrap"])
@pytest.mark.parametrize("bars", [[4], [4, 5]], ids=["one", "two"])
def test_fewer_than_three_error_bars_do_not_choose_the_points(method, bars):
    # A line passes through any two points: fitted alone, these two would give a slope of
    # their own with R² = 1.
    sigma       = np.full(_EF.size, np.nan)
    sigma[bars] = _SIGMA
    track       = _line_track(_SIGMA, sigma)
    result   = _segment(track, **dict(method, rng=np.random.default_rng(0)))
    coef, cov = np.polyfit(_EF, track.peak_energies, 1, cov=True)
    assert result.slope     == pytest.approx(coef[0])
    assert result.slope_err == pytest.approx(np.sqrt(cov[0, 0]), rel=0.15)
    assert result.converged_mask.all()
    assert np.isnan(result.reduced_chi2)


def test_the_points_of_a_later_range_are_marked_where_they_are():
    result = extract_dipole_lengths(_line_track(_SIGMA), index_ranges=[(5, 9)]).segments[0]
    assert np.flatnonzero(result.converged_mask).tolist() == [5, 6, 7, 8, 9]


def test_the_points_left_out_of_a_line_are_named():
    sigma = np.full(_EF.size, _SIGMA)
    sigma[[6, 7, 8, 10, 13]] = np.inf                     # 13 is outside the range
    track = _line_track(_SIGMA, sigma)
    track.peak_energies[4] = np.nan
    expected = (r"5 of the 12 sweep points in range 0 were left out of the line fit\. "
                r"No peak energy: 4 \(-35 mV/nm\)\. "
                r"No error bar: 6 to 8 \(-15 to 5 mV/nm\), 10 \(25 mV/nm\)\. ")
    for extract in (extract_dipole_lengths, extract_energy_shift):
        with pytest.warns(UserWarning, match=expected) as caught:
            extract(track, index_ranges=[(0, 11)])
        assert [w.filename for w in caught] == [__file__]    # at the caller's line


def test_a_line_through_every_point_says_nothing():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _segment(_line_track(_SIGMA))
        _segment(_line_track(_SIGMA, np.nan))                # no error bars at all
