"""
Tests for reference-spectrum contrast: the pure maths in `processing` and the
`bg_spectrum=` / `reference=` wiring on ACSpectralSweep.

Synthetic throughout, except one end-to-end check against the committed
reflectance pair.  The real sample sweep is 314 MB and takes ~20 s to parse, so it
is deliberately kept out of the fast path.
"""

import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from leman import plotting, processing
from leman.loaders import (ACSpectralSweep, SingleSpectrum,
                           SyntheticSpectralSweep)

from test_loaders import N_PIXELS, N_SWEEPS, WAVELENGTH, make_spectral_csv, _roi1
from _paths import DATA


def _write_reference(path, counts) -> None:
    """A 2-row reference CSV in SingleSpectrum format, on the fixture's axis."""
    rows = [",".join(f"{w}" for w in WAVELENGTH),
            ",".join(f"{c}" for c in counts)]
    path.write_text("\n".join(rows) + "\n")


# ---------------------------------------------------------------------------
# processing.subtract_spectrum
# ---------------------------------------------------------------------------


def test_subtract_spectrum_broadcasts_over_sweeps():
    spectra    = np.arange(12, dtype=float).reshape(4, 3)
    background = np.array([1.0, 2.0, 3.0, 4.0])
    out = processing.subtract_spectrum(spectra, background)
    # One measured background, removed from every sweep.
    assert out.shape == spectra.shape
    for j in range(3):
        assert np.allclose(out[:, j], spectra[:, j] - background)


def test_subtract_spectrum_accepts_matching_2d():
    spectra = np.ones((4, 3))
    out = processing.subtract_spectrum(spectra, np.full((4, 3), 0.25))
    assert np.allclose(out, 0.75)


def test_subtract_spectrum_rejects_wrong_length():
    with pytest.raises(ValueError, match="share an"):
        processing.subtract_spectrum(np.ones((4, 3)), np.ones(5))


def test_subtract_spectrum_does_not_mutate_input():
    spectra = np.ones((4, 3))
    processing.subtract_spectrum(spectra, np.ones(4))
    assert np.allclose(spectra, 1.0)


# ---------------------------------------------------------------------------
# processing.spectral_contrast
# ---------------------------------------------------------------------------


def test_contrast_formula():
    sample    = np.array([[2.0], [3.0], [4.0]])
    reference = np.array([1.0, 2.0, 2.0])
    out, guarded = processing.spectral_contrast(sample, reference)
    assert np.allclose(out[:, 0], [1.0, 0.5, 1.0])     # (S - R) / R
    assert not guarded.any()


def test_ratio_is_contrast_plus_one():
    rng = np.random.default_rng(0)
    sample    = rng.uniform(1, 10, size=(6, 4))
    reference = rng.uniform(1, 10, size=6)
    rc, _    = processing.spectral_contrast(sample, reference, mode="contrast")
    ratio, _ = processing.spectral_contrast(sample, reference, mode="ratio")
    assert np.allclose(ratio, rc + 1.0)


def test_jacobian_cancels_in_a_ratio():
    # (S*J)/(R*J) = S/R exactly, which is why energy_contrast is built with the
    # Jacobian off regardless of apply_jacobian.
    rng = np.random.default_rng(1)
    wl        = np.linspace(650.0, 780.0, 40)
    sample    = rng.uniform(1, 10, size=(40, 3))
    reference = rng.uniform(1, 10, size=40)

    plain, _ = processing.spectral_contrast(sample, reference)
    scaled, _ = processing.spectral_contrast(
        processing.jacobian_correction_wvl2E(sample, wl, axis=0),
        processing.jacobian_correction_wvl2E(reference, wl, axis=0),
    )
    assert np.allclose(plain, scaled)


def test_zero_reference_pixels_are_nan_and_reported():
    sample    = np.ones((4, 2))
    reference = np.array([1.0, 0.0, 2.0, -1.0])
    with pytest.warns(UserWarning, match="at or below 0"):
        out, guarded = processing.spectral_contrast(sample, reference)
    assert list(guarded) == [False, True, False, True]
    assert np.isnan(out[1]).all() and np.isnan(out[3]).all()
    # A zero reference must not become inf, which would swamp any colour scale.
    assert np.isfinite(out[[0, 2]]).all()


def test_min_reference_raises_the_floor():
    sample    = np.ones((3, 1))
    reference = np.array([10.0, 0.5, 20.0])
    with pytest.warns(UserWarning):
        out, guarded = processing.spectral_contrast(
            sample, reference, min_reference=1.0)
    assert list(guarded) == [False, True, False]
    assert np.isnan(out[1, 0])


def test_unknown_contrast_mode_lists_the_options():
    with pytest.raises(ValueError, match="ratio"):
        processing.spectral_contrast(np.ones((3, 1)), np.ones(3), mode="absorbance")


def test_contrast_rejects_mismatched_reference_length():
    with pytest.raises(ValueError, match="share an"):
        processing.spectral_contrast(np.ones((4, 2)), np.ones(5))


# ---------------------------------------------------------------------------
# Loader wiring
# ---------------------------------------------------------------------------


@pytest.fixture
def csv_and_ref(tmp_path):
    csv = tmp_path / "scan.csv"
    make_spectral_csv(csv)
    ref = tmp_path / "reference.csv"
    # A reference a little below the sample, so contrast is positive and finite.
    _write_reference(ref, [_roi1(r, 0) - 5.0 for r in range(N_PIXELS)])
    return csv, ref


def test_no_reference_means_no_contrast(csv_and_ref):
    csv, _ = csv_and_ref
    s = ACSpectralSweep(str(csv), spectra_type="R")
    assert s.contrast is None
    assert s.energy_contrast is None
    assert s.reference is None


def test_reference_from_path_builds_contrast(csv_and_ref):
    csv, ref = csv_and_ref
    s = ACSpectralSweep(str(csv), spectra_type="R", reference=str(ref))
    expected = (s.spectra - s.reference[:, None]) / s.reference[:, None]
    assert np.allclose(s.contrast, expected)
    assert s.energy_contrast.shape == s.contrast.shape


def test_reference_accepts_a_single_spectrum_object(csv_and_ref):
    csv, ref = csv_and_ref
    s = ACSpectralSweep(str(csv), spectra_type="R",
                              reference=SingleSpectrum(str(ref)))
    assert s.contrast is not None


def test_reference_accepts_a_bare_array(csv_and_ref):
    # The escape hatch for a caller who has aligned the axes themselves.
    csv, _ = csv_and_ref
    values = np.full(N_PIXELS, 50.0)
    s = ACSpectralSweep(str(csv), spectra_type="R", reference=values)
    assert np.allclose(s.reference, values)


def test_bare_array_of_wrong_length_rejected(csv_and_ref):
    csv, _ = csv_and_ref
    with pytest.raises(ValueError, match="bare array"):
        ACSpectralSweep(str(csv), spectra_type="R",
                              reference=np.ones(N_PIXELS + 1))


def test_reference_on_a_different_axis_raises_rather_than_resampling(tmp_path):
    # Interpolating would change the numbers and smooth the data, so it cannot be
    # a default; the message must say what to do instead.
    csv = tmp_path / "scan.csv"
    make_spectral_csv(csv)
    ref = tmp_path / "shifted.csv"
    rows = [",".join(f"{w + 50.0}" for w in WAVELENGTH),
            ",".join("100.0" for _ in WAVELENGTH)]
    ref.write_text("\n".join(rows) + "\n")
    with pytest.raises(ValueError, match="not resampled automatically"):
        ACSpectralSweep(str(csv), spectra_type="R", reference=str(ref))


def test_reference_scale_biases_the_contrast_as_documented(csv_and_ref):
    csv, ref = csv_and_ref
    plain  = ACSpectralSweep(str(csv), spectra_type="R", reference=str(ref))
    scaled = ACSpectralSweep(str(csv), spectra_type="R", reference=str(ref),
                                   reference_scale=2.0)
    # (S - kR)/(kR) is not a rescaling of (S - R)/R -- that is the whole point of
    # requiring a matched exposure.
    assert not np.allclose(scaled.contrast, plain.contrast / 2.0)
    # The factor stays beside the spectrum it qualifies; only the divisor has it in.
    assert np.array_equal(scaled.reference, plain.reference)
    assert np.allclose(scaled.contrast_reference, plain.contrast_reference * 2.0)


@pytest.mark.parametrize("scale", [0.0, -1.0, np.nan])
def test_a_reference_scale_that_cannot_divide_is_refused(csv_and_ref, scale):
    csv, ref = csv_and_ref
    with pytest.raises(ValueError, match="reference_scale"):
        ACSpectralSweep(str(csv), spectra_type="R", reference=str(ref),
                        reference_scale=scale)


# A sample and a reference that sit on the same pedestal.  The contrast of the light
# alone is known exactly, so every test below can ask for it by value.


def test_a_sweep_of_one_point_is_accepted_as_the_reference(csv_and_ref, tmp_path):
    csv, ref = csv_and_ref
    counts = SingleSpectrum(str(ref)).spectra
    one = tmp_path / "one_point.csv"
    make_spectral_csv(one, roi1=counts[:, None], wavelength=WAVELENGTH,
                      params={"V_A": np.array([0.0])})
    sweep = ACSpectralSweep(str(one), spectra_type="R")
    assert sweep.n_sweeps == 1

    from_sweep  = ACSpectralSweep(str(csv), spectra_type="R", reference=sweep)
    from_single = ACSpectralSweep(str(csv), spectra_type="R", reference=str(ref))
    assert from_sweep.reference.shape == (N_PIXELS,)
    assert np.allclose(from_sweep.contrast, from_single.contrast)


PEDESTAL   = 600.0
TRUE_RATIO = 1.25


# Reflected light only: none in the first three pixels, the background window.
LIGHT     = np.where(np.arange(N_PIXELS) < 3, 0.0, 40.0 + np.arange(N_PIXELS))
BG_WINDOW = (float(WAVELENGTH[0]), float(WAVELENGTH[2]))


def _with_counts(counts, **kwargs):
    """A synthetic sweep whose every point holds the same *counts*."""
    return SyntheticSpectralSweep(
        spectra=np.repeat(counts[:, None], N_SWEEPS, axis=1),
        wavelength=WAVELENGTH, spectra_type="R", **kwargs)


DARK = {"bg_spectrum": np.full(N_PIXELS, PEDESTAL)}


@pytest.mark.filterwarnings("ignore:.*reference pixel")
@pytest.mark.parametrize("background, scale, pedestal", [
    ({"bg_region_nm": BG_WINDOW},         None, PEDESTAL),
    (DARK,                                None, PEDESTAL),
    (DARK,                                1.0,  PEDESTAL),
    ({"bg_region_nm": BG_WINDOW, **DARK}, None, PEDESTAL),
    # Half the exposure: half the light, on whatever pedestal that exposure has.
    ({"bg_region_nm": BG_WINDOW},         2.0,  PEDESTAL),
    ({"bg_region_nm": BG_WINDOW},         2.0,  0.8 * PEDESTAL),
    ({"bg_region_nm": BG_WINDOW},         2.0,  0.5 * PEDESTAL),
], ids=["window", "spectrum", "spectrum-scale-1", "both", "half-exposure-same-pedestal",
        "half-exposure-lower-pedestal", "half-exposure-half-pedestal"])
def test_the_background_comes_off_both_halves_of_a_contrast(background, scale, pedestal):
    k = 1.0 if scale is None else scale
    s = _with_counts(TRUE_RATIO * LIGHT + PEDESTAL,
                     reference=LIGHT / k + pedestal, reference_scale=scale,
                     **background)
    lit = LIGHT > 0
    assert np.allclose(s.contrast[lit], TRUE_RATIO - 1.0)
    assert np.allclose(s.contrast_reference[lit], LIGHT[lit])
    # Dark pixels have no light to divide by, so they are reported, not invented.
    assert np.array_equal(s.reference_guarded, ~lit)
    # The reference itself stays as it was measured.
    assert np.allclose(s.reference, LIGHT / k + pedestal)


def test_a_window_and_a_spectrum_together_remove_one_pedestal():
    s = _with_counts(LIGHT + PEDESTAL, bg_region_nm=BG_WINDOW,
                     bg_spectrum=np.full(N_PIXELS, PEDESTAL))
    assert np.allclose(s.spectra_bg, LIGHT[:, None])


def test_bg_spectrum_refuses_a_reference_already_corrected(csv_and_ref):
    # Subtracting a second time would leave the reference below its own zero.
    csv, ref = csv_and_ref
    corrected = SingleSpectrum(str(ref), bg_region_nm=BG_WINDOW)
    with pytest.raises(ValueError, match="already background-subtracted"):
        ACSpectralSweep(str(csv), spectra_type="R", reference=corrected,
                        bg_spectrum=np.full(N_PIXELS, 10.0))


@pytest.mark.parametrize("window", [{}, {"bg_region_nm": BG_WINDOW}],
                         ids=["alone", "with-a-window"])
def test_a_measured_background_is_refused_for_another_exposure(window):
    # One dark spectrum belongs to one exposure; a factor of 2 says the reference
    # had a different one.
    with pytest.raises(ValueError, match="bg_region_nm"):
        _with_counts(LIGHT + PEDESTAL, reference=LIGHT / 2 + PEDESTAL,
                     reference_scale=2.0, **DARK, **window)


def test_a_background_off_the_reference_alone_is_refused(csv_and_ref):
    csv, ref = csv_and_ref
    corrected = SingleSpectrum(str(ref), bg_region_nm=BG_WINDOW)
    with pytest.raises(ValueError, match="this scan is not"):
        ACSpectralSweep(str(csv), spectra_type="R", reference=corrected)


def test_a_contradictory_background_is_refused_before_the_file_is_read(tmp_path):
    # The path does not exist, so reaching the read would raise something else.
    with pytest.raises(ValueError, match="bg_spectrum cannot be combined"):
        ACSpectralSweep(str(tmp_path / "absent.csv"), spectra_type="R",
                        reference=LIGHT, reference_scale=2.0, **DARK)


def _reference_sweep(power, n_points=1):
    """A reference sweep of flat counts recording *power* in µW, or no power at all."""
    rows = {} if power is None else {"Excitation Power": np.full(n_points, power)}
    return SyntheticSpectralSweep(spectra=np.full((N_PIXELS, n_points), 50.0),
                                  wavelength=WAVELENGTH, spectra_type="R",
                                  parameters=rows)


def _sample(power, **kwargs):
    return _with_counts(np.full(N_PIXELS, 60.0),
                        parameters={"Excitation Power": np.asarray(power, float)},
                        **kwargs)


STEADY = [100.0, 100.1, 99.9]


def test_a_reference_taken_at_another_light_power_warns_and_still_loads():
    with pytest.warns(UserWarning, match=r"light power.*reference_scale=1\.25") as caught:
        s = _sample(STEADY, reference=_reference_sweep(80.0))
    assert len(caught) == 1
    # The warning blames the line that built the scan, and corrects nothing.
    assert caught[0].filename == __file__
    assert np.allclose(s.contrast, 60.0 / 50.0 - 1.0)


def test_a_power_ratio_that_changes_along_the_sweep_offers_no_single_factor():
    with pytest.warns(UserWarning, match="No single reference_scale=") as caught:
        _sample([100.0, 200.0, 400.0], reference=_reference_sweep(100.0))
    assert "2 of 3" in str(caught[0].message)


@pytest.mark.parametrize("reference, scale", [
    (_reference_sweep(99.5),    None),   # inside the 1% limit
    (_reference_sweep(80.0),    1.25),   # the factor is stated
    (_reference_sweep(80.0),    1.0),    # and so is "leave it"
    (_reference_sweep(None),    None),   # no power row
    (_reference_sweep(0.0),     None),   # a meter that recorded nothing
    (np.full(N_PIXELS, 50.0),   None),   # not a sweep
    (_reference_sweep(100.0, N_SWEEPS), None),
], ids=["within-limit", "factor-given", "factor-of-one", "no-power-row",
        "zero-power", "array", "point-by-point"])
def test_no_power_warning_when_there_is_nothing_to_report(reference, scale):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _sample(STEADY, reference=reference, reference_scale=scale)


def test_a_reference_corrected_over_the_same_window_is_unchanged(csv_and_ref):
    csv, ref = csv_and_ref
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = ACSpectralSweep(str(csv), spectra_type="R", bg_region_nm=BG_WINDOW,
                            reference=str(ref))
        b = ACSpectralSweep(str(csv), spectra_type="R", bg_region_nm=BG_WINDOW,
                            reference=SingleSpectrum(str(ref), bg_region_nm=BG_WINDOW))
    assert np.allclose(a.contrast, b.contrast, equal_nan=True)


def test_normalising_skips_missing_pixels():
    values = np.array([[np.nan, np.nan], [2.0, np.nan], [6.0, np.nan], [4.0, np.nan]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        by_range = processing.normalise_minmax(values)
        by_peak  = processing.normalise_peak(values)
    assert np.allclose(by_range[1:, 0], [0.0, 1.0, 0.5])
    assert np.allclose(by_peak[1:, 0], [1 / 3, 1.0, 2 / 3])
    assert np.isnan(by_range[0, 0]) and np.isnan(by_range[:, 1]).all()


@pytest.mark.filterwarnings("ignore:.*reference pixel")
def test_a_peak_marker_ignores_the_excluded_pixels():
    bump = TRUE_RATIO * LIGHT
    bump[6] *= 1.5
    s = _with_counts(bump + PEDESTAL, reference=LIGHT + PEDESTAL,
                     bg_region_nm=BG_WINDOW)
    plot = plotting.plot_spectral_series(
        s, x_axis="wavelength", spectra_source="contrast", peak_marker=True)
    drawn = {id(line) for line in plot.lines}
    markers = [l for l in plot.ax.lines if id(l) not in drawn]
    assert markers and all(m.get_xdata()[0] == WAVELENGTH[6] for m in markers)
    plt.close(plot.fig)


def test_bg_spectrum_alone_populates_energy_spectra_bg(csv_and_ref):
    csv, _ = csv_and_ref
    bg = np.full(N_PIXELS, 3.0)
    s = ACSpectralSweep(str(csv), spectra_type="PL", bg_spectrum=bg)
    assert s.energy_spectra_bg is not None
    assert s.best_energy_spectra is s.energy_spectra_bg
    # Raw arrays are never mutated after load.
    assert np.allclose(s.spectra[:, 0], [_roi1(r, 0) for r in range(N_PIXELS)])


@pytest.mark.filterwarnings("ignore:apply_jacobian=True with no background")
def test_jacobian_never_applied_to_contrast(csv_and_ref):
    # No background here on purpose: this checks the ratio, and the missing-
    # background warning is asserted on in test_jacobian_background.
    csv, ref = csv_and_ref
    off = ACSpectralSweep(str(csv), spectra_type="R", reference=str(ref),
                                apply_jacobian=False)
    on  = ACSpectralSweep(str(csv), spectra_type="R", reference=str(ref),
                                apply_jacobian=True)
    assert np.allclose(on.energy_contrast, off.energy_contrast)
    # ...while the ordinary energy spectra do respond to it.
    assert not np.allclose(on.energy_spectra, off.energy_spectra)


def test_best_energy_spectra_never_returns_the_contrast(csv_and_ref):
    csv, ref = csv_and_ref
    s = ACSpectralSweep(str(csv), spectra_type="R", reference=str(ref))
    assert s.best_energy_spectra is s.energy_spectra
    assert not np.allclose(s.best_energy_spectra, s.energy_contrast)


def test_spectra_type_not_mutated_by_supplying_a_reference(csv_and_ref):
    csv, ref = csv_and_ref
    s = ACSpectralSweep(str(csv), spectra_type="R", reference=str(ref))
    assert s.spectra_type == "R"
    # The subject here is that spectra_type survives a reference=, not the
    # wording: a CCD records counts whichever beam produced them, so the raw
    # array is an intensity and only the derived contrast is a ratio.
    assert s.signal_label == "Reflected intensity (counts)"
    assert s.contrast_label == r"$\Delta R/R_0$"


def test_contrast_label_follows_the_mode(csv_and_ref):
    csv, ref = csv_and_ref
    s = ACSpectralSweep(str(csv), spectra_type="R", reference=str(ref),
                              contrast="ratio")
    assert s.contrast_label == r"$R/R_0$"
    assert np.allclose(s.contrast,
                       s.spectra / s.reference[:, None])


def test_contrast_reachable_through_the_plotting_registry(csv_and_ref):
    from leman import plotting
    csv, ref = csv_and_ref
    s = ACSpectralSweep(str(csv), spectra_type="R", reference=str(ref))
    assert np.allclose(plotting._resolve_spectra(s, "contrast", "energy"),
                       s.energy_contrast)
    # And is unavailable, with a pointed message, when no reference was given.
    plain = ACSpectralSweep(str(csv), spectra_type="R")
    with pytest.raises(ValueError, match="reference="):
        plotting._resolve_spectra(plain, "contrast", "energy")


# ---------------------------------------------------------------------------
# One end-to-end check against the committed reflectance pair
# ---------------------------------------------------------------------------


def test_real_substrate_reference_shares_the_sample_axis():
    # The committed pair is same-session, so the axes match element-wise and no
    # resampling question arises.  Reading the 22 KB reference is cheap; the
    # 314 MB sample sweep is deliberately not loaded here.
    ref = SingleSpectrum(
        str(DATA / "reflectance-contrast" / "substrate_26_07_24_18_20_15.csv"))
    assert ref.n_pixels == 1340
    assert ref.wavelength[0] == pytest.approx(656.906, abs=1e-3)
    assert ref.wavelength[-1] == pytest.approx(781.759, abs=1e-3)
    # Every pixel is usable, so the contrast has no guarded gaps.
    assert (ref.best_spectra > 0).all()


@pytest.mark.filterwarnings("ignore:.*reference pixel")
def test_the_committed_pair_has_a_positive_contrast_in_band():
    # Both spectra sit on about 625 counts, read off the end of the axis where
    # neither holds any light.  Taken off the sample alone, the same band reads
    # -0.28 and the feature changes sign.
    folder = DATA / "reflectance-contrast"
    s = ACSpectralSweep(
        str(folder / "sample_truncated_26_07_24_17_55_47_iter_0.csv"),
        spectra_type="R", bg_region_nm=(775.0, 781.0),
        reference=str(folder / "substrate_26_07_24_18_20_15.csv"))
    band = (s.wavelength >= 690) & (s.wavelength <= 760)
    assert np.nanmedian(s.contrast[band]) == pytest.approx(0.380, abs=0.005)


def test_a_contrast_refuses_a_background_of_several_spectra(csv_and_ref):
    csv, ref = csv_and_ref
    dark = ACSpectralSweep(str(csv), spectra_type="R")
    with pytest.raises(ValueError, match=f"holds {N_SWEEPS} spectra"):
        ACSpectralSweep(str(csv), spectra_type="R", reference=str(ref),
                        bg_spectrum=dark)

    # Without a reference, each spectrum is the background of one sweep point.
    alone = ACSpectralSweep(str(csv), spectra_type="R", bg_spectrum=dark)
    assert np.allclose(alone.spectra_bg, 0.0)


def test_a_contrast_takes_a_background_sweep_of_one_point(csv_and_ref, tmp_path):
    csv, ref = csv_and_ref
    one = tmp_path / "dark.csv"
    make_spectral_csv(one, params={"V_A": [0.0]}, roi1=np.full((N_PIXELS, 1), 2.0))
    scan = ACSpectralSweep(str(csv), spectra_type="R", reference=str(ref),
                           bg_spectrum=ACSpectralSweep(str(one), spectra_type="R"))
    assert np.allclose(scan.contrast_reference, scan.reference - 2.0)
