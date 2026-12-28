# 0043 — A contrast takes its background off both spectra

| | |
|---|---|
| **Status** | Accepted · point 3 superseded by 0049 |
| **Date** | 2026-12-27 |
| **Audit** | A32 |

## Context

`bg_region_nm=` and `bg_spectrum=` were subtracted from the sample only. A contrast
divides one spectrum by the other, so a pedestal left in the reference is not an offset
in the result: it changes its size and can change its sign. On the committed pair
(`examples/data/reflectance-contrast`, both spectra on about 625 counts) the median
contrast over 690–760 nm read −0.275 with the background window at 775–781 nm, and reads
+0.380 with the same window applied to both.

Given together, the two arguments also removed one pedestal twice, because the window
mean was read before `bg_spectrum` had been taken off.

## Decision

1. **Every background given to a scan is taken off its reference as well**, through one
   function (`_SpectralSweep._subtract_backgrounds`) that both arrays pass through.
2. **`bg_spectrum` first, then the window mean of what remains.**
3. **`reference_scale` multiplies what is left: `k·(R − B)`.** The pedestal belongs to the
   detector and is taken not to depend on the exposure that `k` accounts for.
4. **`scan.reference` is the spectrum as supplied.** The array divided by is
   `scan.contrast_reference`.
5. **A `SingleSpectrum` that was loaded with its own window is refused beside
   `bg_spectrum`**, which would come off it a second time. Beside a window it is accepted:
   a second window mean is zero.
6. **The archive layout does not change.** `/auxiliary/reference` still holds `k·R` with
   `scale_applied`; `read_sweep` divides it back out, so older and newer files both return
   the measured spectrum and the factor separately.

## Rejected

- **Warning, and leaving the reference alone.** The uncorrected result has no use: nobody
  wants a contrast between a corrected and an uncorrected spectrum.
- **A `reference_bg_region=` of its own.** The two spectra share an axis and a detector,
  so a second window would be one more way for them to differ.
- **Subtracting from a reference only when it looks uncorrected.** That is a guess about
  data. A bare array carries no record of what was done to it, so the docstring asks for
  the reference as measured.
- **Storing the unscaled reference in the archive.** Cleaner on disk, but a reader from
  before the change would return it with no scale and no error, which by the rule in
  `hdf5.py` needs a new major version and refuses every existing file.

## Consequences

- A contrast loaded with a background option before this change has to be recomputed.
- Pixels where the reference holds no light are now excluded (`NaN`, reported in
  `reference_guarded`), where the pedestal used to stand in for a signal. On the
  committed pair that is 41 of 1340. `normalise_peak`, `normalise_minmax` and the peak
  marker of `plot_spectral_series` skip them.
- `reference_scale` must be positive and finite.
- `cosmic_rays=` still repairs the sample only.

## Load-bearing choices

Point 3. If the pedestal turns out to scale with exposure, the right form for
`bg_spectrum` is `k·R − B` for a `B` taken at the sample's exposure. The window route does
not depend on this, because each spectrum's own mean is used.
