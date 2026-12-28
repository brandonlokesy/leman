# 0051 — The scatter of the points sets the error of a fitted line

| | |
|---|---|
| **Status** | Accepted · point 4 amended by 0054 |
| **Date** | 2026-12-28 |
| **Audit** | A54 |

## Context

`_dipole_wls` fits peak energy against field, weighting each point by `1/σ²`, where `σ` is
the uncertainty of that spectrum's peak centre. It passed `absolute_sigma=True`, so the
error of the slope followed from the `σ` and the fields alone, and did not depend on how far
the points lie from the line.

A `σ` covers the noise inside one spectrum. On `examples/data/stark-shift`, within ±75 mV/nm,
9 of 27 points lie within one `σ` of the line where about 18 should, and the reduced χ² is
10.5. The dipole length was quoted as 0.5044 ± 0.0006 nm. In 4000 simulated repeats with
that much scatter, an error of that size contains the true value 24% of the time, and the
one below 68%.

## Decision

1. **The error is `curve_fit`'s default, `absolute_sigma=False`** (Brandon, 2026-12-28). The
   `σ` set the weights; the scatter about the line sets the size. It equals the old error
   times √χ²ᵣ: ±0.0019 nm on that file. The slope does not change.
2. **The reduced χ² is returned and printed beside it**, as `reduced_chi2` on `DipoleResult`
   and `EnergyShiftSegment`.
3. **`"bootstrap"` draws from the same scatter**, `σ·√χ²ᵣ`, so the two methods agree.
4. **A point without a `σ` is left out of the fit** when at least two others have one. It had
   no weight, and `curve_fit` would count it as a measurement and shrink the error.
5. **Two points give a slope and no error (`NaN`).** There is no scatter to measure.

`extract_amplitude_scaling` has no error bars to use and already worked this way.

## Rejected

- **Keeping the old error and printing χ²ᵣ beside it.** The reader has to know that 10.5
  makes the quoted error unusable.
- **Never letting the error fall below what the `σ` give.** Safer when few points happen to
  lie close to the line, and it was the first version written. `curve_fit`'s own rule was
  preferred: it is the documented behaviour of the function that does the fit.
- **Adding one extra scatter term to every `σ²`** until χ²ᵣ is 1. It gives 0.5050 ± 0.0017 nm
  with 0.29 meV, a readable number, but it moves the length as well as its error.
- **An unweighted fit.** One point with a 15.6 meV `σ` moves the length to 0.5235 nm.

## Load-bearing choices

The rule treats the scatter as random. On the committed file neighbouring points tend to
fall on the same side of the line, and the length goes from 0.497 to 0.505 nm as the field
range widens from ±40 to ±100 mV/nm, so the error may still be too small. χ²ᵣ is printed for
that reason.
