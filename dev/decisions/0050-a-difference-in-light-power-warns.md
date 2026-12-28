# 0050 — A difference in light power between sample and reference warns

| | |
|---|---|
| **Status** | Accepted |
| **Date** | 2026-12-28 |
| **Audit** | A70 |

## Context

A contrast needs the sample and the reference to have been taken at the same light power.
The group sometimes loads the reference as a sweep rather than as a two-row file **because**
the sweep export records that power (`Excitation Power`), and the package read both values
without comparing them. 1% more light on the sample moves a contrast of 0.38 by 0.014.

Over the 50 points of the committed reflectance sweep the recorded power stays within about
0.1%, so a comparison at the 1% level means something.

## Decision

1. **When the reference is a sweep and both record a power, the two are compared**: against
   the one value of a one-point reference, or point by point.
2. **Above 1% it warns, once, with the ratio.** The scan loads and nothing is corrected. The
   limit is one constant, `_POWER_MISMATCH`, expected to be adjusted if it proves too
   sensitive.
3. **Giving `reference_scale=` turns the comparison off**, 1 included: the caller has stated
   the factor.
4. **The message suggests a factor only when the ratio holds along the sweep**, and says that
   it assumes equal exposure times.

## Rejected

- **Refusing.** Brandon, 2026-12-28: the check must not stop anyone from loading a file.
- **Applying the ratio.** Loading is not deciding, and the exposure time, the other half of
  the factor, is in no file.
- **Comparing medians.** It would miss a sample whose power is swept or drifts.
- **Warning that a reference records no power.** That is every two-row file.
- **`PD_V`.** Not a power (Brandon, 2026-12-28).

## Load-bearing choices

The µW calibration of `Excitation Power` may not hold for white light. The ratio does not
depend on it as long as both files use the same scale, which they do unless `curated_scales=`
is given to one and not the other.
