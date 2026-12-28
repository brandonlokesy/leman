# 0048 — The min/max slope method is removed

| | |
|---|---|
| **Status** | Accepted |
| **Date** | 2026-12-28 |
| **Audit** | A53 |

## Context

The straight-line fits offered `"minmax"` beside weighted least squares and the bootstrap:
the steepest and the shallowest line that still pass through every error bar, with half the
difference between them as the uncertainty.

Such lines exist only when the points lie within their error bars of one line. The error bar
on a fitted peak centre is the counting noise of that spectrum, and measured centres scatter
by more than that: on the committed Stark sweep 9 of 27 points are within one error bar of
the line. The linear program then has no solution without slack, the heavy penalty on slack
drives both searches to the same line, and the uncertainty comes out as exactly 0.

## Decision

`"minmax"` is removed from `extract_dipole_length`, `extract_dipole_lengths`,
`extract_amplitude_scaling` and `extract_energy_shift`. Passing it is refused, with the
methods that remain.

## Rejected

- **Widening every error bar until a line fits, then taking the extremes.** The result is a
  statement about the widest outlier, and it grows with the number of points, where an
  uncertainty should shrink.
- **Keeping it with a warning when no line passes through all the bars.** That is the usual
  case, so the method would warn nearly always and return a number nobody should quote.

## Consequences

An uncertainty that was reported with `method="minmax"` cannot be reproduced and was not
meaningful. The slope that came with it was an unweighted fit, so it also differs from the
`"wls"` slope. No notebook in the repository used it.
