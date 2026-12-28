# 0054 — Three points need an error bar before the ones without are left out

| | |
|---|---|
| **Status** | Accepted |
| **Date** | 2026-12-28 |
| **Audit** | A77 · amends point 4 of `0051` |

## Context

`0051` leaves a point without a `σ` out of the line when at least two others have one. A line
passes through any two points, so with exactly two the other points are ignored and nothing
shows it: 21 points on a slope of +4.0e-4 eV/(mV/nm), of which only two neighbours have a `σ`
and lie 4 meV above and below the line, gave −4.0e-4 with R² = 1.000.

## Decision

1. **Points without a `σ` are left out when at least three others have one.** With fewer, every
   point is fitted alike. The case above gives 3.995e-4 ± 0.05e-4 from all 21.
2. **The points left out are named in a warning**, with the reason, by `extract_dipole_length`,
   `extract_dipole_lengths` and `extract_energy_shift` (Brandon, 2026-12-28).

## Rejected

- **A higher number.** Three is the fewest that leaves a distance from the line to measure, and
  nothing in the data singles out a larger one.
- **Always fitting every point alike when any lacks a `σ`.** One failed estimate would then
  throw away the weights of a whole sweep.
- **`print`.** The other fits of the package say what they excluded through a `UserWarning`,
  which a script can silence or turn into an error.

## Consequences

A range of exactly two points is fitted as before, and has no uncertainty.
