# 0046 — A spectral map refuses a sweep that turns back on itself

| | |
|---|---|
| **Status** | Accepted, until hysteresis sweeps are supported · Amended by 0052 |
| **Date** | 2026-12-27 |
| **Audit** | A45 |

## Context

`plot_spectral_map` places each row at its sweep coordinate. A sweep that goes up and comes
back visits every coordinate twice, so the return half is drawn over the outward half and
the figure shows one direction with no sign of the other. The group measures such loops:
one up and one down, a full loop through zero, and repeated loops.

## Decision

A flat sweep whose y-axis turns back is refused, and the message names `y_axis="index"`,
which draws every point in the order it was measured. "Turns back" means retreating by more
than half a typical step (and more than the axis's own reading scatter), the distance at
which `nearest_index` already says a value is not at a point. Meter noise on a one-way sweep
stays below that.

The two directions are never merged or averaged.

## Rejected

- **A warning.** Loading already warns that the sweep axis repeats, and the figure is still
  half missing.
- **Drawing both directions side by side.** Wanted, and a design of its own: whether the
  turning points are declared or detected, how a point is named once a voltage no longer
  identifies it, and what a repeated loop looks like.
- **Refusing every repeated coordinate.** A plateau or a nest read on its slow axis repeats
  without turning back, and loading already describes both.

## Consequences

An undeclared nest read on its fast axis is refused as well, since that axis restarts on
every row. So is a quantity that was held still, whose readings go up and down by scatter
alone. Neither made a readable map.
