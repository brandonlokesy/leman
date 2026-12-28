# 0053 — A map allows a retreat of 5% of the travel

| | |
|---|---|
| **Status** | Accepted |
| **Date** | 2026-12-28 |
| **Audit** | A75 · amends `0052` |

## Context

`0052` refuses a map whose axis retreats by more than half its largest step. In a finely
stepped sweep the steps are smaller than the meter's scatter, so the largest step is scatter
too, and the furthest reading so far runs ahead of the sweep by more than half of it. One-way
sweeps from 1 to 100, 150 of each, share drawn:

| Settings × spectra each | Noise | half the largest step | and 3% of the travel | and 5% | and 10% |
|---|---|---|---|---|---|
| 200 × 1 | 0.5% | 54% | 100% | 100% | 100% |
| 400 × 1 | 0.5% | 0% | 100% | 100% | 100% |
| 1000 × 1 | 0.2% | 1% | 100% | 100% | 100% |
| 400 × 1 | 1% | 0% | 43% | 100% | 100% |
| 1000 × 1 | 1% | 0% | 1% | 97% | 100% |
| 30 × 10 | 1% | 3% | 11% | 99% | 100% |

## Decision

A sweep has turned back when it retreats by more than half its largest step **and** by more
than 5% of its travel (Brandon, 2026-12-28).

## Rejected

- **3% of the travel.** Refuses most fine sweeps at 1% noise.
- **10%.** Draws 3% more of one case, and gives up returns twice as long.
- **A limit from the scatter itself.** The scatter has to be told from the steps first, and
  a fine sweep does not show the difference.

## Consequences

- A return of 5% of the travel or less is drawn over the rows before it. One step back at the
  end of an evenly spaced 21-point sweep is exactly that.
- What `0052` gives up is unchanged. Both are in **A75**.
