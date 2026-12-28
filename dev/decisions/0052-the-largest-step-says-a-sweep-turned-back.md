# 0052 — The largest step decides whether a sweep turned back

| | |
|---|---|
| **Status** | Accepted · Amended by 0053 |
| **Date** | 2026-12-28 |
| **Audit** | A71 · amends `0046` |

## Context

`0046` refuses a map whose axis retreats by more than half a *typical* step, the median. With
several spectra at each setting most steps are the meter's scatter, so the median is the
scatter and half of it is exceeded by the scatter itself. Forty simulated one-way sweeps of
ten settings from 10 to 100, drawn:

| Spectra per setting | median step, 0.1% noise | median step, 1% noise | largest step, either |
|---|---|---|---|
| 1 | 40 | 40 | 40 |
| 2 | 18 | 11 | 40 |
| 3 | 3 | 0 | 40 |
| 5 | 0 | 0 | 40 |

## Decision

The limit is half the **largest** step. The rest of `0046` stands.

## Rejected

- **The median of the steps above a tenth, or a quarter, of the largest.** Refuses more
  one-way sweeps than the largest step does, and misses the same partial returns.
- **Judging the sweep on a logarithmic scale as well.** It would catch the returns this
  misses, and refuse a power sweep that begins with a few readings near zero.
- **Averaging the repeats first.** Needs to know which readings are repeats, which is the
  question being asked.

## Consequences

- A return shorter than half the largest step is drawn. That takes steps of very different
  size: 100, 50, 20, 10, 5, 2, 1, 2, 5, 10 is drawn, and the same sweep continued to 50 is
  refused. Recorded as open in **A75**.
- A one-way sweep whose scatter reaches half its largest step is still refused. Of 300
  sweeps of 30 settings from 10 to 300, five spectra each at 1% noise, 25% are drawn.
