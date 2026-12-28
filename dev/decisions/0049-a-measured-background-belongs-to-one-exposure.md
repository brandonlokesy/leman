# 0049 — A measured background belongs to one exposure

| | |
|---|---|
| **Status** | Accepted |
| **Date** | 2026-12-28 |
| **Audit** | A70 · supersedes point 3 of `0043` |

## Context

`0043` point 3 formed the reference of a contrast as `k·(R − B)`, taking the detector's
background `B` not to depend on the exposure that `k = reference_scale` accounts for.
Brandon, 2026-12-28: the background counts do change with exposure time.

Two arguments remove a background, and only one of them is affected:

- `bg_region_nm=` / `bg_region_eV=` read a level off **each spectrum's own** dark window.
  The sample gives its background and the reference gives the reference's, whatever the two
  exposures were.
- `bg_spectrum=` is **one** separately measured spectrum, subtracted from both. It was taken
  at one exposure, so beside a `reference_scale=` that says the exposures differ it is wrong
  for one of the two.

On the committed pair, with the reference recomputed as if taken at half the exposure and a
quarter of the 625 background counts growing with exposure, the contrast of one sweep point
over 690–760 nm reads +0.374 with `bg_spectrum=` and +0.172 with `bg_region_nm=`; +0.172 is
right.

## Decision

1. **`bg_spectrum=` with a `reference_scale=` other than 1 is refused**, naming
   `bg_region_nm=` / `bg_region_eV=` as the way to do it. A factor of 1 says the exposures
   match, so it passes.
2. **A reference loaded with a background of its own is refused when the scan has none.**
   The pedestal would stay in the sample alone: 0.647 where the contrast is 0.1.
3. **Both are checked before the file is read**, with the other argument checks.
4. The rest of `0043` stands.

## Rejected

- **`k·R − B`.** Right only if the whole background is proportional to exposure. If it is a
  fixed offset it is wrong by `(k − 1)·B`: −0.300 on the pair above, where +0.172 is right.
- **Scaling `B` by the exposure ratio.** Same assumption, and `k` also carries a difference
  in light power, which does not change the background.
- **A background argument of the reference's own.** Correct, and more to learn for a case the
  group avoids: sample and reference are meant to share an exposure.
- **A warning.** The number is wrong and a correct route exists, so there is nothing to
  proceed with.

## Consequences

- `reference_scale=` for a difference in **light power** at one exposure is refused beside
  `bg_spectrum=` too, although `k·(R − B)` is right there. The factor does not say which of
  the two it stands for. A window serves both.
- An archive written with both arguments still opens; rebuilding its contrast from the stored
  values is refused.

## Load-bearing choices

Point 1 rests on `bg_spectrum` being taken at the sample's exposure. No export records an
exposure time, so that cannot be checked.
