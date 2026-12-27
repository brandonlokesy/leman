# 0045 — The cloud analysis uses the background region the image declares

| | |
|---|---|
| **Status** | Accepted |
| **Date** | 2026-12-27 |
| **Audit** | A40 |

## Context

A background region can be declared in two places: on the loader (`ACImg`, `ACImgSweep`)
and on the analysis call (`analyse_diffusion_cloud`, `analyse_diffusion_sequence`). The
analysis read the file's own counts and applied only the region passed to it, so one
declared on the loader did nothing. The threshold is a fraction of the image maximum, so
with the pedestal left in, the "cloud" was the whole image. On
`examples/data/exciton-diffusion/power_dep_iter_0004.csv` (`keep_largest=True`, no
smoothing, region `[412:512, 412:512]`) that is 261121 px² against 1058 px².

The raw counts were read to avoid subtracting twice (A5). That cannot happen: the region's
median is zero after the first subtraction, so a second one takes off nothing (1e-14 counts
measured).

## Decision

1. The analysis starts from the corrected frame wherever the object carries a region:
   `image.img` for a single image, `_resolve_frame(scan, i)` under its `"best"` rule for a
   sequence. That is the rule `ImageSequencePanel` already follows.
2. A region passed to the analysis replaces the declared one. Both take off a constant, so
   subtracting the second from the already corrected frame gives exactly the frame that the
   second alone gives.
3. An image or scan that declares nothing is analysed as it is.

## Rejected

- **Refusing a region given in both places.** The two agree by construction, and existing
  notebooks pass it to the analysis.
- **Warning that the declared region is unused.** It leaves the wrong area as the default
  answer.
- **A `frame_source=` argument on the analysis.** An uncorrected cloud is still available by
  passing `scan.load_frame(i)`.

## Consequences

An area, centroid or second moment computed from a loader with `bg_region=` and no region on
the analysis call changes, and the earlier value has to be recomputed.
