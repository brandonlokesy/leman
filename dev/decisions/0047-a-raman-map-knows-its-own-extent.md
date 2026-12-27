# 0047 — A Raman map supplies its own `extent`

| | |
|---|---|
| **Status** | Accepted |
| **Date** | 2026-12-27 |
| **Audit** | A46 |

## Context

0026 gave `plot_image` an `extent=`, the coordinates of the image's **outer edges**, and its
docstring, its example and the Raman notebook all filled it with
`(x.min(), x.max(), y.min(), y.max())`. Those are the centres of the outermost pixels. The
picture is then squeezed by one step along each axis, and every pixel but the middle one is
drawn off its true position. On the committed 10 × 8 map, a position read off the plot and
given to `RamanMap.nearest_index` returned a neighbouring pixel over 39% of the area.

## Decision

`RamanMap.extent` returns the edges, half a step beyond the first and last position on each
axis. The `plot_image` docstring and the notebook use it.

## Rejected

- **Having `plot_image` widen the given `extent` itself.** `extent` means edges in
  matplotlib, and a caller who already passes edges would get a wrong map.
- **Drawing with `pcolormesh`, which takes centres.** `plot_image` returns an `AxesImage`
  that callers restyle, and the camera images it also draws have no coordinates.

## Consequences

Any figure drawn with the earlier recipe has its axis numbers off by up to half a step at
the edges. The map's values and indices are unaffected.
