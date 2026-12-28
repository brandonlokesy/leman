"""
Tests for the diffusion-cloud analysis and its plots.

The background is the part with two places to declare it: on the loader, when the
image is read, and on the analysis call.  Either one alone has to be enough, both
together have to remove one pedestal, and ``DiffusionResult.image`` has to carry the
array that was actually analysed, which is what a caller should display.
"""

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pytest

from leman import plotting
from leman.diffusion import (
    DiffusionSequenceResult,
    analyse_diffusion_cloud,
    analyse_diffusion_sequence,
)
from leman.loaders import ACImg, ACImgSweep

BG_LEVEL  = 50.0
BG_REGION = (slice(0, 3), slice(0, 3))  # flat corner patch, away from the cloud


def _make_image(tmp_path):
    img = np.full((10, 10), BG_LEVEL)
    img[5:8, 5:8] += 500.0  # bright "cloud", well above background + threshold
    path = tmp_path / "frame.csv"
    np.savetxt(path, img, delimiter=",")
    return path


def test_loader_bg_region_is_a_single_subtraction(tmp_path):
    # Sanity check on the loader itself, independent of the diffusion code:
    # bg_region at construction leaves that patch at ~0 exactly once.
    image = ACImg(_make_image(tmp_path), bg_region=BG_REGION)
    assert np.allclose(image.img[BG_REGION], 0.0, atol=1e-9)
    assert np.allclose(image.img_raw[BG_REGION], BG_LEVEL, atol=1e-9)


def test_analyse_diffusion_cloud_does_not_double_subtract(tmp_path):
    image = ACImg(_make_image(tmp_path), bg_region=BG_REGION)

    result = analyse_diffusion_cloud(image, bg_region=BG_REGION, smooth_sigma=0.0)

    # A second subtraction of the same already-corrected region would drive
    # it to -BG_LEVEL instead of leaving it at ~0.
    assert np.allclose(result.image[BG_REGION], 0.0, atol=1e-9)
    assert not np.allclose(result.image[BG_REGION], -BG_LEVEL, atol=1e-3)
    # The cloud itself is unaffected either way.
    assert result.area_px2 > 0


def test_analyse_diffusion_cloud_on_a_bare_array_still_subtracts_once(tmp_path):
    # A caller who was never handed an _ACImg (a raw array) must
    # still get exactly one subtraction, not zero.
    img = np.full((10, 10), BG_LEVEL)
    img[5:8, 5:8] += 500.0

    result = analyse_diffusion_cloud(img, bg_region=BG_REGION, smooth_sigma=0.0)
    assert np.allclose(result.image[BG_REGION], 0.0, atol=1e-9)


CLOUD_AREA = 9.0            # _make_image's 3 x 3 patch, whatever it sits on


def test_a_region_declared_on_the_image_reaches_the_analysis(tmp_path):
    # Without it the threshold is a fraction of the pedestal and the "cloud" is the
    # whole frame.
    path = tmp_path / "frame.csv"
    img  = np.full((10, 10), 600.0)
    img[5:8, 5:8] += 500.0
    np.savetxt(path, img, delimiter=",")

    declared = analyse_diffusion_cloud(ACImg(path, bg_region=BG_REGION))
    passed   = analyse_diffusion_cloud(ACImg(path), bg_region=BG_REGION)
    assert declared.area_px2 == passed.area_px2 == CLOUD_AREA
    assert np.array_equal(declared.image, passed.image)


def test_a_region_declared_on_the_scan_reaches_every_frame(tmp_path):
    for i in range(3):
        img = np.full((10, 10), 600.0)
        img[5:8, 5:8] += 500.0 + i
        np.savetxt(tmp_path / f"pl_iter_{i}.csv", img, delimiter=",")
    kwargs = dict(smooth_sigma=0.0)

    declared = analyse_diffusion_sequence(
        ACImgSweep(tmp_path, prefix="pl_", bg_region=BG_REGION), **kwargs)
    passed   = analyse_diffusion_sequence(
        ACImgSweep(tmp_path, prefix="pl_"), bg_region=BG_REGION, **kwargs)
    assert [f.area_px2 for f in declared.frames] == [CLOUD_AREA] * 3
    assert [f.area_px2 for f in passed.frames]   == [CLOUD_AREA] * 3


def test_a_region_given_to_the_analysis_replaces_the_declared_one(tmp_path):
    # Two different patches, 50 counts apart.  The result is the one asked for here,
    # not the sum of both.
    path = tmp_path / "frame.csv"
    img  = np.full((10, 10), 600.0)
    img[:3, 7:] = 650.0
    img[5:8, 5:8] += 500.0
    np.savetxt(path, img, delimiter=",")
    other = (slice(0, 3), slice(7, 10))

    result = analyse_diffusion_cloud(ACImg(path, bg_region=BG_REGION), bg_region=other)
    assert np.allclose(result.image, img - 650.0)


@pytest.mark.parametrize("stat", ["Median", "mediam", "max"])
def test_a_misspelt_statistic_is_refused(tmp_path, stat):
    # Taken for the mean, it lets one cosmic ray in the patch move the level.
    path = _make_image(tmp_path)
    with pytest.raises(ValueError, match="bg_stat"):
        analyse_diffusion_cloud(ACImg(path), bg_region=BG_REGION, bg_stat=stat)
    with pytest.raises(ValueError, match="bg_stat"):
        ACImg(path, bg_region=BG_REGION, bg_stat=stat)


@pytest.mark.parametrize("region, message", [
    (((0, 3), (0, 3)),                 "two slices"),       # indexes 2 pixels
    (slice(0, 3),                      "two slices"),
    ((slice(0, 3), 2),                 "two slices"),
    ((slice(20, 30), slice(0, 3)),     "does not lie inside"),   # median of nothing
    ((slice(8, 12), slice(0, 3)),      "does not lie inside"),
    ((slice(3, 3), slice(0, 3)),       "does not lie inside"),
])
def test_a_region_that_is_not_a_patch_of_the_image_is_refused(tmp_path, region, message):
    path = _make_image(tmp_path)
    with pytest.raises(ValueError, match=message):
        ACImg(path, bg_region=region)
    with pytest.raises(ValueError, match=message):
        analyse_diffusion_cloud(ACImg(path), bg_region=region)


def test_a_region_may_count_from_the_far_edge(tmp_path):
    path   = _make_image(tmp_path)
    region = (slice(-2, None), slice(None, 3))
    assert np.allclose(ACImg(path, bg_region=region).img[region], 0.0)


def test_plot_diffusion_cloud_displays_the_same_array_it_analysed(tmp_path):
    image = ACImg(_make_image(tmp_path), bg_region=BG_REGION)

    fig, ax, result = plotting.plot_diffusion_cloud(
        image, bg_region=BG_REGION, smooth_sigma=0.0, laser_annotation=False,
    )
    assert np.allclose(result.image[BG_REGION], 0.0, atol=1e-9)

    displayed = np.asarray(ax.images[0].get_array())
    assert np.array_equal(displayed, result.image)
    matplotlib.pyplot.close(fig)


def test_plot_diffusion_cloud_with_precomputed_result_uses_its_image(tmp_path):
    image = ACImg(_make_image(tmp_path), bg_region=BG_REGION)
    result = analyse_diffusion_cloud(image, bg_region=BG_REGION, smooth_sigma=0.0)

    fig, ax, result_out = plotting.plot_diffusion_cloud(
        image, result=result, laser_annotation=False,
    )
    assert result_out is result
    displayed = np.asarray(ax.images[0].get_array())
    assert np.array_equal(displayed, result.image)
    matplotlib.pyplot.close(fig)


# ---------------------------------------------------------------------------
# scale_units — the unit pixel_scale was calibrated in (B2)
# ---------------------------------------------------------------------------
#
# pixel_scale converts pixels to a real-space length, and the scale is typically
# calibrated per session against a known laser-spot size, so the unit is the
# caller's choice.  It therefore has to travel with the result: nothing
# downstream can infer it, and before B2 it was accepted and dropped.


def _plain_cloud():
    """A bright square on a dark field — no loader, no background involved."""
    img = np.zeros((20, 20))
    img[8:12, 8:12] = 100.0
    return img


def test_the_real_space_lines_carry_the_unit():
    text = repr(analyse_diffusion_cloud(_plain_cloud(),
                                        pixel_scale=65.0, scale_units="nm"))

    assert "Centroid (nm)" in text
    assert "Area (nm²)" in text          # an area is in the unit squared
    assert "(real)" not in text          # the placeholder this replaced


def test_the_default_unit_is_micrometres():
    text = repr(analyse_diffusion_cloud(_plain_cloud(), pixel_scale=0.065))

    assert "Centroid (µm)" in text
    assert "Area (µm²)" in text


def test_no_scale_means_no_unit_is_printed():
    # The unit must never appear beside a number that is still in pixels.
    text = repr(analyse_diffusion_cloud(_plain_cloud()))

    assert "Centroid (px)" in text
    assert "µm" not in text
    assert "Centroid (" in text and text.count("Centroid") == 1


def test_the_unit_reaches_every_frame_of_a_sequence():
    frames = [_plain_cloud() for _ in range(3)]

    seq = analyse_diffusion_sequence(frames, pixel_scale=65.0, scale_units="nm",
                                     smooth_sigma=0.0)

    assert seq.scale_units == "nm"
    assert all(f.scale_units == "nm" for f in seq.frames)


def test_the_trajectory_plot_labels_its_axis_with_the_unit():
    # The assertion that fails before B2: the label read "Centroid (real)",
    # the word "real" standing where a unit belongs.
    frames = [_plain_cloud() for _ in range(3)]
    seq = analyse_diffusion_sequence(frames, pixel_scale=65.0, scale_units="nm",
                                     smooth_sigma=0.0)

    fig, ax = plotting.plot_centroid_trajectory(seq, use_real=True)

    assert ax.get_ylabel() == "Centroid (nm)"
    assert [line.get_label() for line in ax.lines] == ["x (nm)", "y (nm)"]
    matplotlib.pyplot.close(fig)


def test_the_trajectory_plot_still_says_px_without_a_scale():
    frames = [_plain_cloud() for _ in range(3)]
    seq = analyse_diffusion_sequence(frames, smooth_sigma=0.0)

    fig, ax = plotting.plot_centroid_trajectory(seq, use_real=True)

    # use_real=True but nothing was converted, so the pixel branch holds.
    assert ax.get_ylabel() == "Centroid (px)"
    matplotlib.pyplot.close(fig)


# ---------------------------------------------------------------------------
# One value per frame, one analysis per frame
# ---------------------------------------------------------------------------
#
# Frames, their analyses and their values are paired by position alone.  A wrong
# length is the only sign that they come from different acquisitions, and without a
# check the animation plays on with the wrong labels.


class _Sequence:
    laser_ref = None
    bg_region = None

    def __init__(self, n_frames):
        self.n_frames = n_frames

    def load_frame(self, idx):
        return _plain_cloud()


@pytest.mark.parametrize("values", [[1.0, 2.0], [1.0, 2.0, 3.0, 4.0], 5.0,
                                    [[1.0], [2.0], [3.0]]])
def test_values_that_are_not_one_per_frame_are_refused(values):
    scan   = _Sequence(3)
    result = analyse_diffusion_sequence(scan)
    message = r"var_array needs one value per frame, so shape \(3,\)"
    figures = matplotlib.pyplot.get_fignums()
    with pytest.raises(ValueError, match=message):
        analyse_diffusion_sequence(scan, var_array=values)
    with pytest.raises(ValueError, match=message):
        DiffusionSequenceResult(frames=result.frames, var_array=values)
    with pytest.raises(ValueError, match=message):
        plotting.DiffusionCloudPanel(scan, var_array=values)
    with pytest.raises(ValueError, match=message):
        plotting.animate_real_space_PL_map(scan, var_array=values)
    assert matplotlib.pyplot.get_fignums() == figures       # refused before drawing


@pytest.mark.parametrize("n_analysed", [2, 4])
def test_an_analysis_of_another_scan_is_refused(n_analysed):
    result = analyse_diffusion_sequence(_Sequence(n_analysed))
    with pytest.raises(ValueError, match=f"holds {n_analysed} analysed frames .* has 3"):
        plotting.DiffusionCloudPanel(_Sequence(3), seq_result=result)


def test_the_panel_labels_each_frame_with_its_own_value():
    result = analyse_diffusion_sequence(_Sequence(3), var_array=[10.0, 20.0, 30.0],
                                        var_label="Power", var_units="uW")
    panels = [plotting.DiffusionCloudPanel(_Sequence(3), seq_result=result)]
    fig, anim = plotting.animate_panels(panels, frames=[2, 0])
    titles = []
    for frame in anim.new_frame_seq():
        anim._func(frame)
        titles.append(fig.get_suptitle())
    assert [t.split("|")[-1].strip() for t in titles] == ["Power: 30 uW", "Power: 10 uW"]
    anim._draw_was_started = True                 # stepped by hand, never rendered
    matplotlib.pyplot.close(fig)
