"""
Tests for ``animate_wl_pl_spectra_grid``: a raster played in a chosen order.

What can go wrong here is agreement. The white light, the PL image, the spectrum, the
position label and the frame number all have to belong to one sweep point, whatever order
the points are played in. So every fixture frame carries its own index — as the level of
the image and as the position of the spectrum's peak — and the tests read it back off the
artists as the animation advances.
"""

import matplotlib
matplotlib.use("Agg", force=True)      # headless: render without a display

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.animation import PillowWriter

from leman import plotting
from leman.loaders import ACImgSweep, ACSpectralSweep

from test_loaders import make_spectral_csv
from test_loaders_nesting import N_FAST, N_SLOW, N_SWEEPS, RASTER

DARK     = (slice(0, 3), slice(0, 4))
PEDESTAL = 600.0

pytestmark = pytest.mark.filterwarnings(
    "ignore:Animation was deleted without rendering anything:UserWarning"
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _scan(tmp_path, **kwargs):
    """A raster whose spectrum *i* peaks at pixel ``5 + 2 * i``."""
    path   = tmp_path / "raster.csv"
    pixels = np.arange(40)[:, None]                         # (n_pixels, 1)
    peaks  = 5 + 2 * np.arange(N_SWEEPS)                    # (n_sweeps,)
    make_spectral_csv(path, params=RASTER,
                      wavelength=np.linspace(700.0, 800.0, 40),
                      roi1=10.0 + 100.0 * np.exp(-((pixels - peaks) / 2.0) ** 2))
    return ACSpectralSweep(str(path), spectra_type="PL", fast_sweep="Scanner X",
                           slow_sweep="Scanner Y", **kwargs)


@pytest.fixture
def scan(tmp_path):
    return _scan(tmp_path)


def _images(tmp_path, name, n_frames=N_SWEEPS, **kwargs):
    """Frames on a pedestal, frame *i* lit to ``PEDESTAL + i + 1`` outside the dark patch."""
    folder = tmp_path / name
    folder.mkdir()
    for i in range(n_frames):
        frame = np.full((12, 16), PEDESTAL + i + 1)
        frame[DARK] = PEDESTAL
        np.savetxt(folder / f"{name}_iter_{i}.csv", frame, delimiter=",")
    return ACImgSweep(folder, prefix=f"{name}_", **kwargs)


def _read_back(fig) -> dict:
    """What the three panels and the shared title show at this moment."""
    wl_ax, pl_ax, spectrum_ax = fig.axes[:3]
    return dict(
        title = fig.get_suptitle(),
        wl    = float(np.max(wl_ax.images[0].get_array())),
        pl    = float(np.max(pl_ax.images[0].get_array())),
        y     = np.array(spectrum_ax.lines[0].get_ydata()),
    )


def _played(fig, anim) -> list:
    """
    Step through every frame as a writer would, without rasterising each one.

    The layout engine takes most of a second per drawn frame; what is compared here is
    set before any drawing.  ``test_a_saved_file_plays_the_same_frames`` does render.
    """
    seen = []
    for frame in anim.new_frame_seq():
        anim._func(frame)
        seen.append(_read_back(fig))
    return seen


ORDER = np.arange(N_SWEEPS).reshape(N_SLOW, N_FAST)


@pytest.mark.parametrize("kwargs, expected", [
    ({},                                               ORDER.ravel()),
    ({"inner_axis": "slow"},                           ORDER.T.ravel()),
    ({"reverse_fast": True},                           ORDER[:, ::-1].ravel()),
    ({"inner_axis": "slow", "reverse_slow": True},     ORDER[::-1].T.ravel()),
])
@pytest.mark.parametrize("x_axis", ["energy", "wavelength"])
def test_every_panel_shows_the_same_sweep_point(scan, tmp_path, kwargs, expected, x_axis):
    wl, pl = _images(tmp_path, "wl"), _images(tmp_path, "pl")
    fig, anim = plotting.animate_wl_pl_spectra_grid(
        scan, wl=wl, pl=pl, x_axis=x_axis, **kwargs)
    seen = _played(fig, anim)

    spectra = scan.best_energy_spectra if x_axis == "energy" else scan.best_spectra
    assert len(seen) == N_SWEEPS
    for frame, i in zip(seen, expected):
        assert frame["wl"] == frame["pl"] == PEDESTAL + i + 1
        y = spectra[:, i]
        assert np.allclose(frame["y"], (y - y.min()) / (y.max() - y.min()))
        assert f"Frame {i}/{N_SWEEPS}" in frame["title"]
        assert f"scanner_x = {scan.scanner_x[i]:.3g} V" in frame["title"]
        assert f"scanner_y = {scan.scanner_y[i]:.3g} V" in frame["title"]


def test_a_saved_file_plays_the_same_frames(scan, tmp_path):
    wl, pl = _images(tmp_path, "wl"), _images(tmp_path, "pl")
    fig, anim = plotting.animate_wl_pl_spectra_grid(
        scan, wl=wl, pl=pl, inner_axis="slow", figsize=(6, 2))
    seen = []

    class _Reader(PillowWriter):
        def grab_frame(self, **kwargs):
            seen.append(_read_back(fig))
            super().grab_frame(**kwargs)

    anim.save(str(tmp_path / "out.gif"), writer=_Reader(fps=10), dpi=40)
    assert [f["pl"] - PEDESTAL - 1 for f in seen] == list(ORDER.T.ravel())
    assert [f["wl"] for f in seen] == [f["pl"] for f in seen]


def test_the_images_keep_their_background_correction(scan, tmp_path):
    # One frame too many, so the sequence is wrapped before it reaches its panel.
    wl = _images(tmp_path, "wl", n_frames=N_SWEEPS + 1, bg_region=DARK)
    pl = _images(tmp_path, "pl", bg_region=DARK)
    with pytest.warns(UserWarning, match="dropping 1 frame"):
        fig, anim = plotting.animate_wl_pl_spectra_grid(scan, wl=wl, pl=pl)
    seen = _played(fig, anim)
    assert [f["wl"] for f in seen] == [f["pl"] for f in seen] == [
        i + 1 for i in range(N_SWEEPS)]


def test_the_corrected_spectra_are_drawn_on_the_wavelength_axis(tmp_path):
    scan  = _scan(tmp_path, bg_spectrum=np.linspace(0.0, 5.0, 40))
    panel = plotting.NormalizedSpectrumPanel(scan, x_axis="wavelength")
    _, ax = plt.subplots()
    panel.init_artists(ax, [0])
    y = scan.best_spectra[:, 0]
    assert not np.allclose(scan.best_spectra, scan.spectra)
    assert np.allclose(ax.lines[0].get_ydata(), (y - y.min()) / (y.max() - y.min()))


@pytest.mark.parametrize("n_frames, auto_trim", [(N_SWEEPS - 1, True), (N_SWEEPS + 1, False)])
def test_an_image_sequence_of_another_length_is_refused(scan, tmp_path, n_frames, auto_trim):
    pl = _images(tmp_path, "pl", n_frames=n_frames)
    with pytest.raises(ValueError, match=f"{n_frames} frames .* {N_SWEEPS} points"):
        plotting.animate_wl_pl_spectra_grid(scan, pl=pl, auto_trim=auto_trim)
