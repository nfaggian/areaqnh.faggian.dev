"""Drawing the best bands for a set of values, and the grid searches behind it."""

import numpy as np
import pytest
import shapely

from areaqnh import native, synthetic
from areaqnh.drawing import final_piece
from areaqnh.grid import AreaGrid
from areaqnh.isobars import components, distance_to
from areaqnh.model import Area, Field, Settings, window_for
from areaqnh.periods import AreaBands

WINDOW = synthetic.DAY + np.timedelta64(1, "h")


def test_final_geometry_merges_equal_values_and_sorts_the_rest():
    lon = np.arange(0.0, 13.0)
    lat = np.arange(0.0, 4.0)
    times = WINDOW + np.arange(0, 181, 60).astype("timedelta64[m]")
    q = np.broadcast_to(1000.0 + 1.0 * lon, (4, 4, 13)).copy()
    fld = Field(lon, lat, times, q, np.zeros((4, 13)))
    area = Area("1", shapely.box(0, 0, 12, 3))
    grid = AreaGrid(fld, area)
    (piece,) = AreaBands(grid, *window_for(WINDOW), Settings()).pieces()
    assert len(piece.bands) == 2

    # Both bands given the same value: one band, the whole area.
    for b in piece.bands:
        b.value = 1006
    (band,) = final_piece(grid, piece, Settings()).bands
    assert band.value == 1006 and band.polygon.equals(area.polygon)
    assert band.band.n_cells == int(grid.cells.sum())

    # Values out of order: issued in increasing order, each point taking
    # the nearer value, so no point is worse off than under the banding.
    piece.bands[0].value, piece.bands[1].value = 1008, 1004
    final = final_piece(grid, piece, Settings())
    assert [b.value for b in final.bands] == [1004, 1008]
    assert final.bands[0].polygon.bounds[2] == pytest.approx(6.0)
    assert all(b.band.lower <= b.value <= b.band.upper for b in final.bands)


def _components_by_spreading(lab):
    """Each cell takes the smallest index beside it, again and again."""
    ny, nx = lab.shape
    idx = np.arange(lab.size).reshape(ny, nx)
    comp = np.where(lab >= 0, idx, -1)
    big = lab.size + 1
    down = (lab[1:, :] == lab[:-1, :]) & (lab[1:, :] >= 0)
    right = (lab[:, 1:] == lab[:, :-1]) & (lab[:, 1:] >= 0)
    while True:
        cur = np.where(comp >= 0, comp, big)
        new = cur.copy()
        new[1:, :] = np.where(down, np.minimum(new[1:, :], cur[:-1, :]), new[1:, :])
        new[:-1, :] = np.where(down, np.minimum(new[:-1, :], cur[1:, :]), new[:-1, :])
        new[:, 1:] = np.where(right, np.minimum(new[:, 1:], cur[:, :-1]), new[:, 1:])
        new[:, :-1] = np.where(right, np.minimum(new[:, :-1], cur[:, 1:]), new[:, :-1])
        new = np.where(comp >= 0, new, -1)
        # Pointer jumping: follow each id to its own id until it settles.
        flat = new.ravel()
        while True:
            jumped = np.where(flat >= 0, flat[np.maximum(flat, 0)], -1)
            if np.array_equal(jumped, flat):
                break
            flat = jumped
        new = flat.reshape(ny, nx)
        if np.array_equal(new, comp):
            return comp
        comp = new


@pytest.mark.parametrize("compiled", [True, False])
def test_components_are_joined_cells_of_one_label(monkeypatch, compiled):
    if not compiled:
        monkeypatch.setattr(native, "kernels", None)
    rng = np.random.default_rng(0)
    for trial in range(200):
        ny, nx = (int(n) for n in rng.integers(1, 40, 2))
        k = int(rng.integers(1, 5))
        if trial % 2:
            lab = rng.integers(-1, k, (ny, nx))
        else:  # blobs, like bands, with a few holes
            wave = np.add.outer(np.sin(np.arange(ny) * rng.random()), np.cos(np.arange(nx) * rng.random()))
            lab = (wave * k).astype(int) % k
            lab[rng.random((ny, nx)) < 0.05] = -1
        assert np.array_equal(components(lab), _components_by_spreading(lab)), trial


def _distance_by_sweeps(mask, sx, sy):
    """Move every cell one step at a time, until nothing changes."""
    d = np.where(mask, 0.0, np.inf)
    if not mask.any():
        return d
    diag = float(np.hypot(sx, sy))
    steps = ((0, 1, sx), (0, -1, sx), (1, 0, sy), (-1, 0, sy),
             (1, 1, diag), (1, -1, diag), (-1, 1, diag), (-1, -1, diag))
    while True:
        new = d.copy()
        for dy, dx, w in steps:
            shifted = np.full_like(d, np.inf)
            ys = slice(max(dy, 0), d.shape[0] + min(dy, 0))
            yt = slice(max(-dy, 0), d.shape[0] + min(-dy, 0))
            xs = slice(max(dx, 0), d.shape[1] + min(dx, 0))
            xt = slice(max(-dx, 0), d.shape[1] + min(-dx, 0))
            shifted[ys, xs] = d[yt, xt] + w
            np.minimum(new, shifted, out=new)
        if np.array_equal(new, d):
            return d
        d = new


@pytest.mark.parametrize("compiled", [True, False])
def test_distance_matches_moving_one_step_at_a_time(monkeypatch, compiled):
    """To the last bit, on masks from no cell to nearly all."""
    if not compiled:
        monkeypatch.setattr(native, "kernels", None)
    rng = np.random.default_rng(11)
    for trial in range(60):
        shape = (int(rng.integers(1, 40)), int(rng.integers(1, 60)))
        mask = rng.random(shape) < rng.choice([0.0, 0.002, 0.05, 0.5, 0.98])
        if trial % 6 == 0:
            mask[:] = False
            mask[rng.integers(shape[0]), rng.integers(shape[1])] = True
        sx, sy = float(rng.uniform(0.01, 0.3)), float(rng.uniform(0.01, 0.3))
        assert distance_to(mask, sx, sy).tobytes() == _distance_by_sweeps(mask, sx, sy).tobytes()
