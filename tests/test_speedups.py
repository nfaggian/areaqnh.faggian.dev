"""The fast paths give the answers of the plain ones."""

import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, Polygon

from areaqnh import snapping, synthetic
from areaqnh.bands import _unique_keys
from areaqnh.snapping import _CellRows, _near_lines
from areaqnh.solver import solve

WINDOW = synthetic.DAY + np.timedelta64(1, "h")


def _grid(rng, step):
    gx = np.arange(0, 10 + 1e-9, step) + 110
    gy = np.arange(0, 8 + 1e-9, step) - 30
    xx, yy = np.meshgrid(gx, gy)
    keep = rng.random(xx.shape) < rng.choice([0.3, 0.9, 1.0])
    return gx, gy, xx[keep], yy[keep]


@pytest.mark.parametrize("raster_min", [0, 10**9])
def test_cells_in_a_polygon_match_geos(monkeypatch, raster_min):
    """Row filling and the boxed GEOS test both give ``contains_xy``.

    Corners are put on grid points, on grid lines and a hair off them, where
    a rounded crossing could put a cell on the wrong side.
    """
    monkeypatch.setattr(snapping, "RASTER_MIN_CELLS", raster_min)
    rng = np.random.default_rng(7)
    checked = 0
    for trial in range(400):
        gx, gy, x, y = _grid(rng, rng.choice([0.25, 0.1, 0.5]))
        rows = _CellRows(x, y)
        assert rows.ok
        k = int(rng.integers(3, 12))
        kind = trial % 5
        if kind == 0:
            pts = np.c_[rng.uniform(109, 121, k), rng.uniform(-31, -21, k)]
        elif kind == 1:
            pts = np.c_[rng.choice(gx, k), rng.choice(gy, k)]
        elif kind == 2:
            pts = np.c_[rng.choice(gx, k), rng.uniform(-31, -21, k)]
        elif kind == 3:
            pts = np.c_[rng.uniform(109, 121, k), rng.choice(gy, k)]
        else:
            pts = np.c_[
                rng.choice(gx, k) + rng.choice([0, 1e-12, -1e-12, 1e-10], k),
                rng.choice(gy, k) + rng.choice([0, 1e-13, -1e-13], k),
            ]
        geom = shapely.make_valid(Polygon(pts))
        if trial % 7 == 0:
            geom = geom.difference(shapely.make_valid(Polygon(pts * 0.5 + pts.mean(0) * 0.5)))
        parts = [geom] if geom.geom_type in ("Polygon", "MultiPolygon") else list(geom.geoms)
        for g in parts:
            if g.is_empty or g.geom_type not in ("Polygon", "MultiPolygon"):
                continue
            want = np.flatnonzero(shapely.contains_xy(g, x, y))
            assert np.array_equal(rows.inside(g), want)
            claimed = rng.random(x.size) < 0.3
            assert np.array_equal(rows.inside(g, claimed), want[~claimed[want]])
            checked += 1
    assert checked > 300


def test_cells_near_a_line_match_the_plain_search():
    rng = np.random.default_rng(3)
    for trial in range(200):
        gx, gy, x, y = _grid(rng, 0.25)
        rows = _CellRows(x, y)
        k = int(rng.integers(2, 6))
        if trial % 2:
            pts = np.c_[rng.choice(gx, k), rng.choice(gy, k)]  # through grid points
        else:
            pts = np.c_[rng.uniform(109, 121, k), rng.uniform(-31, -21, k)]
        line = LineString(pts)
        plain = _near_lines(line, x, y, 1e-5)
        assert np.array_equal(_near_lines(line, x, y, 1e-5, rows), plain)
        if trial % 2:
            # The corners that are cells are found.
            at = {(float(a), float(b)) for a, b in zip(x[plain], y[plain])}
            cells = {(float(a), float(b)) for a, b in zip(x, y)}
            assert {(float(a), float(b)) for a, b in pts} & cells <= at


def test_rows_refuse_cells_that_are_not_a_grid():
    x = np.array([1.0, 0.0, 2.0])
    y = np.array([0.0, 0.0, 0.0])
    assert not _CellRows(x, y).ok
    assert _CellRows(np.sort(x), y).ok


def test_unique_keys_matches_numpy():
    rng = np.random.default_rng(5)
    for _ in range(50):
        keys = rng.integers(-500, 500, int(rng.integers(1, 4000))).astype(np.int64)
        uniq, inv = np.unique(keys, return_inverse=True)
        got_uniq, got_inv = _unique_keys(keys)
        assert np.array_equal(uniq, got_uniq) and np.array_equal(inv.ravel(), got_inv)
    wide = np.array([0, 10**12, 5], dtype=np.int64)
    assert np.array_equal(_unique_keys(wide)[0], np.unique(wide))


def _snapshot(sol):
    return (
        sol.messages(),
        sol.conflicts,
        [
            (
                p.area_id, p.period, p.warnings, p.line_labels,
                [(b.value, b.band.lower, b.band.upper, b.checked_error, b.polygon.wkt) for b in p.bands],
                [None if ln is None else ln.wkt for ln in p.lines],
            )
            for p in sol.pieces
        ],
    )


@pytest.mark.parametrize("scenario", ["front", "deepening-low"])
def test_workers_give_the_same_solution(scenario):
    fld, areas = synthetic.field(scenario), synthetic.areas()
    assert _snapshot(solve(fld, areas, WINDOW, workers=3)) == _snapshot(solve(fld, areas, WINDOW))
