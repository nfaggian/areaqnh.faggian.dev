"""The fast paths give the answers of the plain ones."""

import os
import shutil
import sys

import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, Polygon

from areaqnh import snapping, synthetic
from areaqnh.bands import _unique_keys
from areaqnh.snapping import _CellRows, _near_lines
from areaqnh.solver import _AreaGrid, _distance_to, solve

WINDOW = synthetic.DAY + np.timedelta64(1, "h")


def test_c_extension_loaded():
    """The C99 acceleration extension compiles and loads when a C compiler is present."""
    if (
        os.environ.get("AREAQNH_NATIVE", "1") != "0"
        and sys.platform.startswith("linux")
        and (shutil.which("cc") or shutil.which("gcc"))
    ):
        from areaqnh import _fast

        assert _fast is not None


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


def _distance_by_sweeps(mask, sx, sy):
    """The margin distance as first written: sweep every cell until nothing changes."""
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


def test_margin_distance_matches_full_sweeps():
    """To the last bit, on masks from one cell to nearly all, and on none."""
    rng = np.random.default_rng(11)
    for trial in range(60):
        shape = (int(rng.integers(1, 40)), int(rng.integers(1, 60)))
        mask = rng.random(shape) < rng.choice([0.0, 0.002, 0.05, 0.5, 0.98])
        if trial % 6 == 0:
            mask[:] = False
            mask[rng.integers(shape[0]), rng.integers(shape[1])] = True
        sx, sy = float(rng.uniform(0.01, 0.3)), float(rng.uniform(0.01, 0.3))
        got = _distance_to(mask, sx, sy)
        assert got.tobytes() == _distance_by_sweeps(mask, sx, sy).tobytes()


def test_check_between_points_matches_worst(monkeypatch):
    """``beyond`` plus the lines says what ``worst(..., along) > limit`` says,
    and ``worst`` finds the same points row by row as with the plain test."""
    fld, area = synthetic.field("deepening-low"), synthetic.areas()[0]
    start, end = WINDOW, WINDOW + np.timedelta64(3, "h")
    grid = _AreaGrid(fld, area, 1000.0)
    plain = _AreaGrid(fld, area, 1000.0)
    plain._rows = (_CellRows(np.empty(0), np.empty(0)), None)  # not usable: the plain test
    hi, lo = grid.hi_lo(start, end)
    mid = float(np.median((hi + lo) / 2))
    minx, miny, maxx, maxy = area.polygon.bounds
    rng = np.random.default_rng(3)
    seen = set()
    for trial in range(60):
        x0, x1 = np.sort(rng.uniform(minx, maxx, 2))
        y0, y1 = np.sort(rng.uniform(miny, maxy, 2))
        poly = shapely.box(x0, y0, x1, y1).intersection(area.polygon)
        if trial % 5 == 0:
            poly = poly.difference(shapely.box(x0, y0, x1, y1).buffer(-0.3 * min(x1 - x0, y1 - y0)))
        along = LineString([(x0, y0 - 1), (x0, y1 + 1)]) if trial % 3 else LineString([(x0 - 1, y1), (x1 + 1, y1)])
        value = round(mid + rng.uniform(-6, 6))
        want = grid.worst(poly, value, start, end, along)
        assert want == plain.worst(poly, value, start, end, along)
        # A fixed limit, and one that only points on the edges can pass.
        for limit in (float(rng.choice([0.5, 2.0, 5.0])) + 1e-9, grid.worst(poly, value, start, end)):
            got = grid.beyond(poly, value, start, end, limit)
            assert got is not None
            over, points = got
            if not over and points is not None:
                over = bool(shapely.dwithin(shapely.points(*points), along, 1e-4).any())
                seen.add(("edge", over))
            assert over == (want > limit)
            seen.add(over)
    assert seen == {True, False, ("edge", True), ("edge", False)}
