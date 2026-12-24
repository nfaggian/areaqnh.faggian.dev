"""The C kernels give what the numpy paths give, and take only arguments that fit."""

import itertools
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, MultiPolygon, Polygon

from areaqnh import native, synthetic
from areaqnh.bands import banding_options, bin_value_costs
from areaqnh.geometry import poly_mask_grid, polygon_edges, refine
from areaqnh.grid import AreaGrid
from areaqnh.isobars import fold_strays
from areaqnh.model import Settings
from areaqnh.scoring import band_errors
from areaqnh.strips.centres import _centre_scores, low_centres
from areaqnh.strips.planning import (
    Block,
    Limits,
    PlanPoints,
    Slabs,
    StripTable,
    falling,
    ladder,
    rising,
    slab_stats,
    value_range,
)

from forecasts import FORECASTS, WINDOW, forecast, outline
from helpers import fewest_bands

ROOT = Path(__file__).resolve().parents[1]
compiled = pytest.mark.skipif(native.kernels is None, reason="needs the C code")


@pytest.fixture
def by_numpy(monkeypatch):
    """Call a function with the C code switched off."""

    def call(f, *args, **kwargs):
        with monkeypatch.context() as m:
            m.setattr(native, "kernels", None)
            return f(*args, **kwargs)

    return call


# --- whole forecasts, and the choice of path -------------------------------


@compiled
@pytest.mark.parametrize("name", FORECASTS)
def test_same_forecast_without_the_c_code(by_numpy, name):
    issued, errors = outline(forecast(name))
    by_numpy_issued, by_numpy_errors = outline(by_numpy(forecast, name))
    assert issued == by_numpy_issued
    assert errors == pytest.approx(by_numpy_errors, abs=1e-9)  # numpy interpolates in another order


def test_only_a_library_built_from_this_source_is_used(tmp_path):
    package = tmp_path / "areaqnh"
    package.mkdir()
    (package / "__init__.py").touch()
    for name in ("native.py", "_kernels.c"):
        shutil.copy(ROOT / "src" / "areaqnh" / name, package / name)

    def loads(**env):
        done = subprocess.run(
            [sys.executable, "-c", "from areaqnh import native; print(native.kernels is not None)"],
            cwd=tmp_path, capture_output=True, text=True, check=True,
            env={k: v for k, v in os.environ.items() if k != "AREAQNH_NATIVE"} | env,
        )
        return done.stdout.strip() == "True"

    assert not loads()  # nothing built
    if native.kernels is not None:
        built = Path(shutil.copy(native.kernels.__file__, package))
        assert loads() and not loads(AREAQNH_NATIVE="0")
        with (package / "_kernels.c").open("a") as f:
            f.write("\n")
        assert not loads()
        built.unlink()
    (package / "_kernels.so").write_bytes(b"not a library")
    assert not loads()


# --- arguments that don't fit ----------------------------------------------

GRID = np.zeros((3, 4))
LINE = tuple(np.array([v]) for v in (0.0, 0.0, 1.0, 1.0))
SIX = np.zeros(6)


@compiled
@pytest.mark.parametrize("name, args", [
    ("refine", (GRID, 2, np.empty(34))),  # one short
    ("refine", (np.zeros((1, 4)), 2, np.empty(7))),  # no step to interpolate over
    ("refine", (GRID.astype(np.float32), 2, np.empty(35))),
    ("refine", (GRID[:, ::2], 2, np.empty(35))),  # not contiguous
    ("components", (np.zeros((3, 4)), np.empty((3, 4), dtype=np.int64))),
    ("components", (np.zeros((3, 4), dtype=np.int64), np.empty((3, 3), dtype=np.int64))),
    ("distance_to", (np.zeros(12, dtype=np.uint8), 1.0, 1.0, np.empty(12))),  # one axis
    ("bilinear", (GRID, 0.0, 1.0, 0.0, 1.0, SIX, SIX[:5], np.empty(6))),
    ("any_point_near", (SIX, SIX, *LINE[:3], SIX[:0], 0.1)),
    ("points_in_polygon", (*LINE, SIX, SIX, 0.1, np.empty(5, dtype=np.int8))),
    ("cells_near", (*LINE, SIX, SIX, np.zeros((6, 6), dtype=np.int64), np.zeros(7, dtype=np.int64), SIX, SIX, 0.1)),
    ("bin_value_costs", (np.zeros((3, 2)), np.array([0, 1, 5]), 1000, np.empty((5, 9)))),  # no bin 5
    ("cheapest_bandings", (SIX, SIX, np.zeros((6, 9)), 5.0, 1000, 5, 0)),  # needs a row more than bins
    ("band_error_sums", (1000.0, np.zeros(4, dtype=np.int64), 0, np.zeros((3, 2)))),
    ("slab_stats", (SIX, SIX, SIX, SIX, np.full(6, 2), 0.0, 1.0, 0.1, np.empty((4, 2, 5)))),  # no depth 2
    ("strip_table", (SIX,) * 6 + (5.0, np.array([1], dtype=np.int32), 0.0, 1.0, 1.0, 0, 0, None, np.empty((6, 9)),
                                  np.empty((6, 9), dtype=np.int64))),
    ("edge_worst", (SIX, SIX, np.array([0, 7]), 0.1, 0.0, 1.0, 0.0, 1.0, *LINE, 0.1, GRID, GRID, GRID,
                    0.0, 1.0, 0.0, 1.0, 1000.0, 0, 1010.0)),  # a ring of 7 corners out of 6
    ("drawing_can_hold", (SIX[:4], SIX[:2], np.zeros((3, 4), dtype=np.int64), SIX, SIX, np.array([1000]), *LINE,
                          5.0, 1e-5, 1.0, 1.0)),
])
def test_arrays_that_dont_fit_are_refused(name, args):
    with pytest.raises(ValueError):
        getattr(native.kernels, name)(*args)


@compiled
def test_wrong_calls_are_refused():
    for args in ((), (GRID, 2), (GRID, 2, np.empty(35), 1), (GRID, "2", np.empty(35)), (None, 2, np.empty(35))):
        with pytest.raises(TypeError):
            native.kernels.refine(*args)
    fixed = np.empty(35)
    fixed.setflags(write=False)
    with pytest.raises(ValueError):
        native.kernels.refine(GRID, 2, fixed)


@compiled
def test_point_tables_keep_their_arrays_and_check_them():
    ny, nx = 3, 20
    zone = np.tile(np.array([[0, nx]], dtype=np.int32), (ny, 1))
    tables = {
        "zone": zone, "zone_at": np.arange(ny + 1, dtype=np.int32),
        "n": np.tile(np.arange(nx + 1, dtype=np.int32), (ny, 1)), "values": np.array([1005.0, 1015.0]),
        "hi": np.full((ny, nx), 1006, dtype=np.float32), "hi_b": np.full((ny, 2), 1006, dtype=np.float32),
        "lo": np.full((ny, nx), 1004, dtype=np.float32), "lo_b": np.full((ny, 2), 1004, dtype=np.float32),
    }
    tables["n_in"] = tables["n"]
    where = ny, nx, 4, 140.0, 0.25, -35.0, 0.25
    drawing = (
        np.array([[141.1, -40.0], [141.1, -39.0], [141.1, -30.0], [141.1, -29.0]]), np.array([0, 4], dtype=np.int32),
        np.array([0], dtype=np.int32), np.zeros((0, 2)), np.array([0, 0], dtype=np.int32),
    )
    made = native.point_tables(*where, dict(tables))
    assert native.point_test(made, *drawing, 5.0)[0] == 2  # holds, with no samples to bound its score by
    east = np.where(np.arange(nx) > 4, 1025, 1006).astype(np.float32)
    split = tables | {"hi": np.tile(east, (ny, 1)), "hi_b": np.full((ny, 2), 1025, dtype=np.float32)}
    made = native.point_tables(*where, split)
    del split, east
    assert native.point_test(made, *drawing, 5.0)[0] == 0  # nothing fits 1004 and 1025

    for name, bad in (
        ("hi", None), ("hi", tables["hi"][:, :-1].copy()), ("n", tables["n"].astype(np.int64)), ("zone", zone + 1),
        ("zone_at", np.array([0, 2, 1, 3], dtype=np.int32)), ("values", np.zeros(33)), ("shi", tables["hi"]),
    ):
        with pytest.raises(ValueError):
            native.point_tables(*where, tables | {name: bad})
    with pytest.raises(ValueError):
        native.point_test(made, drawing[0], np.array([0, 5], dtype=np.int32), *drawing[2:], 5.0)


# --- fields on a grid ------------------------------------------------------


@compiled
def test_refine_and_bilinear_match_numpy(by_numpy):
    rng = np.random.default_rng(53)
    ny, nx = 14, 18
    grid = rng.uniform(985, 1025, size=(ny, nx))
    for factor in (1, 2, 4):
        assert np.allclose(refine(grid, factor), by_numpy(refine, grid, factor), rtol=0, atol=1e-12)

    # Axes that rise and fall, and points beyond the grid.
    for x0, dx, y0, dy in ((110.0, 0.25, -40.0, 0.25), (140.0, 0.1, -20.0, -0.1)):
        x = rng.uniform(x0 - 1.0, x0 + (nx + 1) * dx, 200)
        y = rng.uniform(*sorted((y0 - dy, y0 + (ny + 1) * dy)), 200)
        fx, fy = np.clip((x - x0) / dx, 0.0, nx - 1.0), np.clip((y - y0) / dy, 0.0, ny - 1.0)
        i, j = np.minimum(fx.astype(int), nx - 2), np.minimum(fy.astype(int), ny - 2)
        tx, ty = fx - i, fy - j
        want = (
            (grid[j, i] * (1 - tx) + grid[j, i + 1] * tx) * (1 - ty)
            + (grid[j + 1, i] * (1 - tx) + grid[j + 1, i + 1] * tx) * ty
        )
        assert np.allclose(native.bilinear(grid, (x0, 1 / dx, y0, 1 / dy), x, y), want, rtol=0, atol=1e-12)


@compiled
def test_low_centres_match_numpy(by_numpy):
    rng = np.random.default_rng(41)
    for ny, nx, reach in ((1, 1, 1), (5, 7, 1), (18, 22, 3), (12, 10, 5)):
        q = np.round(rng.uniform(990, 1020, size=(ny, nx)))  # with ties
        pad = np.pad(q, reach, constant_values=np.inf)
        want = np.min(np.lib.stride_tricks.sliding_window_view(pad, (2 * reach + 1,) * 2), axis=(2, 3)) == q
        want[0, :] = want[-1, :] = want[:, 0] = want[:, -1] = False
        assert np.array_equal(native.low_centres(q, reach), want)

    where = synthetic.field("deepening-low"), synthetic.areas()[0].polygon, WINDOW, WINDOW + np.timedelta64(3, "h")
    assert low_centres(*where) == by_numpy(low_centres, *where) != []


@compiled
def test_folding_strays_matches_numpy(by_numpy):
    grid = AreaGrid(synthetic.field("front"), next(a for a in synthetic.areas() if a.id == "41"))
    hi, lo = grid.hi_lo(WINDOW, WINDOW + np.timedelta64(3, "h"))
    values = [b.value for b in fewest_bands(hi[grid.cells], lo[grid.cells])]
    rng = np.random.default_rng(6)
    folded = 0
    for _ in range(20):
        mid = (hi + lo) / 2
        stray = rng.random(mid.shape) < 0.03
        mid[stray] = rng.choice(values, stray.sum())
        for at_edge in (True, False):
            args = grid, values, mid, hi, lo, Settings(), at_edge
            got = fold_strays(*args)
            assert np.array_equal(got, by_numpy(fold_strays, *args))
            folded += not np.array_equal(got, mid)
    assert folded == 40


# --- polygons, lines and points --------------------------------------------


@compiled
def test_points_in_a_polygon_match_geos():
    rng = np.random.default_rng(61)
    shape = MultiPolygon([
        Polygon([(0, 0), (10, 0), (10, 8), (5, 5), (0, 8)], [[(2, 1), (4, 1), (4, 3), (2, 3)]]),
        Polygon([(12, 2), (15, 2), (15, 6), (12, 6)]),
    ])
    corners, *edges = polygon_edges(shape)
    x = np.concatenate([rng.uniform(-1, 16, 300), corners[:, 0]])
    y = np.concatenate([rng.uniform(-1, 9, 300), corners[:, 1]])
    said = native.points_in_polygon(edges, x, y, 1e-9)
    assert np.array_equal(said[said >= 0] == 1, shapely.contains_xy(shape, x, y)[said >= 0])
    assert (said[:300] >= 0).all() and (said[300:] == -1).all()

    gx, gy = np.linspace(-1.0, 16.0, 35), np.linspace(-1.0, 9.0, 21)  # through the corners
    said = native.polygon_mask(corners, edges, gx, gy, 1e-9)
    held = shapely.contains_xy(shape, *np.meshgrid(gx, gy))
    assert np.array_equal(said[said < 2] == 1, held[said < 2]) and 0 < (said == 2).sum() < 150
    for flip_x, flip_y in itertools.product((1, -1), (1, -1)):
        assert np.array_equal(poly_mask_grid(shape, gx[::flip_x], gy[::flip_y]), held[::flip_y, ::flip_x])


@compiled
def test_whether_any_point_is_near_a_line_matches_geos():
    rng = np.random.default_rng(71)
    ends = [(0, 0, 4, 0), (5, 5, 5, 5), (2, 1, 2, 6), (8, 8, 10, 9)]  # the second has no length
    lines = shapely.union_all([LineString([e[:2], e[2:]]) if e[:2] != e[2:] else shapely.Point(e[:2]) for e in ends])
    segments = tuple(np.array(ends, dtype=float).T.copy())
    x, y = rng.uniform(-1, 11, 400), rng.uniform(-1, 10, 400)
    want = shapely.dwithin(shapely.points(x, y), lines, 0.35)
    assert [native.any_point_near(x[i:i + 1], y[i:i + 1], segments, 0.35) for i in range(400)] == want.tolist()
    assert native.any_point_near(x, y, segments, 0.35) and not native.any_point_near(x[~want], y[~want], segments, 0.35)


# --- bands and their errors ------------------------------------------------


@compiled
def test_bandings_match_numpy(by_numpy):
    rng = np.random.default_rng(23)
    several = 0
    for _ in range(60):
        n = int(rng.integers(2, 120))
        samples = rng.uniform(995, 1025, n)[:, None] + rng.uniform(-2.0, 2.0, (n, int(rng.integers(1, 5))))
        hi, lo = samples.max(axis=1), samples.min(axis=1)
        options = dict(tol=5.0, max_diff=int(rng.choice([2, 3, 5])), extra=int(rng.integers(0, 3)))
        got = banding_options(hi, lo, samples, **options)
        want = by_numpy(banding_options, hi, lo, samples, **options)
        assert (got or {}).keys() == (want or {}).keys()
        for k in got or ():
            assert got[k].abs_err == pytest.approx(want[k].abs_err, abs=1e-7)
            assert [b.value for b in got[k].bands] == [b.value for b in want[k].bands]
            several += k > 1

        uniq, inv = np.unique(np.floor((hi + lo) / 0.2).astype(np.int64), return_inverse=True)
        first = math.floor(lo.min() - 5)
        args = samples, inv, uniq.size, first, math.ceil(hi.max() + 5) - first + 1
        assert np.allclose(bin_value_costs(*args), by_numpy(bin_value_costs, *args), rtol=0, atol=1e-9)
    assert several > 50


@compiled
def test_band_errors_match_numpy(by_numpy):
    rng = np.random.default_rng(83)
    samples = rng.uniform(998.0, 1022.0, (250, 4))
    cell_band = rng.integers(-1, 3, size=250)
    for given in (samples, samples[:, 0]):
        for band, value in enumerate([1005, 1012, 1018]):
            got = band_errors(value, cell_band, band, given)
            want = by_numpy(band_errors, value, cell_band, band, given)
            assert (got.n, got.worst) == (want.n, want.worst)
            assert (got.abs_sum, got.signed_sum) == pytest.approx((want.abs_sum, want.signed_sum), abs=1e-9)


@compiled
def test_errors_along_edges_match_numpy(by_numpy):
    area = synthetic.areas()[0]
    grid = AreaGrid(synthetic.field("deepening-low"), area)
    period = WINDOW, WINDOW + np.timedelta64(3, "h")
    hi, lo = grid.hi_lo(*period)
    minx, miny, maxx, maxy = area.polygon.bounds
    middle = 0.5 * (minx + maxx)
    west = shapely.box(minx, miny, middle, 0.5 * (miny + maxy)).intersection(area.polygon)
    along = LineString([(middle, miny - 1), (middle, maxy + 1)])
    value = round(float(np.median((hi[grid.cells] + lo[grid.cells]) / 2.0)))

    want = by_numpy(grid.worst, west, value, *period, along)
    assert grid.worst(west, value, *period, along) == pytest.approx(want, abs=1e-12)
    limit = grid.worst(west, value, *period) - 1e-9
    for over in (limit, limit + 0.01):
        got, want = grid.beyond(west, value, *period, over), by_numpy(grid.beyond, west, value, *period, over)
        assert got[0] == want[0] and got[1][0].size == want[1][0].size
        assert np.allclose(got[1], want[1], rtol=0, atol=1e-9)


# --- drawings of split lines -----------------------------------------------


@compiled
def test_a_drawing_holds_only_when_its_line_parts_the_values():
    x, y = np.linspace(140.0, 145.0, 21), np.linspace(-35.0, -30.0, 21)
    xx = np.meshgrid(x, y)[0].ravel()
    mid = np.where(xx < 142.5, 1005.0, 1020.0)
    cell_map = np.arange(xx.size).reshape(21, 21)

    def holds(line_x, values=(1005, 1020)):
        line = tuple(np.array([v]) for v in (line_x, -36.0, line_x, -29.0))
        return native.drawing_can_hold(x, y, cell_map, mid + 1, mid - 1, values, line, 5 + 1e-9, 1e-5, 0.26, 0.26)

    assert holds(142.4)
    assert not holds(144.5)  # 1005 and 1020 are joined west of it
    assert not holds(142.4, (1005,))
    assert holds(144.5, range(900, 965))  # more values than it can test: draw it


def _chains(hi, lo, radii, targets, within, crosses, values, inner, tail_hi, tail_lo, extra, pad, outer, max_diff,
            tol, extra_cost):
    """The cost of every chain of circles that holds, by its radius indices."""
    n, m = len(radii), len(targets)
    for count in range(1, m + extra + 1):
        for at in itertools.combinations(range(1, n), count):
            cost, allowed, start = max(m - count, 0) * extra_cost, None, 0
            for i, end in enumerate(at):
                held = slice(max(start - pad, 0), end + pad)
                low, high = np.ceil(hi[held].max() - tol - 1e-9), np.floor(lo[held].min() + tol + 1e-9)
                if not within[end]:
                    low, high = max(low, values[inner[i]] if i < m else np.inf), min(high, values[inner[i % m]])
                if allowed is not None:
                    low, high = max(low, allowed[0] - max_diff), min(high, allowed[1] + max_diff)
                if low > high or any(crosses[start + 1:end + 1]):
                    break
                cost += abs(radii[end] - targets[i]) if i < m else extra_cost
                allowed, start = (low, high), end
            else:
                tail, v = max(at[-1] - pad, 0), values[outer]
                if (
                    allowed[0] - max_diff <= v <= allowed[1] + max_diff
                    and tail_hi[tail] - v <= tol + 1e-9 and v - tail_lo[tail] <= tol + 1e-9
                ):
                    yield at, cost


@compiled
def test_circle_chain_is_the_cheapest_that_holds():
    rng = np.random.default_rng(8)
    found = 0
    for _ in range(300):
        n, m = int(rng.integers(2, 9)), int(rng.integers(1, 3))
        ring = 1000 + np.sort(rng.uniform(0, 18, n))
        tail_from = int(rng.integers(0, n + 1))
        beyond = np.arange(n + 1) >= tail_from
        args = (
            ring + rng.uniform(0, 1, n), ring - rng.uniform(0, 1, n), np.arange(n) * 20,
            np.sort(rng.integers(1, 9, m)) * 20.0, np.arange(n) < rng.integers(2, 10), rng.random(n) < 0.05,
            [1000, 1005, 1010, 1015], rng.integers(0, 4, m), np.where(beyond, -np.inf, 1017.0),
            np.where(beyond, np.inf, 1013.0), 1, 1, int(rng.integers(0, 4)), 5, 5.0, 60.0,
        )
        chains = dict(_chains(*args))
        got = native.circle_chain(*args)
        if got is None:
            assert not chains
            continue
        assert [i for i, *_ in got] == list(range(len(got)))
        assert chains[tuple(b for _, b, _, _ in got)] == pytest.approx(min(chains.values()))
        found += 1
    assert 50 < found < 300


# --- strips ----------------------------------------------------------------


@compiled
def test_centre_scores_match_numpy(by_numpy):
    rng = np.random.default_rng(41)
    x, y = rng.uniform(135.0, 145.0, 400), rng.uniform(-38.0, -30.0, 400)
    mid = 995.0 + 4.4 * np.hypot((x - 140.0) * math.cos(math.radians(-34.0)), y + 34.0)
    points = x, y, mid + rng.uniform(0.5, 2.0, 400), mid - rng.uniform(0.5, 2.0, 400)
    centres = list(zip(rng.uniform(137.0, 143.0, 32).tolist(), rng.uniform(-36.0, -32.0, 32).tolist()))
    scores = _centre_scores(centres, points, 9.0)
    assert scores == by_numpy(_centre_scores, centres, points, 9.0)
    assert len(set(scores)) > 16


class _Shape:
    """As much of a set of lines as :func:`slab_stats` looks at."""

    margin_scale = 1.0

    def __init__(self, rng):
        self.width = float(rng.uniform(0.02, 0.4))
        self.levels = rng.uniform(-3, 0) + self.width * np.arange(int(rng.integers(1, 40)))
        self.slack = float(rng.choice([0.0, 0.05]))


@compiled
def test_strips_match_numpy(by_numpy):
    """The slabs' extremes at every depth, and the strips' costs and starts, to the last bit."""
    rng = np.random.default_rng(5)
    for trial in range(150):
        shape = _Shape(rng)
        n = int(rng.integers(1, 400))
        across = rng.uniform(-4, 4, n)
        mid = rng.uniform(1000, 1020) + 2 * across + rng.normal(0, 1, n)
        hi, lo = mid + rng.uniform(0, 2, n), mid - rng.uniform(0, 2, n)
        margin = float(rng.uniform(0, 0.3))
        points = PlanPoints(across, across, hi, lo, mid, margin)
        k = int(rng.integers(1, 5))
        depth = rng.integers(0, k + 1, n) if trial % 2 else None
        got = slab_stats(shape, across, points, depth, k)
        want = by_numpy(slab_stats, shape, across, points, depth, k)
        for name in ("hi", "lo", "count"):
            assert np.array_equal(getattr(got, name), getattr(want, name))
        assert np.allclose(got.total, want.total, rtol=1e-12)
        for q in range(k if depth is not None else 0):
            deep = depth > q
            alone = PlanPoints(*(a[deep] for a in (across, across, hi, lo, mid)), margin)
            alone = by_numpy(slab_stats, shape, across[deep], alone)
            for name in ("hi", "lo", "count", "total"):
                assert np.allclose(getattr(want, name)[q], getattr(alone, name), rtol=1e-12)

        slabs = got if depth is None else Slabs(got.hi[0], got.lo[0], got.count[0], got.total[0])
        filled = np.isfinite(slabs.hi)
        if not filled.any():
            continue
        values = value_range(slabs.hi[filled].max(), slabs.lo[filled].min(), 5, 5)
        size = slabs.hi.size
        limits = Limits(np.full(size, -np.inf), np.full(size, np.inf))
        block = None
        if size > 3 and trial % 3 == 0:
            first = int(rng.integers(0, size - 2))
            block = Block(first, int(rng.integers(first + 1, size)), rng.uniform(0, 3, values.size))
        for moves in (rising(5), falling(5), ladder(2)):
            args = slabs, limits, 5, values, moves, float(n), block
            table, want = StripTable(*args), by_numpy(StripTable, *args)
            assert np.array_equal(table.cost, want.cost)
            reached = np.isfinite(table.cost)
            assert np.array_equal(table.start[reached], want.start[reached])
