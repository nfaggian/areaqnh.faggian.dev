"""Test a drawing of split lines on the low-level points, before any polygon is cut.

Most trial drawings break the tolerance somewhere: some face of the area
holds a point that needs a high value and one that needs a low value. That
shows on the points alone. A drawing's lines cut each row of points into
runs, runs on the same side of every line join into parts, and tables of
each row's extremes and running sums give what a part needs without visiting
its points. (The same idea gives fast wedge sums in wedgelet image coding:
Friedrich, Demaret, Fuehr and Wicker, 2007.)

:meth:`PointTest.check` answers two questions, both on the safe side:

* **Can it hold?** Two points are put in one part only when the step between
  them crosses no line and stays in the zone, so a part never spans two
  faces. A part that no value fits proves that
  :meth:`areaqnh.faces.Cutter.draw` would turn the drawing down.
* **How good could it be?** A bound the drawing's score cannot be under: each
  part at the value that suits it best, only the lines and bands it cannot
  do without. A drawing whose bound is above the best score so far need not
  be drawn.

So the solver gives the same forecast with or without it. It needs the C
kernels (:mod:`areaqnh.native`); without them every drawing is drawn in full.
"""

from __future__ import annotations

import numpy as np
import shapely

from . import native
from .geometry import poly_mask_grid
from .grid import AreaGrid
from .lines import SplitPart
from .scoring import SplitWeights, line_complexity

BLOCK = 16
MAX_LINES = MAX_VALUES = 32
UNKNOWN = -np.inf
"""The bound of a drawing the test can't judge: draw it in full."""


def _runs(mask: np.ndarray, split: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Runs of True along each row, ``[from, to)``, and where each row's runs start.

    ``split[r, c]`` starts a new run at column ``c`` even inside one.
    """
    joined = mask[:, 1:] & mask[:, :-1] & ~split[:, 1:]  # to the point before
    rows, first = np.nonzero(mask & ~np.pad(joined, ((0, 0), (1, 0))))
    _, last = np.nonzero(mask & ~np.pad(joined, ((0, 0), (0, 1))))
    starts = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=mask.shape[0]))])
    return np.stack([first, last + 1], axis=1).astype(np.int32), starts.astype(np.int32)


def _along(a: np.ndarray) -> np.ndarray:
    """Running sums along each row, starting from 0."""
    out = np.zeros((a.shape[0], a.shape[1] + 1), dtype=a.dtype)
    np.cumsum(a, axis=1, out=out[:, 1:])
    return out


def _even(axis: np.ndarray) -> bool:
    """True for a rising, evenly spaced axis."""
    d = np.diff(axis)
    return d.size > 0 and d[0] > 0 and bool(np.all(np.abs(d - d[0]) <= 1e-9))


class _Shape:
    """What every test of one area shares: the zone's runs, and the counts of its low points."""

    def __init__(self, grid: AreaGrid):
        cells = grid.cells
        inside = poly_mask_grid(grid.zone, grid.x, grid.y)
        self.usable = _even(grid.x) and _even(grid.y) and not (cells & ~inside).any()
        if not self.usable:
            return
        zone, zone_at = _runs(inside, _edge_between(grid, inside, 0, 1))
        cut = _edge_between(grid, inside, 1, 0)
        within = cells & poly_mask_grid(grid.area.polygon, grid.x, grid.y)
        self.tables = {
            "zone": zone,
            "zone_at": zone_at,
            "cut": cut.astype(np.uint8) if cut.any() else None,
            "n": _along(cells.astype(np.int32)),
            "n_in": _along(within.astype(np.int32)),
        }


def _edge_between(grid: AreaGrid, inside: np.ndarray, down: int, right: int) -> np.ndarray:
    """Points of the zone with its edge between them and the one ``down`` rows and ``right`` columns before."""
    out = np.zeros_like(inside)
    padded = np.pad(inside, 1)
    n_rows, n_cols = inside.shape
    # The edge can only pass between two inside points close to one outside.
    all_round = np.ones_like(inside)
    for i in range(3):
        for j in range(3):
            all_round &= padded[i:n_rows + i, j:n_cols + j]
    near_edge = inside & ~all_round
    before, after = (slice(0, n_rows - down), slice(0, n_cols - right)), (slice(down, None), slice(right, None))
    r, c = np.nonzero(inside[before] & inside[after] & (near_edge[before] | near_edge[after]))
    if r.size:
        ends = np.stack([
            np.stack([grid.x[c], grid.y[r]], axis=1), np.stack([grid.x[c + right], grid.y[r + down]], axis=1)
        ], axis=1)
        out[r + down, c + right] = ~shapely.covers(grid.zone, shapely.linestrings(ends))
    return out


class _Period:
    """Tables of one area over one period: extremes by row and block, and running sums."""

    def __init__(self, grid: AreaGrid, start, end):
        self.grid = grid
        self.key = (start, end)
        self.samples = grid.samples(start, end)
        hi, lo = grid.hi_lo(start, end)
        self.extremes = self._extremes("hi", hi[grid.cells]) | self._extremes("lo", lo[grid.cells], lowest=True)

    def _spread(self, v: np.ndarray, fill: float = 0.0, dtype=float) -> np.ndarray:
        out = np.full(self.grid.cells.shape, fill, dtype=dtype)
        out[self.grid.cells] = v
        return out

    def _extremes(self, name: str, v: np.ndarray, lowest: bool = False) -> dict[str, np.ndarray]:
        """The value at each point, and the extreme of each :data:`BLOCK` points of a row."""
        op, fill = (np.minimum, np.inf) if lowest else (np.maximum, -np.inf)
        points = self._spread(v, fill, np.float32)
        return {name: points, f"{name}_b": op.reduceat(points, np.arange(0, points.shape[1], BLOCK), axis=1)}

    def score_tables(self, values: list[int]) -> dict:
        q = self.samples
        return self.grid.once(("score tables", *self.key), lambda: (
            self._extremes("shi", q.max(axis=1)) | self._extremes("slo", q.min(axis=1), lowest=True)
            | {"q_sum": _along(self._spread(q.sum(axis=1)))}
        )) | {"abs_sum": [self._abs_sum(v) for v in values]}

    def _abs_sum(self, value: int) -> np.ndarray:
        return self.grid.once(
            ("abs sum", *self.key, value),
            lambda: _along(self._spread(np.abs(self.samples - value).sum(axis=1))),
        )


class PointTest:
    """The test for the drawings of one piece, with ``values`` for its bands.

    Without ``scores`` it only finds the drawings that can't hold.
    """

    def __init__(self, grid: AreaGrid, start, end, values: list[int], tol: float, weights: SplitWeights, scores=True):
        self._tables = None
        if native.kernels is None or len(values) > MAX_VALUES:
            return
        shape = grid.once(("point shape",), lambda: _Shape(grid))
        if not shape.usable:
            return
        period = grid.once(("point period", start, end), lambda: _Period(grid, start, end))
        self.tol, self.w = float(tol), weights
        self.n_samples = period.samples.size
        tables = {**shape.tables, **period.extremes, "values": np.array(values, dtype=float)}
        if scores:
            tables |= period.score_tables(values)
        ny, nx = grid.cells.shape
        self._tables = native.point_tables(
            ny, nx, period.samples.shape[1],
            float(grid.x[0]), float((grid.x[-1] - grid.x[0]) / (nx - 1)),
            float(grid.y[0]), float((grid.y[-1] - grid.y[0]) / (ny - 1)), tables,
        )

    def check(self, parts: list[SplitPart]) -> float | None:
        """A bound that the drawing's score is not under, or ``None`` when it breaks the tolerance.

        :data:`UNKNOWN` when the test can't tell.
        """
        if self._tables is None or not parts or len(parts) > MAX_LINES:
            return UNKNOWN
        lines = [shapely.get_coordinates(p.whole) for p in parts]
        rings = [bool((xy[0] == xy[-1]).all()) for xy in lines]
        # An open line has two or three corners and an end at either side.
        if any(p.inside is not None for p in parts) or any(not r and len(xy) > 5 for r, xy in zip(rings, lines)):
            return UNKNOWN
        sides = [np.stack(p.sides, axis=1) for p in parts]
        status, sums, needed = native.point_test(
            self._tables, np.concatenate(lines), _starts(lines), np.array(rings, dtype=np.int32),
            np.concatenate(sides), _starts(sides), self.tol,
        )
        if status == 0:
            return None
        if status != 1:
            return UNKNOWN
        bands, abs_sum, low, high, worst = sums.tolist()
        w = self.w
        corners, unnamed = line_complexity([p.names for p, use in zip(parts, needed.tolist()) if use])
        bias = max(low, -high, 0.0)
        bound = (
            w.band * max(bands - 1, 0) + w.corner * corners + w.unnamed * unnamed
            + (w.mae * abs_sum + w.bias * bias) / self.n_samples + w.worst * worst
        )
        # The extremes are in single precision: leave room for rounding.
        return bound - 1e-4 * (w.worst + 1e-3)


def _starts(arrays: list[np.ndarray]) -> np.ndarray:
    return np.cumsum([0, *(len(a) for a in arrays)]).astype(np.int32)
