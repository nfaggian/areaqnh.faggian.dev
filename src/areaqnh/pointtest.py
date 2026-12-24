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
  :func:`~areaqnh.snapping.straight_piece` would turn the drawing down.
* **How good could it be?** A bound the drawing's score cannot be under: each
  part at the value that suits it best, only the lines and bands it cannot
  do without. A drawing whose bound is above the best score so far need not
  be drawn.

So the solver gives the same forecast with or without it. It needs the C
kernels (:mod:`areaqnh._native`); without them every drawing is drawn in full.
"""

from __future__ import annotations

import ctypes

import numpy as np
import shapely

from . import _native
from .scoring import SplitWeights, line_complexity
from .snapping import SplitPart, side_samples

BLOCK = 16
MAX_LINES = MAX_VALUES = 32
UNKNOWN = -np.inf
"""The bound of a drawing the test can't judge: draw it in full."""

_FIELDS = (
    "zone zone_at cut hi hi_b lo lo_b shi shi_b slo slo_b n n_in q_sum abs_sum values"
).split()


class _Tables(ctypes.Structure):
    _fields_ = [
        *[(n, ctypes.c_int32) for n in ("ny", "nx", "k", "nt")],
        *[(n, ctypes.c_double) for n in ("x0", "dx", "y0", "dy")],
        *[(n, ctypes.c_void_p) for n in _FIELDS],
    ]


def _runs(mask: np.ndarray, split: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Runs of True along each row, ``[from, to)``, and where each row's runs start.

    ``split[r, c]`` starts a new run at column ``c`` even inside one.
    """
    before = np.zeros_like(mask)
    before[:, 1:] = mask[:, :-1]
    if split is not None:
        before &= ~split
    after = np.zeros_like(mask)
    after[:, :-1] = mask[:, 1:]
    if split is not None:
        after[:, :-1] &= ~split[:, 1:]
    rows, first = np.nonzero(mask & ~before)
    _, last = np.nonzero(mask & ~after)
    at = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=mask.shape[0]))])
    return np.stack([first, last + 1], axis=1).astype(np.int32), at.astype(np.int32)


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
    """What the tests of one area share: the zone's runs, and the counts of its low points."""

    def __init__(self, grid, zone):
        from .geometry import poly_mask_grid

        cells = grid.cells
        inside = poly_mask_grid(zone, grid.x, grid.y)
        self.usable = _even(grid.x) and _even(grid.y) and not (cells & ~inside).any()
        if not self.usable:
            return
        # Neighbouring points of the zone with its edge between them: only
        # near the edge, so look only at points with one outside close by.
        full = np.pad(inside, 1)
        near = inside & ~(
            full[:-2, 1:-1] & full[2:, 1:-1] & full[1:-1, :-2] & full[1:-1, 2:]
            & full[:-2, :-2] & full[2:, 2:] & full[:-2, 2:] & full[2:, :-2]
        )
        split, cut = np.zeros_like(inside), np.zeros_like(inside)
        shapely.prepare(zone)
        for out, dr, dc in ((split, 0, 1), (cut, 1, 0)):
            a = inside[: inside.shape[0] - dr, : inside.shape[1] - dc] & inside[dr:, dc:]
            a &= near[: near.shape[0] - dr, : near.shape[1] - dc] | near[dr:, dc:]
            r, c = np.nonzero(a)
            if r.size:
                ends = np.stack([
                    np.stack([grid.x[c], grid.y[r]], axis=1), np.stack([grid.x[c + dc], grid.y[r + dr]], axis=1)
                ], axis=1)
                out[r + dr, c + dc] = ~shapely.covers(zone, shapely.linestrings(ends))
        self.zone, self.zone_at = _runs(inside, split)
        self.cut = np.ascontiguousarray(cut, dtype=np.uint8) if cut.any() else None
        within = cells & poly_mask_grid(grid.area.polygon, grid.x, grid.y)
        self.n, self.n_in = _along(cells.astype(np.int32)), _along(within.astype(np.int32))
        self.points = int(cells.sum())


class _Period:
    """Tables of one area over one period: extremes by row and block, and running sums."""

    def __init__(self, grid, start, end):
        self.cells = grid.cells
        hi, lo = grid.hi_lo(start, end)
        self.samples = grid.samples(start, end)
        self.hi = self._extremes(hi[self.cells], True)
        self.lo = self._extremes(lo[self.cells], False)
        self.scored = None
        self.abs_sums: dict[int, np.ndarray] = {}

    def _spread(self, v: np.ndarray, fill: float, dtype=float) -> np.ndarray:
        out = np.full(self.cells.shape, fill, dtype=dtype)
        out[self.cells] = v
        return out

    def _extremes(self, v: np.ndarray, highest: bool) -> tuple[np.ndarray, np.ndarray]:
        a = self._spread(v, -np.inf if highest else np.inf, np.float32)
        starts = np.arange(0, a.shape[1], BLOCK)
        return a, np.ascontiguousarray((np.maximum if highest else np.minimum).reduceat(a, starts, axis=1))

    def for_scores(self):
        if self.scored is None:
            q = self.samples
            self.scored = (
                self._extremes(q.max(axis=1), True), self._extremes(q.min(axis=1), False),
                _along(self._spread(q.sum(axis=1), 0.0)),
            )
        return self.scored

    def abs_sum(self, value: int) -> np.ndarray:
        if value not in self.abs_sums:
            self.abs_sums[value] = _along(self._spread(np.abs(self.samples - value).sum(axis=1), 0.0))
        return self.abs_sums[value]


class PointTest:
    """The test for the drawings of one piece, with ``values`` for its bands."""

    def __init__(self, grid, start, end, zone, values: list[int], tol: float, weights: SplitWeights, scores=True):
        self.ready = False
        if _native.lib is None or len(values) > MAX_VALUES:
            return
        with grid._lock:
            kept = grid.__dict__.setdefault("_point_tests", {})
            shape_key = ("shape", zone.wkb)
            shape = kept.get(shape_key)
            if shape is None:
                shape = kept[shape_key] = _Shape(grid, zone)
            if not shape.usable:
                return
            period = kept.get((start, end))
            if period is None:
                period = kept[(start, end)] = _Period(grid, start, end)
            scored_data = period.for_scores() if scores else None
            sums = [period.abs_sum(v) for v in values] if scores else None
        self.tol, self.w = float(tol), weights
        self.samples = shape.points * period.samples.shape[1]
        parts = {
            "zone": shape.zone, "zone_at": shape.zone_at, "cut": shape.cut, "n": shape.n, "n_in": shape.n_in,
            "values": np.array(values, dtype=float),
        }
        parts["hi"], parts["hi_b"] = period.hi
        parts["lo"], parts["lo_b"] = period.lo
        if scores:
            (parts["shi"], parts["shi_b"]), (parts["slo"], parts["slo_b"]), parts["q_sum"] = scored_data
            parts["abs_sum"] = np.array([_native.address(a) for a in sums], dtype=np.uintp)
            self._sums = sums
        self._parts = parts  # keeps the arrays alive while the struct points at them
        ny, nx = grid.cells.shape
        self._tables = _Tables(
            ny, nx, len(values), period.samples.shape[1],
            float(grid.x[0]), float((grid.x[-1] - grid.x[0]) / (nx - 1)),
            float(grid.y[0]), float((grid.y[-1] - grid.y[0]) / (ny - 1)),
            *[_native.address(parts.get(n)) for n in _FIELDS],
        )
        self.ready = True

    def check(self, parts: list[SplitPart]) -> float | None:
        """A bound that the drawing's score is not under, or ``None`` when it breaks the tolerance.

        :data:`UNKNOWN` when the test can't tell.
        """
        if not self.ready or not parts or len(parts) > MAX_LINES or any(p.inside is not None for p in parts):
            return UNKNOWN
        lines, rings, sides = [], [], []
        for p in parts:
            got = p.memo.get("point test")
            if got is None:
                line = p.noding if p.noding is not None else p.cutter
                if line.geom_type != "LineString":
                    return UNKNOWN
                xy = shapely.get_coordinates(line)
                ring = bool((xy[0] == xy[-1]).all())
                if not ring and not 4 <= len(xy) <= 5:
                    return UNKNOWN
                _, _, _, xs, ys = side_samples(p)
                got = p.memo["point test"] = (xy, ring, np.stack([xs, ys], axis=1))
            lines.append(got[0])
            rings.append(got[1])
            sides.append(got[2])
        xy, side = np.concatenate(lines), np.concatenate(sides)
        at = np.concatenate([[0], np.cumsum([len(a) for a in lines])]).astype(np.int32)
        side_at = np.concatenate([[0], np.cumsum([len(a) for a in sides])]).astype(np.int32)
        ring = np.array(rings, dtype=np.int32)
        out, needed = np.zeros(5), np.zeros(len(parts), dtype=np.int32)
        status = _native.lib.point_test(
            ctypes.byref(self._tables), len(parts), *[_native.address(a) for a in (xy, at, ring, side, side_at)],
            self.tol, _native.address(out), _native.address(needed),
        )
        if status == 0:
            return None
        if status != 1:
            return UNKNOWN
        bands, abs_sum, low, high, worst = out.tolist()
        w = self.w
        corners, unnamed = line_complexity([p.names for p, use in zip(parts, needed.tolist()) if use])
        bias = max(low, -high, 0.0)
        bound = (
            w.band * max(bands - 1, 0) + w.corner * corners + w.unnamed * unnamed
            + (w.mae * abs_sum + w.bias * bias) / self.samples + w.worst * worst
        )
        # Room for rounding: the extremes are in single precision.
        return bound - 1e-4 * (w.worst + 1e-3)
