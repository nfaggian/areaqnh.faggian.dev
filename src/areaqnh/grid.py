"""The sample points of one area, and the errors of a value at them."""

from __future__ import annotations

import functools
import threading
from collections.abc import Callable

import numpy as np
import shapely
from shapely.geometry.base import BaseGeometry

from . import native
from .cells import CellRows, LowPoints, ZoneCells, segments_of
from .geometry import poly_mask_grid, refine, refine_axis
from .model import LOW_LEVEL_FT, Area, Field

REFINE = 4
"""Sample points per grid step in each direction."""

EDGE_SAMPLES = 12
"""Points per grid step at which the edges of a band are checked."""

ON_LINE_DEG = 1e-4
"""An edge point this close to a split line is checked with it."""


class AreaGrid:
    """Sample points for one area: the field refined inside the area's bounds.

    The field is taken as bilinear between grid nodes. The highest and
    lowest QNH of a period are supersampled bilinearly from the nodes: the
    bilinear value of the per-node maximum is never below the maximum over
    time of the bilinear field (and the reverse for the minimum), so errors
    measured here are never too small.

    ``cells`` marks the low-level sample points in the area or within half a
    grid step of it.
    """

    def __init__(self, fld: Field, area: Area, low_level_ft: float = LOW_LEVEL_FT, factor: int = REFINE):
        self.fld = fld
        self.area = area
        self.low_level_ft = low_level_ft
        self.factor = factor
        west, south, east, north = area.polygon.bounds
        dx, dy = _largest_step(fld.lon), _largest_step(fld.lat)
        self._cols = _window(fld.lon, west - dx, east + dx)
        self._rows = _window(fld.lat, south - dy, north + dy)
        self.x, self.y, self.xx, self.yy, self.inside = _sample_points(
            area.polygon.wkb, fld.lon[self._cols].tobytes(), fld.lat[self._rows].tobytes(),
            0.5 * max(dx, dy) + 1e-9, factor,
        )
        self.elev = refine(fld.elev_ft[self._rows, self._cols], factor)
        self.low = self.elev < low_level_ft
        self.cells = self.low & self.inside
        self.no_low_ground = not self.cells.any()
        if self.no_low_ground:
            # The accuracy rule has no points to hold at, but the area still
            # needs a value: use every point.
            self.low = np.ones_like(self.low)
            self.cells = self.inside
        self._origin = _even_spacing(self.x, self.y)
        self._bounds = (float(self.x.min()), float(self.x.max()), float(self.y.min()), float(self.y.max()))
        self._edge_spacing = float(abs(self.x[1] - self.x[0])) * factor / EDGE_SAMPLES if self.x.size > 1 else 0.01
        self._kept: dict[tuple, object] = {}
        self._lock = threading.RLock()

    def once(self, key: tuple, make: Callable[[], object]):
        """``make()``, worked out once for ``key``. Other modules keep what they need per area here too."""
        with self._lock:
            if key not in self._kept:
                self._kept[key] = make()
            return self._kept[key]

    @functools.cached_property
    def step(self) -> float:
        """The field's grid step in degrees, the larger of the two directions."""
        return float(max(np.abs(np.diff(self.fld.lon)).min(), np.abs(np.diff(self.fld.lat)).min()))

    @functools.cached_property
    def zone(self) -> BaseGeometry:
        """The area grown by one grid step: where its split lines are drawn."""
        zone = self.area.polygon.buffer(self.step, quad_segs=4)
        shapely.prepare(zone)
        return zone

    @functools.cached_property
    def zone_cells(self) -> ZoneCells:
        return ZoneCells(self.zone, self.xx[self.cells], self.yy[self.cells], reach=0.49 * self.step)

    def hi_lo(self, start, end) -> tuple[np.ndarray, np.ndarray]:
        """Highest and lowest QNH over ``[start, end]`` at every sample point."""

        def make():
            q = self.fld.qnh[self.fld.period_slice(start, end)][:, self._rows, self._cols]
            return refine(q.max(axis=0), self.factor), refine(q.min(axis=0), self.factor)

        return self.once(("hi_lo", start, end), make)

    def low_points(self, start, end) -> LowPoints:
        """The points of ``cells``, with their highest and lowest QNH over ``[start, end]``."""
        hi, lo = self.hi_lo(start, end)
        cells = self.zone_cells.rows
        return LowPoints(cells.x, cells.y, hi[self.cells], lo[self.cells])

    def samples(self, start, end) -> np.ndarray:
        """QNH at each point of ``cells``, ``(points, time steps)``."""

        def at_step(t: int) -> np.ndarray:
            field = self.fld.qnh[t, self._rows, self._cols]
            return self.once(("step", t), lambda: refine(field, self.factor)[self.cells])

        return self.once(
            ("samples", start, end),
            lambda: np.stack([at_step(t) for t in self.fld.period_slice(start, end).tolist()], axis=1),
        )

    def at(self, grid: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Bilinear value of a ``(lat, lon)`` array of this grid at points."""
        if self._origin is None:
            fx, fy = _index_on(self.x, x), _index_on(self.y, y)
        elif native.kernels is not None and x.size:
            return native.bilinear(grid, self._origin, x, y)
        else:
            x0, inv_dx, y0, inv_dy = self._origin
            fx, fy = (x - x0) * inv_dx, (y - y0) * inv_dy
        i = np.clip(np.floor(fx).astype(int), 0, self.x.size - 2)
        j = np.clip(np.floor(fy).astype(int), 0, self.y.size - 2)
        wx, wy = np.clip(fx - i, 0, 1), np.clip(fy - j, 0, 1)
        return (
            grid[j, i] * (1 - wx) * (1 - wy) + grid[j, i + 1] * wx * (1 - wy)
            + grid[j + 1, i] * (1 - wx) * wy + grid[j + 1, i + 1] * wx * wy
        )

    # --- errors of a value ---------------------------------------------------

    def worst(self, polygon: BaseGeometry, value: float, start, end, along: BaseGeometry | None = None) -> float:
        """Worst error of ``value`` over the low-level points inside ``polygon``.

        With ``along`` (split lines), the points :data:`EDGE_SAMPLES` to a
        grid step along the polygon's edges are checked too, where those run
        along the lines. A bilinear field has its extremes over a polygon at
        sample points or on the edges, so this sees an error where a line
        passes between two sample points that are both within the tolerance.
        """
        if polygon.is_empty:
            return 0.0
        hi, lo = self.hi_lo(start, end)
        worst = self._worst_inside(polygon, value, hi, lo)
        if along is None or along.is_empty:
            return worst
        if native.kernels is not None and self._origin is not None and along.geom_type.endswith("LineString"):
            rings = _inner_rings(polygon)
            if rings is None:
                return worst
            at_edge = native.edge_worst(
                rings, self._edge_spacing, self._bounds, segments_of(along), ON_LINE_DEG,
                self.elev, hi, lo, self._origin, self.low_level_ft, self.no_low_ground, value,
            )
        else:
            x, y = self._edge_points(polygon)
            on = shapely.dwithin(shapely.points(x, y), along, ON_LINE_DEG)
            x, y = self._low(x[on], y[on])
            at_edge = self._errors(value, hi, lo, x, y).max(initial=0.0)
        return float(np.maximum(worst, at_edge))

    def beyond(self, polygon: BaseGeometry, value: float, start, end, limit: float):
        """Whether ``value`` is out by more than ``limit`` at a sample point inside, and where on the edges.

        Returns ``(out inside, (x, y))``. The drawing is out along a split
        line when one of those edge points is within :data:`ON_LINE_DEG` of
        it, as :meth:`worst` would find.
        """
        nowhere = np.empty(0), np.empty(0)
        if polygon.is_empty:
            return False, nowhere
        hi, lo = self.hi_lo(start, end)
        if self._worst_inside(polygon, value, hi, lo) > limit:
            return True, nowhere
        if native.kernels is not None and self._origin is not None:
            rings = _inner_rings(polygon)
            if rings is None:
                return False, nowhere
            found = native.edge_beyond(
                rings, self._edge_spacing, self._bounds, self.elev, hi, lo, self._origin,
                self.low_level_ft, self.no_low_ground, value, limit,
            )
            return False, nowhere if found is None else found
        x, y = self._low(*self._edge_points(polygon))
        errors = self._errors(value, hi, lo, x, y)
        if np.isnan(errors).any():
            return False, nowhere
        return False, (x[errors > limit], y[errors > limit])

    def _worst_inside(self, polygon: BaseGeometry, value: float, hi: np.ndarray, lo: np.ndarray) -> float:
        rows, node = self._low_rows
        cells = rows.inside(polygon)
        if cells is None:
            cells = np.flatnonzero(shapely.contains_xy(polygon, rows.x, rows.y))
        at = node[cells]
        return float(np.maximum(hi.ravel()[at] - value, value - lo.ravel()[at]).max(initial=0.0))

    @functools.cached_property
    def _low_rows(self) -> tuple[CellRows, np.ndarray]:
        """The low-level points of the whole grid in rows, and the grid node of each."""
        node = np.flatnonzero(self.low)
        x, y = self.xx.ravel()[node], self.yy.ravel()[node]
        if not _rising(self.x) or not _rising(self.y):
            order = np.lexsort((x, y))
            x, y, node = x[order], y[order], node[order]
        return CellRows(x, y), node

    def _edge_points(self, polygon: BaseGeometry) -> tuple[np.ndarray, np.ndarray]:
        """Evenly spaced points just inside the edges of ``polygon``, on this grid."""
        rings = _inner_rings(polygon)
        if rings is None:
            return np.empty(0), np.empty(0)
        x, y, offsets = rings
        found = [_along_ring(x[a:b], y[a:b], self._edge_spacing) for a, b in zip(offsets[:-1], offsets[1:])]
        x, y = (np.concatenate(v) for v in zip(*found))
        west, east, south, north = self._bounds
        on_grid = (x >= west) & (x <= east) & (y >= south) & (y <= north)
        return x[on_grid], y[on_grid]

    def _low(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The low-level points of ``x, y``."""
        if self.no_low_ground:
            return x, y
        low = self.at(self.elev, x, y) < self.low_level_ft
        return x[low], y[low]

    def _errors(self, value: float, hi: np.ndarray, lo: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.maximum(self.at(hi, x, y) - value, value - self.at(lo, x, y))


def _largest_step(axis: np.ndarray) -> float:
    return float(np.abs(np.diff(axis)).max()) if axis.size > 1 else 0.0


def _rising(axis: np.ndarray) -> bool:
    return bool((np.diff(axis) > 0).all())


def _window(axis: np.ndarray, first: float, last: float) -> slice:
    """Slice of a grid axis that covers ``first`` to ``last`` (at least two nodes)."""
    n = axis.size
    if n < 3 or not _rising(axis):
        return slice(0, n)
    i0 = max(int(np.searchsorted(axis, first, "right")) - 1, 0)
    i1 = min(int(np.searchsorted(axis, last, "left")), n - 1)
    if i1 <= i0:
        i0 = max(min(i0, n - 2), 0)
        i1 = i0 + 1
    return slice(i0, i1 + 1)


@functools.lru_cache(maxsize=256)
def _sample_points(polygon_wkb: bytes, lon: bytes, lat: bytes, margin: float, factor: int) -> tuple:
    """Axes, meshgrid and the points within ``margin`` of the polygon. The web server asks for the same areas again."""
    x, y = refine_axis(np.frombuffer(lon), factor), refine_axis(np.frombuffer(lat), factor)
    inside = poly_mask_grid(shapely.from_wkb(polygon_wkb).buffer(margin), x, y)
    return x, y, *np.meshgrid(x, y), inside


def _even_spacing(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float] | None:
    """``(x0, 1 / dx, y0, 1 / dy)`` when both axes are evenly spaced."""
    origin = []
    for axis in (x, y):
        steps = np.diff(axis)
        if not steps.size or steps[0] == 0.0 or not np.allclose(steps, steps[0], rtol=0.0, atol=1e-9):
            return None
        origin += [float(axis[0]), 1.0 / float(steps[0])]
    return tuple(origin)


def _index_on(axis: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Fractional index of ``v`` on an increasing or decreasing grid axis."""
    if axis[0] < axis[-1]:
        return np.interp(v, axis, np.arange(axis.size))
    return np.interp(v, axis[::-1], np.arange(axis.size)[::-1])


def _inner_rings(polygon: BaseGeometry) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Every ring of ``polygon`` moved 1e-6 inwards: ``(x, y, offsets)``."""
    inner = polygon.buffer(-1e-6, quad_segs=2)
    parts = [g for g in shapely.get_parts(inner) if g.geom_type == "Polygon" and not g.is_empty]
    if not parts:
        return None
    rings = [shapely.get_coordinates(ring) for ring in shapely.get_rings(parts)]
    xy = np.concatenate(rings)
    offsets = np.cumsum([0, *(len(r) for r in rings)])
    return np.ascontiguousarray(xy[:, 0]), np.ascontiguousarray(xy[:, 1]), offsets


def _along_ring(x: np.ndarray, y: np.ndarray, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """Points ``spacing`` apart along a ring, and never fewer than four."""
    dx, dy = np.diff(x), np.diff(y)
    lengths = np.hypot(dx, dy)
    total = float(lengths.sum())
    if total <= 0.0:
        return np.repeat(x[:1], 4), np.repeat(y[:1], 4)
    distance = np.linspace(0.0, total, max(int(total / spacing), 4), endpoint=False)
    travelled = np.concatenate([[0.0], np.cumsum(lengths)])
    i = np.clip(np.searchsorted(travelled, distance, side="right") - 1, 0, lengths.size - 1)
    t = np.where(lengths[i] > 0.0, (distance - travelled[i]) / np.where(lengths[i] > 0.0, lengths[i], 1.0), 0.0)
    return x[i] + dx[i] * t, y[i] + dy[i] * t
