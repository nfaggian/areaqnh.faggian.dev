"""Finding the points of a grid that lie in a polygon or near a line."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry.base import BaseGeometry

from . import native
from .geometry import EDGE_DEG, polygon_edges

Segments = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
"""Line segments as arrays ``(x0, y0, x1, y1)``."""

RASTER_MIN_CELLS = 64 if native.kernels is not None else 4000
"""With fewer cells than this in the rows a polygon spans, GEOS tests them all."""

MAX_TABLE = 20_000_000
"""Largest table of rows and columns that :class:`CellRows` builds."""


@dataclass(frozen=True, eq=False)
class LowPoints:
    """Low-level sample points with the highest and lowest QNH at each over a period."""

    x: np.ndarray
    y: np.ndarray
    hi: np.ndarray
    lo: np.ndarray


class CellRows:
    """Cells looked up by the rows of the grid they lie on.

    ``usable`` is False unless the cells come row by row (equal ``y``) with
    ``x`` rising along each row, as the cells of a grid do. The searches
    then return ``None`` and the caller tests every cell.
    """

    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x, self.y = x, y
        self.usable = False
        if x.size == 0 or not (np.isfinite(x).all() and np.isfinite(y).all()):
            return
        self.ux, self.uy = np.unique(x), np.unique(y)
        self.col, self.row = self.ux.searchsorted(x), self.uy.searchsorted(y)
        n_rows, n_cols = self.uy.size, self.ux.size
        if n_rows * (n_cols + 1) > MAX_TABLE:
            return
        present = np.zeros((n_rows, n_cols + 1), dtype=bool)
        present[self.row, self.col + 1] = True
        if np.count_nonzero(present) != x.size:
            return  # two cells at one place
        # The cell at (r, c) is number start[r] + cum[r, c]: cum counts the
        # cells of row r in the columns before c.
        self.cum = np.cumsum(present, axis=1, dtype=np.int64)
        self.start = np.concatenate([[0], np.cumsum(self.cum[:, -1])])
        self.usable = np.array_equal(self.start[self.row] + self.cum[self.row, self.col], np.arange(x.size))

    def _between(self, rows: np.ndarray, c0: np.ndarray, c1: np.ndarray) -> np.ndarray:
        """Cells of each row ``rows[i]`` in columns ``c0[i] <= c < c1[i]``."""
        some = c1 > c0
        rows, c0, c1 = rows[some], c0[some], c1[some]
        first = self.start[rows] + self.cum[rows, c0]
        last = self.start[rows] + self.cum[rows, c1]
        some = last > first
        if not some.any():
            return np.empty(0, dtype=np.int64)
        return np.concatenate([np.arange(a, b) for a, b in zip(first[some].tolist(), last[some].tolist())])

    def inside(self, geom: BaseGeometry, claimed: np.ndarray | None = None) -> np.ndarray | None:
        """Indices of the cells inside a polygon, as ``shapely.contains_xy`` finds them.

        ``None`` when the rows can't be used or ``geom`` is not a polygon.
        Cells marked in ``claimed`` are left out: the caller knows they lie
        elsewhere.

        A cell is inside when an odd number of the outline's edges cross its
        row to the west of it. Where an edge crosses is worked out in
        floating point, good to about 1e-12 degrees, so the few cells within
        :data:`EDGE_DEG` of a crossing, of an edge along their row or of a
        corner on it go to GEOS instead.
        """
        if not self.usable or geom.geom_type not in ("Polygon", "MultiPolygon") or geom.is_empty:
            return None
        west, south, east, north = geom.bounds
        r0, r1 = int(self.uy.searchsorted(south, "left")), int(self.uy.searchsorted(north, "right"))
        first, last = int(self.start[r0]), int(self.start[r1])
        if last <= first:
            return np.empty(0, dtype=np.int64)
        if last - first <= RASTER_MIN_CELLS:
            xs = self.x[first:last]
            in_box = (xs >= west) & (xs <= east)
            if claimed is not None:
                in_box &= ~claimed[first:last]
            return self._tested(geom, np.flatnonzero(in_box) + first)
        corners, *edges = polygon_edges(geom)
        if len(corners) == 0 or not np.isfinite(corners).all():
            return None
        if native.kernels is None:
            return self._inside_by_crossings(geom, corners, edges, first, last, claimed)
        inside, doubt = native.cells_in_polygon(corners, edges, self, claimed, south, north, EDGE_DEG)
        if not doubt.size:
            return inside
        return np.sort(np.concatenate([inside, self._tested(geom, doubt)]))

    def _tested(self, geom: BaseGeometry, cells: np.ndarray) -> np.ndarray:
        return cells[shapely.contains_xy(geom, self.x[cells], self.y[cells])] if cells.size else cells

    def _inside_by_crossings(self, geom, corners, edges, first: int, last: int, claimed) -> np.ndarray:
        ux, uy = self.ux, self.uy
        x0, y0, x1, y1 = edges
        inside = np.zeros(last - first, dtype=bool)
        doubt = []
        # An edge crosses a row when lower end <= row < upper end, which
        # takes no arithmetic to decide.
        low = uy.searchsorted(np.minimum(y0, y1), "left")
        count = uy.searchsorted(np.maximum(y0, y1), "left") - low
        total = int(count.sum())
        if total:
            edge = np.repeat(np.arange(count.size), count)
            rows = low[edge] + (np.arange(total) - (np.cumsum(count) - count)[edge])
            ex, ey = x0[edge], y0[edge]
            crossing = ex + (uy[rows] - ey) * ((x1[edge] - ex) / (y1[edge] - ey))
            c0 = ux.searchsorted(crossing - EDGE_DEG, "right")
            c1 = ux.searchsorted(crossing + EDGE_DEG, "left")
            flips = np.bincount(self.start[rows] + self.cum[rows, c1] - first, minlength=last - first + 1)
            inside = (flips[: last - first].cumsum() & 1).astype(bool)
            doubt.append(self._between(rows, c0, c1))
        doubt.append(self._on_rows(corners[:, 1], corners[:, 0], corners[:, 0]))
        flat = y0 == y1
        doubt.append(self._on_rows(y0[flat], np.minimum(x0[flat], x1[flat]), np.maximum(x0[flat], x1[flat])))
        for cells in doubt:
            inside[cells - first] = shapely.contains_xy(geom, self.x[cells], self.y[cells])
        if claimed is not None:
            inside &= ~claimed[first:last]
        return np.flatnonzero(inside) + first

    def _on_rows(self, y: np.ndarray, west: np.ndarray, east: np.ndarray) -> np.ndarray:
        """Cells from ``west`` to ``east`` on the rows that lie exactly at ``y``."""
        rows = self.uy.searchsorted(y, "left")
        on = self.uy[np.minimum(rows, self.uy.size - 1)] == y
        c0 = self.ux.searchsorted(west[on] - EDGE_DEG, "left")
        c1 = self.ux.searchsorted(east[on] + EDGE_DEG, "right")
        return self._between(rows[on], c0, c1)

    def near(self, segments: Segments, dist: float) -> np.ndarray | None:
        """A few cells that include every one within ``dist`` of ``segments``."""
        if not self.usable:
            return None
        found = []
        for ax, ay, bx, by in zip(*(a.tolist() for a in segments)):
            r0 = int(self.uy.searchsorted(min(ay, by) - 2 * dist, "left"))
            r1 = int(self.uy.searchsorted(max(ay, by) + 2 * dist, "right"))
            if r1 <= r0:
                continue
            rows = np.arange(r0, r1)
            west = np.full(rows.size, min(ax, bx) - 2 * dist)
            east = np.full(rows.size, max(ax, bx) + 2 * dist)
            dy = by - ay
            if dy != 0:
                # Within ``dist`` of the segment is within ``half``, along
                # the row, of where its straight line crosses it.
                half = 2 * dist * math.hypot(bx - ax, dy) / abs(dy) + 1e-9
                crossing = ax + (self.uy[rows] - ay) * ((bx - ax) / dy)
                west, east = np.maximum(crossing - half, west), np.minimum(crossing + half, east)
            found.append(self._between(rows, self.ux.searchsorted(west, "left"), self.ux.searchsorted(east, "right")))
        return np.unique(np.concatenate(found)) if found else np.empty(0, dtype=np.int64)


def segments_of(geom: BaseGeometry) -> Segments:
    """The segments of a geometry's linework; a lone point is a segment of no length."""
    pieces = []
    for part in shapely.get_parts(geom).tolist():
        c = shapely.get_coordinates(part)
        if len(c):
            a, b = (c, c) if len(c) == 1 else (c[:-1], c[1:])
            pieces.append((a[:, 0], a[:, 1], b[:, 0], b[:, 1]))
    return join_segments(pieces)


def join_segments(pieces: list[Segments]) -> Segments:
    if not pieces:
        return tuple(np.empty(0) for _ in range(4))
    return tuple(np.concatenate(ends) for ends in zip(*pieces))


def cells_near(geom: BaseGeometry, rows: CellRows, dist: float) -> np.ndarray:
    """Indices of the cells of ``rows`` within ``dist`` of the linework of ``geom``."""
    x, y = rows.x, rows.y
    if geom.is_empty or x.size == 0:
        return np.empty(0, dtype=np.int64)
    segments = segments_of(geom)
    if native.kernels is not None and rows.usable:
        return native.cells_near(segments, rows, dist)
    among = rows.near(segments, dist)
    if among is None:
        among = np.arange(x.size)
    x, y = x[among], y[among]
    near = np.zeros(x.shape, dtype=bool)
    for ax, ay, bx, by in zip(*(a.tolist() for a in segments)):
        dx, dy = bx - ax, by - ay
        squared = dx * dx + dy * dy
        # First by distance to the whole straight line, with room for rounding.
        maybe = np.flatnonzero(np.abs((x - ax) * dy - (y - ay) * dx) <= 2.0 * dist * math.sqrt(squared) + 1e-9)
        px, py = x[maybe] - ax, y[maybe] - ay
        t = np.clip((px * dx + py * dy) / (squared or 1.0), 0.0, 1.0)
        ex, ey = px - t * dx, py - t * dy
        near[maybe[(ex * ex + ey * ey) <= dist * dist]] = True
    return among[near]


class ZoneCells:
    """An area's low-level cells and where they lie in its zone, whatever the forecast."""

    NEAR_LINE_DEG = 1e-5
    """Cells nearer than this to a line can be on either side of it by rounding."""

    def __init__(self, zone: BaseGeometry, x: np.ndarray, y: np.ndarray, reach: float):
        self.zone = zone
        self.boundary = zone.boundary
        self.rows = rows = CellRows(x, y)
        self.at_edge = cells_near(self.boundary, rows, self.NEAR_LINE_DEG)
        self.table = None
        """The cell at each row and column; -1 for none, or for one at the zone's edge."""
        self.step_x = self.step_y = 0.0
        """How far apart neighbouring cells may be on the grid to count as side
        by side. A straight step of up to ``reach`` never leaves the zone."""
        if native.kernels is not None and rows.usable and rows.uy.size * rows.ux.size <= MAX_TABLE // 10:
            self.table = np.full((rows.uy.size, rows.ux.size), -1, dtype=np.int64)
            self.table[rows.row, rows.col] = np.arange(x.size)
            self.table[rows.row[self.at_edge], rows.col[self.at_edge]] = -1
            self.step_x, self.step_y = (
                min(1.01 * float(np.diff(a).min()), reach) if a.size > 1 else 0.0 for a in (rows.ux, rows.uy)
            )
