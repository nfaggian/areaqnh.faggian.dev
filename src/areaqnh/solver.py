"""Area QNH solver: areas x 3-hour windows -> issued whole-hPa values."""

from __future__ import annotations

import concurrent.futures
import contextvars
import dataclasses
import itertools
import json
import math
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import MultiLineString, mapping, shape
from shapely.geometry.base import BaseGeometry

from . import constraints
from . import progress as _progress
from . import trace as _trace
from .bands import (
    MAX_NEIGHBOUR_DIFF_HPA,
    TOLERANCE_HPA,
    Band,
    banding_options,
    best_value,
    feasible_interval,
    preferred_value,
)
from .geometry import band_polygons, boundary_lines, is_closed, poly_mask_grid, refine, refine_axis
from .scoring import Complexity, ErrorStats, Score, SplitWeights, extra_parts, line_complexity, piece_errors

if os.environ.get("AREAQNH_NATIVE", "1") == "0":
    _fast = None
else:
    try:
        from . import _fast
    except ImportError:  # pragma: no cover - pure-Python fallback
        _fast = None

LOW_LEVEL_FT = 1000.0
WINDOW_HOURS = 3
FREE_RANGE_HPA = 30
"""How far from its median QNH an area with no low ground may be set."""

TIGHTEN_STEP = 1.0
"""hPa by which the neighbour retry makes an area's banding stricter each time."""

REFINE = 4
"""Sample points per grid step in each direction. The field is taken as
bilinear between grid nodes and sampled this finely for the banding, the
band boundaries and the final check."""


EDGE_SAMPLES = 12
"""Points per grid step at which band edges are checked (see
:meth:`_AreaGrid.worst`)."""


@dataclass
class Field:
    """Forecast QNH on a regular lon/lat grid.

    ``qnh`` has shape ``(time, lat, lon)``; ``elev_ft`` has shape
    ``(lat, lon)``; ``times`` are ``numpy.datetime64`` in UTC.
    """

    lon: np.ndarray
    lat: np.ndarray
    times: np.ndarray
    qnh: np.ndarray
    elev_ft: np.ndarray

    def __post_init__(self) -> None:
        self.lon = np.asarray(self.lon, dtype=float)
        self.lat = np.asarray(self.lat, dtype=float)
        self.times = np.asarray(self.times, dtype="datetime64[m]")
        self.qnh = np.asarray(self.qnh, dtype=float)
        self.elev_ft = np.asarray(self.elev_ft, dtype=float)
        nt, ny, nx = self.qnh.shape
        if (nt, ny, nx) != (self.times.size, self.lat.size, self.lon.size):
            raise ValueError("qnh must have shape (len(times), len(lat), len(lon))")
        if self.elev_ft.shape != (ny, nx):
            raise ValueError("elev_ft must have shape (len(lat), len(lon))")

    @classmethod
    def load(cls, path: str | Path) -> "Field":
        """Load an ``.npz`` with arrays ``lon, lat, times, qnh, elev_ft``."""
        with np.load(path) as data:
            return cls(data["lon"], data["lat"], data["times"], data["qnh"], data["elev_ft"])

    def save(self, path: str | Path) -> None:
        np.savez_compressed(
            path, lon=self.lon, lat=self.lat, times=self.times, qnh=self.qnh, elev_ft=self.elev_ft
        )

    def period_slice(self, start: np.datetime64, end: np.datetime64) -> np.ndarray:
        """Indices of time steps in ``[start, end]`` (both ends inclusive)."""
        idx = np.nonzero((self.times >= start) & (self.times <= end))[0]
        if idx.size == 0:
            raise ValueError(f"field has no time steps between {start} and {end}")
        return idx


@dataclass
class Area:
    id: str
    polygon: BaseGeometry


def load_areas(path: str | Path) -> list[Area]:
    """Read areas from GeoJSON; each feature needs an ``id`` property."""
    data = json.loads(Path(path).read_text())
    return [
        Area(str(f["properties"]["id"]), shape(f["geometry"])) for f in data["features"]
    ]


@dataclass
class IssuedBand:
    value: int
    band: Band
    polygon: BaseGeometry
    checked_error: float | None = None
    """Worst error at low-level points of the refined check grid inside
    ``polygon`` (``None`` until the final check has run)."""

    @property
    def max_error(self) -> float:
        """Worst error of ``value``: at grid cells and, once checked, between them."""
        err = self.band.error(self.value)
        if self.checked_error is not None:
            err = max(err, self.checked_error)
        return err


@dataclass
class Piece:
    """The forecast for one area over one (sub-)period."""

    area_id: str
    start: np.datetime64
    end: np.datetime64
    bands: list[IssuedBand]
    lines: list[BaseGeometry | None]
    """Boundary between ``bands[j]`` and ``bands[j + 1]``: every piece of it
    (a ``MultiLineString`` when the isobar crosses the area more than once)."""
    warnings: list[str] = field(default_factory=list)
    line_labels: list[list[str]] | None = None
    """Names or coordinates of each line's corners, when lines were snapped."""
    high_ground_split: bool = False
    """True when the area's high ground was split off as a band of its own
    (see :func:`_split_high_ground`); its geometry is then final as drawn."""
    part_texts: dict = field(default_factory=dict)
    """How the message writes each straight split line (keyed by the line's
    WKB): ``A/B/C`` for a line, ``30NM OF YSSY`` for a circle."""
    part_cutters: dict = field(default_factory=dict)
    """Where each straight split line cuts the area (keyed like ``part_texts``):
    an open line carried straight on past its end corners to the area's edge."""

    clauses: list | None = None
    """For a piece drawn as strips (see :mod:`areaqnh.strips`): the parts of
    its message, each strip written by the lines either side of it."""

    trace: dict | None = field(default=None, compare=False, repr=False)
    """What the solver tried for this piece, kept only while
    :func:`areaqnh.trace.recording` is on (see :mod:`areaqnh.trace`).
    Never read by the solver."""

    @property
    def period(self) -> str:
        end = _hour(self.end) or 24
        return f"{_hour(self.start):02d}/{end:02d}"

    @property
    def max_error(self) -> float:
        return max((b.max_error for b in self.bands), default=0.0)


@dataclass
class Solution:
    window_start: np.datetime64
    window_end: np.datetime64
    pieces: list[Piece]
    conflicts: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.conflicts and all(p.bands for p in self.pieces)

    def messages(self, gazetteer=None, amendment: bool = False) -> str:
        from .message import format_messages

        return format_messages(self, gazetteer=gazetteer, amendment=amendment)

    def to_geojson(self) -> dict:
        features = []
        for p in self.pieces:
            for j, b in enumerate(p.bands):
                features.append(
                    {
                        "type": "Feature",
                        "geometry": mapping(b.polygon),
                        "properties": {
                            "area_id": p.area_id,
                            "start": str(p.start) + "Z",
                            "end": str(p.end) + "Z",
                            "period": p.period,
                            "band": j,
                            "value": b.value,
                            "accepts": [b.band.lower, b.band.upper],
                            "max_error_hpa": round(b.max_error, 2),
                            "low_level_cells": b.band.n_cells,
                        },
                    }
                )
        return {"type": "FeatureCollection", "features": features}


def _hour(t: np.datetime64) -> int:
    return int((t - t.astype("datetime64[D]")).astype("timedelta64[h]").astype(int))


def window_for(issue_or_start: np.datetime64, hours: int = WINDOW_HOURS) -> tuple:
    start = np.datetime64(issue_or_start, "m")
    return start, start + np.timedelta64(hours * 60, "m")


def time_partitions(start: np.datetime64, end: np.datetime64, step_h: int = 1):
    """All splits of ``[start, end]`` on whole hours, fewest periods first."""
    n = int((end - start) / np.timedelta64(step_h, "h"))
    cuts = [start + np.timedelta64(i * step_h, "h") for i in range(1, n)]
    for k in range(0, len(cuts) + 1):
        for chosen in itertools.combinations(cuts, k):
            bounds = [start, *chosen, end]
            yield list(zip(bounds[:-1], bounds[1:]))


@dataclass
class _PeriodResult:
    start: np.datetime64
    end: np.datetime64
    bands: list[Band]
    mid: np.ndarray


def _widen(band: Band, tol: float) -> Band:
    """The same band, with the values it accepts under the full tolerance."""
    lower, upper = feasible_interval(band.hi, band.lo, tol)
    return dataclasses.replace(
        band, lower=lower, upper=upper, preferred=preferred_value(band.hi, band.lo, lower, upper)
    )


_GRID_MASK_CACHE: dict[tuple, tuple] = {}
_GRID_MASK_LOCK = threading.Lock()


def _ring_sample_points(ring, spacing: float) -> np.ndarray:
    """Sample ``max(int(length / spacing), 4)`` evenly spaced points along ``ring``."""
    coords = shapely.get_coordinates(ring)
    if coords.shape[0] < 2:
        return np.empty((0, 2), dtype=np.float64)
    diffs = np.diff(coords, axis=0)
    seglens = np.hypot(diffs[:, 0], diffs[:, 1])
    total = float(seglens.sum())
    if total <= 0.0:
        return np.repeat(coords[:1], 4, axis=0)
    n = max(int(total / spacing), 4)
    d = np.linspace(0.0, total, n, endpoint=False)
    cum = np.concatenate(([0.0], np.cumsum(seglens)))
    idx = np.clip(np.searchsorted(cum, d, side="right") - 1, 0, seglens.size - 1)
    seg = seglens[idx]
    t = np.where(seg > 0.0, (d - cum[idx]) / np.where(seg > 0.0, seg, 1.0), 0.0)
    return coords[idx] + diffs[idx] * t[:, None]


class _AreaGrid:
    """Sample points for one area: the field refined inside the area's bounds.

    The forecast field is treated as bilinear between grid nodes. ``hi``
    and ``lo`` (per-node maximum and minimum over a period) are supersampled
    bilinearly: the bilinear value of the per-node maximum is never below
    the maximum over time of the bilinear field (and the reverse for the
    minimum), so errors measured at these points are safe upper bounds.

    ``cells`` marks the low-level sample points inside the area or within
    half a grid cell of it (points on the boundary count).
    """

    def __init__(self, fld: Field, area: Area, low_level_ft: float, factor: int = REFINE):
        self.fld = fld
        self.area = area
        minx, miny, maxx, maxy = area.polygon.bounds
        dx = float(np.abs(np.diff(fld.lon)).max()) if fld.lon.size > 1 else 0.0
        dy = float(np.abs(np.diff(fld.lat)).max()) if fld.lat.size > 1 else 0.0
        self.xs = _window(fld.lon, (minx - dx, maxx + dx))
        self.ys = _window(fld.lat, (miny - dy, maxy + dy))
        sub_lon = fld.lon[self.xs]
        sub_lat = fld.lat[self.ys]
        mask_key = (area.polygon.wkb, sub_lon.tobytes(), sub_lat.tobytes(), dx, dy, factor)
        with _GRID_MASK_LOCK:
            cached = _GRID_MASK_CACHE.get(mask_key)
        if cached is not None:
            self.x, self.y, self.xx, self.yy, inside = cached
        else:
            self.x = refine_axis(sub_lon, factor)
            self.y = refine_axis(sub_lat, factor)
            self.xx, self.yy = np.meshgrid(self.x, self.y)
            grown = area.polygon.buffer(0.5 * max(dx, dy) + 1e-9)
            inside = poly_mask_grid(grown, self.x, self.y)
            with _GRID_MASK_LOCK:
                if len(_GRID_MASK_CACHE) > 256:
                    _GRID_MASK_CACHE.clear()
                _GRID_MASK_CACHE[mask_key] = (self.x, self.y, self.xx, self.yy, inside)
        self.elev = np.ascontiguousarray(refine(fld.elev_ft[self.ys, self.xs], factor), dtype=np.float64)
        self.low_level_ft = low_level_ft
        self.low = self.elev < low_level_ft
        self.inside = inside
        self.cells = self.low & inside
        self.no_low_ground = not self.cells.any()
        if self.no_low_ground:
            # No ground below the limit: the accuracy rule has no points to
            # hold at, but the area still needs a value. Use every point.
            self.low = np.ones_like(self.low)
            self.cells = inside
        self.factor = factor
        self._periods: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
        self._step_samples: dict[int, np.ndarray] = {}
        self._rows = None  # see _low_rows
        self._snap_static: dict = {}  # static _CellRows/near_zone/cell_map for _PieceState
        self._lock = threading.Lock()
        # Check whether x/y axes are uniform for O(1) bilinear lookup.
        self._uniform = None
        if self.x.size >= 2 and self.y.size >= 2:
            dxs = np.diff(self.x)
            dys = np.diff(self.y)
            if (
                abs(dxs[0]) > 0.0
                and abs(dys[0]) > 0.0
                and np.allclose(dxs, dxs[0], rtol=0.0, atol=1e-9)
                and np.allclose(dys, dys[0], rtol=0.0, atol=1e-9)
            ):
                self._uniform = (
                    float(self.x[0]),
                    1.0 / float(dxs[0]),
                    float(self.y[0]),
                    1.0 / float(dys[0]),
                )
        self._x_min = float(self.x.min()) if self.x.size else 0.0
        self._x_max = float(self.x.max()) if self.x.size else 0.0
        self._y_min = float(self.y.min()) if self.y.size else 0.0
        self._y_max = float(self.y.max()) if self.y.size else 0.0
        self._edge_spacing = (
            float(abs(self.x[1] - self.x[0])) * self.factor / EDGE_SAMPLES if self.x.size > 1 else 0.01
        )

    def hi_lo(self, start, end) -> tuple[np.ndarray, np.ndarray]:
        """Refined highest and lowest QNH over ``[start, end]``."""
        key = (start, end)
        got = self._periods.get(key)
        if got is not None:
            return got
        with self._lock:
            got = self._periods.get(key)
            if got is None:
                q = self.fld.qnh[self.fld.period_slice(start, end)][:, self.ys, self.xs]
                got = (
                    np.ascontiguousarray(refine(q.max(axis=0), self.factor), dtype=np.float64),
                    np.ascontiguousarray(refine(q.min(axis=0), self.factor), dtype=np.float64),
                )
                self._periods[key] = got
            return got

    def samples(self, start, end) -> np.ndarray:
        """Refined QNH at each low-level sample point, ``(points, time steps)``."""
        key = ("samples", start, end)
        got = self._periods.get(key)
        if got is not None:
            return got
        with self._lock:
            got = self._periods.get(key)
            if got is None:
                idx = self.fld.period_slice(start, end)
                cols = []
                for t in idx.tolist():
                    col = self._step_samples.get(t)
                    if col is None:
                        col = refine(self.fld.qnh[t, self.ys, self.xs], self.factor)[self.cells]
                        self._step_samples[t] = col
                    cols.append(col)
                got = np.ascontiguousarray(np.stack(cols, axis=1), dtype=np.float64)
                self._periods[key] = got
            return got

    def worst(self, polygon: BaseGeometry, value: float, start, end, along: BaseGeometry | None = None) -> float:
        """Worst error of ``value`` over the low-level points inside ``polygon``.

        Checked at the sample points inside it and, with ``along`` (the
        split lines), every ``1 / EDGE_SAMPLES`` of a grid step just inside
        its edges where they run along those lines. The field is bilinear
        between sample points, so within a polygon its highest and lowest
        values lie at sample points or on the edges: a straight split line
        that passes between sample points is checked where it runs, not
        only at the points either side of it.
        """
        if polygon.is_empty:
            return 0.0
        hi, lo = self.hi_lo(start, end)
        worst = 0.0
        minx, miny, maxx, maxy = polygon.bounds
        rows, where = self._low_rows()
        held = rows.inside(polygon)
        if held is not None:
            # The same points: the low ones that the polygon contains.
            if held.size:
                at = where[held]
                worst = float(np.maximum(hi.ravel()[at] - value, value - lo.ravel()[at]).max())
        else:
            xs = np.nonzero((self.x >= minx) & (self.x <= maxx))[0]
            ys = np.nonzero((self.y >= miny) & (self.y <= maxy))[0]
            if xs.size and ys.size:
                sl = np.ix_(ys, xs)
                inside = self.low[sl] & shapely.contains_xy(polygon, self.xx[sl], self.yy[sl])
                if inside.any():
                    worst = float(np.maximum(hi[sl][inside] - value, value - lo[sl][inside]).max())
        if along is not None and not along.is_empty:
            if (
                _fast is not None
                and self._uniform is not None
                and along.geom_type in ("LineString", "MultiLineString")
            ):
                from .snapping import _geom_segments

                segs = _geom_segments(along)
                if segs is not None and segs[0].size > 0:
                    rings = self._inner_rings(polygon)
                    if rings is not None:
                        rx, ry, roffs = rings
                        sx0, sy0, sx1, sy1 = segs
                        x0, inv_dx, y0, inv_dy = self._uniform
                        edge_w = _fast.edge_worst_along_uniform(
                            rx, ry, roffs, int(roffs.size - 1),
                            self._edge_spacing, self._x_min, self._x_max, self._y_min, self._y_max,
                            sx0, sy0, sx1, sy1, int(sx0.size), 1e-4,
                            self.elev, hi, lo, int(hi.shape[0]), int(hi.shape[1]),
                            x0, inv_dx, y0, inv_dy, float(self.low_level_ft), int(self.no_low_ground),
                            float(value),
                        )
                        if edge_w != edge_w or edge_w > worst:
                            worst = edge_w
                    return worst
            x, y = self._edge_points(polygon)
            if x.size:
                ax0, ay0, ax1, ay1 = along.bounds
                in_box = (x >= ax0 - 1e-4) & (x <= ax1 + 1e-4) & (y >= ay0 - 1e-4) & (y <= ay1 + 1e-4)
                x, y = x[in_box], y[in_box]
            if x.size:
                near = None
                if _fast is not None and along.geom_type in ("LineString", "MultiLineString"):
                    from .snapping import _geom_segments

                    segs = _geom_segments(along)
                    if segs is not None and segs[0].size > 0:
                        sx0, sy0, sx1, sy1 = segs
                        mask_u8 = np.empty(x.size, dtype=np.uint8)
                        _fast.points_within_segments(
                            np.ascontiguousarray(x, dtype=np.float64),
                            np.ascontiguousarray(y, dtype=np.float64),
                            int(x.size),
                            sx0,
                            sy0,
                            sx1,
                            sy1,
                            int(sx0.size),
                            mask_u8,
                            1e-4,
                        )
                        near = mask_u8.astype(bool)
                if near is None:
                    near = shapely.dwithin(shapely.points(x, y), along, 1e-4)
                x, y = x[near], y[near]
            if x.size:
                if not self.no_low_ground:
                    low = self._at(self.elev, x, y) < self.low_level_ft
                    x, y = x[low], y[low]
                if x.size:
                    e = np.maximum(self._at(hi, x, y) - value, value - self._at(lo, x, y))
                    worst = max(worst, float(e.max()))
        return worst

    def _low_rows(self):
        """The low sample points as rows (see :class:`~areaqnh.snapping._CellRows`) and where each is in the grid."""
        if self._rows is None:
            with self._lock:
                if self._rows is None:
                    from .snapping import _CellRows

                    where = np.flatnonzero(self.low)
                    x, y = self.xx.ravel()[where], self.yy.ravel()[where]
                    order = np.lexsort((x, y))  # row by row from the south, each from the west
                    self._rows = (_CellRows(x[order], y[order]), where[order])
        return self._rows

    def _inner_rings(self, polygon: BaseGeometry):
        """Contiguous ring coordinate arrays ``(rx, ry, roffs)`` of ``polygon.buffer(-1e-6)``, or ``None``."""
        inner = polygon.buffer(-1e-6, quad_segs=2)
        if inner.is_empty:
            return None
        coords_list = []
        offs = [0]
        for poly in getattr(inner, "geoms", [inner]):
            if poly.geom_type != "Polygon":
                continue
            for ring in [poly.exterior, *poly.interiors]:
                c = shapely.get_coordinates(ring)
                if c.shape[0] >= 2:
                    coords_list.append(c)
                    offs.append(offs[-1] + c.shape[0])
        if not coords_list:
            return None
        xy = coords_list[0] if len(coords_list) == 1 else np.concatenate(coords_list, axis=0)
        return (
            np.ascontiguousarray(xy[:, 0], dtype=np.float64),
            np.ascontiguousarray(xy[:, 1], dtype=np.float64),
            np.asarray(offs, dtype=np.int64),
        )

    def _beyond_xy(self, polygon: BaseGeometry, value: float, start, end, limit: float):
        """Like :meth:`beyond`, returning raw ``(x, y)`` arrays instead of Shapely points."""
        if polygon.is_empty:
            return False, None
        worst = self.worst(polygon, value, start, end)
        if worst != worst:
            return None
        if worst > limit:
            return True, None
        hi, lo = self.hi_lo(start, end)
        if _fast is not None and self._uniform is not None:
            rings = self._inner_rings(polygon)
            if rings is None:
                return False, None
            rx, ry, roffs = rings
            x0, inv_dx, y0, inv_dy = self._uniform
            res = _fast.edge_beyond_uniform(
                rx, ry, roffs, int(roffs.size - 1),
                self._edge_spacing, self._x_min, self._x_max, self._y_min, self._y_max,
                self.elev, hi, lo, int(hi.shape[0]), int(hi.shape[1]),
                x0, inv_dx, y0, inv_dy, float(self.low_level_ft), int(self.no_low_ground),
                float(value), float(limit),
            )
            if res is None:
                return None
            bx, by = res
            if not bx:
                return False, None
            return False, (
                np.frombuffer(bx, dtype=np.float64).copy(),
                np.frombuffer(by, dtype=np.float64).copy(),
            )
        x, y = self._edge_points(polygon)
        if x.size and not self.no_low_ground:
            low = self._at(self.elev, x, y) < self.low_level_ft
            x, y = x[low], y[low]
        if not x.size:
            return False, None
        e = np.maximum(self._at(hi, x, y) - value, value - self._at(lo, x, y))
        if np.isnan(e).any():
            return None
        out = e > limit
        if not out.any():
            return False, None
        return False, (
            np.ascontiguousarray(x[out], dtype=np.float64),
            np.ascontiguousarray(y[out], dtype=np.float64),
        )

    def beyond(self, polygon: BaseGeometry, value: float, start, end, limit: float):
        """What ``worst(polygon, value, start, end, along) > limit`` comes to, apart from ``along``.

        ``(True, None)`` when a sample point inside is out by more than
        ``limit``; otherwise ``(False, points)`` with the low-level points
        just inside the edges that are out by more than ``limit`` (``None``
        for none): the answer is then whether one of them is within 1e-4 of
        the lines. Each point is tested as :meth:`worst` tests it. ``None``
        when a value is not a number (use :meth:`worst`).
        """
        got = self._beyond_xy(polygon, value, start, end, limit)
        if got is None or got[1] is None:
            return got
        return False, shapely.points(got[1][0], got[1][1])

    def _edge_points(self, polygon: BaseGeometry) -> tuple[np.ndarray, np.ndarray]:
        """Points just inside ``polygon``'s edges, ``EDGE_SAMPLES`` per grid step."""
        spacing = self._edge_spacing
        inner = polygon.buffer(-1e-6, quad_segs=2)
        if inner.is_empty:
            return np.empty(0), np.empty(0)
        pts = []
        for poly in getattr(inner, "geoms", [inner]):
            if poly.geom_type != "Polygon":
                continue
            for ring in [poly.exterior, *poly.interiors]:
                pts.append(_ring_sample_points(ring, spacing))
        if not pts:
            return np.empty(0), np.empty(0)
        xy = np.concatenate(pts)
        keep = (
            (xy[:, 0] >= self._x_min) & (xy[:, 0] <= self._x_max)
            & (xy[:, 1] >= self._y_min) & (xy[:, 1] <= self._y_max)
        )
        return xy[keep, 0], xy[keep, 1]

    def _at(self, arr: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Bilinear value of a refined ``(lat, lon)`` array at points."""
        if self._uniform is not None:
            x0, inv_dx, y0, inv_dy = self._uniform
            if _fast is not None and x.size > 0:
                out = np.empty(x.size, dtype=np.float64)
                _fast.bilinear_uniform(
                    np.ascontiguousarray(arr, dtype=np.float64),
                    int(arr.shape[0]),
                    int(arr.shape[1]),
                    x0,
                    inv_dx,
                    y0,
                    inv_dy,
                    np.ascontiguousarray(x, dtype=np.float64),
                    np.ascontiguousarray(y, dtype=np.float64),
                    int(x.size),
                    out,
                )
                return out
            fx = (x - x0) * inv_dx
            fy = (y - y0) * inv_dy
        else:
            fx = _index_of(self.x, x)
            fy = _index_of(self.y, y)
        i0 = np.clip(np.floor(fx).astype(int), 0, self.x.size - 2)
        j0 = np.clip(np.floor(fy).astype(int), 0, self.y.size - 2)
        wx, wy = np.clip(fx - i0, 0, 1), np.clip(fy - j0, 0, 1)
        return (
            arr[j0, i0] * (1 - wx) * (1 - wy) + arr[j0, i0 + 1] * wx * (1 - wy)
            + arr[j0 + 1, i0] * (1 - wx) * wy + arr[j0 + 1, i0 + 1] * wx * wy
        )


def _index_of(axis: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Fractional index of ``v`` on an increasing or decreasing grid axis."""
    if axis[0] < axis[-1]:
        return np.interp(v, axis, np.arange(axis.size))
    return np.interp(v, axis[::-1], np.arange(axis.size)[::-1])


def _window(axis: np.ndarray, span) -> slice:
    """Slice of a grid axis that covers ``span`` (at least two nodes)."""
    n = axis.size
    if n < 3 or not np.all(np.diff(axis) > 0):
        return slice(0, n)
    i0 = max(int(np.searchsorted(axis, span[0], "right")) - 1, 0)
    i1 = min(int(np.searchsorted(axis, span[1], "left")), n - 1)
    if i1 <= i0:
        i0 = max(min(i0, n - 2), 0)
        i1 = i0 + 1
    return slice(i0, i1 + 1)


def _period_options(grid: _AreaGrid, start, end, tol, max_diff, bin_width, tighten, w: SplitWeights):
    """Bandings of one period (fewest bands, and up to ``w.max_extra_bands`` more).

    Each comes with its :class:`~areaqnh.scoring.Score` (bands and the
    errors of the preferred values), cheapest first; ``None`` when no
    banding meets the tolerance.
    """
    hi, lo = grid.hi_lo(start, end)
    cells_hi, cells_lo = hi[grid.cells], lo[grid.cells]
    samples = grid.samples(start, end)
    # ``tighten`` > 0 bands to a stricter tolerance, which gives narrower
    # bands that each accept more values under the real tolerance. The
    # neighbour step uses that slack when areas would otherwise clash.
    opts = banding_options(
        cells_hi, cells_lo, samples, tol - tighten, max_diff, bin_width,
        extra=w.max_extra_bands, worst_weight=w.value_worst,
    )
    if not opts:
        return None
    mid = (hi + lo) / 2
    cell_mid = mid[grid.cells]
    out = []
    for banding in opts.values():
        bands = banding.bands
        if tighten:
            bands = [_prefer(_widen(b, tol), samples, cell_mid, w) for b in bands]
        thresholds = [(a.m_max + b.m_min) / 2 for a, b in zip(bands[:-1], bands[1:])]
        cell_band = np.searchsorted(np.asarray(thresholds), cell_mid)
        errors = piece_errors([b.preferred for b in bands], cell_band, samples)
        out.append((Score([Complexity(len(bands))], errors), _PeriodResult(start, end, bands, mid)))
    out.sort(key=lambda t: t[0].total(w))
    return out


def _prefer(band: Band, samples: np.ndarray, cell_mid: np.ndarray, w: SplitWeights) -> Band:
    """``band`` with its preferred value re-picked by mean error."""
    sel = (cell_mid >= band.m_min - 1e-9) & (cell_mid <= band.m_max + 1e-9)
    if not sel.any():
        return band
    pref = best_value(samples[sel], band.hi, band.lo, band.lower, band.upper, w.value_worst)
    return dataclasses.replace(band, preferred=pref)


def _band_area(
    grid: _AreaGrid,
    start: np.datetime64,
    end: np.datetime64,
    tol: float,
    max_diff: int,
    bin_width: float,
    tighten: float = 0,
    weights: SplitWeights | None = None,
    split_high: bool = False,
    solved: dict | None = None,
) -> list[Piece]:
    """Banding for one area, before the values are final.

    With ``split_high``, an area whose low ground takes one value in every
    period gets its high ground split off as a band of its own (see
    :func:`_split_high_ground`); otherwise the flag changes nothing.

    Every hourly split of the window is tried, and in each period the
    fewest bands (and up to ``max_extra_bands`` more). Each period keeps its
    lowest-scoring banding, and the time split with the lowest total score
    wins (see :mod:`areaqnh.scoring`: periods, bands, then mean error, bias
    and worst error). When one value meets the tolerance for the whole
    window, nothing is split. The polygons returned here are provisional
    (cut where the banding cut the sorted cells); they only say which bands
    touch, so that neighbours can be reconciled. The issued geometry comes
    from :func:`_finalise`.

    ``solved`` caches the period bandings; it may be shared between calls
    that differ only in ``split_high`` (the split works on the result).
    """
    w = SplitWeights.parse(weights)
    area = grid.area
    if not grid.cells.any():
        return [Piece(area.id, start, end, [], [], ["no grid points in this area"])]
    if grid.no_low_ground:
        return [_free_piece(grid, start, end)]

    solved = {} if solved is None else solved

    def period(s, e):
        if (s, e) not in solved:
            solved[(s, e)] = _period_options(grid, s, e, tol, max_diff, bin_width, tighten, w)
        return solved[(s, e)]

    whole = period(start, end)
    one_value = whole is not None and any(len(r.bands) == 1 for _, r in whole)

    best = None
    best_key = None
    table = [] if _trace.active() is not None else None
    for partition in time_partitions(start, end):
        if one_value and len(partition) > 1:
            break
        if table is None and best_key is not None and w.period * (len(partition) - 1) >= best_key[0]:
            break
        if table is None:
            options = []
            for s, e in partition:
                o = period(s, e)
                if o is None:
                    options = None
                    break
                options.append(o)
            if options is None:
                continue
        else:
            options = [period(s, e) for s, e in partition]
            if any(o is None for o in options):
                table.append(_time_split_row(partition, options, None, w))
                continue
        score = Score()
        for o in options:
            score = score + o[0][0]
        key = (score.total(w), len(partition))
        if table is not None:
            table.append(_time_split_row(partition, options, key[0], w))
        if best_key is None or key < best_key:
            best, best_key = [o[0][1] for o in options], key
            if table is not None:
                for row in table:
                    row["chosen"] = False
                table[-1]["chosen"] = True

    if best is None:
        return [
            Piece(
                area.id,
                start,
                end,
                [],
                [],
                ["no feasible forecast even with hourly time splits"],
            )
        ]

    pieces = []
    coarse_prov = grid.factor >= 2 and grid.x.size >= 5 and grid.y.size >= 5
    for r in best:
        thresholds = [
            (lo_band.m_max + hi_band.m_min) / 2
            for lo_band, hi_band in zip(r.bands[:-1], r.bands[1:])
        ]
        if coarse_prov and thresholds:
            polys = band_polygons(grid.x[::2], grid.y[::2], r.mid[::2, ::2], thresholds, area.polygon)
        else:
            polys = band_polygons(grid.x, grid.y, r.mid, thresholds, area.polygon)
        issued = [IssuedBand(b.value, b, poly) for b, poly in zip(r.bands, polys)]
        pieces.append(Piece(area.id, r.start, r.end, issued, [],
                            trace=None if table is None else {"time_splits": table, "tighten": tighten}))
    if split_high:
        split = [_split_high_ground(grid, p) for p in pieces]
        if all(sp is not None for sp in split):
            return split
    return pieces


def _period_label(s, e) -> str:
    end = _hour(e) or 24
    return f"{_hour(s):02d}/{end:02d}"


def _time_split_row(partition, options, total, w: SplitWeights) -> dict:
    """One time split as the solver scored it, for the trace."""
    periods = []
    for (s, e), o in zip(partition, options):
        if o is None:
            periods.append({"period": _period_label(s, e), "bands": None, "options": 0})
            continue
        sc, r = o[0]
        periods.append({
            "period": _period_label(s, e),
            "bands": len(r.bands),
            "options": len(o),
            "score": round(float(sc.total(w)), 4),
            "values": [int(b.preferred) for b in r.bands],
            "mae": round(float(sc.errors.mae), 3),
        })
    return {
        "periods": [_period_label(s, e) for s, e in partition],
        "detail": periods,
        "score": None if total is None else round(float(total), 4),
        "chosen": False,
    }


HIGH_GROUND_SPLIT = (
    "high ground split off: the accuracy rule has no low-level points in the "
    "{side} part, so its value follows the neighbouring areas"
)


def _split_high_ground(grid: _AreaGrid, piece: Piece) -> Piece | None:
    """Split an area's high ground off from its low ground, or ``None``.

    The ±5 hPa rule only holds at ground below 1,000 ft. When an area's low
    ground is a small part of it (a valley in one corner of a plateau), one
    value for the whole area is tied to that corner, and it can clash with
    neighbours that touch only the high ground. This draws a simple box
    (the smallest rotated rectangle round the low sample points, grown by
    one grid step) round the low ground: the box keeps the banded value,
    and the rest of the area gets a band of its own that, like an area with
    no low ground, accepts any value within ``FREE_RANGE_HPA`` of its median
    QNH and follows the neighbour rule. The box has four corners, so the
    message describes the same line the map draws.

    Only for a piece whose low ground took one value; ``None`` when the
    split would leave too little high ground to matter.
    """
    if len(piece.bands) != 1:
        return None
    area = grid.area.polygon
    step = float(max(np.abs(np.diff(grid.fld.lon)).min(), np.abs(np.diff(grid.fld.lat)).min()))
    inside_area = shapely.contains_xy(area, grid.xx, grid.yy)
    if grid.cells.sum() > 0.5 * max(int(inside_area.sum()), 1):
        return None  # mostly low ground: nothing worth splitting off
    lows = shapely.MultiPoint(np.column_stack([grid.xx[grid.cells], grid.yy[grid.cells]]))
    box = shapely.minimum_rotated_rectangle(lows.convex_hull.buffer(step))
    low_part = shapely.make_valid(area.intersection(box))
    high_part = shapely.make_valid(area.difference(box))
    if high_part.is_empty or high_part.area < 0.1 * area.area:
        return None
    inside = shapely.contains_xy(high_part, grid.xx, grid.yy) & ~grid.low
    if not inside.any():
        return None
    hi, lo = grid.hi_lo(piece.start, piece.end)
    mid = ((hi + lo) / 2)[inside]
    centre = int(round(float(np.median(mid))))
    free = Band(
        value=centre,
        lower=centre - FREE_RANGE_HPA,
        upper=centre + FREE_RANGE_HPA,
        preferred=centre,
        hi=float(hi[inside].max()),
        lo=float(lo[inside].min()),
        m_min=float(mid.min()),
        m_max=float(mid.max()),
        n_cells=int(inside.sum()),
    )
    low = piece.bands[0]
    line = shapely.make_valid(box.exterior.intersection(area))
    parts = [g for g in getattr(line, "geoms", [line]) if g.geom_type == "LineString" and g.length > 0]
    if not parts:
        return None
    line = parts[0] if len(parts) == 1 else shapely.MultiLineString(parts)
    c = high_part.centroid
    lat_side = "N" if c.y > low_part.centroid.y else "S"
    lon_side = "E" if c.x > low_part.centroid.x else "W"
    return Piece(
        piece.area_id,
        piece.start,
        piece.end,
        [IssuedBand(low.value, low.band, low_part), IssuedBand(centre, free, high_part)],
        [line],
        list(piece.warnings) + [HIGH_GROUND_SPLIT.format(side=lat_side + lon_side)],
        high_ground_split=True,
    )


NO_LOW_GROUND = (
    "no ground below 1,000 ft: the accuracy rule has no points here, so the "
    "value follows the area's QNH and its neighbours"
)


def _free_piece(grid: _AreaGrid, start, end) -> Piece:
    """One value for an area with no ground below 1,000 ft.

    The ±5 hPa rule has no points to hold at, so the band accepts any value
    within ``FREE_RANGE_HPA`` of the area's median QNH (the neighbour rule
    still applies) and prefers that median. Over a hot plateau the QNH
    reduced from high ground runs well below the lowland around it, and a
    band held to ±5 hPa of it would clash with every neighbour.
    """
    hi, lo = grid.hi_lo(start, end)
    hi, lo = hi[grid.cells], lo[grid.cells]
    mid = (hi + lo) / 2
    centre = int(round(float(np.median(mid))))
    band = Band(
        value=centre,
        lower=centre - FREE_RANGE_HPA,
        upper=centre + FREE_RANGE_HPA,
        preferred=centre,
        hi=float(hi.max()),
        lo=float(lo.min()),
        m_min=float(mid.min()),
        m_max=float(mid.max()),
        n_cells=int(hi.size),
    )
    return Piece(
        grid.area.id, start, end, [IssuedBand(centre, band, grid.area.polygon)], [], [NO_LOW_GROUND]
    )


def _band_stats(value: int, hi: np.ndarray, lo: np.ndarray, tol: float) -> Band:
    """Band record for the grid cells that take ``value``."""
    if hi.size == 0:
        return Band(value, value, value, value, float(value), float(value), np.nan, np.nan, 0)
    band_hi, band_lo = float(hi.max()), float(lo.min())
    lower, upper = feasible_interval(band_hi, band_lo, tol)
    mid = (hi + lo) / 2
    return Band(
        value=value,
        lower=lower,
        upper=upper,
        preferred=preferred_value(band_hi, band_lo, lower, upper),
        hi=band_hi,
        lo=band_lo,
        m_min=float(mid.min()),
        m_max=float(mid.max()),
        n_cells=int(hi.size),
    )


def _finalise(
    grid: _AreaGrid,
    piece: Piece,
    tol: float,
    max_diff: int = MAX_NEIGHBOUR_DIFF_HPA,
    points=None,
    weights: SplitWeights | None = None,
    fold: str = "edges",
) -> Piece:
    """Redraw one piece from its final values.

    The error of a value ``v`` at a point is ``err(v) = max(hi - v, v - lo)
    = |v - m| + (hi - lo) / 2`` with ``m = (hi + lo) / 2``, so of two values
    the one nearer ``m`` is never worse. The boundary between consecutive
    values ``a < b`` is therefore where ``err(a) = err(b)``: the contour of
    ``m`` at ``(a + b) / 2``. Every point then carries the issued value
    with the smallest error there, which is at least as good as the value
    of the band the banding had put it in. Bands that ended with the same
    value merge, the values are taken in increasing order whatever order
    the neighbour step left them in, and a value whose region is empty
    inside the area is dropped.
    """
    if not piece.bands:
        return piece
    if piece.high_ground_split:
        return dataclasses.replace(piece, bands=[dataclasses.replace(b) for b in piece.bands])
    values = sorted({int(b.value) for b in piece.bands})
    hi, lo = grid.hi_lo(piece.start, piece.end)
    mid = (hi + lo) / 2
    if fold != "none" and SplitWeights.parse(weights).part > 0 and len(values) > 1:
        # Fold stray pieces, including pieces at the area's edge, unless the
        # message could then not describe every part of a band.
        from .message import plan

        for edges in (True, False) if fold == "edges" else (False,):
            tidy = _tidy_regions(grid, mid, values, hi, lo, tol, max_diff, edges=edges)
            if np.array_equal(tidy, mid):
                break
            drawn = _draw_final(grid, piece, values, tidy, hi, lo, tol, max_diff, points, weights)
            if not plan(drawn)[1]:
                return drawn
    return _draw_final(grid, piece, values, mid, hi, lo, tol, max_diff, points, weights)


def _draw_final(grid: _AreaGrid, piece: Piece, values, mid, hi, lo, tol, max_diff, points, weights):
    """Bands, lines and snapped labels for ``values`` drawn on the field ``mid``."""
    area = grid.area
    thresholds = [(a + b) / 2 for a, b in zip(values[:-1], values[1:])]
    polys = band_polygons(grid.x, grid.y, mid, thresholds, area.polygon)
    cell_hi, cell_lo = hi[grid.cells], lo[grid.cells]
    which = np.searchsorted(np.asarray(thresholds), mid[grid.cells], side="left")

    bands = []
    for j, (value, poly) in enumerate(zip(values, polys)):
        if poly.is_empty or poly.area <= 1e-9:
            continue
        cells = which == j
        bands.append(IssuedBand(value, _band_stats(value, cell_hi[cells], cell_lo[cells], tol), poly))

    lines: list[BaseGeometry | None] = []
    if len(bands) > 1:
        from contourpy import LineType, contour_generator

        gen = contour_generator(x=grid.x, y=grid.y, z=mid, line_type=LineType.Separate)
        area_edge = area.polygon.buffer(1e-9, quad_segs=2)
        for a, b in zip(bands[:-1], bands[1:]):
            parts = boundary_lines(
                grid.x, grid.y, mid, (a.value + b.value) / 2, area.polygon,
                gen=gen, area_edge=area_edge,
            )
            if not parts:
                lines.append(None)
            else:
                lines.append(parts[0] if len(parts) == 1 else MultiLineString(parts))
    warnings = list(piece.warnings)
    labels, texts, cutters = None, {}, {}
    logs = [] if _trace.active() is not None else None
    iso = [_trace.coords(ln, tolerance=0.01) for ln in lines] if logs is not None else None
    if len(bands) > 1:
        snapped = _snap(grid, piece, bands, lines, points, tol, max_diff, weights, logs)
        if snapped is not None:
            bands, lines, labels, texts, cutters = snapped
        else:
            warnings.append(CURVED_SPLIT)
    record = None
    if logs is not None:
        record = {"tighten": (piece.trace or {}).get("tighten")}
        record["drawn_from"] = [int(v) for v in values]
        record["isobar_lines"] = iso
        record["snaps"] = [lg.to_dict() for lg in logs]
    return Piece(
        piece.area_id, piece.start, piece.end, bands, lines, warnings, labels,
        part_texts=texts, part_cutters=cutters, trace=record,
    )


CURVED_SPLIT = (
    "split lines kept as isobars: no straight line, ring or circle kept every "
    "low-level point within the tolerance"
)

NO_STRAIGHT_SPLIT = (
    "no split of straight lines (at most three points) or circles meets the "
    "rules here; no forecast issued, for a forecaster to set"
)


STRIP_SPLIT = (
    "split drawn as parallel straight lines or circles round one centre: no "
    "line or circle along the isobars kept every low-level point within the tolerance"
)


def _strip_curved(
    grids, final: list[Piece], start, end, tol: float, max_diff: int, points, workers: int = 1
) -> list[Piece]:
    """Redraw every area that has a split along the isobars as strips.

    The other areas keep their bands and values: each strip is held within
    ``max_diff`` of every band it touches. First each such piece is redrawn
    over its own period; if that fails for one, the area's window is split
    in time again (fewest periods first) and every period without a
    straight forecast of its own is drawn as strips. The strips of one area
    bind those of the next, so several such areas are taken in every order
    (first to last and last to first when there are more than three) until
    one order leaves none out. An area still left out is then tried with
    circles round centres looked for minute by minute, which is slower. One
    that has no drawing even so keeps its pieces as they were. Returns
    ``final`` itself when it has no such area.
    """
    from .strips import strip_piece

    def curved(p: Piece) -> bool:
        return CURVED_SPLIT in p.warnings

    todo = list(dict.fromkeys(p.area_id for p in final if curved(p)))
    if not todo:
        return final
    drawn: dict = {}  # strips drawn before, by area, period and the bands round them
    drawn_lock = threading.Lock()
    area_bounds = {aid: grids[aid].area.polygon.bounds for aid in todo}

    def _fixed_for(out: list[Piece], aid: str, s, e):
        ab = area_bounds[aid]
        pad = 1e-4
        return [
            (b.polygon, int(b.value))
            for q in out
            if q.area_id != aid and q.bands and not curved(q) and q.start < e and s < q.end
            for b in q.bands
            if not b.polygon.is_empty
            and not (
                b.polygon.bounds[0] > ab[2] + pad
                or b.polygon.bounds[2] < ab[0] - pad
                or b.polygon.bounds[1] > ab[3] + pad
                or b.polygon.bounds[3] < ab[1] - pad
            )
        ]

    def strips(out: list[Piece], aid: str, s, e, warnings, inner_workers: int = 1, search=False) -> Piece | None:
        fixed = _fixed_for(out, aid, s, e)
        kept = [w for w in warnings if w != CURVED_SPLIT] + [STRIP_SPLIT]
        key = (aid, s, e, tuple(kept), tuple((id(g), v) for g, v in fixed), search)
        with drawn_lock:
            hit = drawn.get(key)
        if hit is None:
            _progress.emit("region", id=aid, step="strips", state="start")

            def make(bands, lines, labels, texts, cutters, clauses):
                return Piece(
                    aid, s, e, bands, lines, list(kept), labels,
                    part_texts=texts, part_cutters=cutters, clauses=clauses,
                )

            res = strip_piece(
                grids[aid], s, e, tol, max_diff, points, fixed, make, workers=inner_workers, search_centre=search,
            )
            with drawn_lock:
                drawn[key] = (fixed, res)
            _progress.emit("region", id=aid, step="strips", state="done")
            return res
        return hit[1]

    def _strip_batch(out: list[Piece], aid: str, jobs: list[tuple]) -> list[Piece | None]:
        if workers <= 1 or len(jobs) <= 1:
            inner_w = max(int(workers), 1)
            return [strips(out, aid, s, e, w, inner_workers=inner_w) for s, e, w in jobs]

        def run(idx: int, shared):
            s, e, w = shared[idx]
            return strips(out, aid, s, e, w, inner_workers=1)

        return _in_workers(run, len(jobs), workers, jobs)

    def redraw(out: list[Piece], aid: str) -> list[Piece] | None:
        """``out`` with the area's curved pieces drawn as strips, or ``None``."""
        mine = [i for i, p in enumerate(out) if p.area_id == aid]
        curved_idx = [i for i in mine if curved(out[i])]
        made = _strip_batch(out, aid, [(out[i].start, out[i].end, out[i].warnings) for i in curved_idx])
        redrawn = dict(zip(curved_idx, made))
        if all(p is not None for p in redrawn.values()):
            return [redrawn.get(i, p) for i, p in enumerate(out)]
        have = {(out[i].start, out[i].end): out[i] for i in mine if not curved(out[i]) and out[i].bands}
        have.update({(p.start, p.end): p for p in redrawn.values() if p is not None})
        parts = list(time_partitions(start, end))
        # Group partitions by period count (fewest periods first) and draw
        # missing sub-periods in each tier in parallel.
        by_len: dict[int, list] = {}
        for partition in parts:
            by_len.setdefault(len(partition), []).append(partition)
        for k_len in sorted(by_len):
            tier = by_len[k_len]
            if workers > 1:
                missing = list(dict.fromkeys((s, e) for part in tier for s, e in part if (s, e) not in have))
                if len(missing) > 1:
                    res = _strip_batch(out, aid, [(s, e, []) for s, e in missing])
                    for se, p in zip(missing, res):
                        have[se] = p or False
            for partition in tier:
                pieces = []
                for s, e in partition:
                    piece = have.get((s, e))
                    if piece is None:
                        piece = have[(s, e)] = strips(out, aid, s, e, []) or False
                    if not piece:
                        break
                    pieces.append(piece)
                else:
                    return out[: mine[0]] + pieces + [p for i, p in enumerate(out) if i > mine[0] and i not in mine]
        return None

    def search(out: list[Piece], aid: str) -> list[Piece] | None:
        """As :func:`redraw`, with a closer look for a centre wherever that left a period with nothing."""
        at = next(i for i, p in enumerate(out) if p.area_id == aid)
        have = {(p.start, p.end): p for p in out if p.area_id == aid and p.bands and not curved(p)}
        for partition in sorted(time_partitions(start, end), key=len):
            pieces = []
            for s, e in partition:
                if (s, e) not in have:
                    have[(s, e)] = strips(out, aid, s, e, []) or strips(out, aid, s, e, [], search=True)
                if have[(s, e)] is None:
                    break
                pieces.append(have[(s, e)])
            else:
                return out[:at] + pieces + [p for p in out[at:] if p.area_id != aid]
        return None

    # The strips of one area bind those of the next: when the areas taken
    # in order leave one without a drawing, try them in other orders.
    best, best_left = list(final), len(todo) + 1
    orders = itertools.permutations(todo) if len(todo) <= 3 else [todo, todo[::-1]]
    for order in orders:
        out, left = list(final), 0
        for aid in order:
            got = redraw(out, aid)
            if got is None:
                left += 1
            else:
                out = got
        if left < best_left:
            best, best_left = out, left
        if not left:
            break
    for aid in todo:
        if any(p.area_id == aid and curved(p) for p in best):
            best = search(best, aid) or best
    return best


def _components(lab: np.ndarray) -> np.ndarray:
    """Connected-component ids (4-neighbour) of equal non-negative labels; -1 elsewhere.

    Each component's id is the smallest flat index in it. Union-find over
    the grid edges, done on whole arrays: every round links the root of
    each edge's larger end to the root of its smaller end, then compresses
    the paths by pointer jumping. A root's parent only ever gets smaller
    and comes from the same component, so the smallest index stays its
    component's root.
    """
    ny, nx = lab.shape
    if _fast is not None and lab.size > 0:
        out = np.empty((ny, nx), dtype=np.int64)
        _fast.connected_components(np.ascontiguousarray(lab, dtype=np.int64), int(ny), int(nx), out)
        return out
    idx = np.arange(lab.size).reshape(ny, nx)
    down = (lab[1:, :] == lab[:-1, :]) & (lab[1:, :] >= 0)
    right = (lab[:, 1:] == lab[:, :-1]) & (lab[:, 1:] >= 0)
    u = np.concatenate([idx[:-1, :][down], idx[:, :-1][right]])
    v = np.concatenate([idx[1:, :][down], idx[:, 1:][right]])
    parent = np.arange(lab.size)

    def compress(par: np.ndarray) -> np.ndarray:
        while True:
            nxt = par[par]
            if np.array_equal(nxt, par):
                return par
            par = nxt

    while u.size:
        ru, rv = parent[u], parent[v]
        apart = ru != rv
        if not apart.any():
            break
        u, v, ru, rv = u[apart], v[apart], ru[apart], rv[apart]
        np.minimum.at(parent, np.maximum(ru, rv), np.minimum(ru, rv))
        parent = compress(parent)
    return np.where(lab >= 0, parent.reshape(ny, nx), -1)


def _tidy_regions(grid: _AreaGrid, mid, values, hi, lo, tol, max_diff, rounds: int = 4, edges: bool = True):
    """``mid`` with stray pieces of a value folded into the value around them.

    Drawing each value where it is the best one can leave small separate
    pieces (islands, or a second piece of a band). Each piece of a value
    other than its largest is given the value of the band it borders most
    inside the area, when that value is still within the
    tolerance at every low-level sample point of the piece and within
    ``max_diff`` of every other value the piece touches. With ``edges``
    False, only pieces wholly inside the area are folded. The forecast stays
    valid; the regions become simpler. The returned field is ``mid`` with
    those points set to their new value, so contours of it give the new
    boundaries.
    """
    if len(values) < 2:
        return mid
    vals = np.ascontiguousarray(values, dtype=np.float64)
    thresholds = (vals[:-1] + vals[1:]) / 2
    lab = np.ascontiguousarray(
        np.where(grid.inside, np.searchsorted(thresholds, mid, side="left"), -1), dtype=np.int64
    )
    out = np.ascontiguousarray(mid.copy(), dtype=np.float64)
    ny, nx = lab.shape
    if _fast is not None and lab.size > 0:
        low_u8 = np.ascontiguousarray(grid.low, dtype=np.uint8)
        hi_c = np.ascontiguousarray(hi, dtype=np.float64)
        lo_c = np.ascontiguousarray(lo, dtype=np.float64)
        comp = np.empty((ny, nx), dtype=np.int64)
        for _ in range(rounds):
            _fast.connected_components(lab, int(ny), int(nx), comp)
            if not _fast.tidy_regions_step(
                lab, comp, low_u8, hi_c, lo_c, vals, out,
                int(ny), int(nx), int(vals.size), float(tol), int(max_diff), int(edges),
            ):
                break
        return out
    for _ in range(rounds):
        comp = _components(lab)
        ids, sizes = np.unique(comp[comp >= 0], return_counts=True)
        if ids.size == 0:
            break
        label_of = lab.ravel()[ids]
        keep = {}
        for cid, size, lb in zip(ids, sizes, label_of):
            if lb not in keep or size > keep[lb][1]:
                keep[lb] = (cid, size)
        changed = False
        # Pre-group flat indices by component id for O(area) bounding-box crops.
        stray = [
            (cid, lb)
            for cid, _size, lb in sorted(zip(ids, sizes, label_of), key=lambda t: t[1])
            if keep[lb][0] != cid
        ]
        if not stray:
            break
        for cid, _lb in stray:
            ys, xs = np.nonzero(comp == cid)
            if ys.size == 0:
                continue
            y0, y1 = max(int(ys.min()) - 1, 0), min(int(ys.max()) + 2, ny)
            x0, x1 = max(int(xs.min()) - 1, 0), min(int(xs.max()) + 2, nx)
            sub_comp = comp[y0:y1, x0:x1]
            sub_lab = lab[y0:y1, x0:x1]
            sel = sub_comp == cid
            ring = np.zeros_like(sel)
            ring[1:, :] |= sel[:-1, :]
            ring[:-1, :] |= sel[1:, :]
            ring[:, 1:] |= sel[:, :-1]
            ring[:, :-1] |= sel[:, 1:]
            ring &= ~sel
            if not edges and (
                (sub_lab[ring] < 0).any()
                or (y0 == 0 and sel[0, :].any())
                or (y1 == ny and sel[-1, :].any())
                or (x0 == 0 and sel[:, 0].any())
                or (x1 == nx and sel[:, -1].any())
            ):
                continue
            ring_lab = sub_lab[ring]
            nbs, counts = np.unique(ring_lab[ring_lab >= 0], return_counts=True)
            if nbs.size == 0:
                continue
            low = sel & grid.low[y0:y1, x0:x1]
            sub_hi = hi[y0:y1, x0:x1]
            sub_lo = lo[y0:y1, x0:x1]
            for nb in nbs[np.argsort(-counts)]:
                v = vals[nb]
                if low.any() and (
                    (sub_hi[low] - v).max() > tol + 1e-9 or (v - sub_lo[low]).max() > tol + 1e-9
                ):
                    continue
                if any(abs(vals[t] - v) > max_diff for t in nbs if t != nb):
                    continue
                sub_lab[sel] = nb
                out[y0:y1, x0:x1][sel] = v
                changed = True
                break
        if not changed:
            break
    return out


def _snap(grid: _AreaGrid, piece: Piece, bands, lines, points, tol, max_diff, weights=None, log=None):
    """Straight split lines through named points (or plain coordinates), if they hold.

    The isobars between the final values are tried first as the guide for
    each line (see :func:`_snap_parts`). An isobar can wander about inside
    the room the tolerance leaves it, and a line of a few corners drawn
    along it then misses; so next the guide is the middle of that room:
    the line half way between the points that need the lower value and the
    points that need the higher one (see :func:`_margin_lines`).

    Returns ``(bands, lines, labels, texts, cutters)`` or ``None``. With
    ``log`` (a list) and tracing on, a :class:`~areaqnh.trace.SnapLog` of
    each guide tried is appended to it.
    """
    contour_parts = []
    for line in lines:
        if line is not None:
            contour_parts += [g for g in getattr(line, "geoms", [line]) if g.geom_type == "LineString"]
    if not contour_parts:
        return None
    logs = log if log is not None else []
    got = _snap_parts(grid, piece, bands, contour_parts, points, tol, max_diff, weights, logs, "isobars")
    if got is not None:
        return got
    margin = _margin_lines(grid, piece, [b.value for b in bands], tol)
    if margin and margin != contour_parts:
        return _snap_parts(grid, piece, bands, margin, points, tol, max_diff, weights, logs, "middle")
    return None


def _distance_to(mask: np.ndarray, sx: float, sy: float) -> np.ndarray:
    """Distance (in degrees, scaled by ``sx``, ``sy`` per step) to the nearest ``True`` cell.

    An 8-neighbour chamfer distance, relaxed until it settles.
    """
    if _fast is not None and mask.size > 0:
        h, w = mask.shape
        out = np.empty((h, w), dtype=np.float64)
        _fast.chamfer_distance(np.ascontiguousarray(mask, dtype=np.uint8), int(h), int(w), float(sx), float(sy), out)
        return out
    d = np.where(mask, 0.0, np.inf)
    if not mask.any():
        return d
    # Only cells whose value fell in the last round can lower a neighbour,
    # so each round looks at those alone. It ends where a sweep over every
    # cell would: when no step from any cell lowers its neighbour. There is
    # one such answer (each value is the smallest sum, added up step by
    # step from a ``True`` cell, over the paths to it), so the result is
    # the same to the last bit. A border of ``-inf`` is never lowered.
    h, w = mask.shape
    pad = np.full((h + 2, w + 2), -np.inf)
    pad[1:-1, 1:-1] = d
    flat = pad.ravel()
    diag = float(np.hypot(sx, sy))
    row = w + 2
    offs = np.array([1, -1, row, -row, row + 1, row - 1, -row + 1, -row - 1])[:, None]
    weights = np.array([sx, sx, sy, sy, diag, diag, diag, diag])[:, None]
    last = np.zeros(flat.size, dtype=np.int64)
    # A ``True`` cell with no neighbour above zero lowers nothing.
    front = np.flatnonzero(flat == 0.0)
    front = front[(flat[front + offs] > 0.0).any(axis=0)]
    while front.size:
        to = (front + offs).ravel()
        new = (flat[front] + weights).ravel()
        better = new < flat[to]
        to = to[better]
        np.minimum.at(flat, to, new[better])
        # Each cell that fell, once: where it stands last in ``to``.
        n = np.arange(to.size)
        last[to] = n
        front = to[last[to] == n]
    return pad[1:-1, 1:-1].copy()


def _margin_lines(grid: _AreaGrid, piece: Piece, values, tol) -> list:
    """For each pair of consecutive values, the line half way between the
    low-level points that need the lower value and those that need the
    higher one (where the tolerance rules the other out), inside the area.
    """
    from contourpy import LineType, contour_generator

    hi, lo = grid.hi_lo(piece.start, piece.end)
    mid = (hi + lo) / 2
    sx = float(abs(grid.x[1] - grid.x[0])) * float(np.cos(np.radians(np.mean(grid.y))))
    sy = float(abs(grid.y[1] - grid.y[0]))
    low = grid.cells if not grid.no_low_ground else np.zeros_like(grid.cells)
    area = grid.area.polygon.buffer(1e-9, quad_segs=2)
    shapely.prepare(area)
    ab = area.bounds
    out = []
    for a, b in zip(values[:-1], values[1:]):
        thr = (a + b) / 2
        need_low = low & (mid < thr) & (b - lo > tol + 1e-9)
        need_high = low & (mid >= thr) & (hi - a > tol + 1e-9)
        if not need_low.any() or not need_high.any():
            continue
        g = _distance_to(need_low, sx, sy) - _distance_to(need_high, sx, sy)
        if not np.isfinite(g).all():
            continue
        gen = contour_generator(x=grid.x, y=grid.y, z=g, line_type=LineType.Separate)
        for arr in gen.lines(0.0):
            if len(arr) < 2:
                continue
            if (
                arr[:, 0].max() < ab[0]
                or arr[:, 0].min() > ab[2]
                or arr[:, 1].max() < ab[1]
                or arr[:, 1].min() > ab[3]
            ):
                continue
            clipped = shapely.LineString(arr).intersection(area)
            for part in getattr(clipped, "geoms", [clipped]):
                if part.geom_type == "LineString" and part.length > 0:
                    out.append(part)
    return out


BREAKS_RULE = "accuracy or neighbour rule"
"""In the record: why a drawing was dropped before it was scored."""


def _snap_parts(
    grid: _AreaGrid, piece: Piece, bands, contour_parts, points, tol, max_diff, weights=None,
    logs: list | None = None, guide: str = "isobars",
):
    """Straight split lines drawn from guide lines ``contour_parts``, if they hold.

    Every guide piece is redrawn as a straight line of up to three points or, for a
    closed one, a straight line that cuts it off or a circle round a point.
    The area is then cut along those lines and each part takes a final
    value (see :func:`~areaqnh.snapping.straight_piece`). A drawing is used
    only if every low-level sample point keeps a value within the
    tolerance, touching bands stay within ``max_diff`` and the message can
    describe every part of every band. Every snap radius and line shape
    that holds is scored (bands, corners, corners written as coordinates,
    split-up bands, and the mean error, bias and worst error; see
    :mod:`areaqnh.scoring`) and the lowest score is used.

    With tracing on (see :mod:`areaqnh.trace`), every drawing tried, its
    score or the rule it broke, goes in a log appended to ``logs``.
    """
    from .message import plan
    from .pointtest import UNKNOWN, PointTest
    from .snapping import (
        RING_LINE_ANGLES,
        SNAP_RADII_KM,
        SNAP_SHAPES,
        fit_circles,
        line_vertices,
        make_parts,
        straight_piece,
    )

    w = SplitWeights.parse(weights)
    hi, lo = grid.hi_lo(piece.start, piece.end)
    cells = grid.cells
    samples = grid.samples(piece.start, piece.end)
    step = float(max(np.abs(np.diff(grid.fld.lon)).min(), np.abs(np.diff(grid.fld.lat)).min()))
    min_part = 0.25 * step * step
    area = grid.area.polygon
    zone = area.buffer(step, quad_segs=4)
    area_edge = area.buffer(1e-9, quad_segs=2)
    values = [b.value for b in bands]
    polys = [b.polygon for b in bands]
    empty_polys = [shapely.Polygon() for _ in range(64)]
    radii = SNAP_RADII_KM if points is not None else (0.0,)
    has_rings = any(is_closed(p) for p in contour_parts)
    # Lines first: straight lines of up to three points (``A/B/C``), a closed isobar
    # cut off by a straight line. Only when no all-line split holds is a
    # closed isobar drawn as a circle. Splits never bend to follow the
    # isobars and are never polygons.
    tiers = [(SNAP_SHAPES, [("line", a) for a in (RING_LINE_ANGLES if has_rings else (None,))])]
    if has_rings:
        tiers.append((SNAP_SHAPES, [("circle", None), ("fitted", 5), ("fitted", 1)]))
    seen = set()
    parts_cache: dict = {}  # lines drawn before, see make_parts
    plan_cache: dict = {}
    cells_x, cells_y, cells_hi, cells_lo = grid.xx[cells], grid.yy[cells], hi[cells], lo[cells]
    with grid._lock:
        snap_static = grid._snap_static.get(zone.wkb)
        if snap_static is None:
            from .snapping import NEAR_LINE_DEG, _CellRows, _near_lines

            zb = zone.boundary
            rows_s = _CellRows(cells_x, cells_y)
            nz = _near_lines(zb, cells_x, cells_y, NEAR_LINE_DEG, rows_s)
            cmap = None
            dx_min = 0.0
            dy_min = 0.0
            if _fast is not None and rows_s.ok and cells_x.size > 0:
                ny_s, nx_s = rows_s.uy.size, rows_s.ux.size
                if ny_s * nx_s <= 2_000_000:
                    cmap_arr = np.full((ny_s, nx_s), -1, dtype=np.int64)
                    cmap_arr[rows_s._row, rows_s._col] = np.arange(cells_x.size, dtype=np.int64)
                    if nz.size:
                        cmap_arr[rows_s._row[nz], rows_s._col[nz]] = -1
                    cmap = np.ascontiguousarray(cmap_arr, dtype=np.int64)
                    dx_min = float(np.diff(rows_s.ux).min()) if nx_s > 1 else 0.0
                    dy_min = float(np.diff(rows_s.uy).min()) if ny_s > 1 else 0.0
            snap_static = grid._snap_static[zone.wkb] = {
                "zone_wkb": zone.wkb,
                "zone_boundary": zb,
                "rows": rows_s,
                "near_zone": nz,
                "cell_map": cmap,
                "dx_min": dx_min,
                "dy_min": dy_min,
            }
    face_cache: dict = {"grid_static": snap_static, "disjoint_bands": True}
    band_errors: dict = {}  # (cells of a band, value) -> ErrorStats
    band_parts: dict = {}  # band polygon -> its extra parts
    edge_cache: dict = {}  # (band polygon, value) -> the polygon and grid.beyond() for it
    samp_2d = np.ascontiguousarray(samples[:, None] if samples.ndim == 1 else samples, dtype=np.float64)

    def part_memo(p):
        """``(WKB of the line, its cutter inside the area)`` of one drawn line."""
        got = p.memo.get("written")
        if got is None:
            got = p.memo["written"] = (p.line.wkb, shapely.intersection(p.cutter, area_edge))
        return got

    log = _trace.SnapLog(guide, contour_parts) if logs is not None and _trace.active() is not None else None
    if log is not None:
        logs.append(log)
    why = [None, None, None]  # for the trace: the rule a drawing broke, its score, what it drew

    def evaluate(parts, use_values=values, beat=None):
        """``(score, result)`` for one drawing, or ``None`` when it breaks a rule.

        With ``beat`` (the best score so far), also ``None`` for a drawing
        that does not score lower than it by more than 1e-9.
        """
        why[0], why[1], why[2] = BREAKS_RULE, None, None
        use_polys = polys if len(use_values) == len(polys) else (
            polys + empty_polys[: len(use_values) - len(polys)]
        )
        out = straight_piece(
            area, zone, step, cells_x, cells_y, cells_hi, cells_lo,
            use_values, use_polys, parts, tol, max_diff, 0.0, face_cache,
        )
        if out is None:
            return None
        why[2] = out
        labels = [list(p.names) for p in out.parts]
        texts = {part_memo(p)[0]: p.text for p in out.parts}
        cutters = {part_memo(p)[0]: part_memo(p)[1] for p in out.parts}
        issued = [IssuedBand(sb.value, sb, poly) for sb, poly in zip(out.bands, out.polygons)]
        trial = Piece(
            piece.area_id, piece.start, piece.end, issued, out.lines,
            part_texts=texts, part_cutters=cutters,
        )
        clauses, unwritten = plan(trial, plan_cache)
        if unwritten:
            why[0] = "message could not describe it"
            return None  # part of a band the message could not describe
        used = {ln.wkb for c in clauses for ln in c.lines}
        if any(part_memo(p)[0] not in used for p in out.parts):
            why[0] = "message could not describe it"
            return None  # a line on the map that the message leaves out
        corners, unnamed = line_complexity(labels)
        extra = 0
        for poly in out.polygons:
            if id(poly) not in band_parts:
                band_parts[id(poly)] = (poly, extra_parts([poly], min_part))
            extra += band_parts[id(poly)][1]
        cx = Complexity(len(out.bands), corners, unnamed, extra)
        if out.band_cells is None:
            errors = piece_errors(out.values, out.cell_band, samples)
        else:
            # The same sums as piece_errors, band by band in the same order;
            # a band that holds the same cells at the same value as one met
            # before has the same sums.
            errors = ErrorStats()
            cb_arr = np.ascontiguousarray(out.cell_band, dtype=np.int64) if _fast is not None else None
            for j, (v, held) in enumerate(zip(out.values, out.band_cells)):
                stats = band_errors.get((held, v))
                if stats is None:
                    if _fast is not None and samp_2d.size > 0:
                        a_s, s_s, wst, cnt = _fast.band_error_stats(
                            float(v), cb_arr, int(j), samp_2d, int(samp_2d.shape[0]), int(samp_2d.shape[1])
                        )
                        stats = band_errors[(held, v)] = ErrorStats(a_s, s_s, wst, int(cnt)) if cnt > 0 else False
                    else:
                        sel = out.cell_band == j
                        stats = band_errors[(held, v)] = ErrorStats.of(v - samples[sel]) if sel.any() else False
                if stats:
                    errors = errors + stats
        score = Score([cx], errors).total(w)
        why[1] = score
        if beat is not None and not score < beat - 1e-9:
            why[0] = "scored no better"
            return None  # the caller would not take it: no need for the last check
        why[0] = "accuracy rule between grid points"
        if not grid.no_low_ground and out.parts:
            # Out between the sample points, along a split line? What does
            # not depend on the lines is kept for each band polygon and value.
            along = None
            along_segs = None
            for poly, v in zip(out.polygons, out.values):
                key = (id(poly), v)
                if key not in edge_cache:
                    edge_cache[key] = (poly, grid._beyond_xy(poly, v, piece.start, piece.end, tol + 1e-9))
                got = edge_cache[key][1]
                if got is not None and got[1] is None:
                    if got[0]:
                        return None
                    continue
                if got is None:
                    if along is None:
                        along = shapely.unary_union([p.cutter for p in out.parts])
                    if grid.worst(poly, v, piece.start, piece.end, along) > tol + 1e-9:
                        return None
                elif _fast is not None:
                    if along_segs is None:
                        from .snapping import _geom_segments

                        segs_list = []
                        for p in out.parts:
                            cs = p.memo.get("cutter_segs")
                            if cs is None:
                                cs = p.memo["cutter_segs"] = _geom_segments(p.cutter)
                            if cs is not None and cs[0].size:
                                segs_list.append(cs)
                        if segs_list:
                            if len(segs_list) == 1:
                                along_segs = segs_list[0]
                            else:
                                along_segs = (
                                    np.ascontiguousarray(np.concatenate([s[0] for s in segs_list]), dtype=np.float64),
                                    np.ascontiguousarray(np.concatenate([s[1] for s in segs_list]), dtype=np.float64),
                                    np.ascontiguousarray(np.concatenate([s[2] for s in segs_list]), dtype=np.float64),
                                    np.ascontiguousarray(np.concatenate([s[3] for s in segs_list]), dtype=np.float64),
                                )
                        else:
                            along_segs = False
                    if along_segs is not False:
                        ex, ey = got[1]
                        sx0, sy0, sx1, sy1 = along_segs
                        if _fast.any_point_within_segments(
                            ex, ey, int(ex.size), sx0, sy0, sx1, sy1, int(sx0.size), 1e-4
                        ):
                            return None
                else:
                    if along is None:
                        along = shapely.unary_union([p.cutter for p in out.parts])
                    if not along.is_empty and shapely.dwithin(shapely.points(got[1][0], got[1][1]), along, 1e-4).any():
                        return None
        why[0] = None
        return score, (issued, list(out.lines), labels, texts, cutters)

    # Most drawings break the tolerance, or could not score lower than one
    # already held: test them on the low-level points first, and cut the area
    # up only for the rest (see :mod:`areaqnh.pointtest`). The record needs
    # the score of every drawing that holds, so with it on only those that
    # break the tolerance are left undrawn.
    test = None

    def bound(parts, use_values):
        """What the drawing's score is not under; ``None`` when it breaks the tolerance."""
        nonlocal test
        if use_values != values:
            return UNKNOWN
        if test is None:
            test = PointTest(grid, piece.start, piece.end, zone, values, tol, w, scores=log is None)
        return test.check(parts)

    avoid_cache: dict = {}
    for shapes, modes in tiers:
        best, best_score, best_args = None, None, None
        held_back = []  # (bound, parts, values, args) of drawings not drawn yet
        for simplify_deg, max_points in shapes:
            for radius in radii:
                for ring_mode, angle in modes:
                    args = (simplify_deg, max_points, radius, ring_mode, angle)
                    fitted, use_values = None, values
                    if ring_mode == "fitted":
                        # The circles must not cross the other split lines as drawn.
                        open_parts = make_parts(
                            [p for p in contour_parts if not is_closed(p)], points, radius, zone,
                            simplify_deg, max_points, area=area, cache=parts_cache,
                        )
                        if open_parts is None:
                            continue
                        if open_parts:
                            akey = tuple(id(p) for p in open_parts)
                            avoid = avoid_cache.get(akey)
                            if avoid is None:
                                avoid = avoid_cache[akey] = shapely.unary_union(
                                    [shapely.intersection(p.noding, zone) for p in open_parts]
                                )
                        else:
                            avoid = None
                        got_fit = fit_circles(
                            contour_parts, polys, values, cells_x, cells_y,
                            cells_hi, cells_lo, tol, max_diff, area, points, radius,
                            step_nm=angle, avoid=avoid, cache=parts_cache,
                        )
                        if got_fit is None:
                            continue
                        fitted, changed = got_fit
                        n_extra = max([j + 1 for j in changed] + [len(values)]) - len(values)
                        use_values = [changed.get(j, v) for j, v in enumerate(values)] + [
                            changed[len(values) + i] for i in range(n_extra)
                        ]
                    parts = make_parts(
                        contour_parts, points, radius, zone, simplify_deg, max_points,
                        "circle" if fitted else ring_mode, None if fitted else angle, area, None, fitted,
                        parts_cache,
                    )
                    if parts is None:
                        continue
                    key = (tuple(p.text for p in parts), tuple(use_values))
                    if key in seen:
                        continue
                    seen.add(key)
                    least = bound(parts, use_values)
                    if least is None:
                        if log is not None:
                            log.add(ring_mode, parts, use_values, None, BREAKS_RULE, "drawn")
                        continue
                    if log is None:
                        held_back.append((least, parts, use_values, args))
                        continue
                    got = evaluate(parts, use_values, best_score)
                    k = log.add(ring_mode, parts, use_values, why[1], why[0], "drawn", why[2])
                    if got is not None and (best_score is None or got[0] < best_score - 1e-9):
                        best_score, best = got
                        best_args = args
                        log.chosen = k
        if held_back:
            # Draw the most promising first, until no other could score as
            # low as the lowest found. Then take them in the order they were
            # tried, as drawing every one in turn would.
            drawn, lowest = {}, math.inf
            for n in sorted(range(len(held_back)), key=lambda n: held_back[n][0]):
                least, parts, use_values, _ = held_back[n]
                if least > lowest + 1e-6:
                    break
                got = evaluate(parts, use_values, lowest + 1e-6)
                if got is not None:
                    drawn[n] = got
                    lowest = min(lowest, got[0])
            for n in sorted(drawn):
                if best_score is None or drawn[n][0] < best_score - 1e-9:
                    best_score, best = drawn[n]
                    best_args = held_back[n][3]
        if best is None:
            continue
        if points is None:
            return best
        # One radius for every corner can fail for the sake of one corner:
        # try moving each corner still written as a coordinate onto a named
        # point on its own, keeping each move that holds and scores lower.
        simplify_deg, max_points, radius, ring_mode, angle = best_args
        if ring_mode == "fitted":
            return best
        overrides: dict = {}
        for n, part in enumerate(contour_parts):
            if is_closed(part) and ring_mode == "circle":
                continue
            corners, _ = line_vertices(part, simplify_deg, max_points)
            if is_closed(part) and ring_mode == "line":
                corners = [None, None]
            for i in range(len(corners)):
                for r in SNAP_RADII_KM:
                    if r <= overrides.get((n, i), radius):
                        break
                    trial_over = {**overrides, (n, i): r}
                    parts = make_parts(
                        contour_parts, points, radius, zone, simplify_deg, max_points,
                        ring_mode, angle, area, trial_over, cache=parts_cache,
                    )
                    if parts is None:
                        continue
                    key = (tuple(p.text for p in parts), tuple(values))
                    if key in seen:
                        continue
                    seen.add(key)
                    least = bound(parts, values)
                    if least is None or (log is None and least >= best_score):
                        if log is not None:
                            log.add(ring_mode, parts, values, None, BREAKS_RULE, "corner moved")
                        continue
                    got = evaluate(parts, beat=best_score)
                    if log is not None:
                        k = log.add(ring_mode, parts, values, why[1], why[0], "corner moved", why[2])
                    if got is not None and got[0] < best_score - 1e-9:
                        best_score, best = got
                        overrides = trial_over
                        if log is not None:
                            log.chosen = k
                        break
        return best
    return None


def solve_area(
    fld: Field,
    area: Area,
    start: np.datetime64,
    end: np.datetime64,
    tol: float = TOLERANCE_HPA,
    max_diff: int = MAX_NEIGHBOUR_DIFF_HPA,
    low_level_ft: float = LOW_LEVEL_FT,
    bin_width: float = 0.1,
    tighten: float = 0,
    points=None,
    weights: SplitWeights | str | dict | None = None,
) -> list[Piece]:
    """Best pieces for one area on its own (no neighbours considered).

    With ``points`` (a :class:`~areaqnh.geometry.Gazetteer`), split lines
    are re-drawn through named points where the tolerance still holds.
    """
    grid = _AreaGrid(fld, area, low_level_ft)
    weights = SplitWeights.parse(weights)
    pieces = _band_area(grid, start, end, tol, max_diff, bin_width, tighten, weights)
    return [_finalise(grid, p, tol, max_diff, points, weights) for p in pieces]


def _overlaps(a: Piece, b: Piece) -> bool:
    return a.start < b.end and b.start < a.end


_TOUCH_BUFFER = 1e-6
_buffer_cache: dict[int, tuple[BaseGeometry, BaseGeometry, np.ndarray]] = {}


def _grown(geom: BaseGeometry) -> tuple[BaseGeometry, np.ndarray]:
    """``geom.buffer(1e-6)`` and its bounds, worked out once per geometry.

    The neighbour checks compare every pair of bands, and the same band
    polygons come back on every retry of the neighbour step, so the buffer
    is kept (keyed by the geometry object, which the entry holds on to so
    its id is not reused). :func:`solve` clears the cache when it is done.
    """
    hit = _buffer_cache.get(id(geom))
    if hit is not None and hit[0] is geom:
        return hit[1], hit[2]
    if len(_buffer_cache) > 20000:
        _buffer_cache.clear()
    grown = geom.buffer(_TOUCH_BUFFER, quad_segs=2)
    shapely.prepare(grown)
    bounds = np.asarray(grown.bounds, dtype=float)
    _buffer_cache[id(geom)] = (geom, grown, bounds)
    return grown, bounds


_touch_cache: dict[tuple[int, int], tuple[BaseGeometry, BaseGeometry, bool]] = {}
_union_cache: dict[tuple, tuple] = {}


def _touches(a: BaseGeometry, b: BaseGeometry) -> bool:
    """``shapely.intersects(a.buffer(1e-6), b)``, skipping pairs whose boxes are apart.

    The answer for a pair of geometry objects is kept (the entry holds on
    to both, so their ids are not reused): the neighbour step asks about
    the same pairs on every retry. :func:`solve` clears it when it is done.
    """
    hit = _touch_cache.get((id(a), id(b)))
    if hit is not None:
        return hit[2]
    ab = a.bounds
    bb = b.bounds
    pad = 2.0 * _TOUCH_BUFFER
    if not ab or not bb or bb[0] > ab[2] + pad or bb[2] < ab[0] - pad or bb[1] > ab[3] + pad or bb[3] < ab[1] - pad:
        return False
    grown, gb = _grown(a)
    # Disjoint bounding boxes cannot intersect: same answer, no GEOS call.
    if bb[0] > gb[2] or bb[2] < gb[0] or bb[1] > gb[3] or bb[3] < gb[1]:
        out = False
    else:
        out = bool(shapely.intersects(grown, b))
    if len(_touch_cache) > 2_000_000:
        _touch_cache.clear()
    _touch_cache[(id(a), id(b))] = (a, b, out)
    return out


def _neighbour_edges(pieces: list[Piece]):
    """Bands that must stay within the neighbour limit of each other."""
    nodes = {(pi, j): b for pi, p in enumerate(pieces) for j, b in enumerate(p.bands)}
    edges = []
    for pi, p in enumerate(pieces):
        edges += [((pi, j), (pi, j + 1)) for j in range(len(p.bands) - 1)]
    # Pairs of bands of different areas whose periods overlap, in the
    # order of the bands (piece by piece, then band by band).
    for ia, pa in enumerate(pieces):
        later = [
            (ib, pb) for ib, pb in enumerate(pieces[ia + 1:], ia + 1)
            if pb.bands and pa.area_id != pb.area_id and _overlaps(pa, pb)
        ]
        if not later:
            continue
        for ja, band_a in enumerate(pa.bands):
            ga = band_a.polygon
            if ga.is_empty:
                continue
            for ib, pb in later:
                for jb, band_b in enumerate(pb.bands):
                    gb = band_b.polygon
                    if gb.is_empty:
                        continue
                    if _touches(ga, gb):
                        edges.append(((ia, ja), (ib, jb)))
    return nodes, edges


def _bands_union(piece: Piece) -> tuple[BaseGeometry, BaseGeometry]:
    """The union of a piece's band polygons, and that union grown by 1e-6.

    Kept by the polygons' ids (the entry holds on to them): the neighbour
    step asks for the same pieces again and again.
    """
    polys = [b.polygon for b in piece.bands]
    key = tuple(id(g) for g in polys)
    hit = _union_cache.get(key)
    if hit is None:
        joined = polys[0] if len(polys) == 1 else shapely.unary_union(polys)
        hit = _union_cache[key] = (polys, joined, [])
    if not hit[2]:
        g = hit[1].buffer(1e-6, quad_segs=2)
        shapely.prepare(g)
        hit[2].append(g)
    return hit[1], hit[2][0]


def _touching_pieces(pieces: list[Piece], pi: int) -> list[int]:
    out = []
    geom = _bands_union(pieces[pi])[1]
    gb = geom.bounds
    for n, p in enumerate(pieces):
        if n != pi and _overlaps(p, pieces[pi]) and p.bands:
            # Quick bbox reject before computing unary_union on non-adjacent areas.
            if not any(
                not b.polygon.is_empty
                and not (
                    b.polygon.bounds[0] > gb[2]
                    or b.polygon.bounds[2] < gb[0]
                    or b.polygon.bounds[1] > gb[3]
                    or b.polygon.bounds[3] < gb[1]
                )
                for b in p.bands
            ):
                continue
            other = _bands_union(p)[0]
            key = ("meets", id(geom), id(other))
            hit = _union_cache.get(key)
            if hit is None:
                hit = _union_cache[key] = (geom, other, bool(shapely.intersects(geom, other)))
            if hit[2]:
                out.append(n)
    return out


def _reconcile(pieces: list[Piece], max_diff: int, extra_edges=()):
    """Set every band's value; return ``(piece index, reason)`` on a conflict."""
    nodes, edges = _neighbour_edges(pieces)
    if not nodes:
        return None
    edges = edges + [e for e in extra_edges if e[0] in nodes and e[1] in nodes]
    bounds = {k: (b.band.lower, b.band.upper) for k, b in nodes.items()}
    preferred = {k: b.band.preferred for k, b in nodes.items()}
    try:
        values = constraints.assign(bounds, preferred, edges, max_diff)
    except constraints.InfeasibleError as exc:
        return exc.node[0], str(exc)
    for (pi, j), v in values.items():
        pieces[pi].bands[j].value = int(v)
    return None


def _neighbour_breaks(pieces: list[Piece], max_diff: int) -> list[tuple[int, int, int, int]]:
    """Touching issued bands more than ``max_diff`` apart, on the final geometry.

    Returns ``(piece, band, piece, band)`` index tuples.
    """
    nodes = [(pi, j, b) for pi, p in enumerate(pieces) for j, b in enumerate(p.bands)]
    out = []
    for (pa, ja, a), (pb, jb, b) in itertools.combinations(nodes, 2):
        if abs(a.value - b.value) <= max_diff:
            continue
        if pa != pb:
            if pieces[pa].area_id == pieces[pb].area_id or not _overlaps(pieces[pa], pieces[pb]):
                continue
        if a.polygon.is_empty or b.polygon.is_empty:
            continue
        if _touches(a.polygon, b.polygon):
            out.append((pa, ja, pb, jb))
    return out


def _final_checks(grids: dict[str, _AreaGrid], pieces: list[Piece], tol: float, workers: int = 1) -> list[str]:
    """Check the issued geometry and text at the sample points.

    Sets ``checked_error`` on every band and returns conflicts.
    """
    from .message import plan

    def check_piece(i: int, shared) -> list[str]:
        with _progress.region(shared[i].area_id, "checks"):
            return check(shared[i])

    def check(p: Piece) -> list[str]:
        if not p.bands:
            return []
        local_conflicts = []
        grid = grids[p.area_id]
        along = shapely.unary_union(list(p.part_cutters.values())) if p.part_cutters else None
        for b in p.bands:
            b.checked_error = grid.worst(b.polygon, b.value, p.start, p.end, along)
            if grid.no_low_ground:
                continue  # no low-level points: nothing for the rule to hold at
            if b.checked_error > tol + 1e-6:
                local_conflicts.append(
                    f"area {p.area_id} {p.period}: {b.value} is up to "
                    f"{b.checked_error:.2f} hPa out between grid points (limit {tol:g})"
                )
        # Parts of a band that no line separates from the rest of the area
        # cannot be written; the text leaves them under the REST value.
        _, unwritten = plan(p)
        for face, value, rest in unwritten:
            err = grid.worst(face, rest, p.start, p.end)
            what = f"part of the {value} band has no boundary line to describe it"
            if err > tol + 1e-6:
                local_conflicts.append(
                    f"area {p.area_id} {p.period}: {what}, and REST {rest} "
                    f"would be up to {err:.2f} hPa out there (limit {tol:g})"
                )
            else:
                p.warnings.append(
                    f"{what}; the text gives it REST {rest} "
                    f"(worst error there {err:.2f} hPa) while the map keeps {value}"
                )
        return local_conflicts

    if workers > 1 and len(pieces) > 1:
        per = _in_workers(check_piece, len(pieces), workers, pieces)
    else:
        per = [check_piece(i, pieces) for i in range(len(pieces))]
    conflicts = []
    for c in per:
        conflicts.extend(c)
    return conflicts


def _copy_piece(piece: Piece) -> Piece:
    """A copy whose bands, lines, labels and warnings can be changed freely."""
    return dataclasses.replace(
        piece,
        bands=[dataclasses.replace(b) for b in piece.bands],
        lines=list(piece.lines),
        warnings=list(piece.warnings),
        line_labels=None if piece.line_labels is None else [list(n) for n in piece.line_labels],
    )


def _finalise_cached(cache, grid, piece, tol, max_diff, points, weights, fold="edges") -> Piece:
    """:func:`_finalise`, reusing an earlier result for the same inputs.

    Apart from the fixed solve settings, the redrawn piece depends only on
    the area, the period, the set of final values and the piece's warnings
    (a high-ground split keeps its geometry and is cheap, so it is not
    cached). The neighbour step re-finalises every piece on each retry while
    usually changing only one area, so most redraws repeat. A copy is
    returned, as the final checks set errors and add warnings in place.
    """
    if cache is None or piece.high_ground_split or not piece.bands:
        with _progress.region(piece.area_id, "lines"):
            return _finalise(grid, piece, tol, max_diff, points, weights, fold)
    key = _finalise_key(piece, fold)
    if key not in cache:
        with _progress.region(piece.area_id, "lines"):
            cache[key] = _finalise(grid, piece, tol, max_diff, points, weights, fold)
    return _copy_piece(cache[key])


def _finalise_key(piece: Piece, fold: str = "edges") -> tuple:
    return (
        piece.area_id,
        piece.start,
        piece.end,
        tuple(sorted({int(b.value) for b in piece.bands})),
        tuple(piece.warnings),
        fold,
    )


def _can_fork() -> bool:
    return True


def _in_workers(job, n_jobs: int, workers: int, shared: tuple) -> list:
    """``[job(i) for i in range(n_jobs)]`` run across threads (GIL-free C/GEOS/NumPy).

    Thread pools have zero fork or pickle overhead, preserve ``contextvars``
    (so tracing works identically), and are safe inside a threaded web server.
    """
    n_threads = min(workers, n_jobs)
    if n_threads <= 1:
        return [job(i, shared) for i in range(n_jobs)]
    ctx = contextvars.copy_context()

    def run(i: int):
        return ctx.copy().run(job, i, shared)

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as pool:
        return list(pool.map(run, range(n_jobs)))


def _finalise_job(i: int, shared: tuple) -> Piece:
    grids, jobs, tol, max_diff, points, weights = shared
    piece, fold = jobs[i]
    with _progress.region(piece.area_id, "lines"):
        return _finalise(grids[piece.area_id], piece, tol, max_diff, points, weights, fold)


def _band_area_job(i: int, shared: tuple):
    grids, aids, start, end, tol, max_diff, bin_width, weights = shared
    solved: dict = {}
    with _progress.region(aids[i], "values"):
        pieces = _band_area(grids[aids[i]], start, end, tol, max_diff, bin_width, 0, weights, False, solved)
    return pieces, solved


def _grid_job(i: int, shared: tuple) -> tuple[str, _AreaGrid]:
    fld, areas, low_level_ft, refine_factor = shared
    a = areas[i]
    return a.id, _AreaGrid(fld, a, low_level_ft, refine_factor)


def _finalise_threadsafe() -> bool:
    """True when core drawing/scoring callables have not been monkeypatched."""
    from . import pointtest, snapping

    return (
        snapping.straight_piece.__module__ == snapping.__name__
        and Score.total.__module__ == Score.__module__
        and pointtest.PointTest.check.__module__ == pointtest.__name__
    )


def _finalise_all(grids, pieces, tol, max_diff, points, weights, cache=None, workers: int = 1) -> list[Piece]:
    """Final geometry for every piece, folding stray band pieces where it is safe.

    Folding a piece at an area's edge into another value can make bands
    touch across the edge that break the neighbour rule. Pieces in such a
    clash are redrawn folding only pieces inside the area, then not folding
    at all, before the clash is left to the neighbour step. ``cache`` (a
    dict kept for one :func:`solve`) lets repeated redraws be reused.

    With ``workers`` above 1 the pieces not yet drawn that have a split are
    drawn first across worker threads; the rest of the step then finds
    them drawn. Each piece is drawn from its own area's grid alone, so the
    drawings are the ones this thread would make.
    """
    parallel = workers > 1 and _finalise_threadsafe()
    drawn = cache if cache is not None or not parallel else {}

    def draw_first(wanted: list[Piece], fold: str) -> None:
        """Draw the pieces of ``wanted`` not yet drawn, in the workers."""
        jobs = {}
        for p in wanted:
            if p.high_ground_split or len({int(b.value) for b in p.bands}) < 2:
                continue
            key = _finalise_key(p, fold)
            if key not in drawn:
                jobs.setdefault(key, (p, fold))
        if len(jobs) > 1:
            items = list(jobs.items())
            made = _in_workers(
                _finalise_job, len(items), workers,
                (grids, [v for _, v in items], tol, max_diff, points, weights),
            )
            drawn.update(zip((k for k, _ in items), made))

    if parallel:
        draw_first(pieces, "edges")
    final = [
        _finalise_cached(drawn, grids[p.area_id], p, tol, max_diff, points, weights) for p in pieces
    ]
    for fold in ("interior", "none"):
        breaks = _neighbour_breaks(final, max_diff)
        if not breaks:
            break
        again = {i for pa, _, pb, _ in breaks for i in (pa, pb)}
        if parallel:
            draw_first([pieces[i] for i in again], fold)
        for i in again:
            p = pieces[i]
            final[i] = _finalise_cached(
                drawn, grids[p.area_id], p, tol, max_diff, points, weights, fold
            )
    return final


def solve(
    fld: Field,
    areas: list[Area],
    window_start: np.datetime64,
    hours: int = WINDOW_HOURS,
    tol: float = TOLERANCE_HPA,
    max_diff: int = MAX_NEIGHBOUR_DIFF_HPA,
    low_level_ft: float = LOW_LEVEL_FT,
    bin_width: float = 0.1,
    refine_factor: int = REFINE,
    points=None,
    weights: SplitWeights | str | dict | None = None,
    workers: int | None = None,
    coarse: int | None = None,
) -> Solution:
    """Solve every area for one validity window and reconcile neighbours.

    See :func:`_solve`.

    ``coarse`` (default 0, or the environment variable ``AREAQNH_COARSE``)
    set to a refine factor below ``refine_factor`` solves on that coarser
    grid of sample points first, which is faster but can give a different
    forecast. The answer is then checked at every sample point of the full
    grid (see :func:`_full_grid_check`); if any band is out there, the
    window is solved again on the full grid. Off by default. The buffered band outlines kept by :func:`_grown`
    are dropped when the solve ends, whether it succeeds or raises.

    ``workers`` above 1 bands the areas and draws the pieces across that many
    worker threads (see :func:`_finalise_all`); the answer is the same.
    Defaults to ``AREAQNH_WORKERS`` if set, otherwise up to 8 CPU threads.
    """
    if workers is None:
        env_w = os.environ.get("AREAQNH_WORKERS")
        workers = int(env_w) if env_w else min(os.cpu_count() or 1, 8)
    if coarse is None:
        coarse = int(os.environ.get("AREAQNH_COARSE", "0") or 0)
    try:
        if 0 < coarse < refine_factor:
            first = _solve(
                fld, areas, window_start, hours, tol, max_diff, low_level_ft, bin_width,
                coarse, points, weights, max(int(workers), 1),
            )
            checked = _full_grid_check(fld, areas, first, tol, low_level_ft, refine_factor)
            COARSE_LAST["fell_back"] = checked is None
            if checked is not None:
                return checked
            _progress.emit("note", text="The coarse grid's answer was out on the full grid, so solving again on that.")
            t = _trace.active()
            if t is not None:
                # The full-grid solve below starts its record afresh.
                t.events.clear()
                t.areas.clear()
            _buffer_cache.clear()
            _touch_cache.clear()
            _union_cache.clear()
        return _solve(
            fld, areas, window_start, hours, tol, max_diff, low_level_ft, bin_width,
            refine_factor, points, weights, max(int(workers), 1),
        )
    finally:
        _buffer_cache.clear()
        _touch_cache.clear()
        _union_cache.clear()


COARSE_LAST: dict = {}  # whether the last coarse solve fell back to the full grid


def _full_grid_check(
    fld: Field, areas: list[Area], sol: Solution, tol: float, low_level_ft: float, refine_factor: int,
) -> Solution | None:
    """``sol`` (solved on a coarser grid) checked at every full-grid sample point.

    Each issued band is checked as :func:`_final_checks` checks it, on the
    grid of ``refine_factor``: every low-level point inside it, and out
    between the points along its split lines. So is each part of a band
    the text leaves under the REST value. Returns a copy of ``sol`` with
    the full-grid errors, or ``None`` when any of them is over ``tol``
    where the coarse grid found it within: the window must then be solved
    on the full grid.
    """
    from .message import plan

    by_id = {a.id: a for a in areas}
    grids: dict[str, _AreaGrid] = {}
    pieces = []
    for p in sol.pieces:
        q = _copy_piece(p)
        pieces.append(q)
        if not q.bands:
            continue
        if q.area_id not in grids:
            grids[q.area_id] = _AreaGrid(fld, by_id[q.area_id], low_level_ft, refine_factor)
        grid = grids[q.area_id]
        along = shapely.unary_union(list(q.part_cutters.values())) if q.part_cutters else None
        for b in q.bands:
            was_over = b.checked_error is not None and b.checked_error > tol + 1e-6
            b.checked_error = grid.worst(b.polygon, b.value, q.start, q.end, along)
            if not grid.no_low_ground and b.checked_error > tol + 1e-6 and not was_over:
                return None
        if grid.no_low_ground:
            continue
        for face, _value, rest in plan(q)[1]:
            if grid.worst(face, rest, q.start, q.end) > tol + 1e-6:
                return None
    return Solution(sol.window_start, sol.window_end, pieces, list(sol.conflicts))


def _clash_text(pieces: list[Piece], message: str) -> str:
    """A neighbour clash in words: each ``(piece, band)`` node named by its area and values."""
    import re

    def name(m):
        pi, j = int(m.group(1)), int(m.group(2))
        if pi >= len(pieces) or j >= len(pieces[pi].bands):
            return m.group(0)
        p, b = pieces[pi], pieces[pi].bands[j].band
        accepts = f"{b.lower}" if b.lower == b.upper else f"{b.lower}-{b.upper}"
        return f"area {p.area_id}'s band that accepts {accepts}"

    text = re.sub(r"\((\d+), (\d+)\)", name, message)
    return text.replace("cannot be within", "can't be within")


def _note(area: str, kind: str, text: str) -> None:
    """Write one step of the neighbour work in the trace, if one is on, and report it."""
    # The part after the colon says which bands clashed: too long to read as it goes by.
    _progress.emit("note", id=area, text=f"Area {area}: {text.split(': ')[0]}.")
    t = _trace.active()
    if t is not None:
        t.event(area, kind, text)


def _solve(
    fld: Field,
    areas: list[Area],
    window_start: np.datetime64,
    hours: int = WINDOW_HOURS,
    tol: float = TOLERANCE_HPA,
    max_diff: int = MAX_NEIGHBOUR_DIFF_HPA,
    low_level_ft: float = LOW_LEVEL_FT,
    bin_width: float = 0.1,
    refine_factor: int = REFINE,
    points=None,
    weights: SplitWeights | str | dict | None = None,
    workers: int = 1,
) -> Solution:
    """Solve every area for one validity window and reconcile neighbours.

    Each area is banded on its own, then touching bands are reconciled.
    When the neighbour rule can't be met, the area at the conflict is
    re-banded more finely (``TIGHTEN_STEP`` stricter each time, up to ``tol - 1``),
    which gives its bands more room, and the reconciliation is retried. A
    stricter level that leaves the area with no forecast is never used.

    Once the values are final the band boundaries are redrawn from them
    (see :func:`_finalise`). If the redrawn bands touch across areas in a
    way the provisional ones did not and break the neighbour rule, that
    pair is added to the constraints and the values are reconciled again.
    Last, every issued band is checked at the sample points it covers.
    """
    start, end = window_for(window_start, hours)
    weights = SplitWeights.parse(weights)
    tighten = {a.id: 0 for a in areas}
    _progress.stage("values")
    if workers > 1 and len(areas) > 1:
        grids = dict(_in_workers(_grid_job, len(areas), workers, (fld, areas, low_level_ft, refine_factor)))
    else:
        grids = {a.id: _AreaGrid(fld, a, low_level_ft, refine_factor) for a in areas}
    cache: dict[tuple[str, float, bool], list[Piece]] = {}
    drawn: dict[tuple, Piece] = {}  # finalised pieces, see _finalise_cached

    split_high = {a.id: False for a in areas}

    periods: dict[tuple[str, float], dict] = {}

    def banded(aid: str, level: float, split: bool = False) -> list[Piece]:
        key = (aid, level, split)
        if key not in cache:
            with _progress.region(aid, "values"):
                cache[key] = _band_area(
                    grids[aid], start, end, tol, max_diff, bin_width, level, weights, split,
                    periods.setdefault((aid, level), {}),
                )
        return cache[key]

    if workers > 1 and len(areas) > 1:
        # Every area is banded at the plain tolerance first, whatever
        # happens next: do those in the workers.
        aids = [a.id for a in areas]
        made = _in_workers(
            _band_area_job, len(aids), workers,
            (grids, aids, start, end, tol, max_diff, bin_width, weights),
        )
        for aid, (pieces_, solved) in zip(aids, made):
            cache[(aid, 0, False)] = pieces_
            periods[(aid, 0)] = solved

    def area_pieces(aid: str) -> list[Piece]:
        return [
            dataclasses.replace(p, bands=[dataclasses.replace(b) for b in p.bands])
            for p in banded(aid, tighten[aid], split_high[aid])
        ]

    def can_split(aid: str) -> bool:
        """True when splitting off the area's high ground changes its banding."""
        if split_high[aid]:
            return False
        return any(p.high_ground_split for p in banded(aid, tighten[aid], True))

    max_tighten = max(0.0, float(tol) - 1.0)
    stuck: set[str] = set()

    def can_tighten(aid: str) -> bool:
        """True when one more level still gives every piece of the area a forecast."""
        if aid in stuck or tighten[aid] + TIGHTEN_STEP > max_tighten + 1e-9:
            return False
        if all(p.bands for p in banded(aid, tighten[aid] + TIGHTEN_STEP)):
            return True
        # A fast-changing area can become infeasible under a stricter
        # tolerance. Keep its last good level.
        stuck.add(aid)
        return False

    # Pairs of provisional bands found touching only once the final
    # boundaries were drawn, keyed by (area, period start, band index).
    extra: set[tuple] = set()

    def reconcile_all():
        pieces: list[Piece] = []
        for area in areas:
            pieces.extend(area_pieces(area.id))
        index = {(p.area_id, p.start): pi for pi, p in enumerate(pieces)}
        edges = [
            ((index[a[:2]], a[2]), (index[b[:2]], b[2]))
            for a, b in extra
            if a[:2] in index and b[:2] in index
        ]
        return pieces, _reconcile(pieces, max_diff, edges)

    conflicts: list[str] = []
    final: list[Piece] = []
    _progress.stage("lines")
    for _ in range((int(4 / TIGHTEN_STEP) + 1) * len(areas) + 8):
        pieces, conflict = reconcile_all()
        if conflict is not None:
            pi, message = conflict
            culprit = pieces[pi].area_id
            candidates = [culprit] + [
                pieces[n].area_id
                for n in _touching_pieces(pieces, pi)
                if pieces[n].area_id != culprit
            ]
            # Splitting off an area's high ground adds one band, where
            # tightening re-bands the whole area, so try every split first.
            for aid in candidates:
                if can_split(aid):
                    split_high[aid] = True
                    extra = {e for e in extra if aid not in (e[0][0], e[1][0])}
                    _note(aid, "high ground",
                          f"split off its high ground to meet the neighbour rule: {_clash_text(pieces, message)}")
                    break
            else:
                aid = None
            if aid is not None:
                continue
            for aid in candidates:
                if can_tighten(aid):
                    tighten[aid] += TIGHTEN_STEP
                    # Band indices change with the banding.
                    extra = {e for e in extra if aid not in (e[0][0], e[1][0])}
                    _note(aid, "tighten", f"banded {tighten[aid]:g} hPa stricter to meet the neighbour rule: "
                          f"{_clash_text(pieces, message)}")
                    break
            else:
                _note(culprit, "conflict", f"neighbour rule could not be met: {_clash_text(pieces, message)}")
                conflicts = [
                    f"area {culprit} {pieces[pi].period}: neighbour rule cannot be met ({message})"
                ]
                final = _finalise_all(grids, pieces, tol, max_diff, points, weights, drawn, workers)
                break
            continue


        final = _finalise_all(grids, pieces, tol, max_diff, points, weights, drawn, workers)
        breaks = _neighbour_breaks(final, max_diff)
        if not breaks:
            break
        # Link the provisional bands behind each clashing pair and retry.
        added = False
        for pa, ja, pb, jb in breaks:
            va, vb = final[pa].bands[ja].value, final[pb].bands[jb].value
            for a_j, a in enumerate(pieces[pa].bands):
                for b_j, b in enumerate(pieces[pb].bands):
                    if a.value == va and b.value == vb:
                        edge = (
                            (pieces[pa].area_id, pieces[pa].start, a_j),
                            (pieces[pb].area_id, pieces[pb].start, b_j),
                        )
                        if edge not in extra:
                            extra.add(edge)
                            added = True
                            _note(pieces[pa].area_id, "redrawn edge",
                                  f"its {va} band met area {pieces[pb].area_id}'s {vb} once the lines were drawn; "
                                  "held to the neighbour rule and solved again")
        if not added:
            conflicts = [
                f"area {final[pa].area_id} {final[pa].period} ({final[pa].bands[ja].value}) touches "
                f"area {final[pb].area_id} {final[pb].period} ({final[pb].bands[jb].value}): "
                f"more than {max_diff} hPa apart"
                for pa, ja, pb, jb in breaks
            ]
            break
    else:  # pragma: no cover - the loop always breaks
        conflicts = ["neighbour rule could not be reconciled"]

    if not conflicts:
        # Each clash tightened one area a step at a time, and a step taken
        # early may no longer be needed once others were taken. Relax every
        # tightened area to the loosest level at which the whole solution
        # still holds, so no area is split more finely than the clashes need.
        for aid in sorted((a for a in tighten if tighten[a] > 0), key=lambda a: -tighten[a]):
            kept_level, kept_extra = tighten[aid], extra
            extra = {e for e in extra if aid not in (e[0][0], e[1][0])}
            level = 0.0
            while level < kept_level - 1e-9:
                tighten[aid] = level
                pieces, conflict = reconcile_all()
                if conflict is None:
                    trial = _finalise_all(grids, pieces, tol, max_diff, points, weights, drawn, workers)
                    if not _neighbour_breaks(trial, max_diff):
                        final = trial
                        _note(aid, "relax",
                              f"stepped back to {level:g} hPa stricter (from {kept_level:g}): still meets every rule")
                        break
                level += TIGHTEN_STEP
            else:
                tighten[aid], extra = kept_level, kept_extra
        # Likewise drop a high-ground split that is no longer needed.
        for aid in [a for a in split_high if split_high[a]]:
            kept_extra = extra
            extra = {e for e in extra if aid not in (e[0][0], e[1][0])}
            split_high[aid] = False
            pieces, conflict = reconcile_all()
            if conflict is None:
                trial = _finalise_all(grids, pieces, tol, max_diff, points, weights, drawn, workers)
                if not _neighbour_breaks(trial, max_diff):
                    final = trial
                    _note(aid, "relax", "high ground split no longer needed: dropped")
                    continue
            split_high[aid], extra = True, kept_extra

        # A split that could only be drawn along the isobars: band the area
        # more strictly (narrower bands leave the values room to spare), so
        # that a straight line can be drawn, while the whole solution holds.
        def curved(pieces) -> int:
            return sum(CURVED_SPLIT in p.warnings for p in pieces)

        for aid in sorted({p.area_id for p in final if CURVED_SPLIT in p.warnings}):
            kept_level, kept_extra = tighten[aid], extra
            before = curved(final)
            while can_tighten(aid):
                tighten[aid] += TIGHTEN_STEP
                extra = {e for e in extra if aid not in (e[0][0], e[1][0])}
                pieces, conflict = reconcile_all()
                if conflict is not None:
                    continue
                trial = _finalise_all(grids, pieces, tol, max_diff, points, weights, drawn, workers)
                if _neighbour_breaks(trial, max_diff) or curved(trial) >= before:
                    continue
                final = trial
                _note(aid, "tighten", f"banded {tighten[aid]:g} hPa stricter so a straight split could be drawn")
                break
            else:
                tighten[aid], extra = kept_level, kept_extra

    if conflicts:
        # The values were left unreconciled: say where they clash.
        conflicts += [
            f"area {final[pa].area_id} {final[pa].period} ({final[pa].bands[ja].value}) touches "
            f"area {final[pb].area_id} {final[pb].period} ({final[pb].bands[jb].value}): "
            f"more than {max_diff} hPa apart"
            for pa, ja, pb, jb in _neighbour_breaks(final, max_diff)
        ]
        conflicts = list(dict.fromkeys(conflicts))
    # A split that could only be drawn along the isobars is not a valid
    # forecast shape. Draw the area again as strips between parallel lines,
    # or between circles round the low (see :mod:`areaqnh.strips`).
    redrawn = _strip_curved(grids, final, start, end, tol, max_diff, points, workers)
    if redrawn is not final:
        for aid in dict.fromkeys(p.area_id for p in redrawn if STRIP_SPLIT in p.warnings):
            _note(aid, "strips", "no straight split held, so it was drawn as strips between parallel lines or circles")
        final = redrawn
        # The strips were held to the neighbour rule as they were drawn;
        # check the whole solution once more all the same.
        conflicts += [
            f"area {final[pa].area_id} {final[pa].period} ({final[pa].bands[ja].value}) touches "
            f"area {final[pb].area_id} {final[pb].period} ({final[pb].bands[jb].value}): "
            f"more than {max_diff} hPa apart"
            for pa, ja, pb, jb in _neighbour_breaks(final, max_diff)
            if STRIP_SPLIT in final[pa].warnings or STRIP_SPLIT in final[pb].warnings
        ]
        conflicts = list(dict.fromkeys(conflicts))
    _progress.stage("checks")
    conflicts += _final_checks(grids, final, tol, workers)
    # A piece still drawn along the isobars gets no forecast and is
    # reported, like a neighbour clash, for a forecaster to set by hand.
    final = [
        dataclasses.replace(
            p, bands=[], lines=[], line_labels=None, part_texts={}, part_cutters={},
            warnings=[w for w in p.warnings if w != CURVED_SPLIT] + [NO_STRAIGHT_SPLIT],
        )
        if CURVED_SPLIT in p.warnings else p
        for p in final
    ]
    for p in final:
        if not p.bands:
            conflicts.append(f"area {p.area_id} {p.period}: {'; '.join(p.warnings)}")
    t = _trace.active()
    if t is not None:
        for a in areas:
            provisional = cache.get((a.id, tighten[a.id], False)) or []
            t.areas[a.id] = {
                "tighten": float(tighten[a.id]),
                "split_high": bool(split_high[a.id]),
                "time_splits": (provisional[0].trace or {}).get("time_splits") if provisional else None,
            }
    return Solution(start, end, final, conflicts)
