"""Area QNH solver: areas x 3-hour windows -> issued whole-hPa values."""

from __future__ import annotations

import dataclasses
import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import MultiLineString, mapping, shape
from shapely.geometry.base import BaseGeometry

from . import constraints
from .bands import (
    MAX_NEIGHBOUR_DIFF_HPA,
    TOLERANCE_HPA,
    Band,
    feasible_interval,
    preferred_value,
    solve_bands,
)
from .geometry import band_polygons, boundary_lines, refine, refine_axis

LOW_LEVEL_FT = 1000.0
WINDOW_HOURS = 3
TIGHTEN_STEP = 1.0
"""hPa by which the neighbour retry makes an area's banding stricter each time."""

REFINE = 4
"""Sample points per grid step in each direction. The field is taken as
bilinear between grid nodes and sampled this finely for the banding, the
band boundaries and the final check."""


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
        self.x = refine_axis(fld.lon[self.xs], factor)
        self.y = refine_axis(fld.lat[self.ys], factor)
        self.xx, self.yy = np.meshgrid(self.x, self.y)
        self.low = refine(fld.elev_ft[self.ys, self.xs], factor) < low_level_ft
        grown = area.polygon.buffer(0.5 * max(dx, dy) + 1e-9)
        inside = shapely.contains_xy(grown, self.xx, self.yy)
        self.cells = self.low & inside
        self.no_low_ground = not self.cells.any()
        if self.no_low_ground:
            # No ground below the limit: the accuracy rule has no points to
            # hold at, but the area still needs a value. Use every point.
            self.low = np.ones_like(self.low)
            self.cells = inside
        self.factor = factor
        self._periods: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

    def hi_lo(self, start, end) -> tuple[np.ndarray, np.ndarray]:
        """Refined highest and lowest QNH over ``[start, end]``."""
        key = (start, end)
        if key not in self._periods:
            q = self.fld.qnh[self.fld.period_slice(start, end)][:, self.ys, self.xs]
            self._periods[key] = (
                refine(q.max(axis=0), self.factor),
                refine(q.min(axis=0), self.factor),
            )
        return self._periods[key]

    def worst(self, polygon: BaseGeometry, value: float, start, end) -> float:
        """Worst error of ``value`` over the low-level points inside ``polygon``."""
        if polygon.is_empty:
            return 0.0
        minx, miny, maxx, maxy = polygon.bounds
        xs = np.nonzero((self.x >= minx) & (self.x <= maxx))[0]
        ys = np.nonzero((self.y >= miny) & (self.y <= maxy))[0]
        if xs.size == 0 or ys.size == 0:
            return 0.0
        sl = np.ix_(ys, xs)
        inside = self.low[sl] & shapely.contains_xy(polygon, self.xx[sl], self.yy[sl])
        if not inside.any():
            return 0.0
        hi, lo = self.hi_lo(start, end)
        return float(np.maximum(hi[sl][inside] - value, value - lo[sl][inside]).max())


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


def _solve_period(grid: _AreaGrid, start, end, tol, max_diff, bin_width, tighten=0):
    hi, lo = grid.hi_lo(start, end)
    # ``tighten`` > 0 bands to a stricter tolerance, which gives narrower
    # bands that each accept more values under the real tolerance. The
    # neighbour step uses that slack when areas would otherwise clash.
    bands = solve_bands(hi[grid.cells], lo[grid.cells], tol - tighten, max_diff, bin_width)
    if bands is None:
        return None
    if tighten:
        bands = [_widen(b, tol) for b in bands]
    return _PeriodResult(start, end, bands, (hi + lo) / 2)


def _band_area(
    grid: _AreaGrid,
    start: np.datetime64,
    end: np.datetime64,
    tol: float,
    max_diff: int,
    bin_width: float,
    tighten: float = 0,
) -> list[Piece]:
    """Banding for one area, before the values are final.

    Every hourly split of the window is tried. The preference is: fewest
    message pieces (the sum of bands over the periods), then fewest
    periods, then smallest worst-case error. The polygons returned here are
    provisional (cut where the banding cut the sorted cells); they only say
    which bands touch, so that neighbours can be reconciled. The issued
    geometry comes from :func:`_finalise`.
    """
    area = grid.area
    if not grid.cells.any():
        return [Piece(area.id, start, end, [], [], ["no grid points in this area"])]

    solved: dict[tuple, _PeriodResult | None] = {}

    def period(s, e):
        if (s, e) not in solved:
            solved[(s, e)] = _solve_period(grid, s, e, tol, max_diff, bin_width, tighten)
        return solved[(s, e)]

    best = None
    best_key = None
    for partition in time_partitions(start, end):
        n = len(partition)
        # n periods need at least n pieces, so this split cannot win.
        if best_key is not None and (n, n) > best_key[:2]:
            continue
        results = [period(s, e) for s, e in partition]
        if any(r is None for r in results):
            continue
        key = _plan_key(results)
        if best_key is None or key < best_key:
            best, best_key = results, key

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
    for r in best:
        thresholds = [
            (lo_band.m_max + hi_band.m_min) / 2
            for lo_band, hi_band in zip(r.bands[:-1], r.bands[1:])
        ]
        polys = band_polygons(grid.x, grid.y, r.mid, thresholds, area.polygon)
        issued = [IssuedBand(b.value, b, poly) for b, poly in zip(r.bands, polys)]
        warnings = []
        if grid.no_low_ground:
            warnings.append(
                "no ground below 1,000 ft: the value suits the whole area, "
                "though the accuracy rule has no low-level points here"
            )
        pieces.append(Piece(area.id, r.start, r.end, issued, [], warnings))
    return pieces


def _plan_key(results: list[_PeriodResult]) -> tuple[int, int, float]:
    """Sort key of a time split: (message pieces, periods, worst error)."""
    n_pieces = sum(len(r.bands) for r in results)
    err = max(b.error() for r in results for b in r.bands)
    return n_pieces, len(results), err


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
    grid: _AreaGrid, piece: Piece, tol: float, max_diff: int = MAX_NEIGHBOUR_DIFF_HPA, points=None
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
    area = grid.area
    values = sorted({int(b.value) for b in piece.bands})
    hi, lo = grid.hi_lo(piece.start, piece.end)
    mid = (hi + lo) / 2
    thresholds = [(a + b) / 2 for a, b in zip(values[:-1], values[1:])]
    polys = band_polygons(grid.x, grid.y, mid, thresholds, area.polygon)
    cell_hi, cell_lo = hi[grid.cells], lo[grid.cells]
    which = np.searchsorted(np.asarray(thresholds), (cell_hi + cell_lo) / 2, side="left")

    bands = []
    for j, (value, poly) in enumerate(zip(values, polys)):
        if poly.is_empty or poly.area <= 1e-9:
            continue
        cells = which == j
        bands.append(IssuedBand(value, _band_stats(value, cell_hi[cells], cell_lo[cells], tol), poly))

    lines: list[BaseGeometry | None] = []
    for a, b in zip(bands[:-1], bands[1:]):
        parts = boundary_lines(grid.x, grid.y, mid, (a.value + b.value) / 2, area.polygon)
        if not parts:
            lines.append(None)
        else:
            lines.append(parts[0] if len(parts) == 1 else MultiLineString(parts))
    warnings = list(piece.warnings)
    labels = None
    if len(bands) > 1:
        snapped = _snap(grid, piece, bands, lines, points, tol, max_diff)
        if snapped is not None:
            bands, lines, labels = snapped
        else:
            warnings.append("split lines kept as isobars: no simplified line met the tolerance")
    return Piece(piece.area_id, piece.start, piece.end, bands, lines, warnings, labels)


def _snap(grid: _AreaGrid, piece: Piece, bands, lines, points, tol, max_diff):
    """Split lines through named points (or plain coordinates), if they hold.

    Runs on the final values: a snapped line is used only if every band
    still accepts its final value at all its low-level sample points.
    Lines with several separate parts are left as isobars.
    """
    from .snapping import SNAP_RADII_KM, snap_piece

    if any(line is None or line.geom_type != "LineString" for line in lines):
        return None
    hi, lo = grid.hi_lo(piece.start, piece.end)
    cells = grid.cells
    step = float(max(np.abs(np.diff(grid.fld.lon)).min(), np.abs(np.diff(grid.fld.lat)).min()))
    radii = SNAP_RADII_KM if points is not None else (0.0,)
    for radius in radii:
        out = snap_piece(
            grid.area.polygon, step, grid.xx[cells], grid.yy[cells], hi[cells], lo[cells],
            [b.polygon for b in bands], lines, points, radius, tol, max_diff,
        )
        if out is None:
            continue
        if not all(sb.lower <= b.value <= sb.upper for sb, b in zip(out.bands, bands)):
            continue
        issued = [
            IssuedBand(b.value, dataclasses.replace(sb, value=b.value), poly)
            for b, sb, poly in zip(bands, out.bands, out.polygons)
        ]
        return issued, list(out.lines), out.labels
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
) -> list[Piece]:
    """Best pieces for one area on its own (no neighbours considered).

    With ``points`` (a :class:`~areaqnh.geometry.Gazetteer`), split lines
    are re-drawn through named points where the tolerance still holds.
    """
    grid = _AreaGrid(fld, area, low_level_ft)
    pieces = _band_area(grid, start, end, tol, max_diff, bin_width, tighten)
    return [_finalise(grid, p, tol, max_diff, points) for p in pieces]


def _overlaps(a: Piece, b: Piece) -> bool:
    return a.start < b.end and b.start < a.end


def _neighbour_edges(pieces: list[Piece]):
    """Bands that must stay within the neighbour limit of each other."""
    nodes = {(pi, j): b for pi, p in enumerate(pieces) for j, b in enumerate(p.bands)}
    edges = []
    for pi, p in enumerate(pieces):
        edges += [((pi, j), (pi, j + 1)) for j in range(len(p.bands) - 1)]
    for a, b in itertools.combinations(list(nodes), 2):
        if a[0] == b[0]:
            continue
        pa, pb = pieces[a[0]], pieces[b[0]]
        if pa.area_id == pb.area_id or not _overlaps(pa, pb):
            continue
        ga, gb = nodes[a].polygon, nodes[b].polygon
        if ga.is_empty or gb.is_empty:
            continue
        if shapely.intersects(ga.buffer(1e-6), gb):
            edges.append((a, b))
    return nodes, edges


def _touching_pieces(pieces: list[Piece], pi: int) -> list[int]:
    out = []
    geom = shapely.unary_union([b.polygon for b in pieces[pi].bands]).buffer(1e-6)
    for n, p in enumerate(pieces):
        if n != pi and _overlaps(p, pieces[pi]) and p.bands:
            if shapely.intersects(geom, shapely.unary_union([b.polygon for b in p.bands])):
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
        if shapely.intersects(a.polygon.buffer(1e-6), b.polygon):
            out.append((pa, ja, pb, jb))
    return out


def _final_checks(grids: dict[str, _AreaGrid], pieces: list[Piece], tol: float) -> list[str]:
    """Check the issued geometry and text at the sample points.

    Sets ``checked_error`` on every band and returns conflicts.
    """
    from .message import plan

    conflicts = []
    for p in pieces:
        if not p.bands:
            continue
        grid = grids[p.area_id]
        for b in p.bands:
            b.checked_error = grid.worst(b.polygon, b.value, p.start, p.end)
            if b.checked_error > tol + 1e-6:
                conflicts.append(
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
                conflicts.append(
                    f"area {p.area_id} {p.period}: {what}, and REST {rest} "
                    f"would be up to {err:.2f} hPa out there (limit {tol:g})"
                )
            else:
                p.warnings.append(
                    f"{what}; the text gives it REST {rest} "
                    f"(worst error there {err:.2f} hPa) while the map keeps {value}"
                )
    return conflicts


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
    tighten = {a.id: 0 for a in areas}
    grids = {a.id: _AreaGrid(fld, a, low_level_ft, refine_factor) for a in areas}
    cache: dict[tuple[str, float], list[Piece]] = {}

    def banded(aid: str, level: float) -> list[Piece]:
        key = (aid, level)
        if key not in cache:
            cache[key] = _band_area(grids[aid], start, end, tol, max_diff, bin_width, level)
        return cache[key]

    def area_pieces(aid: str) -> list[Piece]:
        return [
            dataclasses.replace(p, bands=[dataclasses.replace(b) for b in p.bands])
            for p in banded(aid, tighten[aid])
        ]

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
    for _ in range(int(4 / TIGHTEN_STEP) * len(areas) + 8):
        pieces, conflict = reconcile_all()
        if conflict is not None:
            pi, message = conflict
            culprit = pieces[pi].area_id
            candidates = [culprit] + [
                pieces[n].area_id
                for n in _touching_pieces(pieces, pi)
                if pieces[n].area_id != culprit
            ]
            for aid in candidates:
                if can_tighten(aid):
                    tighten[aid] += TIGHTEN_STEP
                    # Band indices change with the banding.
                    extra = {e for e in extra if aid not in (e[0][0], e[1][0])}
                    break
            else:
                conflicts = [
                    f"area {culprit} {pieces[pi].period}: neighbour rule cannot be met ({message})"
                ]
                final = [_finalise(grids[p.area_id], p, tol, max_diff, points) for p in pieces]
                break
            continue

        final = [_finalise(grids[p.area_id], p, tol, max_diff, points) for p in pieces]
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
                    trial = [_finalise(grids[p.area_id], p, tol, max_diff, points) for p in pieces]
                    if not _neighbour_breaks(trial, max_diff):
                        final = trial
                        break
                level += TIGHTEN_STEP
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
    conflicts += _final_checks(grids, final, tol)
    for p in final:
        if not p.bands:
            conflicts.append(f"area {p.area_id} {p.period}: {'; '.join(p.warnings)}")
    return Solution(start, end, final, conflicts)
