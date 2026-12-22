"""Area QNH solver: areas x 3-hour windows -> issued whole-hPa values."""

from __future__ import annotations

import dataclasses
import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, mapping, shape
from shapely.geometry.base import BaseGeometry

from . import constraints
from .bands import (
    MAX_NEIGHBOUR_DIFF_HPA,
    TOLERANCE_HPA,
    Band,
    banding_options,
    best_value,
    feasible_interval,
    preferred_value,
    solve_bands,
)
from .geometry import band_polygons, boundary_line, cell_mask, describe_line
from .scoring import Complexity, Score, SplitWeights, extra_parts, line_complexity, piece_errors

LOW_LEVEL_FT = 1000.0
WINDOW_HOURS = 3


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

    @property
    def max_error(self) -> float:
        return self.band.error(self.value)


@dataclass
class Piece:
    """The forecast for one area over one (sub-)period."""

    area_id: str
    start: np.datetime64
    end: np.datetime64
    bands: list[IssuedBand]
    lines: list[LineString | None]
    """Boundary between ``bands[j]`` and ``bands[j + 1]``."""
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


def _solve_period(fld: Field, mask: np.ndarray, start, end, tol, max_diff, bin_width, tighten=0):
    idx = fld.period_slice(start, end)
    q = fld.qnh[idx]
    hi_grid = q.max(axis=0)
    lo_grid = q.min(axis=0)
    # ``tighten`` > 0 bands to a stricter tolerance, which gives narrower
    # bands that each accept more values under the real tolerance. The
    # neighbour step uses that slack when areas would otherwise clash.
    bands = solve_bands(hi_grid[mask], lo_grid[mask], tol - tighten, max_diff, bin_width)
    if bands is None:
        return None
    if tighten:
        bands = [_widen(b, tol) for b in bands]
    return _PeriodResult(start, end, bands, (hi_grid + lo_grid) / 2)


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
    weights: SplitWeights | None = None,
) -> list[Piece]:
    """Simplest, lowest-error valid pieces for one area.

    Every candidate (time partition, band count per period, split-line
    shape) meets the tolerance and the neighbour limit between its bands;
    :mod:`areaqnh.scoring` picks among them. With ``points`` (a
    :class:`~areaqnh.geometry.Gazetteer`), split lines are re-drawn through
    named points where the tolerance still holds.
    """
    w = SplitWeights.parse(weights)
    mask = cell_mask(area.polygon, fld.lon, fld.lat) & (fld.elev_ft < low_level_ft)
    if not mask.any():
        return [
            Piece(area.id, start, end, [], [], ["no low-level grid points in this area"])
        ]
    xx, yy = np.meshgrid(fld.lon, fld.lat)
    cells_x, cells_y = xx[mask], yy[mask]
    cell = _cell_size(fld)

    options: dict[tuple, list | None] = {}

    def period_options(s, e):
        """Bandings for one period, cheapest estimate first."""
        if (s, e) not in options:
            idx = fld.period_slice(s, e)
            q = fld.qnh[idx]
            hi_grid, lo_grid = q.max(axis=0), q.min(axis=0)
            samples = q[:, mask].T
            opts = banding_options(
                hi_grid[mask], lo_grid[mask], samples, tol - tighten, max_diff, bin_width,
                extra=w.max_extra_bands, worst_weight=w.value_worst,
            )
            if not opts:
                options[(s, e)] = None
            else:
                mid = (hi_grid + lo_grid) / 2
                found = []
                for k, banding in opts.items():
                    bands = banding.bands
                    if tighten:
                        bands = [_widen(b, tol) for b in bands]
                        bands = [_prefer(b, samples, mid[mask], w) for b in bands]
                    est = w.band * (k - 1) + w.mae * banding.mae
                    found.append((est, _PeriodResult(s, e, bands, mid), samples))
                found.sort(key=lambda t: t[0])
                options[(s, e)] = found
        return options[(s, e)]

    # Quick estimates (bands and banding error, no geometry) for every
    # time partition; only the promising ones are drawn and scored in full.
    # BoM rule: no split at all when one value meets the tolerance for the window.
    whole = period_options(start, end)
    one_value = whole is not None and any(len(r.bands) == 1 for _, r, _ in whole)
    estimates = []
    for partition in time_partitions(start, end):
        if one_value and len(partition) > 1:
            break
        per = [period_options(s, e) for s, e in partition]
        if any(p is None for p in per):
            continue
        est = w.period * (len(partition) - 1) + sum(p[0][0] for p in per)
        estimates.append((est, len(partition), partition))
    if not estimates:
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
    estimates.sort(key=lambda t: (t[0], t[1]))
    floor_est = estimates[0][0]

    drawn: dict[tuple, list] = {}

    def period_candidates(s, e):
        if (s, e) not in drawn:
            opts = period_options(s, e)
            best_est = opts[0][0]
            cands = []
            for est, r, samples in opts:
                if est > best_est + w.slack and cands:
                    continue
                cands += _draw(fld, area, mask, cells_x, cells_y, cell, r, samples, points, tol, max_diff, w)
            cands.sort(key=lambda c: c[0].total(w))
            drawn[(s, e)] = cands
        return drawn[(s, e)]

    best, best_score = None, None
    for est, _, partition in estimates:
        if best is not None and est > floor_est + w.slack:
            break
        chosen = [period_candidates(s, e)[0] for s, e in partition]
        score = Score()
        for sc, _ in chosen:
            score = score + sc
        total = score.total(w)
        if best_score is None or total < best_score - 1e-9:
            best, best_score = [piece for _, piece in chosen], total
    return [dataclasses.replace(p, area_id=area.id) for p in best]


def _cell_size(fld: Field) -> float:
    return float(max(np.abs(np.diff(fld.lon)).min(), np.abs(np.diff(fld.lat)).min()))


def _prefer(band: Band, samples: np.ndarray, cell_mid: np.ndarray, w: SplitWeights) -> Band:
    """``band`` with its preferred value re-picked by mean error."""
    sel = (cell_mid >= band.m_min - 1e-9) & (cell_mid <= band.m_max + 1e-9)
    if not sel.any():
        return band
    pref = best_value(samples[sel], band.hi, band.lo, band.lower, band.upper, w.value_worst)
    return dataclasses.replace(band, preferred=pref)


def _draw(fld, area, mask, cells_x, cells_y, cell, r, samples, points, tol, max_diff, w):
    """Every valid drawing of one banding, as ``(Score, Piece)`` pairs."""
    cell_mid = r.mid[mask]
    if len(r.bands) == 1:
        piece = Piece(area.id, r.start, r.end, [IssuedBand(r.bands[0].value, r.bands[0], area.polygon)], [])
        errs = piece_errors([r.bands[0].preferred], np.zeros(cell_mid.size, dtype=int), samples)
        return [(Score([Complexity(1)], errs), piece)]

    thresholds = [
        (lo_band.m_max + hi_band.m_min) / 2 for lo_band, hi_band in zip(r.bands[:-1], r.bands[1:])
    ]
    polys = band_polygons(fld.lon, fld.lat, r.mid, thresholds, area.polygon)
    lines, warnings = [], []
    for t in thresholds:
        line, n = boundary_line(fld.lon, fld.lat, r.mid, t, area.polygon)
        lines.append(line)
        if n > 1:
            warnings.append(f"the {t:.1f} hPa boundary has {n} pieces; described by the longest")
        if line is None:
            warnings.append(f"no boundary line found at {t:.1f} hPa")
    min_part = 0.25 * cell * cell
    out = []
    for snapped in _snap_options(area, cell, cells_x, cells_y, r, samples, polys, lines, points, tol, max_diff, w):
        corners, unnamed = line_complexity(snapped.labels)
        cx = Complexity(len(snapped.bands), corners, unnamed, extra_parts(snapped.polygons, min_part))
        errs = piece_errors([b.preferred for b in snapped.bands], snapped.cell_band, samples)
        issued = [IssuedBand(b.value, b, poly) for b, poly in zip(snapped.bands, snapped.polygons)]
        notes = [x for x in warnings if "pieces" not in x]
        piece = Piece(area.id, r.start, r.end, issued, snapped.lines, notes, snapped.labels)
        out.append((Score([cx], errs), piece))
    if out:
        return out
    # Isobars as drawn: only when no simplified line meets the tolerance.
    labels = [describe_line(x, points).split("/") if x is not None else [] for x in lines]
    corners, unnamed = line_complexity(labels)
    cx = Complexity(len(r.bands), corners, unnamed, extra_parts(polys, min_part))
    cell_band = np.searchsorted(np.asarray(thresholds), cell_mid)
    errs = piece_errors([b.preferred for b in r.bands], cell_band, samples)
    issued = [IssuedBand(b.value, b, poly) for b, poly in zip(r.bands, polys)]
    warnings = warnings + ["split lines kept as isobars: no simplified line met the tolerance"]
    return [(Score([cx], errs), Piece(area.id, r.start, r.end, issued, lines, warnings))]


def _snap_options(area, cell, cells_x, cells_y, r, samples, polys, lines, points, tol, max_diff, w):
    """Snapped split lines for a piece at every radius and line shape that keep the tolerance."""
    from .snapping import SNAP_RADII_KM, SNAP_SHAPES, snap_piece

    hi, lo = samples.max(axis=1), samples.min(axis=1)
    radii = SNAP_RADII_KM if points is not None else (0.0,)
    out, seen = [], set()
    for simplify_deg, max_points in SNAP_SHAPES:
        for radius in radii:
            snapped = snap_piece(
                area.polygon, cell, cells_x, cells_y, hi, lo, polys, lines,
                points, radius, tol, max_diff, samples, simplify_deg, max_points, w.value_worst,
            )
            if snapped is None:
                continue
            key = tuple(tuple(names) for names in snapped.labels)
            if key in seen:
                continue
            seen.add(key)
            out.append(snapped)
    return out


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


def _reconcile(pieces: list[Piece], max_diff: int):
    """Set every band's value; return ``(piece index, reason)`` on a conflict."""
    nodes, edges = _neighbour_edges(pieces)
    if not nodes:
        return None
    bounds = {k: (b.band.lower, b.band.upper) for k, b in nodes.items()}
    preferred = {k: b.band.preferred for k, b in nodes.items()}
    try:
        values = constraints.assign(bounds, preferred, edges, max_diff)
    except constraints.InfeasibleError as exc:
        return exc.node[0], str(exc)
    for (pi, j), v in values.items():
        pieces[pi].bands[j].value = int(v)
    return None


def solve(
    fld: Field,
    areas: list[Area],
    window_start: np.datetime64,
    hours: int = WINDOW_HOURS,
    tol: float = TOLERANCE_HPA,
    max_diff: int = MAX_NEIGHBOUR_DIFF_HPA,
    low_level_ft: float = LOW_LEVEL_FT,
    bin_width: float = 0.1,
    points=None,
    weights: SplitWeights | str | dict | None = None,
) -> Solution:
    """Solve every area for one validity window and reconcile neighbours.

    Each area is banded on its own, then touching bands are reconciled.
    When the neighbour rule can't be met, the area at the conflict is
    re-banded more finely (1 hPa stricter each time, up to ``tol - 1``),
    which gives its bands more room, and the reconciliation is retried.
    """
    start, end = window_for(window_start, hours)
    weights = SplitWeights.parse(weights)
    tighten = {a.id: 0 for a in areas}
    by_id = {a.id: a for a in areas}
    cache: dict[tuple[str, float], list[Piece]] = {}

    def area_pieces(aid: str) -> list[Piece]:
        key = (aid, tighten[aid])
        if key not in cache:
            cache[key] = solve_area(
                fld, by_id[aid], start, end, tol, max_diff, low_level_ft, bin_width, tighten[aid],
                points, weights,
            )
        return [dataclasses.replace(p, bands=[dataclasses.replace(b) for b in p.bands]) for p in cache[key]]

    max_tighten = max(0, int(tol) - 1)
    for _ in range(4 * len(areas) + 1):
        pieces: list[Piece] = []
        for area in areas:
            pieces.extend(area_pieces(area.id))
        conflict = _reconcile(pieces, max_diff)
        if conflict is None:
            conflicts: list[str] = []
            break
        pi, message = conflict
        culprit = pieces[pi].area_id
        candidates = [culprit] + [
            pieces[n].area_id for n in _touching_pieces(pieces, pi) if pieces[n].area_id != culprit
        ]
        bumped = False
        for aid in candidates:
            if tighten[aid] < max_tighten:
                tighten[aid] += 1
                bumped = True
                break
        if not bumped:
            conflicts = [f"area {culprit} {pieces[pi].period}: neighbour rule cannot be met ({message})"]
            break
    else:  # pragma: no cover - the loop always breaks
        conflicts = ["neighbour rule could not be reconciled"]

    for p in pieces:
        if not p.bands:
            conflicts.append(f"area {p.area_id} {p.period}: {'; '.join(p.warnings)}")
    return Solution(start, end, pieces, conflicts)
