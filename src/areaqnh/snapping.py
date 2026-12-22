"""Draw split lines through named points (aerodromes and navaids).

The banding step gives split lines as isobars. A BoM message describes each
split line by a few points, "coordinates or PCA locations". This module
replaces each isobar by such a polyline, moving its corners onto nearby
named points, and re-draws the bands from the polyline, so the map and the
message describe the same line.

Moving a line moves grid points from one band to the next. A snapped line
is kept only if every band still has a whole-hPa value that is within the
tolerance of all its low-level points, and neighbouring bands can still be
within the neighbour limit. The snap radius is shrunk until that holds;
at radius 0 the corners stay as coordinates.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import split

from .bands import Band, best_value, feasible_interval, preferred_value
from .geometry import Gazetteer, format_point, haversine_km, is_closed

SNAP_RADII_KM = (75.0, 50.0, 30.0, 15.0, 0.0)
SNAP_SHAPES = ((0.25, 5), (0.5, 4), (1.0, 3))
"""``(simplify_deg, max_points)`` pairs tried for each split line: the
default detailed line, and two coarser ones with fewer corners."""


@dataclass
class SnappedPiece:
    bands: list[Band]
    polygons: list[BaseGeometry]
    lines: list[LineString]
    labels: list[list[str]]
    radius_km: float
    cell_band: np.ndarray | None = None
    """Band index of each low-level cell passed to :func:`snap_piece`."""


def line_vertices(line: LineString, simplify_deg: float = 0.25, max_points: int = 5):
    """A few corners that describe ``line``; ``closed`` for rings."""
    closed = is_closed(line)
    coords = list(line.simplify(simplify_deg, preserve_topology=False).coords)
    if closed and len(coords) > 1 and coords[0] == coords[-1]:
        coords = coords[:-1]
    if len(coords) > max_points:
        idx = np.linspace(0, len(coords) - 1, max_points).round().astype(int)
        coords = [coords[i] for i in idx]
    if closed and len(coords) < 3:
        coords = list(line.coords)[:-1]
        idx = np.linspace(0, len(coords) - 1, min(max_points, len(coords))).round().astype(int)
        coords = [coords[i] for i in idx]
    return [tuple(map(float, c)) for c in coords], closed


def snap_vertices(coords, gazetteer: Gazetteer | None, radius_km: float):
    """Move corners onto the nearest named point within ``radius_km``."""
    out, labels = [], []
    for lon, lat in coords:
        loc = None
        if gazetteer is not None and radius_km > 0:
            loc = gazetteer.nearest(lon, lat, radius_km)
        if loc is not None:
            pt, label = (loc.lon, loc.lat), loc.name
        else:
            pt, label = (lon, lat), format_point(lon, lat)
        if labels and labels[-1] == label:
            continue
        out.append(pt)
        labels.append(label)
    return out, labels


def _extend(coords, dist: float):
    """Push both ends of an open polyline outwards so it cuts a polygon."""
    (x0, y0), (x1, y1) = coords[0], coords[1]
    (xa, ya), (xb, yb) = coords[-2], coords[-1]

    def push(px, py, qx, qy):
        dx, dy = px - qx, py - qy
        n = math.hypot(dx, dy) or 1.0
        return px + dx / n * dist, py + dy / n * dist

    return [push(x0, y0, x1, y1), *coords, push(xb, yb, xa, ya)]


def _low_side(zone: BaseGeometry, coords, closed: bool, lower_ref: BaseGeometry):
    """The part of ``zone`` on the lower-QNH side of the polyline."""
    if closed:
        if len(coords) < 3:
            return None
        ring = shapely.make_valid(Polygon(coords))
        parts = [zone.intersection(ring), zone.difference(ring)]
    else:
        if len(coords) < 2:
            return None
        cutter = LineString(_extend(coords, 5.0))
        parts = list(split(zone, cutter).geoms)
        if len(parts) < 2:
            return None
    low = [
        p for p in parts if not p.is_empty and p.area > 0 and p.intersection(lower_ref).area > 0.5 * p.area
    ]
    if not low or len(low) == len(parts):
        return None
    return shapely.unary_union(low)


def snap_piece(
    area_polygon: BaseGeometry,
    cell_size: float,
    cells_x: np.ndarray,
    cells_y: np.ndarray,
    cells_hi: np.ndarray,
    cells_lo: np.ndarray,
    contour_polys: list[BaseGeometry],
    contour_lines: list[LineString | None],
    gazetteer: Gazetteer | None,
    radius_km: float,
    tol: float,
    max_diff: int,
    cells_samples: np.ndarray | None = None,
    simplify_deg: float = 0.25,
    max_points: int = 5,
    worst_weight: float = 0.0,
    cache: dict | None = None,
) -> SnappedPiece | None:
    """Re-draw one piece's bands from snapped split lines, or ``None``."""
    k = len(contour_polys)
    if k < 2:
        return None
    if any(line is None for line in contour_lines):
        return None
    # The zone and each line's reference region depend only on the piece:
    # callers trying several radii and shapes can pass one ``cache`` dict.
    cache = {} if cache is None else cache
    if "zone" not in cache:
        cache["zone"] = area_polygon.buffer(cell_size)
        cache["refs"] = [
            shapely.unary_union(contour_polys[: j + 1]).buffer(1.5 * cell_size)
            for j in range(len(contour_lines))
        ]
    zone = cache["zone"]
    drawn = []
    for line in contour_lines:
        corners, closed = line_vertices(line, simplify_deg, max_points)
        snapped, names = snap_vertices(corners, gazetteer, radius_km)
        drawn.append((tuple(snapped), tuple(names), closed))
    # Several radii and shapes often give the same corners: the rest of
    # the work depends only on them, so reuse an earlier answer.
    results = cache.setdefault("results", {})
    key = tuple(drawn)
    if key in results:
        hit = results[key]
        return None if hit is None else dataclasses.replace(hit, radius_km=radius_km)
    lows_cache = cache.setdefault("lows", {})
    lines, labels, lows, insides = [], [], [], []
    for j, (snapped, names, closed) in enumerate(drawn):
        snapped = list(snapped)
        if (j, drawn[j]) not in lows_cache:
            low = _low_side(zone, snapped, closed, cache["refs"][j])
            inside = None if low is None else _contains(low, cells_x, cells_y)
            lows_cache[(j, drawn[j])] = (low, inside)
        low, inside = lows_cache[(j, drawn[j])]
        if low is None:
            results[key] = None
            return None
        lows.append(low)
        insides.append(inside)
        lines.append(LineString(snapped + [snapped[0]] if closed else snapped))
        labels.append(list(names))

    # Each cell goes to the first band whose low side holds it.
    band_of = np.full(cells_x.size, k - 1)
    for j in reversed(range(k - 1)):
        band_of[insides[j]] = j

    bands: list[Band] = []
    mid = (cells_hi + cells_lo) / 2
    for j in range(k):
        sel = band_of == j
        if not sel.any():
            results[key] = None
            return None
        hi, lo = float(cells_hi[sel].max()), float(cells_lo[sel].min())
        lower, upper = feasible_interval(hi, lo, tol)
        if lower > upper:
            results[key] = None
            return None
        if cells_samples is None:
            pref = preferred_value(hi, lo, lower, upper)
        else:
            pref = best_value(cells_samples[sel], hi, lo, lower, upper, worst_weight)
        bands.append(
            Band(pref, lower, upper, pref, hi, lo, float(mid[sel].min()), float(mid[sel].max()), int(sel.sum()))
        )
    for a, b in zip(bands, bands[1:]):
        if b.lower - a.upper > max_diff or a.lower - b.upper > max_diff:
            results[key] = None
            return None

    polys, taken = [], None
    for j in range(k):
        region = zone if j == k - 1 else lows[j]
        if taken is not None:
            region = region.difference(taken)
        taken = region if taken is None else taken.union(region)
        polys.append(shapely.make_valid(region.intersection(area_polygon)))
    out = SnappedPiece(bands, polys, lines, labels, radius_km, band_of)
    results[key] = out
    return out


def _contains(geom: BaseGeometry, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``shapely.contains_xy(geom, x, y)``, testing only points inside its bounds."""
    minx, miny, maxx, maxy = geom.bounds
    box = (x >= minx) & (x <= maxx) & (y >= miny) & (y <= maxy)
    out = np.zeros(x.shape, dtype=bool)
    if box.any():
        out[box] = shapely.contains_xy(geom, x[box], y[box])
    return out


def nearest_km(gazetteer: Gazetteer, lon: float, lat: float) -> float:
    loc = gazetteer.nearest(lon, lat, 1e9)
    return haversine_km(lat, lon, loc.lat, loc.lon) if loc else math.inf
