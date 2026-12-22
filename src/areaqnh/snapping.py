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
from shapely.geometry import LineString, Point, Polygon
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


def snap_vertices(coords, gazetteer: Gazetteer | None, radius_km):
    """Move corners onto the nearest named point within ``radius_km``.

    ``radius_km`` is one radius for every corner, or a function of the
    corner's index that gives each its own.
    """
    out, labels = [], []
    for i, (lon, lat) in enumerate(coords):
        loc = None
        r = radius_km(i) if callable(radius_km) else radius_km
        if gazetteer is not None and r > 0:
            loc = gazetteer.nearest(lon, lat, r)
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


def _contains(
    geom: BaseGeometry, x: np.ndarray, y: np.ndarray, among: np.ndarray | None = None
) -> np.ndarray:
    """``shapely.contains_xy(geom, x, y)``, testing only points inside its bounds.

    With ``among``, only those points are tested and the rest come back
    False: the caller must know they are not in ``geom``.
    """
    minx, miny, maxx, maxy = geom.bounds
    box = (x >= minx) & (x <= maxx) & (y >= miny) & (y <= maxy)
    if among is not None:
        box &= among
    out = np.zeros(x.shape, dtype=bool)
    if box.any():
        out[box] = shapely.contains_xy(geom, x[box], y[box])
    return out


def nearest_km(gazetteer: Gazetteer, lon: float, lat: float) -> float:
    loc = gazetteer.nearest(lon, lat, 1e9)
    return haversine_km(lat, lon, loc.lat, loc.lon) if loc else math.inf


# ---------------------------------------------------------------------------
# Straight split lines for every boundary
# ---------------------------------------------------------------------------

NM_KM = 1.852
CIRCLE_STEP_NM = 5
"""Circle radii are written in whole multiples of this many nautical miles."""

FALLBACK_SHAPES = ((0.1, 8), (0.05, 12))

EXTRA_CIRCLES = 3
"""Circles a fitted cyclone may have beyond its closed isobars."""
EXTRA_CIRCLE_COST = 50.0
"""What one more circle (or one fewer) costs the fit, in NM of radius."""
"""Line shapes with more corners, tried only when no shape in
:data:`SNAP_SHAPES` gives a valid split."""


@dataclass
class SplitPart:
    """One written split line: a polyline, a polygon ring or a circle."""

    line: LineString
    """The line as written (a closed ring for polygons and circles)."""
    names: list[str]
    """Corner labels (a circle has one: its centre)."""
    text: str
    """How the message writes it: ``A/B/C`` or ``30NM OF YSSY``."""
    cutter: BaseGeometry
    """Where the line cuts the zone: an open line is carried straight on
    past its end corners to the zone's edge."""
    inside: int | None = None
    """For a fitted circle: the band inside it (see :func:`fit_circles`)."""
    scope: BaseGeometry | None = None
    """For a fitted circle: where ``inside`` applies (the region of the
    outermost closed isobar round the same centre). Beyond it the circle
    may cross other split lines, and the isobar drawing decides."""
    noding: BaseGeometry | None = None
    """The whole line (an open line carried well past the zone) for cutting
    the zone into faces: a line clipped exactly at the zone's edge may miss
    it by a rounding error and cut nothing."""


@dataclass
class StraightPiece:
    values: list[int]
    bands: list[Band]
    polygons: list[BaseGeometry]
    lines: list[BaseGeometry | None]
    parts: list[SplitPart]
    cell_band: np.ndarray
    radius_km: float


def circle_text(radius_nm: int, centre: str) -> str:
    return f"{radius_nm}NM OF {centre}"


def _km_to_deg(lat: float) -> tuple[float, float]:
    """Degrees of longitude and latitude per km at ``lat``."""
    dlat = 1.0 / 111.195
    return dlat / max(math.cos(math.radians(lat)), 0.05), dlat


def circle_ring(lon: float, lat: float, radius_km: float, n: int = 48) -> LineString:
    """Closed ring of a circle on the ground, ``radius_km`` round a point."""
    dx, dy = _km_to_deg(lat)
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    xs = lon + radius_km * dx * np.cos(t)
    ys = lat + radius_km * dy * np.sin(t)
    pts = list(zip(xs.tolist(), ys.tolist()))
    return LineString(pts + [pts[0]])


def _circle_for(
    ring: LineString,
    gazetteer: Gazetteer | None,
    radius_km: float,
    centre: tuple[float, float] | None = None,
):
    """A circle that stands in for a closed isobar, or ``None``.

    The centre is ``centre`` (the middle of the innermost closed isobar,
    so that rings round one cyclone share a centre) or the middle of
    ``ring``, moved onto a named point within ``radius_km`` when there is
    one. The radius is the multiple of :data:`CIRCLE_STEP_NM` whose circle
    differs least from the region the isobar encloses.
    """
    poly = shapely.make_valid(Polygon(ring))
    if poly.is_empty or poly.area <= 0:
        return None
    c = poly.centroid if centre is None else Point(centre)
    loc = gazetteer.nearest(c.x, c.y, radius_km) if gazetteer is not None and radius_km > 0 else None
    cx, cy = (loc.lon, loc.lat) if loc else (c.x, c.y)
    label = loc.name if loc else format_point(c.x, c.y)
    far_km = max(haversine_km(cy, cx, y, x) for x, y in ring.coords)
    best, best_nm = None, None
    for nm in range(CIRCLE_STEP_NM, int(far_km / NM_KM) + 2 * CIRCLE_STEP_NM, CIRCLE_STEP_NM):
        circle = Polygon(circle_ring(cx, cy, nm * NM_KM))
        miss = circle.symmetric_difference(poly).area
        if best is None or miss < best:
            best, best_nm = miss, nm
    if best_nm is None:
        return None
    return circle_ring(cx, cy, best_nm * NM_KM), label, circle_text(best_nm, label)


def _ring_centres(contour_parts: list[LineString]) -> dict[int, tuple[float, float]]:
    """For each closed isobar, the middle of the innermost one inside it."""
    rings = {i: shapely.make_valid(Polygon(p)) for i, p in enumerate(contour_parts) if is_closed(p)}
    out = {}
    for i, poly in rings.items():
        inner = [q for q in rings.values() if not q.is_empty and poly.covers(q.representative_point()) and q.area <= poly.area]
        core = min(inner, key=lambda q: q.area) if inner else poly
        c = core.centroid
        out[i] = (c.x, c.y)
    return out


def fit_circles(
    contour_parts: list[LineString],
    contour_polys: list[BaseGeometry],
    values: list[int],
    cells_x: np.ndarray,
    cells_y: np.ndarray,
    cells_hi: np.ndarray,
    cells_lo: np.ndarray,
    tol: float,
    max_diff: int,
    area: BaseGeometry,
    gazetteer: Gazetteer | None = None,
    radius_km: float = 0.0,
    step_nm: int = CIRCLE_STEP_NM,
    avoid: BaseGeometry | None = None,
):
    """Circles for nested closed isobars (round a cyclone), fitted to the points.

    Rings round one centre share it and are taken innermost first. The
    value between two circles holds on a ring-shaped zone,
    ``r_in <= distance < r_out``. A dynamic programme over the radii (in
    steps of ``step_nm``) finds circles where every such zone has a
    whole-hPa value within the tolerance of all its low-level points, each
    within ``max_diff`` of the next, staying as near the isobars as it can.
    No circle may cross ``avoid`` (the other split lines as drawn; by
    default the other isobars). A cyclone moves during the period, so the points at one
    distance from its centre span a wider range than the isobars suggest;
    the values inside the circles are therefore chosen again, each within
    ``max_diff`` of the next and of the value outside the outermost circle,
    as close as possible to the values they replace. A circle that crosses
    the area's edge keeps the value it replaces, which the neighbouring
    areas were reconciled with.

    Returns ``(circles, new values)``: ``{part index: (lon, lat, label,
    radius in NM, band inside, scope)}`` and ``{band index: value}``, or ``None``.
    """
    centres = _ring_centres(contour_parts)
    if not centres:
        return None
    groups: dict[tuple[float, float], list[int]] = {}
    for n, c in centres.items():
        groups.setdefault(c, []).append(n)
    circles, new_values = {}, {}

    def band_of(region) -> int | None:
        overlap = [region.intersection(p).area if not p.is_empty else 0.0 for p in contour_polys]
        k = int(np.argmax(overlap))
        return k if overlap[k] > 0 else None

    for (cx, cy), members in groups.items():
        loc = gazetteer.nearest(cx, cy, radius_km) if gazetteer is not None and radius_km > 0 else None
        if loc is not None:
            cx, cy, label = loc.lon, loc.lat, loc.name
        else:
            label = format_point(cx, cy)
        members.sort(key=lambda n: Polygon(contour_parts[n]).area)
        dx, dy = _km_to_deg(cy)
        dist_nm = np.hypot((cells_x - cx) / dx, (cells_y - cy) / dy) / NM_KM
        # Band inside each ring, and the band outside the outermost one.
        inner, prev = [], None
        for n in members:
            ring = shapely.make_valid(Polygon(contour_parts[n]))
            j = band_of(ring if prev is None else ring.difference(prev))
            if j is None:
                return None
            inner.append(j)
            prev = ring
        j_out = band_of(prev.buffer(0.1).difference(prev))
        if j_out is None:
            return None

        # Radii on a grid of ``step_nm``, out a little past the outermost isobar.
        far_nm = 1.3 * max(
            haversine_km(cy, cx, y, x) for x, y in contour_parts[members[-1]].coords
        ) / NM_KM
        n_r = int(far_nm // step_nm) + 2
        radii_nm = np.arange(n_r) * step_nm
        bin_of = np.minimum((dist_nm // step_nm).astype(int), n_r)
        # Highest and lowest QNH in each ring-shaped bin (beyond the grid: ignored).
        b_hi = np.full(n_r, -np.inf)
        b_lo = np.full(n_r, np.inf)
        inside = bin_of < n_r
        np.maximum.at(b_hi, bin_of[inside], cells_hi[inside])
        np.minimum.at(b_lo, bin_of[inside], cells_lo[inside])
        within = [Polygon(circle_ring(cx, cy, max(r, step_nm) * NM_KM)).within(area) for r in radii_nm]
        # A circle must not cross the other split lines (isobars that are
        # not rings round this centre): the region between would touch
        # values more than ``max_diff`` apart.
        if avoid is None:
            others = [p for k, p in enumerate(contour_parts) if k not in members]
            avoid = shapely.unary_union(others) if others else None
        crosses = [
            avoid is not None and circle_ring(cx, cy, max(r, step_nm) * NM_KM).intersects(avoid)
            for r in radii_nm
        ]
        # Each circle as near its isobar as it can be (area-equivalent radius).
        target = []
        for n in members:
            poly = shapely.make_valid(Polygon(contour_parts[n]))
            ddx, ddy = _km_to_deg(cy)
            target.append(math.sqrt(poly.area / (ddx * ddy) / math.pi) / NM_KM)
        m = len(members)
        scope = shapely.make_valid(Polygon(contour_parts[members[-1]])).buffer(0.1)
        extra = EXTRA_CIRCLES
        BIG = 10**6
        # best[i][b]: (cost, prev end, value interval) for circle i at radius index b.
        # Circles past the isobars' own (``i >= m``) add bands of their own:
        # a moving cyclone can need more rings than its isobars have.
        best: list[dict[int, tuple[float, int, tuple[int, int]]]] = [dict() for _ in range(m + extra)]
        starts = {0: (0.0, -1, (-BIG, BIG))}
        for i in range(m + extra):
            j = inner[i] if i < m else None
            for a, (cost_a, _, (pv_lo, pv_hi)) in starts.items():
                h, l = -np.inf, np.inf
                for b in range(a + 1, n_r):
                    h, l = max(h, b_hi[b - 1]), min(l, b_lo[b - 1])
                    lo_v = math.ceil(h - tol - 1e-9) if h > -np.inf else -BIG
                    hi_v = math.floor(l + tol + 1e-9) if l < np.inf else BIG
                    if lo_v > hi_v:
                        break  # the segment only grows from here
                    if crosses[b]:
                        break
                    if not within[b]:
                        if j is None:
                            continue
                        lo_v, hi_v = max(lo_v, values[j]), min(hi_v, values[j])
                    if i > 0:
                        lo_v, hi_v = max(lo_v, pv_lo - max_diff), min(hi_v, pv_hi + max_diff)
                    if lo_v > hi_v:
                        continue
                    step_cost = abs(radii_nm[b] - target[i]) if i < m else EXTRA_CIRCLE_COST
                    cost = cost_a + step_cost
                    if b not in best[i] or cost < best[i][b][0]:
                        best[i][b] = (cost, a, (lo_v, hi_v))
            starts = best[i]
            if not starts:
                break
        v_out = values[j_out]
        ends = [
            (c + (m - 1 - i) * EXTRA_CIRCLE_COST if i < m - 1 else c, i, b)
            for i in range(m + extra)
            for b, (c, _, (lo_v, hi_v)) in best[i].items()
            if lo_v - max_diff <= v_out <= hi_v + max_diff
        ]
        if not ends:
            return None
        _, last, b = min(ends)
        chain = []
        for i in range(last, -1, -1):
            cost, a, interval = best[i][b]
            if i < m:
                key, j = members[i], inner[i]
            else:
                key, j = ("extra", cx, cy, i), len(values) + len(new_values) + (i - m)
            chain.append((key, j, int(radii_nm[b]), interval))
            b = a
        chain.reverse()
        for n in members[last + 1:]:
            circles[n] = None  # an isobar no circle stands in for
        # Values: as near the ones they replace as the chain allows, the
        # last within ``max_diff`` of the value outside.
        bounds = [list(iv) for _, _, _, iv in chain] + [[v_out, v_out]]
        for i in range(len(bounds) - 2, -1, -1):
            bounds[i][0] = max(bounds[i][0], bounds[i + 1][0] - max_diff)
            bounds[i][1] = min(bounds[i][1], bounds[i + 1][1] + max_diff)
            if bounds[i][0] > bounds[i][1]:
                return None
        chosen = []
        for i, (key, j, r, _) in enumerate(chain):
            lo_v, hi_v = bounds[i]
            if chosen:
                lo_v, hi_v = max(lo_v, chosen[-1] - max_diff), min(hi_v, chosen[-1] + max_diff)
            if lo_v > hi_v:
                return None
            want = values[j] if j < len(values) else (lo_v + hi_v) // 2
            v = int(min(max(want, lo_v), hi_v))
            chosen.append(v)
            circles[key] = (cx, cy, label, r, j, scope)
            if new_values.get(j, v) != v:
                return None
            new_values[j] = v
    return circles, new_values


def _open_cutter(coords, zone: BaseGeometry):
    """``coords`` carried straight on past both ends: ``(clipped to zone, whole)``."""
    minx, miny, maxx, maxy = zone.bounds
    reach = 2.0 * math.hypot(maxx - minx, maxy - miny) + 1.0
    long = LineString(_extend(coords, reach))
    clipped = long.intersection(zone)
    parts = [g for g in getattr(clipped, "geoms", [clipped]) if g.geom_type == "LineString" and g.length > 0]
    if not parts:
        return None, long
    return (parts[0] if len(parts) == 1 else shapely.MultiLineString(parts)), long


def _ring_as_line(ring: LineString, area: BaseGeometry, angle: float | None):
    """Corners of a straight line that cuts a closed isobar's region off.

    The line is a support line of the region enclosed by ``ring``: the
    region lies wholly on one side of it. ``angle`` (radians) is the
    direction of that side; ``None`` points it from the area's centre
    towards the ring, which cuts off the corner of the area the ring sits
    in. Returns the two points where the line crosses the area's outline,
    or ``None`` when it misses the area.
    """
    poly = Polygon(ring)
    if poly.is_empty:
        return None
    if angle is None:
        a, c = area.centroid, poly.centroid
        dx, dy = c.x - a.x, c.y - a.y
        if math.hypot(dx, dy) < 1e-9:
            return None
        angle = math.atan2(dy, dx)
    nx, ny = math.cos(angle), math.sin(angle)
    pts = np.asarray(ring.coords)
    proj = pts[:, 0] * nx + pts[:, 1] * ny
    i = int(np.argmin(proj))
    px, py = pts[i]
    tx, ty = -ny, nx
    minx, miny, maxx, maxy = area.bounds
    reach = 2.0 * math.hypot(maxx - minx, maxy - miny) + 1.0
    long = LineString([(px - tx * reach, py - ty * reach), (px + tx * reach, py + ty * reach)])
    cut = long.intersection(area)
    segs = [g for g in getattr(cut, "geoms", [cut]) if g.geom_type == "LineString" and g.length > 0]
    if not segs:
        return None
    seg = max(segs, key=lambda g: g.length)
    (x0, y0), (x1, y1) = seg.coords[0], seg.coords[-1]
    return [(float(x0), float(y0)), (float(x1), float(y1))]


RING_LINE_ANGLES = (None, *[k * math.pi / 4 for k in range(8)])
"""Directions tried when a closed isobar is cut off by a straight line."""


def make_parts(
    contour_parts: list[LineString],
    gazetteer: Gazetteer | None,
    radius_km: float,
    zone: BaseGeometry,
    simplify_deg: float,
    max_points: int,
    ring_mode: str = "line",
    angle: float | None = None,
    area: BaseGeometry | None = None,
    overrides: dict | None = None,
    circles: dict | None = None,
) -> list[SplitPart] | None:
    """Straight versions of contour pieces.

    An open isobar becomes a polyline with a few corners. A closed isobar
    (round a high or low) becomes, by ``ring_mode``:

    * ``line``: a straight line that cuts its region off (see
      :func:`_ring_as_line`), so the message stays all lines;
    * ``polygon``: a ring of a few corners (``WITHIN A/B/C``);
    * ``circle``: a circle round a point (``WITHIN 30NM OF YSSY``).

    ``overrides`` maps ``(part index, corner index)`` to a snap radius for
    that one corner, in place of ``radius_km``. ``circles`` gives fitted
    circles by part index (see :func:`fit_circles`).
    """
    out = []
    centres = _ring_centres(contour_parts) if ring_mode == "circle" else {}
    for n, part in enumerate(contour_parts):
        corners, closed = line_vertices(part, simplify_deg, max_points)
        corner_radius = radius_km
        if overrides:
            def corner_radius(i, n=n):
                return overrides.get((n, i), radius_km)
        if closed and ring_mode == "circle" and circles and n in circles:
            if circles[n] is None:
                continue
            cx, cy, label, nm, j, scope = circles[n]
            ring = circle_ring(cx, cy, nm * NM_KM)
            cutter = shapely.make_valid(ring.intersection(zone))
            if cutter.is_empty:
                return None
            out.append(SplitPart(ring, [label], circle_text(nm, label), cutter, inside=j, scope=scope, noding=ring))
            continue
        if closed and ring_mode == "circle":
            made = _circle_for(part, gazetteer, radius_km, centres.get(n))
            if made is None:
                return None
            ring, label, text = made
            cutter = shapely.make_valid(ring.intersection(zone))
            if cutter.is_empty:
                return None
            out.append(SplitPart(ring, [label], text, cutter, noding=ring))
            continue
        if closed and ring_mode == "line":
            ends = _ring_as_line(part, area if area is not None else zone, angle)
            if ends is None:
                return None
            corners, closed = ends, False
        snapped, names = snap_vertices(corners, gazetteer, corner_radius)
        if closed:
            if len(set(names)) < 3:
                snapped, names = snap_vertices(corners, None, 0.0)
            if len(set(names)) < 3:
                return None
            line = LineString(snapped + [snapped[0]])
            cutter = shapely.make_valid(line.intersection(zone))
            noding = line
        else:
            if len(snapped) < 2:
                return None
            line = LineString(snapped)
            cutter, noding = _open_cutter(snapped, zone)
        if cutter is None or cutter.is_empty:
            return None
        out.append(SplitPart(line, names, "/".join(names), cutter, noding=noding))
    for key, fit in (circles or {}).items():
        if not (isinstance(key, tuple) and key[0] == "extra") or fit is None:
            continue
        cx, cy, label, nm, j, scope = fit
        ring = circle_ring(cx, cy, nm * NM_KM)
        cutter = shapely.make_valid(ring.intersection(zone))
        if cutter.is_empty:
            return None
        out.append(SplitPart(ring, [label], circle_text(nm, label), cutter, inside=j, scope=scope, noding=ring))
    return out


def _faces(zone: BaseGeometry, cutters: list[BaseGeometry]) -> list[Polygon]:
    noded = shapely.unary_union([zone.boundary, *cutters])
    polys = shapely.get_parts(shapely.polygonize(shapely.get_parts(noded)))
    out = []
    for p in polys:
        if p.area <= 1e-12:
            continue
        if zone.covers(p.representative_point()):
            out.append(p.intersection(zone) if not zone.covers(p) else p)
    return out


def _side_values(cutter: BaseGeometry, region_of, eps: float) -> list[tuple[int, int]]:
    """Value index on each side of ``cutter``, sampled along it.

    ``region_of`` takes arrays of x and y and gives each point's value
    index, or -1 where no face holds it.
    """
    xs, ys = [], []
    for seg in getattr(cutter, "geoms", [cutter]):
        if seg.geom_type != "LineString":
            continue
        coords = list(seg.coords)
        for (x0, y0), (x1, y1) in zip(coords[:-1], coords[1:]):
            L = math.hypot(x1 - x0, y1 - y0)
            if L <= 0:
                continue
            nx, ny = -(y1 - y0) / L, (x1 - x0) / L
            for f in (0.25, 0.5, 0.75):
                x, y = x0 + f * (x1 - x0), y0 + f * (y1 - y0)
                xs += [x + nx * eps, x - nx * eps]
                ys += [y + ny * eps, y - ny * eps]
    if not xs:
        return []
    got = region_of(np.asarray(xs), np.asarray(ys))
    a, b = got[0::2], got[1::2]
    ok = (a >= 0) & (b >= 0)
    return [(int(i), int(j)) for i, j in zip(a[ok], b[ok])]


def _apart(a, b) -> bool:
    """True when bounding boxes ``a`` and ``b`` (minx, miny, maxx, maxy) don't meet."""
    return a[0] > b[2] or a[2] < b[0] or a[1] > b[3] or a[3] < b[1]


def _face_order(face: BaseGeometry, overlap: list[float], polys: list[BaseGeometry]):
    """Band indices in the order ``sorted(key=(-overlap, distance))`` gives, lazily.

    Bands the face overlaps come first, largest overlap first (they touch
    the face, so their distance is 0 and ties keep index order). Distances,
    which are slow, are only worked out for the rest, and only if a caller
    gets that far: usually the first band is taken.
    """
    k = len(overlap)
    yield from sorted((j for j in range(k) if overlap[j] > 0), key=lambda j: -overlap[j])
    rest = [j for j in range(k) if not overlap[j] > 0]
    yield from sorted(rest, key=lambda j: face.distance(polys[j]) if not polys[j].is_empty else math.inf)


def _overlaps(face: BaseGeometry, polys: list[BaseGeometry], bounds: list) -> list[float]:
    """Area of ``face`` inside each band polygon, as far as the face order needs it.

    Exactly ``face.intersection(poly).area`` except in one case: when only
    one band meets the face and holds it strictly inside, that band's entry
    is the face's own area (the intersection is the face, so the two agree
    to rounding). It is then the only positive entry either way, so the
    order of :func:`_face_order` is the same. Bands whose box is apart from
    the face's, or that don't meet it at all, overlap it by exactly 0. The
    band polygons are left prepared (faster predicates, same geometry).
    """
    fb = face.bounds
    near = []
    out = [0.0] * len(polys)
    for j, (poly, pb) in enumerate(zip(polys, bounds)):
        if pb is None or _apart(fb, pb):
            continue
        shapely.prepare(poly)  # fast predicates; the geometry is unchanged
        if not shapely.intersects(poly, face):
            continue
        near.append(j)
    if len(near) == 1 and shapely.contains_properly(polys[near[0]], face):
        out[near[0]] = face.area
        return out
    for j in near:
        out[j] = face.intersection(polys[j]).area
    return out


def _hint_first(hint: int, order):
    yield hint
    yield from (j for j in order if j != hint)


def straight_piece(
    area_polygon: BaseGeometry,
    zone: BaseGeometry,
    cell_size: float,
    cells_x: np.ndarray,
    cells_y: np.ndarray,
    cells_hi: np.ndarray,
    cells_lo: np.ndarray,
    values: list[int],
    contour_polys: list[BaseGeometry],
    parts: list[SplitPart],
    tol: float,
    max_diff: int,
    radius_km: float,
    cache: dict | None = None,
) -> StraightPiece | None:
    """Bands drawn from straight split lines, or ``None`` when they break a rule.

    The zone is cut into faces by every split line. Each face takes the
    final value that covers most of it on the isobar drawing, or the next
    best one, provided every low-level point in the face is within ``tol``
    of it. Faces with the same value make one band. The split is kept only
    when every low-level point has a value within ``tol``, touching bands
    are within ``max_diff`` of each other, and every written line separates
    one pair of consecutive bands (so the message can describe it).
    """
    faces = _faces(zone, [p.noding if p.noding is not None else p.cutter for p in parts])
    if not faces:
        return None
    k = len(values)
    fitted = sorted(
        [(Polygon(p.line), p.inside, p.scope) for p in parts if p.inside is not None], key=lambda t: t[0].area
    )
    face_val = []
    poly_bounds = [None if poly.is_empty else poly.bounds for poly in contour_polys]
    # Faces repeat between drawings that differ in one line only. With
    # ``cache`` (one dict per piece, the same bands and cells every call),
    # each face's overlaps and cell mask are worked out once.
    if cache is not None:
        cache = cache.setdefault(("faces", tuple(None if p.is_empty else id(p) for p in contour_polys)), {})
    # Faces don't overlap, so a point strictly inside one face is in no
    # other: a new face's cell mask only needs the points no face has yet.
    claimed = np.zeros(cells_x.shape, dtype=bool)
    masks = []
    for face in faces:
        key = face.wkb if cache is not None else None
        hit = cache.get(key) if cache is not None else None
        if hit is None:
            overlap = _overlaps(face, contour_polys, poly_bounds)
            hit = (overlap, _contains(face, cells_x, cells_y, ~claimed))
            if cache is not None:
                cache[key] = hit
        overlap, inside = hit
        claimed |= inside
        masks.append(inside)
        order = _face_order(face, overlap, contour_polys)
        if fitted:
            # A fitted circle says which band lies inside it.
            pt = face.representative_point()
            hint = next(
                (j for poly, j, scope in fitted if poly.contains(pt) and (scope is None or scope.contains(pt))),
                None,
            )
            if hint is not None:
                order = _hint_first(hint, order)
        pick = None
        for j in order:
            v = values[j]
            if not inside.any() or (
                (cells_hi[inside] - v).max() <= tol + 1e-9 and (v - cells_lo[inside]).max() <= tol + 1e-9
            ):
                pick = j
                break
        if pick is None:
            return None
        face_val.append(pick)

    # Faces with the same value make one band, bands in increasing value.
    uniq = sorted({values[j] for j in face_val})
    rank = {v: i for i, v in enumerate(uniq)}
    face_val = [rank[values[j]] for j in face_val]
    values = uniq
    k = len(values)

    regions = []
    for j in range(k):
        mine = [f for f, fv in zip(faces, face_val) if fv == j]
        regions.append(shapely.unary_union(mine) if mine else Polygon())

    # Each cell goes to the first band whose region, grown by 1e-9, holds it.
    # A cell strictly inside one of a band's faces is inside that grown
    # region without a test; only the other cells still free are tested.
    cell_face_val = np.full(cells_x.size, -1)
    for mask, fv in zip(masks, face_val):
        cell_face_val[mask] = fv
    band_of = np.full(cells_x.size, -1)
    for j, region in enumerate(regions):
        free = band_of < 0
        mine = free & (cell_face_val == j)
        band_of[mine] = j
        band_of[_contains(region.buffer(1e-9), cells_x, cells_y, free & ~mine)] = j
    if (band_of < 0).any():
        return None

    # Touching bands within the neighbour limit.
    for a in range(k):
        for b in range(a + 1, k):
            if abs(values[a] - values[b]) <= max_diff:
                continue
            if regions[a].buffer(1e-7).intersects(regions[b]):
                return None

    tree = shapely.STRtree(faces)
    face_val_arr = np.asarray(face_val)

    def region_of(x, y):
        # The value of the first face (in the tree's order) holding each point,
        # as a query point by point would give; -1 where none does.
        which, hit = tree.query(shapely.points(x, y), predicate="intersects")
        out = np.full(len(x), -1)
        pts, first = np.unique(which, return_index=True)
        out[pts] = face_val_arr[hit[first]]
        return out

    eps = 1e-4
    lines: list[list[LineString]] = [[] for _ in range(k - 1)]
    kept_parts = []
    for part in parts:
        pairs = [(a, b) for a, b in _side_values(part.cutter, region_of, eps) if a != b]
        if not pairs:
            continue  # both sides took the same value: the line is not needed
        kinds = {tuple(sorted(p)) for p in pairs}
        if len(kinds) != 1:
            return None
        lo_j, hi_j = next(iter(kinds))
        if hi_j != lo_j + 1:
            return None
        lines[lo_j].append(part.line)
        kept_parts.append(part)

    polys = [shapely.make_valid(regions[j].intersection(area_polygon)) for j in range(k)]
    keep = [j for j in range(k) if not polys[j].is_empty and polys[j].area > 1e-9]
    if not keep or any(b != a + 1 for a, b in zip(keep[:-1], keep[1:])):
        return None
    bands = []
    mid = (cells_hi + cells_lo) / 2
    for j in keep:
        sel = band_of == j
        v = values[j]
        if sel.any():
            hi, lo = float(cells_hi[sel].max()), float(cells_lo[sel].min())
            lower, upper = feasible_interval(hi, lo, tol)
            bands.append(Band(v, lower, upper, v, hi, lo, float(mid[sel].min()), float(mid[sel].max()), int(sel.sum())))
        else:
            bands.append(Band(v, v, v, v, float(v), float(v), np.nan, np.nan, 0))
    out_lines: list[BaseGeometry | None] = []
    for a in keep[:-1]:
        ls = lines[a]
        out_lines.append(None if not ls else ls[0] if len(ls) == 1 else shapely.MultiLineString(ls))
    # Each cell's band among those kept (-1 for a band that was dropped).
    remap = np.full(k, -1)
    remap[keep] = np.arange(len(keep))
    cell_band = remap[band_of]
    return StraightPiece(
        [values[j] for j in keep], bands, [polys[j] for j in keep], out_lines, kept_parts, cell_band, radius_km
    )
