"""Draw split lines through named points (aerodromes and navaids).

The banding step gives split lines as isobars. A BoM message describes each
split line by a few points, "coordinates or PCA locations". This module
replaces each isobar by a straight line of at most three points (or, where
no line can do it, a circle round a point), moves its corners onto nearby
named points, and re-draws the bands from those lines, so the map and the
message describe the same split.

Moving a line moves grid points from one band to the next. A drawing is
kept only if every band still has a whole-hPa value that is within the
tolerance of all its low-level points, and neighbouring bands can still be
within the neighbour limit. Every snap radius and line shape that holds is
scored (:mod:`areaqnh.scoring`) and the lowest is used; at radius 0 the
corners stay as coordinates.
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
import math
import os
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry

from .bands import Band, feasible_interval
from .geometry import Gazetteer, format_point, haversine_km, is_closed

try:
    from . import _fast as _fast_mod

    _fast = None if os.environ.get("AREAQNH_NATIVE", "1") == "0" else _fast_mod
except ImportError:  # pragma: no cover - pure-Python fallback
    _fast = None

SNAP_RADII_KM = (75.0, 50.0, 30.0, 15.0, 0.0)
SNAP_SHAPES = ((None, 3), (1.0, 3), (None, 2))
"""``(simplify_deg, max_points)`` pairs tried for each split line: the line
of at most three points (``A/B/C``, easy to read out and to draw from the
message) that stays closest to the guide (``None``), a coarser one, and a
straight line between two points."""


def _max_perp_dist(pts: np.ndarray) -> tuple[int, float]:
    """Index and perpendicular distance of the vertex furthest from chord (pts[0], pts[-1])."""
    a, b = pts[0], pts[-1]
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy)
    if length == 0.0:
        d = np.hypot(pts[:, 0] - a[0], pts[:, 1] - a[1])
    else:
        d = np.abs((pts[:, 0] - a[0]) * dy - (pts[:, 1] - a[1]) * dx) / length
    k = int(np.argmax(d))
    return k, float(d[k])


def line_vertices(line: LineString, simplify_deg: float | None = None, max_points: int = 3):
    """A few corners that describe ``line``; ``closed`` for rings."""
    closed = is_closed(line)
    if simplify_deg is None and not closed:
        pts = np.asarray(line.coords, dtype=float)
        if len(pts) <= max_points:
            return [tuple(map(float, c)) for c in pts], False
        if max_points == 2:
            return [(float(pts[0, 0]), float(pts[0, 1])), (float(pts[-1, 0]), float(pts[-1, 1]))], False
        if max_points == 3:
            k, d_main = _max_perp_dist(pts)
            if d_main <= 0.0:
                return [(float(pts[0, 0]), float(pts[0, 1])), (float(pts[-1, 0]), float(pts[-1, 1]))], False
            if 0 < k < len(pts) - 1 and d_main < 4.0:
                _, d1 = _max_perp_dist(pts[: k + 1])
                _, d2 = _max_perp_dist(pts[k:])
                if d1 < d_main - 1e-12 and d2 < d_main - 1e-12:
                    return [
                        (float(pts[0, 0]), float(pts[0, 1])),
                        (float(pts[k, 0]), float(pts[k, 1])),
                        (float(pts[-1, 0]), float(pts[-1, 1])),
                    ], False
    if simplify_deg is None:
        simplify_deg = _tightest_simplify(line, max_points + (1 if closed else 0))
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


def _tightest_simplify(line: LineString, max_points: int) -> float:
    """The smallest simplification tolerance that leaves at most ``max_points`` corners."""
    lo_t, hi_t = 0.0, 4.0
    for _ in range(20):
        t = (lo_t + hi_t) / 2
        if len(line.simplify(t, preserve_topology=False).coords) <= max_points:
            hi_t = t
        else:
            lo_t = t
    return hi_t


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
    """Push both ends of an open line outwards so it cuts a polygon."""
    (x0, y0), (x1, y1) = coords[0], coords[1]
    (xa, ya), (xb, yb) = coords[-2], coords[-1]

    def push(px, py, qx, qy):
        dx, dy = px - qx, py - qy
        n = math.hypot(dx, dy) or 1.0
        return px + dx / n * dist, py + dy / n * dist

    return [push(x0, y0, x1, y1), *coords, push(xb, yb, xa, ya)]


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


# ---------------------------------------------------------------------------
# Straight split lines for every boundary
# ---------------------------------------------------------------------------

NM_KM = 1.852
CIRCLE_STEP_NM = 5
"""Circle radii are written in whole multiples of this many nautical miles."""


EXTRA_CIRCLES = 3
"""Circles a fitted cyclone may have beyond its closed isobars."""
EXTRA_CIRCLE_COST = 50.0
"""What one more circle (or one fewer) costs the fit, in NM of radius."""



@dataclass
class SplitPart:
    """One written split line: a straight line of up to three points, or a circle."""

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
    memo: dict = dataclasses.field(default_factory=dict, repr=False, compare=False)
    """Values worked out from this part alone (its WKB, sample points and
    the like), kept by the code that needs them. Never part of the result."""


@dataclass
class StraightPiece:
    values: list[int]
    bands: list[Band]
    polygons: list[BaseGeometry]
    lines: list[BaseGeometry | None]
    parts: list[SplitPart]
    cell_band: np.ndarray
    radius_km: float
    band_cells: list | None = None
    """One key per band, when the caller passed a cache: two results of
    one piece whose bands have the same key hold the same cells there.
    ``None`` when that is not known."""


def circle_text(radius_nm: int, centre: str) -> str:
    return f"{radius_nm}NM OF {centre}"


def _km_to_deg(lat: float) -> tuple[float, float]:
    """Degrees of longitude and latitude per km at ``lat``."""
    dlat = 1.0 / 111.195
    return dlat / max(math.cos(math.radians(lat)), 0.05), dlat


def circle_ring(lon: float, lat: float, radius_km: float, n: int = 48) -> LineString:
    """Closed ring of a circle on the ground, ``radius_km`` round a point.

    The same ring comes back for the same arguments (geometries are not
    changed in place, so sharing one is safe).
    """
    return _circle_ring(float(lon), float(lat), float(radius_km), int(n))


@functools.lru_cache(maxsize=16384)
def _circle_ring(lon: float, lat: float, radius_km: float, n: int) -> LineString:
    dx, dy = _km_to_deg(lat)
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    coords = np.empty((n + 1, 2))
    coords[:n, 0] = lon + radius_km * dx * np.cos(t)
    coords[:n, 1] = lat + radius_km * dy * np.sin(t)
    coords[n] = coords[0]
    return shapely.linestrings(coords)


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
        inner = [
            q for q in rings.values()
            if not q.is_empty and poly.covers(q.representative_point()) and q.area <= poly.area
        ]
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
    cache: dict | None = None,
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

    ``cache`` is a dict the caller keeps while it calls with the same
    isobars, band polygons and area (one :func:`~areaqnh.solver._snap`):
    the rings' centres, the band inside each ring, and whether a circle
    lies within the area or crosses ``avoid`` depend only on those and are
    then worked out once. So are, for the same cells too (the same arrays),
    the bins round a centre and, for the same values and limits, the circles
    chosen where the same radii are open to them.
    """
    if cache is None:
        cache = {}
    held = cache.setdefault("held", {})

    def uid(obj) -> int:
        # Kept in the cache so that its id stays its own.
        held.setdefault(id(obj), obj)
        return id(obj)

    def memo(key, make):
        if key not in cache:
            cache[key] = make()
        return cache[key]

    parts_key = tuple(uid(p) for p in contour_parts)
    polys_key = tuple(uid(p) for p in contour_polys)
    cells_key = (uid(cells_x), uid(cells_y), uid(cells_hi), uid(cells_lo))
    centres = memo(("fit centres", parts_key), lambda: _ring_centres(contour_parts))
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
        # Band inside each ring, and the band outside the outermost one.
        def bands_inside(members=members):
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
            return inner, j_out

        got = memo(("fit bands", parts_key, polys_key, tuple(members)), bands_inside)
        if got is None:
            return None
        inner, j_out = got

        m = len(members)

        def bins(cx=cx, cy=cy, members=members):
            """What the cells and the rings give, whatever the other lines."""
            dx, dy = _km_to_deg(cy)
            dist_nm = np.hypot((cells_x - cx) / dx, (cells_y - cy) / dy) / NM_KM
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
            # The same, only for points inside the outermost closed isobar: past
            # the last circle these must take the value outside the rings.
            outer_poly = shapely.make_valid(Polygon(contour_parts[members[-1]]))
            shapely.prepare(outer_poly)
            in_scope = inside & shapely.contains_xy(outer_poly, cells_x, cells_y)
            s_hi = np.full(n_r + 1, -np.inf)
            s_lo = np.full(n_r + 1, np.inf)
            np.maximum.at(s_hi, bin_of[in_scope], cells_hi[in_scope])
            np.minimum.at(s_lo, bin_of[in_scope], cells_lo[in_scope])
            tail_hi = np.maximum.accumulate(s_hi[::-1])[::-1]
            tail_lo = np.minimum.accumulate(s_lo[::-1])[::-1]
            # Sample spacing, in bins: the nearest sample points a circle passes between.
            if cells_x.size > 1:
                gaps = np.diff(np.unique(np.round(cells_x, 9)))
                spacing_nm = float(gaps.min()) / dx / NM_KM if gaps.size else step_nm
            else:
                spacing_nm = step_nm
            pad = max(1, math.ceil(spacing_nm / step_nm))
            # Each circle as near its isobar as it can be (area-equivalent radius).
            target = []
            for n in members:
                poly = shapely.make_valid(Polygon(contour_parts[n]))
                ddx, ddy = _km_to_deg(cy)
                target.append(math.sqrt(poly.area / (ddx * ddy) / math.pi) / NM_KM)
            scope = shapely.make_valid(Polygon(contour_parts[members[-1]])).buffer(0.1)
            return n_r, radii_nm, b_hi, b_lo, tail_hi, tail_lo, pad, target, scope

        n_r, radii_nm, b_hi, b_lo, tail_hi, tail_lo, pad, target, scope = memo(
            ("fit bins", parts_key, cells_key, cx, cy, tuple(members), step_nm), bins
        )
        ring_km = [float(max(r, step_nm) * NM_KM) for r in radii_nm]
        area_key = uid(area)

        def _check_within(km: float) -> bool:
            return memo(
                ("fit within", cx, cy, km, area_key),
                lambda km=km: bool(Polygon(circle_ring(cx, cy, km)).within(area)),
            )

        # Concentric 48-gons are nested: within(area) is monotone in radius,
        # so binary search finds the cutoff in O(log n_r) GEOS calls.
        lo_w, hi_w = 0, len(ring_km)
        while lo_w < hi_w:
            mid_w = (lo_w + hi_w) // 2
            if _check_within(ring_km[mid_w]):
                lo_w = mid_w + 1
            else:
                hi_w = mid_w
        within = [i < lo_w for i in range(len(ring_km))]
        # A circle must not cross the other split lines (isobars that are
        # not rings round this centre): the region between would touch
        # values more than ``max_diff`` apart.
        if avoid is None:
            others = [p for k, p in enumerate(contour_parts) if k not in members]
            avoid = shapely.unary_union(others) if others else None
        avoid_key = None if avoid is None else avoid.wkb
        if avoid is None or avoid.is_empty:
            crosses = [False] * len(ring_km)
        else:
            shapely.prepare(avoid)
            dx_c, dy_c = _km_to_deg(cy)
            ax0, ay0, ax1, ay1 = avoid.bounds
            # Quick lower/upper bound on scaled-km distance from (cx, cy) to avoid's bbox.
            near_dx = 0.0 if ax0 <= cx <= ax1 else min(abs(cx - ax0), abs(cx - ax1))
            near_dy = 0.0 if ay0 <= cy <= ay1 else min(abs(cy - ay0), abs(cy - ay1))
            min_avoid_km = math.hypot(near_dx / dx_c, near_dy / dy_c) - 1e-3
            far_dx = max(abs(cx - ax0), abs(cx - ax1))
            far_dy = max(abs(cy - ay0), abs(cy - ay1))
            max_avoid_km = math.hypot(far_dx / dx_c, far_dy / dy_c) + 1e-3
            crosses = [
                (min_avoid_km <= km <= max_avoid_km) and memo(
                    ("fit crosses", cx, cy, km, avoid_key),
                    lambda km=km: bool(avoid.intersects(circle_ring(cx, cy, km))),
                )
                for km in ring_km
            ]

        n_new = len(new_values)

        def chain_of(cx=cx, cy=cy, members=members, inner=inner, j_out=j_out, n_new=n_new):
            """``(isobars left without a circle, [(key, band, radius, value)])``, or ``None``."""
            extra = EXTRA_CIRCLES
            v_out = values[j_out]
            if _fast is not None and n_r > 1:
                raw_chain = _fast.fit_circles_chain(
                    np.ascontiguousarray(b_hi, dtype=np.float64),
                    np.ascontiguousarray(b_lo, dtype=np.float64),
                    np.ascontiguousarray(radii_nm, dtype=np.int64),
                    np.ascontiguousarray(target, dtype=np.float64),
                    np.asarray(within, dtype=np.uint8),
                    np.asarray(crosses, dtype=np.uint8),
                    np.asarray(values, dtype=np.int64),
                    np.asarray(inner, dtype=np.int64),
                    np.ascontiguousarray(tail_hi, dtype=np.float64),
                    np.ascontiguousarray(tail_lo, dtype=np.float64),
                    int(n_r),
                    int(m),
                    int(len(values)),
                    int(extra),
                    int(pad),
                    int(j_out),
                    int(max_diff),
                    float(tol),
                    float(EXTRA_CIRCLE_COST),
                )
                if raw_chain is None:
                    return None
                last = raw_chain[-1][0]
                chain = []
                for i, b, lo_v, hi_v in raw_chain:
                    if i < m:
                        key, j = members[i], inner[i]
                    else:
                        key, j = ("extra", cx, cy, i), len(values) + n_new + (i - m)
                    chain.append((key, j, int(radii_nm[b]), (lo_v, hi_v)))
            else:
                BIG = 10**6
                best: list[dict[int, tuple[float, int, tuple[int, int]]]] = [dict() for _ in range(m + extra)]
                starts = {0: (0.0, -1, (-BIG, BIG))}
                for i in range(m + extra):
                    j = inner[i] if i < m else None
                    for a, (cost_a, _, (pv_lo, pv_hi)) in starts.items():
                        a0 = max(a - pad, 0)
                        h = float(b_hi[a0:a].max()) if a > a0 else -np.inf
                        low = float(b_lo[a0:a].min()) if a > a0 else np.inf
                        for b in range(a + 1, n_r):
                            top = min(b - 1 + pad, n_r - 1)
                            h = max(h, float(b_hi[b - 1:top + 1].max()))
                            low = min(low, float(b_lo[b - 1:top + 1].min()))
                            lo_v = math.ceil(h - tol - 1e-9) if h > -np.inf else -BIG
                            hi_v = math.floor(low + tol + 1e-9) if low < np.inf else BIG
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

                def tail_ok(b: int) -> bool:
                    k = max(b - pad, 0)
                    return tail_hi[k] - v_out <= tol + 1e-9 and v_out - tail_lo[k] <= tol + 1e-9

                ends = [
                    (c + (m - 1 - i) * EXTRA_CIRCLE_COST if i < m - 1 else c, i, b)
                    for i in range(m + extra)
                    for b, (c, _, (lo_v, hi_v)) in best[i].items()
                    if lo_v - max_diff <= v_out <= hi_v + max_diff and tail_ok(b)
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
                        key, j = ("extra", cx, cy, i), len(values) + n_new + (i - m)
                    chain.append((key, j, int(radii_nm[b]), interval))
                    b = a
                chain.reverse()
            # Values: as near the ones they replace as the chain allows, the
            # last within ``max_diff`` of the value outside.
            bounds = [list(iv) for _, _, _, iv in chain] + [[v_out, v_out]]
            for i in range(len(bounds) - 2, -1, -1):
                bounds[i][0] = max(bounds[i][0], bounds[i + 1][0] - max_diff)
                bounds[i][1] = min(bounds[i][1], bounds[i + 1][1] + max_diff)
                if bounds[i][0] > bounds[i][1]:
                    return None
            chosen = []
            for i, (_key, j, _r, _) in enumerate(chain):
                lo_v, hi_v = bounds[i]
                if chosen:
                    lo_v, hi_v = max(lo_v, chosen[-1] - max_diff), min(hi_v, chosen[-1] + max_diff)
                if lo_v > hi_v:
                    return None
                want = values[j] if j < len(values) else (lo_v + hi_v) // 2
                chosen.append(int(min(max(want, lo_v), hi_v)))
            return members[last + 1:], [(key, j, r, v) for (key, j, r, _), v in zip(chain, chosen)]

        got = memo(
            (
                "fit chain", parts_key, polys_key, cells_key, cx, cy, tuple(members), step_nm,
                tuple(values), tol, max_diff, tuple(within), tuple(crosses), len(new_values),
            ),
            chain_of,
        )
        if got is None:
            return None
        for n in got[0]:
            circles[n] = None  # an isobar no circle stands in for
        for key, j, r, v in got[1]:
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
    cache: dict | None = None,
) -> list[SplitPart] | None:
    """Straight versions of contour pieces.

    An open isobar becomes a straight line of up to three points. A closed isobar
    (round a high or low) becomes, by ``ring_mode``:

    * ``line``: a straight line that cuts its region off (see
      :func:`_ring_as_line`), so the message stays all lines;
    * ``circle``: a circle round a point (``WITHIN 30NM OF YSSY``).

    A split is never issued as a polygon ring.

    ``overrides`` maps ``(part index, corner index)`` to a snap radius for
    that one corner, in place of ``radius_km``. ``circles`` gives fitted
    circles by part index (see :func:`fit_circles`).

    ``cache`` is a dict the caller keeps while it calls with the same
    isobars, gazetteer, zone and area (one :func:`~areaqnh.solver._snap`).
    Each step below depends only on its own arguments, so a step met before
    is looked up instead of worked out again, and a line drawn through the
    same corners comes back as the same :class:`SplitPart` object. Callers
    must treat the parts as read-only.
    """
    if cache is None:
        cache = {}
    # The isobars are kept in the cache so that their ids stay theirs.
    held = cache.setdefault("held", {})

    def pid(part) -> int:
        held.setdefault(id(part), part)
        return id(part)

    def memo(key, make):
        if key not in cache:
            cache[key] = make()
        return cache[key]

    out = []
    centres = (
        memo(("centres", tuple(pid(p) for p in contour_parts)), lambda: _ring_centres(contour_parts))
        if ring_mode == "circle" else {}
    )
    cut_area = area if area is not None else zone

    def ring_cutter(cx, cy, nm):
        def make():
            ring = circle_ring(cx, cy, nm * NM_KM)
            return ring, shapely.make_valid(ring.intersection(zone))
        return memo(("ring", cx, cy, nm), make)

    for n, part in enumerate(contour_parts):
        corners, closed = memo(
            ("vertices", pid(part), simplify_deg, max_points),
            lambda: line_vertices(part, simplify_deg, max_points),
        )
        if closed and ring_mode == "circle" and circles and n in circles:
            if circles[n] is None:
                continue
            cx, cy, label, nm, j, scope = circles[n]
            ring, cutter = ring_cutter(cx, cy, nm)
            if cutter.is_empty:
                return None
            out.append(SplitPart(ring, [label], circle_text(nm, label), cutter, inside=j, scope=scope, noding=ring))
            continue
        if closed and ring_mode == "circle":
            def circle_part(part=part, n=n):
                made = _circle_for(part, gazetteer, radius_km, centres.get(n))
                if made is None:
                    return None
                ring, label, text = made
                cutter = shapely.make_valid(ring.intersection(zone))
                if cutter.is_empty:
                    return None
                return SplitPart(ring, [label], text, cutter, noding=ring)

            made = memo(("circle", pid(part), radius_km, centres.get(n)), circle_part)
            if made is None:
                return None
            out.append(made)
            continue
        if closed and ring_mode == "line":
            ends = memo(
                ("ring line", pid(part), angle), lambda: _ring_as_line(part, cut_area, angle)
            )
            if ends is None:
                return None
            corners, closed = ends, False
        # The radius of each corner decides where it goes.
        radii = tuple(
            overrides.get((n, i), radius_km) if overrides else radius_km for i in range(len(corners))
        )
        key = ("part", tuple(corners), closed, radii)
        if key not in cache:
            cache[key] = _drawn_part(corners, closed, gazetteer, radii, zone)
        made = cache[key]
        if made is None:
            return None
        out.append(made)
    for key, fit in (circles or {}).items():
        if not (isinstance(key, tuple) and key[0] == "extra") or fit is None:
            continue
        cx, cy, label, nm, j, scope = fit
        ring, cutter = ring_cutter(cx, cy, nm)
        if cutter.is_empty:
            return None
        out.append(SplitPart(ring, [label], circle_text(nm, label), cutter, inside=j, scope=scope, noding=ring))
    return out


def _drawn_part(corners, closed: bool, gazetteer, radii: tuple, zone: BaseGeometry) -> SplitPart | None:
    """The line through ``corners``, each snapped within its radius.

    :func:`make_parts` turns every closed isobar into a straight line or a
    circle first, so ``closed`` is always False from the solver."""
    snapped, names = snap_vertices(corners, gazetteer, lambda i: radii[i])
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
    return SplitPart(line, names, "/".join(names), cutter, noding=noding)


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


def _side_points(cutter: BaseGeometry, eps: float) -> tuple[np.ndarray, np.ndarray]:
    """Points ``eps`` to either side of ``cutter``, three pairs per segment.

    Even entries are on one side, odd entries on the other.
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
    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)


NEAR_LINE_DEG = 1e-5
"""Cells nearer than this to a split line or the zone's edge are tested
against the grown band regions one by one (see :func:`straight_piece`)."""

EDGE_DEG = 1e-9
"""A cell this near (in x) to where a polygon's edge crosses its row is
tested by GEOS; cells further off are placed by counting crossings."""


RASTER_MIN_CELLS = 64 if _fast is not None else 4000
"""Fewer cells than this in the rows a face spans: GEOS tests them faster."""


class _CellRows:
    """The cells as rows of a grid, to find those in a polygon or near a line fast.

    ``x`` and ``y`` are the cells' coordinates. When they come row by row
    (equal ``y``) with ``x`` rising along each row, as the cells of a grid
    do, ``ok`` is True and the two searches below work on whole rows.
    Otherwise ``ok`` is False and callers use the plain tests.
    """

    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x, self.y = x, y
        self.n = x.size
        self.ok = False
        if x.ndim != 1 or x.size == 0 or not (np.isfinite(x).all() and np.isfinite(y).all()):
            return
        self.ux, col = np.unique(x, return_inverse=True)
        self.uy, row = np.unique(y, return_inverse=True)
        n_rows, n_cols = self.uy.size, self.ux.size
        if n_rows * (n_cols + 1) > 20_000_000:
            return
        # cum[r, c]: cells of row r in columns before c.
        has = np.zeros((n_rows, n_cols + 1), dtype=np.int64)
        np.add.at(has, (row, col + 1), 1)
        if has.max() > 1:
            return  # two cells at one place
        self.cum = np.ascontiguousarray(np.cumsum(has, axis=1), dtype=np.int64)
        self.start = np.ascontiguousarray(np.concatenate([[0], np.cumsum(self.cum[:, -1])]), dtype=np.int64)
        # Rows one after the other, each from west to east: the cell at
        # (r, c) is then number start[r] + cum[r, c].
        if not np.array_equal(self.start[row] + self.cum[row, col], np.arange(self.n)):
            return
        self.ux = np.ascontiguousarray(self.ux, dtype=np.float64)
        self.uy = np.ascontiguousarray(self.uy, dtype=np.float64)
        self._row = row
        self._col = col
        self.ok = True

    def _cells(self, rows: np.ndarray, c0: np.ndarray, c1: np.ndarray) -> np.ndarray:
        """Cells of each row ``rows[i]`` in columns ``c0[i] <= c < c1[i]``."""
        some = c1 > c0
        if not some.any():
            return np.empty(0, dtype=np.int64)
        rows, c0, c1 = rows[some], c0[some], c1[some]
        lo = self.start[rows] + self.cum[rows, c0]
        hi = self.start[rows] + self.cum[rows, c1]
        some = hi > lo
        if not some.any():
            return np.empty(0, dtype=np.int64)
        return np.concatenate([np.arange(a, b) for a, b in zip(lo[some].tolist(), hi[some].tolist())])

    def inside(self, geom: BaseGeometry, claimed: np.ndarray | None = None) -> np.ndarray | None:
        """Indices of the cells ``shapely.contains_xy(geom, x, y)`` holds, or ``None``.

        ``None`` when the rows are not usable or ``geom`` is not a polygon
        or multipolygon. Cells marked in ``claimed`` are left out (the
        caller knows they are not in ``geom``).

        With few cells in the rows that ``geom`` spans, those inside its
        box are tested by GEOS. With many, a cell is inside when an odd
        number of the outline's edges cross its row to the west of it. An
        edge counts for a row when one end is above the row and the other
        is not, which is decided without any arithmetic. Where it crosses
        is worked out in floating point, to within about 1e-12 degrees
        (differences of two coordinates are rounded once, and nothing is
        divided by a difference that the product does not cancel). So every
        cell further than :data:`EDGE_DEG` from all the crossings of its
        row, from every edge that lies along the row and from every corner
        on the row, is placed as exact arithmetic would place it, which is
        what GEOS does; the few cells nearer are handed to GEOS.
        """
        if not self.ok or geom.geom_type not in ("Polygon", "MultiPolygon") or geom.is_empty:
            return None
        uy, ux = self.uy, self.ux
        minx, miny, maxx, maxy = geom.bounds
        r_lo, r_hi = int(uy.searchsorted(miny, "left")), int(uy.searchsorted(maxy, "right"))
        base, top = int(self.start[r_lo]), int(self.start[r_hi])
        if top <= base:
            return np.empty(0, dtype=np.int64)
        if top - base <= RASTER_MIN_CELLS:
            xs = self.x[base:top]
            box = (xs >= minx) & (xs <= maxx)
            if claimed is not None:
                box &= ~claimed[base:top]
            cand = box.nonzero()[0] + base
            if not cand.size:
                return cand
            return cand[shapely.contains_xy(geom, self.x[cand], self.y[cand])]
        if geom.geom_type == "Polygon" and not shapely.get_num_interior_rings(geom):
            coords = shapely.get_coordinates(geom)
            x0, y0, x1, y1 = coords[:-1, 0], coords[:-1, 1], coords[1:, 0], coords[1:, 1]
        else:
            coords, ring = shapely.get_coordinates(
                shapely.get_rings(shapely.get_parts(geom)), return_index=True
            )
            same = ring[1:] == ring[:-1]
            x0, y0, x1, y1 = coords[:-1, 0][same], coords[:-1, 1][same], coords[1:, 0][same], coords[1:, 1][same]
        if len(coords) == 0 or not np.isfinite(coords).all():
            return None
        if _fast is not None:
            cl_arg = None if claimed is None else np.ascontiguousarray(claimed, dtype=np.uint8)
            in_b, db_b = _fast.poly_inside_rows(
                np.ascontiguousarray(x0, dtype=np.float64),
                np.ascontiguousarray(y0, dtype=np.float64),
                np.ascontiguousarray(x1, dtype=np.float64),
                np.ascontiguousarray(y1, dtype=np.float64),
                np.ascontiguousarray(coords[:, 0], dtype=np.float64),
                np.ascontiguousarray(coords[:, 1], dtype=np.float64),
                int(x0.size),
                int(coords.shape[0]),
                uy,
                ux,
                self.cum,
                self.start,
                cl_arg,
                int(uy.size),
                int(ux.size),
                float(miny),
                float(maxy),
                float(EDGE_DEG),
            )
            inside = np.frombuffer(in_b, dtype=np.int64)
            if not db_b:
                return inside.copy()
            doubt = np.unique(np.frombuffer(db_b, dtype=np.int64))
            if claimed is not None:
                doubt = doubt[~claimed[doubt]]
            if doubt.size:
                doubt = doubt[shapely.contains_xy(geom, self.x[doubt], self.y[doubt])]
            if not doubt.size:
                return inside.copy()
            if not inside.size:
                return doubt
            return np.sort(np.concatenate([inside, doubt]))
        out = np.zeros(top - base, dtype=bool)
        doubt = []
        # Rows each edge counts for: lower end <= row < upper end.
        a = uy.searchsorted(np.minimum(y0, y1), "left")
        count = uy.searchsorted(np.maximum(y0, y1), "left") - a
        total = int(count.sum())
        if total:
            edge = np.repeat(np.arange(count.size), count)
            rows = a[edge] + (np.arange(total) - (np.cumsum(count) - count)[edge])
            ex0, ey0 = x0[edge], y0[edge]
            xc = ex0 + (uy[rows] - ey0) * ((x1[edge] - ex0) / (y1[edge] - ey0))
            c_left = ux.searchsorted(xc - EDGE_DEG, "right")
            c_right = ux.searchsorted(xc + EDGE_DEG, "left")
            flips = np.bincount(self.start[rows] + self.cum[rows, c_right] - base, minlength=top - base + 1)
            out = (flips[: top - base].cumsum() & 1).astype(bool)
            if (c_right > c_left).any():
                doubt.append(self._cells(rows, c_left, c_right))
        # Corners that lie on a row (a corner at the top of the outline is
        # on its row without any edge counting for it), and edges that lie
        # along a row.
        rows = uy.searchsorted(coords[:, 1], "left")
        on = uy[np.minimum(rows, uy.size - 1)] == coords[:, 1]
        if on.any():
            vx, v_rows = coords[on, 0], rows[on]
            doubt.append(
                self._cells(v_rows, ux.searchsorted(vx - EDGE_DEG, "left"), ux.searchsorted(vx + EDGE_DEG, "right"))
            )
            flat = np.flatnonzero(y0 == y1)
            if flat.size:
                fy = y0[flat]
                f_rows = uy.searchsorted(fy, "left")
                hit = uy[np.minimum(f_rows, uy.size - 1)] == fy
                if hit.any():
                    flat, f_rows = flat[hit], f_rows[hit]
                    c0 = ux.searchsorted(np.minimum(x0[flat], x1[flat]) - EDGE_DEG, "left")
                    c1 = ux.searchsorted(np.maximum(x0[flat], x1[flat]) + EDGE_DEG, "right")
                    doubt.append(self._cells(f_rows, c0, c1))
        for idx in doubt:
            if idx.size:
                out[idx - base] = shapely.contains_xy(geom, self.x[idx], self.y[idx])
        if claimed is not None:
            out &= ~claimed[base:top]
        return out.nonzero()[0] + base

    def near(self, geom: BaseGeometry, dist: float) -> np.ndarray | None:
        """A few cells that include every one within ``dist`` of the linework of ``geom``."""
        if not self.ok:
            return None
        found = []
        uy, ux = self.uy, self.ux
        for g in shapely.get_parts(geom).tolist():
            c = shapely.get_coordinates(g)
            if len(c) == 0 or not np.isfinite(c).all():
                continue
            if len(c) == 1:
                c = np.vstack([c, c])
            for (ax, ay), (bx, by) in zip(c[:-1].tolist(), c[1:].tolist()):
                r0 = int(np.searchsorted(uy, min(ay, by) - 2 * dist, "left"))
                r1 = int(np.searchsorted(uy, max(ay, by) + 2 * dist, "right"))
                if r1 <= r0:
                    continue
                rows = np.arange(r0, r1)
                west, east = min(ax, bx) - 2 * dist, max(ax, bx) + 2 * dist
                dy = by - ay
                if dy != 0:
                    # Within ``dist`` of the segment means within this much,
                    # along the row, of where its straight line crosses it.
                    half = 2 * dist * math.hypot(bx - ax, dy) / abs(dy) + 1e-9
                    xc = ax + (uy[rows] - ay) * ((bx - ax) / dy)
                    c0 = np.searchsorted(ux, np.maximum(xc - half, west), "left")
                    c1 = np.searchsorted(ux, np.minimum(xc + half, east), "right")
                else:
                    c0 = np.full(rows.size, np.searchsorted(ux, west, "left"))
                    c1 = np.full(rows.size, np.searchsorted(ux, east, "right"))
                found.append(self._cells(rows, c0, c1))
        found = [f for f in found if f.size]
        return np.unique(np.concatenate(found)) if found else np.empty(0, dtype=np.int64)


def _geom_segments(geom: BaseGeometry) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Segment endpoints ``(sx0, sy0, sx1, sy1)`` of a geometry, or ``None`` if non-finite."""
    x0s, y0s, x1s, y1s = [], [], [], []
    if geom is not None and not geom.is_empty:
        for g in shapely.get_parts(geom).tolist():
            c = shapely.get_coordinates(g)
            if len(c) == 0:
                continue
            if not np.isfinite(c).all():
                return None
            if len(c) == 1:
                x0s.append(c[:, 0])
                y0s.append(c[:, 1])
                x1s.append(c[:, 0])
                y1s.append(c[:, 1])
            else:
                x0s.append(c[:-1, 0])
                y0s.append(c[:-1, 1])
                x1s.append(c[1:, 0])
                y1s.append(c[1:, 1])
    if x0s:
        return (
            np.ascontiguousarray(np.concatenate(x0s), dtype=np.float64),
            np.ascontiguousarray(np.concatenate(y0s), dtype=np.float64),
            np.ascontiguousarray(np.concatenate(x1s), dtype=np.float64),
            np.ascontiguousarray(np.concatenate(y1s), dtype=np.float64),
        )
    empty = np.empty(0, dtype=np.float64)
    return empty, empty, empty, empty


def _near_lines(
    geom: BaseGeometry, x: np.ndarray, y: np.ndarray, dist: float, rows: _CellRows | None = None
) -> np.ndarray:
    """Indices of the points within ``dist`` of the linework of ``geom``.

    Never leaves out a point that is within ``dist``; consecutive
    coordinates of each part are taken as segments (for a polygon that adds
    a few segments that are not there, so a few extra points at most).
    With ``rows`` only the cells near where each segment crosses a row are
    looked at.
    """
    if geom is None or geom.is_empty or x.size == 0:
        return np.empty(0, dtype=np.int64)
    if _fast is not None and rows is not None and rows.ok:
        segs = _geom_segments(geom)
        if segs is not None:
            sx0, sy0, sx1, sy1 = segs
            if sx0.size == 0:
                return np.empty(0, dtype=np.int64)
            raw = _fast.near_lines_rows(
                sx0,
                sy0,
                sx1,
                sy1,
                int(sx0.size),
                rows.uy,
                rows.ux,
                rows.cum,
                rows.start,
                int(rows.uy.size),
                int(rows.ux.size),
                np.ascontiguousarray(rows.x, dtype=np.float64),
                np.ascontiguousarray(rows.y, dtype=np.float64),
                int(rows.n),
                float(dist),
            )
            return np.frombuffer(raw, dtype=np.int64).copy() if raw else np.empty(0, dtype=np.int64)
    near = np.zeros(x.shape, dtype=bool)
    among = rows.near(geom, dist) if rows is not None else None
    if among is not None:
        if not among.size:
            return among
        x, y = x[among], y[among]
        near = np.zeros(x.shape, dtype=bool)
    for g in shapely.get_parts(geom).tolist():
        c = shapely.get_coordinates(g)
        if len(c) == 0:
            continue
        if len(c) == 1:
            c = np.vstack([c, c])
        for (ax, ay), (bx, by) in zip(c[:-1].tolist(), c[1:].tolist()):
            dx, dy = bx - ax, by - ay
            L2 = dx * dx + dy * dy
            # Quick test first: the distance to the whole straight line
            # (times the segment's length), with room to spare for rounding.
            cand = np.flatnonzero(
                np.abs((x - ax) * dy - (y - ay) * dx) <= 2.0 * dist * math.sqrt(L2) + 1e-9
            )
            if not cand.size:
                continue
            px, py = x[cand] - ax, y[cand] - ay
            t = np.clip((px * dx + py * dy) / (L2 if L2 > 0 else 1.0), 0.0, 1.0)
            ex, ey = px - t * dx, py - t * dy
            near[cand[(ex * ex + ey * ey) <= dist * dist]] = True
    return np.flatnonzero(near) if among is None else among[near]


_SIDE_IDS = itertools.count()
"""A number for each line's side samples, to look them up per face."""

SIDE_EPS = 1e-4
"""How far to either side of a line, in degrees, its two sides are sampled."""


def side_samples(part: SplitPart) -> tuple:
    """Points either side of ``part``: ``(count, their box, a number, xs, ys)``, worked out once."""
    side = part.memo.get("side points")
    if side is None:
        xs, ys = _side_points(part.cutter, SIDE_EPS)
        xs = np.ascontiguousarray(xs, dtype=np.float64)
        ys = np.ascontiguousarray(ys, dtype=np.float64)
        box = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())) if xs.size else None
        side = part.memo["side points"] = (xs.size, box, next(_SIDE_IDS), xs, ys)
    return side


def _part_segments(part: SplitPart) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cached segment endpoints ``(sx0, sy0, sx1, sy1)`` of a part's noding line."""
    hit = part.memo.get("segs")
    if hit is not None:
        return hit
    geom = part.noding if part.noding is not None else part.cutter
    hit = _geom_segments(geom)
    if hit is None:
        empty = np.empty(0, dtype=np.float64)
        hit = (empty, empty, empty, empty)
    part.memo["segs"] = hit
    return hit


class _Face:
    """One face of the cut-up zone, with what depends on the face alone."""

    __slots__ = (
        "geom", "fid", "box", "idx", "hmax", "lmin", "feasible", "picks", "meets", "overlap", "distance",
        "rep", "hits", "edges", "prepared",
    )

    def __init__(self, geom, fid):
        self.geom = geom
        self.fid = fid
        self.box = geom.bounds
        self.idx = None  # low-level cells strictly inside, once worked out
        self.hmax = self.lmin = None
        self.feasible: dict = {}  # per (values, bands): band indices every cell allows
        self.picks: dict = {}  # per (values, bands): the band the face takes, -1 for none
        self.meets: dict = {}  # per bands: which bands touch the face
        self.overlap: dict = {}  # per band polygon: area of the face inside it
        self.distance: dict = {}  # per band polygon: distance from the face
        self.rep = None
        self.hits: dict = {}  # per split line: its side samples in the face
        self.edges = False  # lazy cached (x0, y0, x1, y1) or None
        self.prepared = False

    def get_edges(self):
        """Cached polygon ring edge arrays ``(x0, y0, x1, y1)`` for C99 PIP."""
        if self.edges is False:
            g = self.geom
            if g.geom_type == "Polygon" and not shapely.get_num_interior_rings(g):
                coords = shapely.get_coordinates(g)
                if len(coords) >= 2 and np.isfinite(coords).all():
                    self.edges = (
                        np.ascontiguousarray(coords[:-1, 0], dtype=np.float64),
                        np.ascontiguousarray(coords[:-1, 1], dtype=np.float64),
                        np.ascontiguousarray(coords[1:, 0], dtype=np.float64),
                        np.ascontiguousarray(coords[1:, 1], dtype=np.float64),
                    )
                else:
                    self.edges = None
            elif g.geom_type in ("Polygon", "MultiPolygon"):
                coords, ring = shapely.get_coordinates(
                    shapely.get_rings(shapely.get_parts(g)), return_index=True
                )
                if len(coords) >= 2 and np.isfinite(coords).all():
                    same = ring[1:] == ring[:-1]
                    self.edges = (
                        np.ascontiguousarray(coords[:-1, 0][same], dtype=np.float64),
                        np.ascontiguousarray(coords[:-1, 1][same], dtype=np.float64),
                        np.ascontiguousarray(coords[1:, 0][same], dtype=np.float64),
                        np.ascontiguousarray(coords[1:, 1][same], dtype=np.float64),
                    )
                else:
                    self.edges = None
            else:
                self.edges = None
        return self.edges

    def find_cells(self, st: "_PieceState", claimed: np.ndarray) -> None:
        """Set the cells strictly inside, leaving out those ``claimed`` by other faces.

        Faces of one drawing don't overlap, so a cell strictly inside
        another face of the drawing is not inside this one: leaving those
        out changes nothing, whichever of the other faces were looked at.
        """
        _, _, cells_x, cells_y, cells_hi, cells_lo = st.given
        idx = st.rows.inside(self.geom, claimed)
        if idx is None:
            idx = np.flatnonzero(_contains(self.geom, cells_x, cells_y, ~claimed))
        self.idx = idx
        if idx.size:
            self.hmax, self.lmin = cells_hi[idx].max(), cells_lo[idx].min()


class _Region:
    """Faces that took one value, joined, with what depends on them alone."""

    __slots__ = ("geom", "rid", "final", "kept", "grown9", "grown7", "stats")

    def __init__(self, geom, rid):
        self.geom = geom
        self.rid = rid
        self.final = None  # the region inside the area
        self.kept = False
        self.grown9 = None
        self.grown7 = None
        self.stats = None  # (hi, lo, mid min, mid max, cells) of the cells inside


class _PieceState:
    """What :func:`straight_piece` keeps between drawings of one piece."""

    def __init__(self, area_polygon, zone, cells_x, cells_y, cells_hi, cells_lo, grid_static=None):
        self.given = (area_polygon, zone, cells_x, cells_y, cells_hi, cells_lo)
        shapely.prepare(zone)
        shapely.prepare(area_polygon)
        if grid_static is not None and grid_static.get("zone_wkb") == zone.wkb:
            self.zone_boundary = grid_static["zone_boundary"]
            self.rows = grid_static["rows"]
            self.near_zone = grid_static["near_zone"]
            self.cell_map = grid_static["cell_map"]
            self.dx_min = grid_static["dx_min"]
            self.dy_min = grid_static["dy_min"]
        else:
            self.zone_boundary = zone.boundary
            self.rows = _CellRows(cells_x, cells_y)
            self.near_zone = _near_lines(self.zone_boundary, cells_x, cells_y, NEAR_LINE_DEG, self.rows)
            self.cell_map = None
            self.dx_min = 0.0
            self.dy_min = 0.0
            if _fast is not None and self.rows.ok and cells_x.size > 0:
                ny, nx = self.rows.uy.size, self.rows.ux.size
                if ny * nx <= 2_000_000:
                    cmap = np.full((ny, nx), -1, dtype=np.int64)
                    cmap[self.rows._row, self.rows._col] = np.arange(cells_x.size, dtype=np.int64)
                    if self.near_zone.size:
                        cmap[self.rows._row[self.near_zone], self.rows._col[self.near_zone]] = -1
                    self.cell_map = np.ascontiguousarray(cmap, dtype=np.int64)
                    self.dx_min = float(np.diff(self.rows.ux).min()) if nx > 1 else 0.0
                    self.dy_min = float(np.diff(self.rows.uy).min()) if ny > 1 else 0.0
            if grid_static is not None:
                grid_static["zone_wkb"] = zone.wkb
                grid_static["zone_boundary"] = self.zone_boundary
                grid_static["rows"] = self.rows
                grid_static["near_zone"] = self.near_zone
                grid_static["cell_map"] = self.cell_map
                grid_static["dx_min"] = self.dx_min
                grid_static["dy_min"] = self.dy_min
        self.mid = (cells_hi + cells_lo) / 2
        self.faces: dict = {}  # polygonized face (WKB) -> _Face, or None for one left out
        self.regions: dict = {}  # face ids -> _Region
        self.touch: dict = {}  # (region id, region id) -> the first, grown, meets the second
        self.keys: dict = {}  # small ints for (values, bands) and bands
        self.held: list = []  # objects whose ids are used as keys
        self.hi_c = np.ascontiguousarray(cells_hi, dtype=np.float64) if self.cell_map is not None else None
        self.lo_c = np.ascontiguousarray(cells_lo, dtype=np.float64) if self.cell_map is not None else None

    def same(self, area_polygon, zone, cells_x, cells_y, cells_hi, cells_lo) -> bool:
        g = self.given
        if g[0] is not area_polygon and not g[0].equals_exact(area_polygon, 0.0):
            return False
        if g[1] is not zone and not g[1].equals_exact(zone, 0.0):
            return False
        return all(
            a is b or np.array_equal(a, b) for a, b in zip(g[2:], (cells_x, cells_y, cells_hi, cells_lo))
        )

    def key(self, what) -> int:
        if what not in self.keys:
            self.keys[what] = len(self.keys)
        return self.keys[what]


def _cut_faces(st: _PieceState, zone: BaseGeometry, cutters: list[BaseGeometry]) -> list[_Face]:
    """:func:`_faces` as :class:`_Face` records, reusing those met before.

    Each polygon that the noded lines make is looked up by its WKB. What
    :func:`_faces` does with it (drop it, keep it, clip it to the zone)
    depends on the polygon alone. A new face comes without its cells
    (see :meth:`_Face.find_cells`).
    """
    noded = shapely.unary_union([st.zone_boundary, *cutters])
    polys = shapely.get_parts(shapely.polygonize(shapely.get_parts(noded)))
    known = st.faces
    out: list[_Face] = []
    for p, key in zip(polys.tolist(), shapely.to_wkb(polys).tolist()):
        face = known.get(key, False)
        if face is False:
            face = None
            if not p.area <= 1e-12 and zone.covers(p.representative_point()):
                face = _Face(p.intersection(zone) if not zone.covers(p) else p, len(known))
            known[key] = face
        if face is not None:
            out.append(face)
    return out


def _allowed(face: _Face, values, key, limit) -> tuple:
    """Indices of the values within the tolerance of every cell in ``face``.

    The highest and lowest cell decide: rounding keeps the order of
    ``hi - v`` over the cells, so the largest is that of the highest cell.
    """
    allowed = face.feasible.get(key)
    if allowed is None:
        if face.hmax is None:
            allowed = tuple(range(len(values)))
        else:
            hmax, lmin = face.hmax, face.lmin
            allowed = tuple(j for j, v in enumerate(values) if hmax - v <= limit and v - lmin <= limit)
        face.feasible[key] = allowed
    return allowed


def _pick_band(
    face: _Face, values, polys, pbounds, key, pkey, limit, without=None, disjoint: bool = False
) -> int:
    """The band ``face`` takes, or -1: the first in the face order that every cell allows.

    The face order is: bands that overlap the face, largest overlap first,
    then the rest, nearest first, ties in index order (see
    :func:`_face_order`). A value is allowed when every low-level cell in
    the face is within the tolerance of it; the highest and lowest cell
    decide that (rounding keeps the order of ``hi - v`` over the cells).
    Only the allowed bands are compared, and their order among themselves
    is the same as in the full order. Overlap areas are worked out only
    when two or more allowed bands meet the face, or when the one that does
    might only touch it. ``without`` leaves bands out of the order.
    """
    allowed = _allowed(face, values, key, limit)
    if without:
        allowed = tuple(j for j in allowed if j not in without)
    if not allowed:
        return -1
    if len(allowed) == 1:
        return allowed[0]
    geom = face.geom
    fb = face.box
    meets = face.meets.get(pkey)
    if meets is None:
        meets = face.meets[pkey] = {}
    met = []
    for j in allowed:
        m = meets.get(j)
        if m is None:
            pb = pbounds[j]
            if not pb or pb[0] > fb[2] or pb[2] < fb[0] or pb[1] > fb[3] or pb[3] < fb[1]:
                m = False
            else:
                m = bool(polys[j].intersects(geom))
            meets[j] = m
        if m:
            met.append(j)
    if len(met) == 1:
        p0 = polys[met[0]]
        if shapely.contains_properly(p0, geom) or shapely.relate_pattern(p0, geom, "2********"):
            # Only one allowed band meets the face, and its interior overlaps
            # the face (positive area), so it wins without computing the area.
            return met[0]
        # Only boundary touch (zero overlap): fall through to nearest distance.
        met = []
    best, best_overlap = -1, 0.0
    if len(met) >= 2 and disjoint:
        # Interior-disjoint band polygons: check the band holding face.rep
        # first so a >50% majority exits after a single GEOS intersection.
        if face.rep is None:
            face.rep = geom.representative_point()
        rep = face.rep
        first = None
        for j in met:
            if polys[j].contains(rep):
                first = j
                break
        order = ([first] + [j for j in met if j != first]) if first is not None else met
        face_area = geom.area
        acc_overlap = 0.0
        for j in order:
            o = face.overlap.get(id(polys[j]))
            if o is None:
                o = face.overlap[id(polys[j])] = geom.intersection(polys[j]).area
            acc_overlap += o
            if o > best_overlap or (o == best_overlap and o > 0.0 and (best < 0 or j < best)):
                best, best_overlap = j, o
            if best >= 0 and face_area - acc_overlap < best_overlap - 1e-12:
                break
    else:
        for j in met:
            o = face.overlap.get(id(polys[j]))
            if o is None:
                o = face.overlap[id(polys[j])] = geom.intersection(polys[j]).area
            if o > best_overlap:
                best, best_overlap = j, o
    if best >= 0:
        return best
    best, best_dist = -1, None
    for j in allowed:
        if polys[j].is_empty:
            d = math.inf
        else:
            d = face.distance.get(id(polys[j]))
            if d is None:
                d = face.distance[id(polys[j])] = geom.distance(polys[j])
        if best_dist is None or d < best_dist:
            best, best_dist = j, d
    return best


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

    ``cache`` is a dict the caller keeps for one piece: the same area,
    zone and cells on every call. Drawings of one piece differ in a line or
    two, so most faces, and most bands made of them, come back; what
    depends on a face or on a band's faces alone is worked out once.
    """
    st = None if cache is None else cache.get("state")
    if st is None or not st.same(area_polygon, zone, cells_x, cells_y, cells_hi, cells_lo):
        grid_static = None if cache is None else cache.get("grid_static")
        st = _PieceState(area_polygon, zone, cells_x, cells_y, cells_hi, cells_lo, grid_static)
        if cache is not None:
            cache["state"] = st
    disjoint = bool(cache is not None and cache.get("disjoint_bands"))
    limit = tol + 1e-9
    # Sound C99 pre-filter: if any connected component of uncrossed adjacent
    # grid cells admits no value in ``values``, no GEOS polygonization is needed.
    if _fast is not None and st.cell_map is not None and values and parts:
        segs = [_part_segments(p) for p in parts]
        if len(segs) == 1:
            sx0, sy0, sx1, sy1 = segs[0]
        else:
            sx0 = np.ascontiguousarray(np.concatenate([s[0] for s in segs]), dtype=np.float64)
            sy0 = np.ascontiguousarray(np.concatenate([s[1] for s in segs]), dtype=np.float64)
            sx1 = np.ascontiguousarray(np.concatenate([s[2] for s in segs]), dtype=np.float64)
            sy1 = np.ascontiguousarray(np.concatenate([s[3] for s in segs]), dtype=np.float64)
        vals_arr = np.asarray(values, dtype=np.int64)
        max_dx = min(st.dx_min * 1.01, 0.49 * cell_size) if st.dx_min > 0.0 else 0.0
        max_dy = min(st.dy_min * 1.01, 0.49 * cell_size) if st.dy_min > 0.0 else 0.0
        if not _fast.snap_grid_prefilter(
            st.rows.ux,
            st.rows.uy,
            st.cell_map,
            int(st.rows.uy.size),
            int(st.rows.ux.size),
            st.hi_c,
            st.lo_c,
            vals_arr,
            int(vals_arr.size),
            sx0,
            sy0,
            sx1,
            sy1,
            int(sx0.size),
            float(limit),
            float(NEAR_LINE_DEG),
            float(max_dx),
            float(max_dy),
        ):
            return None
    faces = _cut_faces(st, zone, [p.noding if p.noding is not None else p.cutter for p in parts])
    if not faces:
        return None
    k = len(values)
    n_cells = cells_x.size
    fitted = [p for p in parts if p.inside is not None]
    if fitted:
        fitted = sorted(
            [(Polygon(p.line), p.inside, p.scope) for p in fitted], key=lambda t: t[0].area
        )
    # Band polygons are looked up by id: the state holds on to them.
    ids = tuple(None if poly.is_empty else id(poly) for poly in contour_polys)
    if ("bands", ids) not in st.keys:
        st.held.append(list(contour_polys))
        parr = np.array(list(contour_polys), dtype=object)
        shapely.prepare(parr)  # fast predicates; the geometry is unchanged
        pbounds = [None if poly.is_empty else poly.bounds for poly in contour_polys]
        st.keys[("bands", ids)] = (len(st.keys), pbounds)
    pkey, pbounds = st.keys[("bands", ids)]
    key = st.key(("values", tuple(values), pkey))
    limit = tol + 1e-9
    # The cells of faces not met before are looked for only once the
    # cheaper tests on the faces already known have passed.
    claimed = None

    def all_cells() -> bool:
        """Find the cells of the new faces; False when one has no value it allows."""
        nonlocal claimed
        for face in faces:
            if face.idx is not None:
                continue
            if claimed is None:
                claimed = np.zeros(n_cells, dtype=bool)
                for other in faces:
                    if other.idx is not None:
                        claimed[other.idx] = True
            face.find_cells(st, claimed)
            claimed[face.idx] = True
            if not _allowed(face, values, key, limit):
                return False
        return True

    # No value at all for some face: every cell in it must allow one.
    for face in faces:
        if face.idx is not None and not _allowed(face, values, key, limit):
            return None

    def pick(face: _Face) -> int:
        got = face.picks.get(key)
        if got is None:
            got = face.picks[key] = _pick_band(
                face, values, contour_polys, pbounds, key, pkey, limit, disjoint=disjoint
            )
        return got

    # The value each face takes, worked out only when it is needed: most
    # drawings that fail do so at the first test below, on a few faces.
    face_value: list = [None] * len(faces)
    if fitted:
        if not all_cells():
            return None
        ringed = frozenset(j for _, j, _ in fitted)
        ringed_key = st.key(("ringed", key, ringed)) if any(j not in ringed for j in range(k)) else None
        for i, face in enumerate(faces):
            # A fitted circle says which band lies inside it; it goes first
            # when every cell in the face allows it.
            if face.rep is None:
                face.rep = face.geom.representative_point()
            pt = face.rep
            hint = next(
                (h for poly, h, scope in fitted if poly.contains(pt) and (scope is None or scope.contains(pt))),
                None,
            )
            if hint is not None:
                j = hint if hint in _allowed(face, values, key, limit) else pick(face)
            elif ringed_key is not None:
                # Outside every circle: the bands inside them don't reach here.
                j = face.picks.get(ringed_key)
                if j is None:
                    j = face.picks[ringed_key] = _pick_band(
                        face, values, contour_polys, pbounds, key, pkey, limit, ringed, disjoint=disjoint
                    )
                if j < 0:
                    return None
            else:
                j = pick(face)
            face_value[i] = values[j]
    else:
        for i, face in enumerate(faces):
            j = face.picks.get(key)
            if j is not None:
                face_value[i] = values[j]

    # The faces on each side of every line, sampled along it: for each
    # sample point the first face (in the tree's order) that holds it, as a
    # query point by point would give; none where no face does. A line must
    # separate one pair of values. Sides with the same value don't count.
    samples = [side_samples(part) for part in parts]
    sizes = [side[0] for side in samples]
    got = np.full(sum(sizes), -1)
    if got.size:
        # Which samples each face holds is kept per face and line. When no
        # sample is in two faces the answer does not depend on any order;
        # when one is, the tree is asked.
        twice = False
        found = [-1] * got.size
        at = 0
        offsets = []
        for (sz, box, sid, xs, ys), size in zip(samples, sizes):
            if size:
                offsets.append((sz, box, sid, at, xs, ys))
            at += size
        for i, face in enumerate(faces):
            hits = face.hits
            missing = [o for o in offsets if o[2] not in hits]
            if missing:
                # One test for the samples of every line not yet looked at.
                fb = face.box
                near = [
                    o for o in missing
                    if not (o[1][0] > fb[2] or o[1][2] < fb[0] or o[1][1] > fb[3] or o[1][3] < fb[1])
                ]
                for o in missing:
                    hits[o[2]] = None
                if near:
                    px = near[0][4] if len(near) == 1 else np.ascontiguousarray(np.concatenate([o[4] for o in near]))
                    py = near[0][5] if len(near) == 1 else np.ascontiguousarray(np.concatenate([o[5] for o in near]))
                    edges = face.get_edges() if _fast is not None else None
                    if edges is not None:
                        ex0, ey0, ex1, ey1 = edges
                        st_arr = np.empty(px.size, dtype=np.int8)
                        _fast.points_in_poly(
                            ex0, ey0, ex1, ey1, int(ex0.size), px, py, int(px.size), st_arr, float(EDGE_DEG)
                        )
                        doubt = np.flatnonzero(st_arr < 0)
                        if doubt.size:
                            if not face.prepared:
                                shapely.prepare(face.geom)
                                face.prepared = True
                            st_arr[doubt] = shapely.intersects_xy(face.geom, px[doubt], py[doubt]).astype(np.int8)
                        held = np.flatnonzero(st_arr > 0).tolist()
                    else:
                        if not face.prepared:
                            shapely.prepare(face.geom)
                            face.prepared = True
                        held = shapely.intersects_xy(face.geom, px, py).nonzero()[0].tolist()
                    if held:
                        lo, n = 0, 0
                        for o in near:
                            hi = lo + o[0]
                            m = n
                            while m < len(held) and held[m] < hi:
                                m += 1
                            if m > n:
                                hits[o[2]] = [h - lo for h in held[n:m]]
                            lo, n = hi, m
            for _, _, sid, at, _, _ in offsets:
                held = hits[sid]
                if held is not None:
                    for h in held:
                        if found[at + h] >= 0:
                            twice = True
                        found[at + h] = i
        got = np.asarray(found)
        if twice:
            # Faces whose box holds the point, then the test itself on
            # those pairs: the same pairs in the same order as the tree's
            # own "intersects" query, which prepares every point first.
            got[:] = -1
            face_geoms = np.array([f.geom for f in faces], dtype=object)
            sample_pts = np.concatenate([
                shapely.points(side[3], side[4]) if side[0] else np.empty(0, dtype=object) for side in samples
            ])
            which, hit = shapely.STRtree(face_geoms).query(sample_pts)
            ok = shapely.intersects(face_geoms[hit], sample_pts[which])
            which, hit = which[ok], hit[ok]
            pts, first = np.unique(which, return_index=True)
            got[pts] = hit[first]
    sides: list[list[tuple[int, int]]] = []
    at = 0
    for size in sizes:
        a, b = got[at:at + size:2], got[at + 1:at + size:2]
        at += size
        ok = (a >= 0) & (b >= 0) & (a != b)
        sides.append(np.unique(a[ok] * len(faces) + b[ok]).tolist() if ok.any() else [])
    # First with the values already known, which costs nothing.
    for pairs in sides:
        kinds = set()
        for ab in pairs:
            va, vb = face_value[ab // len(faces)], face_value[ab % len(faces)]
            if va is not None and vb is not None and va != vb:
                kinds.add((va, vb) if va < vb else (vb, va))
        if len(kinds) > 1:
            return None
    if not fitted and not all_cells():
        return None
    part_kind = []
    for pairs in sides:
        kinds = set()
        for ab in pairs:
            ia, ib = ab // len(faces), ab % len(faces)
            va, vb = face_value[ia], face_value[ib]
            if va is None:
                va = face_value[ia] = values[pick(faces[ia])]
            if vb is None:
                vb = face_value[ib] = values[pick(faces[ib])]
            if va != vb:
                kinds.add((va, vb) if va < vb else (vb, va))
        if len(kinds) > 1:
            return None
        part_kind.append(next(iter(kinds)) if kinds else None)
    for i, face in enumerate(faces):
        if face_value[i] is None:
            face_value[i] = values[pick(face)]

    # Faces with the same value make one band, bands in increasing value.
    uniq = sorted(set(face_value))
    rank = {v: i for i, v in enumerate(uniq)}
    face_val = [rank[v] for v in face_value]
    values = uniq
    k = len(values)

    # Every written line separates two consecutive bands.
    lines: list[list[LineString]] = [[] for _ in range(k - 1)]
    kept_parts = []
    for part, kind in zip(parts, part_kind):
        if kind is None:
            continue  # both sides took the same value: the line is not needed
        lo_j, hi_j = rank[kind[0]], rank[kind[1]]
        if hi_j != lo_j + 1:
            return None
        lines[lo_j].append(part.line)
        kept_parts.append(part)

    members: list[list[_Face]] = [[] for _ in range(k)]
    for face, fv in zip(faces, face_val):
        members[fv].append(face)
    regions: list[_Region] = []
    for mine in members:
        rkey = tuple(f.fid for f in mine)
        region = st.regions.get(rkey)
        if region is None:
            geom = (
                mine[0].geom if len(mine) == 1 else (shapely.unary_union([f.geom for f in mine]) if mine else Polygon())
            )
            region = st.regions[rkey] = _Region(geom, len(st.regions))
        regions.append(region)

    # Each cell goes to the first band whose region, grown by 1e-9, holds it.
    # A cell strictly inside one of a band's faces is inside that grown
    # region without a test. It can be inside the grown region of an earlier
    # band only if it is within 1e-9 of that band, so of its own face's
    # edge, which runs along the split lines and the zone's edge: only
    # cells within NEAR_LINE_DEG of those (10,000 times further), and cells
    # in no face at all, are tested.
    band_of = np.full(n_cells, -1)
    held_cells = 0
    for face, fv in zip(faces, face_val):
        band_of[face.idx] = fv
        held_cells += face.idx.size
    near = [st.near_zone] if st.near_zone.size else []
    for part in parts:
        idx = part.memo.get(st)
        if idx is None:
            line = part.noding if part.noding is not None else part.cutter
            idx = part.memo[st] = _near_lines(line, cells_x, cells_y, NEAR_LINE_DEG, st.rows)
        if idx.size:
            near.append(idx)
    free = band_of < 0
    plain = not near and held_cells == n_cells and not free.any()
    if not plain:
        cand = np.unique(np.concatenate([np.flatnonzero(free), *near]))
        for j, region in enumerate(regions):
            at = band_of[cand]
            todo = cand[(at < 0) | (at > j)]
            if not todo.size:
                continue
            if region.grown9 is None:
                region.grown9 = region.geom.buffer(1e-9, quad_segs=2)
                shapely.prepare(region.grown9)
            band_of[todo[shapely.contains_xy(region.grown9, cells_x[todo], cells_y[todo])]] = j
        if (band_of < 0).any():
            return None

    # Touching bands within the neighbour limit.
    for a in range(k):
        for b in range(a + 1, k):
            if abs(values[a] - values[b]) <= max_diff:
                continue
            pair = (regions[a].rid, regions[b].rid)
            hit = st.touch.get(pair)
            if hit is None:
                ab = regions[a].geom.bounds
                bb = regions[b].geom.bounds
                if (
                    not ab
                    or not bb
                    or bb[0] > ab[2] + 2e-7
                    or bb[2] < ab[0] - 2e-7
                    or bb[1] > ab[3] + 2e-7
                    or bb[3] < ab[1] - 2e-7
                ):
                    hit = st.touch[pair] = False
                else:
                    if regions[a].grown7 is None:
                        regions[a].grown7 = regions[a].geom.buffer(1e-7, quad_segs=2)
                        shapely.prepare(regions[a].grown7)
                    hit = st.touch[pair] = bool(regions[a].grown7.intersects(regions[b].geom))
            if hit:
                return None

    for region in regions:
        if region.final is None:
            inter = region.geom.intersection(area_polygon)
            if not inter.is_valid:
                inter = shapely.make_valid(inter)
            region.final = inter
            region.kept = not region.final.is_empty and region.final.area > 1e-9
    keep = [j for j in range(k) if regions[j].kept]
    if not keep or any(b != a + 1 for a, b in zip(keep[:-1], keep[1:])):
        return None
    bands = []
    for j in keep:
        region = regions[j]
        stats = region.stats if plain else None
        if stats is None:
            sel = band_of == j
            if sel.any():
                mid = st.mid[sel]
                stats = (
                    float(cells_hi[sel].max()), float(cells_lo[sel].min()),
                    float(mid.min()), float(mid.max()), int(sel.sum()),
                )
            else:
                stats = ()
            if plain:
                region.stats = stats
        v = values[j]
        if stats:
            hi, lo, m_min, m_max, n = stats
            lower, upper = feasible_interval(hi, lo, tol)
            bands.append(Band(v, lower, upper, v, hi, lo, m_min, m_max, n))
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
        [values[j] for j in keep], bands, [regions[j].final for j in keep], out_lines, kept_parts,
        cell_band, radius_km, [regions[j] for j in keep] if plain else None,
    )
