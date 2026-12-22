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
    lines, labels, lows = [], [], []
    for j, line in enumerate(contour_lines):
        corners, closed = line_vertices(line, simplify_deg, max_points)
        snapped, names = snap_vertices(corners, gazetteer, radius_km)
        lower_ref = cache["refs"][j]
        low = _low_side(zone, snapped, closed, lower_ref)
        if low is None:
            return None
        lows.append(low)
        lines.append(LineString(snapped + [snapped[0]] if closed else snapped))
        labels.append(names)

    # Each cell goes to the first band whose low side holds it.
    band_of = np.full(cells_x.size, k - 1)
    for j in reversed(range(k - 1)):
        inside = shapely.contains_xy(lows[j], cells_x, cells_y)
        band_of[inside] = j

    bands: list[Band] = []
    mid = (cells_hi + cells_lo) / 2
    for j in range(k):
        sel = band_of == j
        if not sel.any():
            return None
        hi, lo = float(cells_hi[sel].max()), float(cells_lo[sel].min())
        lower, upper = feasible_interval(hi, lo, tol)
        if lower > upper:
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
            return None

    polys, taken = [], None
    for j in range(k):
        region = zone if j == k - 1 else lows[j]
        if taken is not None:
            region = region.difference(taken)
        taken = region if taken is None else taken.union(region)
        polys.append(shapely.make_valid(region.intersection(area_polygon)))
    return SnappedPiece(bands, polys, lines, labels, radius_km, band_of)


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


def _circle_for(ring: LineString, gazetteer: Gazetteer | None, radius_km: float):
    """A circle that stands in for a small closed line, or ``None``."""
    poly = Polygon(ring)
    if poly.is_empty or poly.area <= 0:
        return None
    c = poly.centroid
    dx, dy = _km_to_deg(c.y)
    equiv_km = math.sqrt(poly.area / (dx * dy) / math.pi)
    loc = gazetteer.nearest(c.x, c.y, radius_km) if gazetteer is not None and radius_km > 0 else None
    centre = (loc.lon, loc.lat) if loc else (c.x, c.y)
    label = loc.name if loc else format_point(c.x, c.y)
    # The centre may have moved: reach the far side of the ring from it.
    far_km = max(haversine_km(centre[1], centre[0], y, x) for x, y in ring.coords)
    near_km = equiv_km
    nm = max(CIRCLE_STEP_NM, CIRCLE_STEP_NM * round(min(far_km, max(near_km, 1.0)) / NM_KM / CIRCLE_STEP_NM))
    return circle_ring(centre[0], centre[1], nm * NM_KM), label, circle_text(nm, label)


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
) -> list[SplitPart] | None:
    """Straight versions of contour pieces.

    An open isobar becomes a polyline with a few corners. A closed isobar
    (round a high or low) becomes, by ``ring_mode``:

    * ``line``: a straight line that cuts its region off (see
      :func:`_ring_as_line`), so the message stays all lines;
    * ``polygon``: a ring of a few corners (``WITHIN A/B/C``);
    * ``circle``: a circle round a point (``WITHIN 30NM OF YSSY``).

    ``overrides`` maps ``(part index, corner index)`` to a snap radius for
    that one corner, in place of ``radius_km``.
    """
    out = []
    for n, part in enumerate(contour_parts):
        corners, closed = line_vertices(part, simplify_deg, max_points)
        corner_radius = radius_km
        if overrides:
            def corner_radius(i, n=n):
                return overrides.get((n, i), radius_km)
        if closed and ring_mode == "circle":
            made = _circle_for(part, gazetteer, radius_km)
            if made is None:
                return None
            ring, label, text = made
            cutter = shapely.make_valid(ring.intersection(zone))
            if cutter.is_empty:
                return None
            out.append(SplitPart(ring, [label], text, cutter, ring))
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
        out.append(SplitPart(line, names, "/".join(names), cutter, noding))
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
    """Value index on each side of ``cutter``, sampled along it."""
    pairs = []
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
                a = region_of(x + nx * eps, y + ny * eps)
                b = region_of(x - nx * eps, y - ny * eps)
                if a is None or b is None:
                    continue
                pairs.append((a, b))
    return pairs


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
    face_val = []
    for face in faces:
        overlap = [face.intersection(poly).area if not poly.is_empty else 0.0 for poly in contour_polys]
        order = sorted(range(k), key=lambda j: (-overlap[j], face.distance(contour_polys[j]) if not contour_polys[j].is_empty else math.inf))
        inside = shapely.contains_xy(face, cells_x, cells_y)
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

    regions = []
    for j in range(k):
        mine = [f for f, fv in zip(faces, face_val) if fv == j]
        regions.append(shapely.unary_union(mine) if mine else Polygon())

    band_of = np.full(cells_x.size, -1)
    for j, region in enumerate(regions):
        if region.is_empty:
            continue
        band_of[(band_of < 0) & shapely.contains_xy(region.buffer(1e-9), cells_x, cells_y)] = j
    if (band_of < 0).any():
        return None

    # Touching bands within the neighbour limit.
    for a in range(k):
        for b in range(a + 1, k):
            if abs(values[a] - values[b]) <= max_diff or regions[a].is_empty or regions[b].is_empty:
                continue
            if regions[a].buffer(1e-7).intersects(regions[b]):
                return None

    tree = shapely.STRtree(faces)

    def region_of(x, y):
        hits = tree.query(Point(x, y), predicate="intersects")
        return face_val[int(hits[0])] if len(hits) else None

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
    if len(keep) < 1:
        return None
    # A value dropped out: the lines either side of it must have gone too.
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
    for a, b in zip(keep[:-1], keep[1:]):
        if b != a + 1:
            return None
        ls = lines[a]
        out_lines.append(None if not ls else ls[0] if len(ls) == 1 else shapely.MultiLineString(ls))
    remap = {j: i for i, j in enumerate(keep)}
    cell_band = np.array([remap.get(int(j), -1) for j in band_of])
    return StraightPiece(
        [values[j] for j in keep], bands, [polys[j] for j in keep], out_lines, kept_parts, cell_band, radius_km
    )
