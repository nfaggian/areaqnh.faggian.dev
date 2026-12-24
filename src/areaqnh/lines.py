"""Split lines as a message writes them: straight, through at most three points.

A line is written as ``A/B/C``, by named points or by coordinates. Past its
end corners it runs straight on to the edge of the area, and that is where
it is taken to cut.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.geometry.base import BaseGeometry

from .cells import Segments, segments_of
from .geometry import Gazetteer, format_point

SIDE_DEG = 1e-4
"""How far to either side of a line its two sides are sampled."""


@dataclass(eq=False)
class SplitPart:
    """One written split line: a straight line of up to three points, or a circle."""

    line: LineString
    """The line as written (a closed ring for a circle)."""
    names: list[str]
    """Corner labels (a circle has one: its centre)."""
    text: str
    """How the message writes it: ``A/B/C`` or ``30NM OF YSSY``."""
    cutter: BaseGeometry
    """The line inside the zone, carried on past its end corners."""
    whole: BaseGeometry
    """The line carried on well past the zone. A line clipped at the zone's
    edge can miss it by a rounding error and cut nothing."""
    inside: int | None = None
    """For a fitted circle: the index of the value inside it."""
    scope: BaseGeometry | None = None
    """For a fitted circle: where ``inside`` applies. Beyond it the circle
    may cross other split lines, and the guide drawing decides."""

    @functools.cached_property
    def wkb(self) -> bytes:
        return self.line.wkb

    @functools.cached_property
    def segments(self) -> Segments:
        """The segments of ``whole``."""
        return segments_of(self.whole)

    @functools.cached_property
    def cutter_segments(self) -> Segments:
        return segments_of(self.cutter)

    @functools.cached_property
    def sides(self) -> tuple[np.ndarray, np.ndarray]:
        """Points on either side of ``cutter``, three pairs to a segment: even ones on one side, odd on the other."""
        x0, y0, x1, y1 = self.cutter_segments
        dx, dy = x1 - x0, y1 - y0
        length = np.hypot(dx, dy)
        some = length > 0
        x0, y0, dx, dy, length = (a[some, None] for a in (x0, y0, dx, dy, length))
        along = np.array([0.25, 0.5, 0.75])
        off_x, off_y = -dy / length * SIDE_DEG, dx / length * SIDE_DEG
        x, y = x0 + along * dx, y0 + along * dy
        return (
            np.stack([x + off_x, x - off_x], axis=-1).ravel(),
            np.stack([y + off_y, y - off_y], axis=-1).ravel(),
        )

    @functools.cached_property
    def sides_box(self) -> tuple[float, float, float, float]:
        x, y = self.sides
        return float(x.min()), float(y.min()), float(x.max()), float(y.max())


def corners_of(line: LineString, max_points: int, simplify_deg: float | None = None) -> list[tuple[float, float]]:
    """At most ``max_points`` (two or three) corners that describe an open line.

    Those that keep closest to it or, with ``simplify_deg``, those left
    when it is simplified by that much.
    """
    xy = shapely.get_coordinates(line)
    if simplify_deg is None:
        kept = _closest_corners(xy, max_points)
        if kept is not None:
            return [tuple(c) for c in xy[kept].tolist()]
        simplify_deg = _tightest_simplify(line, max_points)
    xy = shapely.get_coordinates(line.simplify(simplify_deg, preserve_topology=False))
    if len(xy) > max_points:
        xy = xy[np.linspace(0, len(xy) - 1, max_points).round().astype(int)]
    return [tuple(c) for c in xy.tolist()]


def _closest_corners(xy: np.ndarray, max_points: int) -> list[int] | None:
    """Indices of the corners to keep, when one look at the furthest point settles it."""
    last = len(xy) - 1
    if last < max_points:
        return list(range(last + 1))
    k, off = _furthest_from_chord(xy)
    if max_points == 2 or off <= 0.0:
        return [0, last]
    if 0 < k < last and off < MAX_SIMPLIFY_DEG:
        if max(_furthest_from_chord(xy[: k + 1])[1], _furthest_from_chord(xy[k:])[1]) < off - 1e-12:
            return [0, k, last]
    return None


def _furthest_from_chord(xy: np.ndarray) -> tuple[int, float]:
    """The point furthest from the straight line between the two ends, and how far it is."""
    (x0, y0), (x1, y1) = xy[0], xy[-1]
    dx, dy = x1 - x0, y1 - y0
    length = math.hypot(dx, dy)
    if length == 0.0:
        off = np.hypot(xy[:, 0] - x0, xy[:, 1] - y0)
    else:
        off = np.abs((xy[:, 0] - x0) * dy - (xy[:, 1] - y0) * dx) / length
    k = int(np.argmax(off))
    return k, float(off[k])


MAX_SIMPLIFY_DEG = 4.0


def _tightest_simplify(line: LineString, max_points: int) -> float:
    """The smallest simplification that leaves at most ``max_points`` corners."""
    low, high = 0.0, MAX_SIMPLIFY_DEG
    for _ in range(20):
        middle = (low + high) / 2
        if len(line.simplify(middle, preserve_topology=False).coords) <= max_points:
            high = middle
        else:
            low = middle
    return high


def line_through(
    corners: list[tuple[float, float]], radii_km: tuple[float, ...], points: Gazetteer | None, zone: BaseGeometry
) -> SplitPart | None:
    """The line through ``corners``, each moved to the nearest named point within its radius."""
    kept, names = [], []
    for (lon, lat), radius in zip(corners, radii_km):
        named = points.nearest(lon, lat, radius) if points is not None and radius > 0 else None
        at, name = ((named.lon, named.lat), named.name) if named else ((lon, lat), format_point(lon, lat))
        if not names or names[-1] != name:
            kept.append(at)
            names.append(name)
    if len(kept) < 2:
        return None
    cutter, whole = carried_on(kept, zone)
    if cutter is None:
        return None
    return SplitPart(LineString(kept), names, "/".join(names), cutter, whole)


def carried_on(corners: list[tuple[float, float]], zone: BaseGeometry) -> tuple[BaseGeometry | None, LineString]:
    """The line through ``corners`` run straight on past both ends: inside ``zone``, and whole."""
    reach = _reach_across(zone)
    first, last = _pushed(corners[0], corners[1], reach), _pushed(corners[-1], corners[-2], reach)
    whole = LineString([first, *corners, last])
    parts = [g for g in shapely.get_parts(whole.intersection(zone)) if g.geom_type == "LineString" and g.length > 0]
    if not parts:
        return None, whole
    return parts[0] if len(parts) == 1 else shapely.MultiLineString(parts), whole


def _pushed(end: tuple[float, float], before: tuple[float, float], reach: float) -> tuple[float, float]:
    """``end`` moved ``reach`` further away from ``before``."""
    dx, dy = end[0] - before[0], end[1] - before[1]
    length = math.hypot(dx, dy) or 1.0
    return end[0] + dx / length * reach, end[1] + dy / length * reach


def _reach_across(geom: BaseGeometry) -> float:
    """A length that carries any line through ``geom`` out past it."""
    west, south, east, north = geom.bounds
    return 2.0 * math.hypot(east - west, north - south) + 1.0


def line_cutting_off(ring: LineString, area: BaseGeometry, angle: float | None) -> list[tuple[float, float]] | None:
    """Ends of a straight line across ``area`` with the whole of ``ring`` just on one side of it.

    ``angle`` (radians) is the direction of that side; ``None`` points it
    from the area's centre towards the ring, which cuts off the corner of
    the area the ring sits in.
    """
    if angle is None:
        inside, centre = Polygon(ring).centroid, area.centroid
        dx, dy = inside.x - centre.x, inside.y - centre.y
        if math.hypot(dx, dy) < 1e-9:
            return None
        angle = math.atan2(dy, dx)
    nx, ny = math.cos(angle), math.sin(angle)
    xy = shapely.get_coordinates(ring)
    px, py = xy[int(np.argmin(xy[:, 0] * nx + xy[:, 1] * ny))]
    tx, ty = -ny, nx
    reach = _reach_across(area)
    across = LineString([(px - tx * reach, py - ty * reach), (px + tx * reach, py + ty * reach)]).intersection(area)
    parts = [g for g in shapely.get_parts(across) if g.geom_type == "LineString" and g.length > 0]
    if not parts:
        return None
    longest = max(parts, key=lambda g: g.length)
    return [longest.coords[0], longest.coords[-1]]
