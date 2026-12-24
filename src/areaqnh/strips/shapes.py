"""The two shapes a row of strips can have: parallel lines, and circles round one centre."""

from __future__ import annotations

import math

import numpy as np
import shapely
from shapely.geometry import LineString
from shapely.geometry.base import BaseGeometry

from ..circles import CIRCLE_STEP_NM, KM_PER_DEG, NM_KM, circle_part, circle_ring, km_to_deg
from ..geometry import Gazetteer, format_point
from ..lines import SplitPart, carried_on

BOX_DEG = 0.5
"""A line is written by where it enters and leaves a box this far outside the area."""
LEAST_APART_DEG = 1.0
"""Named points closer together than this don't fix a line's direction."""


def _to_minute(degrees: float) -> float:
    return round(degrees * 60) / 60


class Lines:
    """Parallel straight lines, each written by two points."""

    margin_scale = 1.0
    """Degrees to the unit of :meth:`across`."""
    slack = 1.0 / 60
    """How far, in degrees, a line as drawn may be from its level: corners are written to the minute."""

    def __init__(self, angle: float, width: float, area: BaseGeometry):
        self.nx, self.ny = math.cos(angle), math.sin(angle)
        self.width = width
        xy = shapely.get_coordinates(area)
        reach = self.across(xy[:, 0], xy[:, 1])
        first, last = math.floor(reach.min() / width) + 1, math.ceil(reach.max() / width) - 1
        self.levels = np.arange(first, last + 1) * width
        west, south, east, north = area.bounds
        self._box = shapely.box(west - BOX_DEG, south - BOX_DEG, east + BOX_DEG, north + BOX_DEG)

    def across(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """How far across the strips a point is. A split line is a level of this."""
        return self.nx * x + self.ny * y

    def part(
        self, level: float, zone: BaseGeometry, points: Gazetteer | None = None, radius_km: float = 0.0
    ) -> SplitPart | None:
        """The line at one level, or one through two named points within ``radius_km`` of it."""
        x, y = self.nx * level, self.ny * level
        tx, ty = -self.ny, self.nx
        far = 400.0
        line = LineString([(x - tx * far, y - ty * far), (x + tx * far, y + ty * far)])
        if points is not None:
            named = _named_ends(points, line, zone, radius_km)
            if named is None:
                return None
            corners, names = [(p.lon, p.lat) for p in named], [p.name for p in named]
        else:
            seen = line.intersection(self._box)
            if seen.is_empty or seen.geom_type != "LineString":
                return None
            corners = [(_to_minute(x), _to_minute(y)) for x, y in (seen.coords[0], seen.coords[-1])]
            names = [format_point(x, y) for x, y in corners]
        if names[0] == names[1]:
            return None
        cutter, whole = carried_on(corners, zone)
        if cutter is None:
            return None
        return SplitPart(LineString(corners), names, "/".join(names), cutter, whole)

    def beyond(self, part: SplitPart, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Whether each point is past a line as drawn, on the side where the levels are higher."""
        (x0, y0), (dx, dy) = part.line.coords[0], self._direction(part)
        side = dx * (y - y0) - dy * (x - x0)
        return side > 0 if dx * self.ny - dy * self.nx > 0 else side < 0

    @staticmethod
    def _direction(part: SplitPart) -> tuple[float, float]:
        (x0, y0), (x1, y1) = part.line.coords[0], part.line.coords[-1]
        return x1 - x0, y1 - y0

    def half_plane(self, part: SplitPart, higher: bool, area: BaseGeometry) -> BaseGeometry:
        """All of ``area`` on one side of a line as drawn, as a large rectangle."""
        (x0, y0), (dx, dy) = part.line.coords[0], self._direction(part)
        length = math.hypot(dx, dy)
        tx, ty = dx / length, dy / length
        nx, ny = -ty, tx
        if (dx * self.ny - dy * self.nx > 0) != higher:
            nx, ny = -nx, -ny
        west, south, east, north = area.bounds
        along = (0.5 * (west + east) - x0) * tx + (0.5 * (south + north) - y0) * ty
        x, y = x0 + along * tx, y0 + along * ty  # beside the middle of the area
        far = 2.0 * math.hypot(east - west, north - south) + 2.0
        a, b = (x - far * tx, y - far * ty), (x + far * tx, y + far * ty)
        return shapely.Polygon([a, b, (b[0] + far * nx, b[1] + far * ny), (a[0] + far * nx, a[1] + far * ny)])


def _named_ends(points: Gazetteer, line: LineString, zone: BaseGeometry, radius_km: float):
    """Two named points close to ``line``, as far apart as there are near the zone; or ``None``."""
    lon, lat = points.lon_lat
    west, south, east, north = zone.bounds
    near = np.flatnonzero((lon >= west - 1) & (lon <= east + 1) & (lat >= south - 1) & (lat <= north + 1))
    (x0, y0), (x1, y1) = line.coords[0], line.coords[-1]
    length = math.hypot(x1 - x0, y1 - y0)
    tx, ty = (x1 - x0) / length, (y1 - y0) / length
    off = (lon[near] - x0) * -ty + (lat[near] - y0) * tx
    off_km = np.abs(off) * KM_PER_DEG * np.hypot(ty * np.cos(np.radians(lat[near])), tx)
    near = near[off_km <= radius_km]
    if near.size < 2:
        return None
    along = (lon[near] - x0) * tx + (lat[near] - y0) * ty
    if along.max() - along.min() < LEAST_APART_DEG:
        return None
    return points.locations[near[np.argmin(along)]], points.locations[near[np.argmax(along)]]


class Circles:
    """Circles round one centre, on radii ``step_nm`` apart."""

    slack = 0.005
    """In degrees: the ring drawn is a polygon just inside the circle."""

    def __init__(
        self, lon: float, lat: float, area: BaseGeometry, step_nm: int = CIRCLE_STEP_NM, label: str | None = None
    ):
        self.lon, self.lat = lon, lat
        self.label = label or format_point(lon, lat)
        self.dx, self.dy = km_to_deg(lat)
        self.margin_scale = 1.0 / min(self.dx, self.dy)
        xy = shapely.get_coordinates(area.segmentize(0.05))
        reach = self.across(xy[:, 0], xy[:, 1])
        self.width = step_nm * NM_KM
        near = 0.0 if area.covers(shapely.Point(lon, lat)) else float(reach.min())
        first, last = max(math.floor(near / self.width) + 1, 1), math.ceil(float(reach.max()) / self.width) - 1
        self.radii_nm = [k * step_nm for k in range(first, last + 1)]
        self.levels = np.array(self.radii_nm, dtype=float) * NM_KM

    @classmethod
    def at_minute(cls, lon: float, lat: float, area: BaseGeometry, step_nm: int = CIRCLE_STEP_NM) -> Circles:
        """Round the nearest place written in whole minutes."""
        return cls(_to_minute(lon), _to_minute(lat), area, step_nm)

    def across(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Distance from the centre in kilometres."""
        return np.hypot((x - self.lon) / self.dx, (y - self.lat) / self.dy)

    def part(self, level: float, zone: BaseGeometry) -> SplitPart | None:
        corners = 48 if level < 250 else 96 if level < 1000 else 192
        part = circle_part(circle_ring(self.lon, self.lat, level, corners), int(round(level / NM_KM)), self.label, zone)
        return part if part is not None and part.cutter.length > 0 else None

    def beyond(self, part: SplitPart, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Whether each point is outside a circle as drawn, by the largest circle inside its polygon."""
        radius_nm = int(part.text.split("NM", 1)[0])
        corners = len(part.line.coords) - 1
        return self.across(x, y) > radius_nm * NM_KM * math.cos(math.pi / corners)


Shape = Lines | Circles
