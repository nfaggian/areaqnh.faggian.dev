"""Grids, polygons and lines in degrees, and how a message writes a place."""

from __future__ import annotations

import csv
import functools
import itertools
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import shapely
from contourpy import FillType, contour_generator
from shapely.geometry import LineString, MultiLineString, Point, Polygon
from shapely.geometry.base import BaseGeometry

from . import native

EARTH_RADIUS_KM = 6371.0
EDGE_DEG = 1e-9
"""A point this near a polygon's edge is left to GEOS to place."""
MAX_REMEMBERED = 100_000
"""Places whose nearest named point is remembered at once."""


def polygon_edges(geom: BaseGeometry) -> tuple:
    """``(corners, x0, y0, x1, y1)`` of a polygon or multipolygon: every corner, and the two ends of each edge."""
    if geom.geom_type == "Polygon" and not shapely.get_num_interior_rings(geom):
        corners = shapely.get_coordinates(geom)
        a, b = corners[:-1], corners[1:]
    else:
        corners, ring = shapely.get_coordinates(
            shapely.get_rings(shapely.get_parts(geom)), return_index=True
        )
        same = ring[1:] == ring[:-1]
        a, b = corners[:-1][same], corners[1:][same]
    return corners, *(np.ascontiguousarray(v, dtype=np.float64) for v in (a[:, 0], a[:, 1], b[:, 0], b[:, 1]))


def poly_mask_grid(geom: BaseGeometry, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``shapely.contains_xy`` at every node of a grid, as a ``(y, x)`` mask."""
    if y.size == 0 or x.size == 0 or geom.is_empty:
        return np.zeros((y.size, x.size), dtype=bool)
    if native.kernels is not None and geom.geom_type in ("Polygon", "MultiPolygon") and y.size * x.size >= 256:
        # The C code wants both axes rising.
        columns, rows = (slice(None, None, -1 if a.size > 1 and a[0] > a[-1] else 1) for a in (x, y))
        x_up, y_up = x[columns], y[rows]
        corners, *edges = polygon_edges(geom)
        if np.isfinite(corners).all() and all((np.diff(a) > 0).all() for a in (x_up, y_up)):
            mask = native.polygon_mask(corners, edges, x_up, y_up, EDGE_DEG)
            r, c = np.nonzero(mask == 2)  # too near an edge for it to say
            if r.size:
                mask[r, c] = shapely.contains_xy(geom, x_up[c], y_up[r])
            return np.ascontiguousarray(mask.astype(bool)[rows, columns])
    return shapely.contains_xy(geom, *np.meshgrid(x, y))


def cell_mask(polygon: BaseGeometry, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Grid nodes inside the polygon or within half a grid step of it.

    The forecast must hold "within or on the boundary" of the area.
    """
    dx = float(np.abs(np.diff(lon)).min()) if lon.size > 1 else 0.0
    dy = float(np.abs(np.diff(lat)).min()) if lat.size > 1 else 0.0
    grown = polygon.buffer(0.5 * max(dx, dy) + 1e-9)
    return poly_mask_grid(grown, lon, lat)


def band_polygons(
    lon: np.ndarray, lat: np.ndarray, field: np.ndarray, levels: list[float], area: BaseGeometry
) -> list[BaseGeometry]:
    """``area`` cut along the contours of ``field`` at ``levels``: one shape more than levels, lowest first."""
    if not levels:
        return [area]
    shapely.prepare(area)
    west, south, east, north = area.bounds
    contours = contour_generator(x=lon, y=lat, z=field, fill_type=FillType.OuterOffset)
    bounds = [float(np.nanmin(field)) - 1.0, *levels, float(np.nanmax(field)) + 1.0]
    out = []
    for lower, upper in zip(bounds[:-1], bounds[1:]):
        region = _region_from_rings(*contours.filled(lower, upper))
        if region.is_empty:
            out.append(Polygon())
            continue
        w, s, e, n = region.bounds
        if w > east or e < west or s > north or n < south:
            out.append(Polygon())
        elif area.contains_properly(region):
            out.append(polygonal(region))
        else:
            inside = region.intersection(area)
            out.append(polygonal(inside if inside.is_valid else shapely.make_valid(inside)))
    return out


def _region_from_rings(points: list, offsets: list) -> BaseGeometry:
    """The shape behind ``contourpy``'s rings: the outline first, then its holes, for each polygon."""
    polygons = []
    for xy, at in zip(points, offsets):
        rings = [ring for a, b in zip(at[:-1], at[1:]) if len(ring := xy[a:b]) >= 4]
        if rings:
            polygon = Polygon(rings[0], rings[1:])
            polygons.append(polygon if polygon.is_valid else shapely.make_valid(polygon))
    if not polygons:
        return Polygon()
    return polygons[0] if len(polygons) == 1 else shapely.unary_union(polygons)


def polygonal(geom: BaseGeometry) -> BaseGeometry:
    """The polygon parts of ``geom`` (drops stray points and lines)."""
    if geom.is_empty:
        return Polygon()
    if geom.geom_type in ("Polygon", "MultiPolygon"):
        return geom
    parts = [g for g in getattr(geom, "geoms", []) if g.geom_type in ("Polygon", "MultiPolygon")]
    return shapely.unary_union(parts) if parts else Polygon()


def faces(geom: BaseGeometry, min_area: float = 1e-9) -> list[Polygon]:
    """Separate connected parts of a (multi)polygon, largest first."""
    geom = polygonal(geom)
    parts = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
    parts = [g for g in parts if g.area > min_area]
    return sorted(parts, key=lambda g: -g.area)


def boundary_lines(contours, level: float, area: BaseGeometry) -> list[LineString]:
    """Every piece of the contour at ``level`` inside ``area``, longest first.

    ``contours`` is a ``contourpy`` generator with ``LineType.Separate``. A
    contour can cross an area several times (a trough) or close on itself
    (round a low).
    """
    pieces: list[LineString] = []
    for xy in contours.lines(level):
        if len(xy) >= 2:
            inside = shapely.get_parts(LineString(xy).intersection(area))
            pieces += [g for g in inside if g.geom_type == "LineString" and g.length > 0]
    if len(pieces) > 1:
        # The clip can cut one contour in two where it grazes the area's edge.
        pieces = shapely.get_parts(shapely.line_merge(MultiLineString(pieces))).tolist()
    return sorted(pieces, key=lambda p: -p.length)


def refine_axis(a: np.ndarray, factor: int) -> np.ndarray:
    """Grid axis with ``factor`` steps for every original step."""
    if factor == 1:
        return np.asarray(a, dtype=float).copy()
    n = a.size
    return np.interp(np.arange((n - 1) * factor + 1) / factor, np.arange(n), a)


def refine(arr: np.ndarray, factor: int) -> np.ndarray:
    """Bilinear supersample of a ``(lat, lon)`` grid, nodes kept in place."""
    ny, nx = arr.shape
    if ny < 2 or nx < 2:
        raise ValueError("refine needs at least a 2 x 2 grid")
    if factor == 1:
        return np.asarray(arr, dtype=float).copy()
    if native.kernels is not None:
        return native.refine(arr, factor)
    xi = np.arange((nx - 1) * factor + 1) / factor
    x0 = np.minimum(xi.astype(int), nx - 2)
    wx = (xi - x0)[None, :]
    horiz = arr[:, x0] * (1.0 - wx) + arr[:, x0 + 1] * wx
    yi = np.arange((ny - 1) * factor + 1) / factor
    y0 = np.minimum(yi.astype(int), ny - 2)
    wy = (yi - y0)[:, None]
    return horiz[y0] * (1.0 - wy) + horiz[y0 + 1] * wy


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def format_lat(lat: float) -> str:
    """``2730S`` for -27.5, and ``27S`` for a whole degree."""
    degrees, minutes = divmod(round(abs(lat) * 60), 60)
    return f"{degrees:02d}" + (f"{minutes:02d}" if minutes else "") + ("S" if lat < 0 else "N")


def format_lon(lon: float) -> str:
    """``13115E`` for 131.25, and ``131E`` for a whole degree."""
    degrees, minutes = divmod(round(abs(lon) * 60), 60)
    return f"{degrees:03d}" + (f"{minutes:02d}" if minutes else "") + ("W" if lon < 0 else "E")


def format_point(lon: float, lat: float) -> str:
    return format_lat(lat) + format_lon(lon)


@dataclass(frozen=True)
class Location:
    name: str
    lat: float
    lon: float


class Gazetteer:
    """Named places, such as aerodromes and waypoints, for the corners of split lines."""

    def __init__(self, locations: list[Location], snap_km: float = 30.0):
        self.locations = locations
        self.snap_km = snap_km
        self._closest: dict[tuple[float, float], tuple[int, float]] = {}

    @classmethod
    def from_csv(cls, path: str | Path, snap_km: float = 30.0) -> Gazetteer:
        """Read a CSV with columns ``name,lat,lon``."""
        with open(path, newline="") as fh:
            rows = csv.DictReader(fh)
            return cls([Location(r["name"].strip(), float(r["lat"]), float(r["lon"])) for r in rows], snap_km)

    @functools.cached_property
    def lon_lat(self) -> tuple[np.ndarray, np.ndarray]:
        return np.array([p.lon for p in self.locations]), np.array([p.lat for p in self.locations])

    @functools.cached_property
    def _radians(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        lon, lat = (np.radians(a) for a in self.lon_lat)
        return lon, lat, np.cos(lat)

    def nearest(self, lon: float, lat: float, radius_km: float | None = None) -> Location | None:
        """Closest location within ``radius_km`` (default: ``snap_km``), or ``None``."""
        if not self.locations:
            return None
        # The solver asks about the same corners at several radii.
        key = (float(lon), float(lat))
        if key not in self._closest:
            if len(self._closest) >= MAX_REMEMBERED:
                self._closest.clear()
            self._closest[key] = self._find_closest(*key)
        i, distance = self._closest.get(key) or self._find_closest(*key)
        return self.locations[i] if distance <= (self.snap_km if radius_km is None else radius_km) else None

    def _find_closest(self, lon: float, lat: float) -> tuple[int, float]:
        """Index of the closest location, and its distance in kilometres."""
        lons, lats, cos_lats = self._radians
        x, y = math.radians(lon), math.radians(lat)
        a = np.sin((lats - y) * 0.5) ** 2 + math.cos(y) * cos_lats * np.sin((lons - x) * 0.5) ** 2
        i = int(np.argmin(a))
        return i, 2.0 * EARTH_RADIUS_KM * math.asin(math.sqrt(min(max(float(a[i]), 0.0), 1.0)))


def describe_line(
    line: LineString, gazetteer: Gazetteer | None = None, simplify_deg: float = 0.25, max_points: int = 4
) -> str:
    """A line as a message writes it: ``OBSH/27S131E/YERN``."""
    corners = list(line.simplify(simplify_deg, preserve_topology=False).coords)
    closed = is_closed(line)
    if closed and len(corners) > 1 and corners[0] == corners[-1]:
        corners = corners[:-1]
    if closed and len(corners) < 3:
        # Two points enclose nothing: take corners spread round the ring.
        ring = line.coords[:-1]
        corners = [ring[int(i)] for i in np.linspace(0, len(ring), max(max_points, 3), endpoint=False)]
    if len(corners) > max_points:
        corners = [corners[i] for i in np.linspace(0, len(corners) - 1, max_points).round().astype(int)]
    labels = _corner_labels(corners, gazetteer)
    if gazetteer is not None and len(set(labels)) < (3 if closed else 2):
        # Too many corners moved to one named point: "WITHIN YPPD" describes no region.
        labels = _corner_labels(corners, None)
    return "/".join(labels)


def _corner_labels(corners: list[tuple[float, float]], gazetteer: Gazetteer | None) -> list[str]:
    """The nearest name or the coordinates of each corner, one after another only once."""
    labels = []
    for lon, lat in corners:
        named = gazetteer.nearest(lon, lat) if gazetteer else None
        labels.append(named.name if named else format_point(lon, lat))
    return [label for label, _ in itertools.groupby(labels)]


def is_closed(line: LineString, tol: float = 1e-6) -> bool:
    """Whether the line is a ring, like an isobar round a low."""
    (x0, y0), (x1, y1) = line.coords[0], line.coords[-1]
    return len(line.coords) > 3 and abs(x0 - x1) < tol and abs(y0 - y1) < tol


_COMPASS = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]


def side_of(line: LineString, region: BaseGeometry) -> str:
    """The compass side of ``line`` that ``region`` is on: ``N``, ``SE`` and so on."""
    target = region.representative_point() if not region.is_empty else Point(line.centroid)
    near = line.interpolate(line.project(target))
    dx = (target.x - near.x) * math.cos(math.radians(near.y))
    dy = target.y - near.y
    if dx == 0 and dy == 0:
        return "N"
    angle = math.degrees(math.atan2(dy, dx)) % 360
    return _COMPASS[int(((angle + 22.5) % 360) // 45)]
