"""Geometry helpers: area masks, band polygons, boundary lines, formatting."""

from __future__ import annotations

import csv
import math
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import shapely
from contourpy import FillType, LineType, contour_generator
from shapely.geometry import LineString, MultiLineString, Point, Polygon
from shapely.geometry.base import BaseGeometry

if os.environ.get("AREAQNH_NATIVE", "1") == "0":
    _fast = None
else:
    try:
        from . import _fast
    except ImportError:  # pragma: no cover - pure-Python fallback
        _fast = None

EARTH_RADIUS_KM = 6371.0


def poly_mask_grid(geom: BaseGeometry, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact ``shapely.contains_xy(geom, xx, yy)`` on a regular 2D grid ``(y, x)``.

    Uses the C99 scanline rasteriser when available (handling both increasing
    and decreasing axes) and delegates only the tiny set of points within
    ``1e-9`` degrees of an edge or vertex to GEOS.
    """
    ny, nx = y.size, x.size
    if ny == 0 or nx == 0 or geom.is_empty:
        return np.zeros((ny, nx), dtype=bool)
    if _fast is not None and geom.geom_type in ("Polygon", "MultiPolygon") and ny * nx >= 256:
        flip_x = nx > 1 and bool(x[0] > x[-1])
        flip_y = ny > 1 and bool(y[0] > y[-1])
        ux = np.ascontiguousarray(x[::-1] if flip_x else x, dtype=np.float64)
        uy = np.ascontiguousarray(y[::-1] if flip_y else y, dtype=np.float64)
        x_ok = nx < 2 or bool(np.all(np.diff(ux) > 0.0))
        y_ok = ny < 2 or bool(np.all(np.diff(uy) > 0.0))
        if x_ok and y_ok:
            if geom.geom_type == "Polygon" and not shapely.get_num_interior_rings(geom):
                coords = shapely.get_coordinates(geom)
                x0, y0, x1, y1 = coords[:-1, 0], coords[:-1, 1], coords[1:, 0], coords[1:, 1]
            else:
                coords, ring = shapely.get_coordinates(
                    shapely.get_rings(shapely.get_parts(geom)), return_index=True
                )
                same = ring[1:] == ring[:-1]
                x0 = coords[:-1, 0][same]
                y0 = coords[:-1, 1][same]
                x1 = coords[1:, 0][same]
                y1 = coords[1:, 1][same]
            if len(coords) > 0 and np.isfinite(coords).all():
                raw = np.empty((ny, nx), dtype=np.uint8)
                _fast.poly_mask_grid(
                    np.ascontiguousarray(x0, dtype=np.float64),
                    np.ascontiguousarray(y0, dtype=np.float64),
                    np.ascontiguousarray(x1, dtype=np.float64),
                    np.ascontiguousarray(y1, dtype=np.float64),
                    np.ascontiguousarray(coords[:, 0], dtype=np.float64),
                    np.ascontiguousarray(coords[:, 1], dtype=np.float64),
                    int(x0.size),
                    int(coords.shape[0]),
                    ux,
                    uy,
                    int(ny),
                    int(nx),
                    1e-9,
                    raw,
                )
                doubt_r, doubt_c = np.nonzero(raw == 2)
                if doubt_r.size:
                    raw[doubt_r, doubt_c] = shapely.contains_xy(
                        geom, ux[doubt_c], uy[doubt_r]
                    ).astype(np.uint8)
                mask = raw.astype(bool)
                if flip_y:
                    mask = mask[::-1, :]
                if flip_x:
                    mask = mask[:, ::-1]
                return np.ascontiguousarray(mask)
    xx, yy = np.meshgrid(x, y)
    return shapely.contains_xy(geom, xx, yy)


def cell_mask(polygon: BaseGeometry, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Grid nodes inside the polygon or on its boundary.

    The polygon is buffered by half a grid cell so that nodes straddling the
    boundary count, matching the rule that the forecast must hold "within
    or on the boundary" of the area.
    """
    dx = float(np.abs(np.diff(lon)).min()) if lon.size > 1 else 0.0
    dy = float(np.abs(np.diff(lat)).min()) if lat.size > 1 else 0.0
    grown = polygon.buffer(0.5 * max(dx, dy) + 1e-9)
    return poly_mask_grid(grown, lon, lat)


def _polygons_from_filled(points: list, offsets: list) -> BaseGeometry:
    parts = []
    for pts, offs in zip(points, offsets):
        rings = [pts[offs[i] : offs[i + 1]] for i in range(len(offs) - 1)]
        rings = [r for r in rings if len(r) >= 4]
        if not rings:
            continue
        p = Polygon(rings[0], rings[1:])
        if not p.is_valid:
            p = shapely.make_valid(p)
        parts.append(p)
    if not parts:
        return Polygon()
    if len(parts) == 1:
        return parts[0]
    return shapely.unary_union(parts)


def band_polygons(
    lon: np.ndarray,
    lat: np.ndarray,
    mid: np.ndarray,
    thresholds: list[float],
    area: BaseGeometry,
) -> list[BaseGeometry]:
    """Split ``area`` along contours of ``mid`` at the given thresholds.

    Returns ``len(thresholds) + 1`` geometries, lowest band first.
    """
    if not thresholds:
        return [area]
    shapely.prepare(area)
    ab = area.bounds
    gen = contour_generator(x=lon, y=lat, z=mid, fill_type=FillType.OuterOffset)
    edges = [float(np.nanmin(mid)) - 1.0, *thresholds, float(np.nanmax(mid)) + 1.0]
    out = []
    for lower, upper in zip(edges[:-1], edges[1:]):
        points, offsets = gen.filled(lower, upper)
        region = _polygons_from_filled(points, offsets)
        if region.is_empty:
            out.append(Polygon())
            continue
        rb = region.bounds
        if not rb or rb[0] > ab[2] or rb[2] < ab[0] or rb[1] > ab[3] or rb[3] < ab[1]:
            out.append(Polygon())
            continue
        if area.contains_properly(region):
            out.append(polygonal(region))
            continue
        if not area.intersects(region):
            out.append(Polygon())
            continue
        inter = region.intersection(area)
        if not inter.is_valid:
            inter = shapely.make_valid(inter)
        out.append(polygonal(inter))
    return out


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


def boundary_lines(
    lon: np.ndarray,
    lat: np.ndarray,
    mid: np.ndarray,
    threshold: float,
    area: BaseGeometry,
    gen=None,
    area_edge: BaseGeometry | None = None,
) -> list[LineString]:
    """Every piece of the ``threshold`` contour inside ``area``, longest first.

    A contour can cross an area several times (a trough) or close on itself
    (around a high or low), so there may be more than one piece.
    """
    if gen is None:
        gen = contour_generator(x=lon, y=lat, z=mid, line_type=LineType.Separate)
    clip = area.buffer(1e-9) if area_edge is None else area_edge
    pieces: list[LineString] = []
    for arr in gen.lines(threshold):
        if len(arr) < 2:
            continue
        clipped = LineString(arr).intersection(clip)
        if isinstance(clipped, LineString) and not clipped.is_empty:
            pieces.append(clipped)
        elif isinstance(clipped, MultiLineString):
            pieces.extend(g for g in clipped.geoms if not g.is_empty)
        elif hasattr(clipped, "geoms"):
            pieces.extend(g for g in clipped.geoms if isinstance(g, LineString))
    pieces = [p for p in pieces if p.length > 0]
    if len(pieces) > 1:
        # Clipping can cut one isobar where it grazes the area boundary.
        merged = shapely.line_merge(MultiLineString(pieces))
        pieces = list(merged.geoms) if hasattr(merged, "geoms") else [merged]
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
    if _fast is not None:
        out = np.empty(((ny - 1) * factor + 1, (nx - 1) * factor + 1), dtype=np.float64)
        _fast.bilinear_refine(np.ascontiguousarray(arr, dtype=np.float64), int(ny), int(nx), int(factor), out)
        return out
    # Separable 1D linear passes (x then y) cut temporary arrays and work ~3x.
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
    """``-27.5`` -> ``2730S``; whole degrees drop the minutes (``27S``)."""
    total = round(abs(lat) * 60)
    deg, minutes = divmod(total, 60)
    hemi = "S" if lat < 0 else "N"
    return f"{deg:02d}{hemi}" if minutes == 0 else f"{deg:02d}{minutes:02d}{hemi}"


def format_lon(lon: float) -> str:
    """``131.25`` -> ``13115E``; whole degrees drop the minutes (``131E``)."""
    total = round(abs(lon) * 60)
    deg, minutes = divmod(total, 60)
    hemi = "W" if lon < 0 else "E"
    return f"{deg:03d}{hemi}" if minutes == 0 else f"{deg:03d}{minutes:02d}{hemi}"


def format_point(lon: float, lat: float) -> str:
    return format_lat(lat) + format_lon(lon)


@dataclass(frozen=True)
class Location:
    name: str
    lat: float
    lon: float


class Gazetteer:
    """Named locations (ICAO codes, PCA waypoints) used to label lines."""

    def __init__(self, locations: list[Location], snap_km: float = 30.0):
        self.locations = locations
        self.snap_km = snap_km
        self._lock = threading.Lock()

    @classmethod
    def from_csv(cls, path: str | Path, snap_km: float = 30.0) -> "Gazetteer":
        """Read a CSV with columns ``name,lat,lon``."""
        with open(path, newline="") as fh:
            rows = csv.DictReader(fh)
            locs = [Location(r["name"].strip(), float(r["lat"]), float(r["lon"])) for r in rows]
        return cls(locs, snap_km)

    def _ensure_index(self) -> None:
        if not hasattr(self, "_lat"):
            with self._lock:
                if not hasattr(self, "_lat"):
                    lat = np.radians([loc.lat for loc in self.locations])
                    self._lon = np.radians([loc.lon for loc in self.locations])
                    self._cos_lat = np.cos(lat)
                    self._seen: dict[tuple[float, float], tuple[int, float]] = {}
                    self._lat = lat

    def nearest(self, lon: float, lat: float, radius_km: float | None = None) -> Location | None:
        """Closest location within ``radius_km`` (default: ``snap_km``), or ``None``."""
        if not self.locations:
            return None
        self._ensure_index()
        # The solver asks about the same corners at several radii: keep the
        # closest location and its distance for each point asked about. Like
        # the arrays above, this assumes ``locations`` is not changed later.
        key = (float(lon), float(lat))
        hit = self._seen.get(key)
        if hit is None:
            p1, l1 = math.radians(lat), math.radians(lon)
            a = (
                np.sin((self._lat - p1) * 0.5) ** 2
                + math.cos(p1) * self._cos_lat * np.sin((self._lon - l1) * 0.5) ** 2
            )
            i = int(np.argmin(a))
            dist = 2.0 * EARTH_RADIUS_KM * math.asin(math.sqrt(min(max(float(a[i]), 0.0), 1.0)))
            hit = (i, dist)
            with self._lock:
                if len(self._seen) > 100_000:
                    self._seen.clear()
                self._seen[key] = hit
        i, dist = hit
        limit = self.snap_km if radius_km is None else radius_km
        return self.locations[i] if dist <= limit else None


def describe_line(
    line: LineString,
    gazetteer: Gazetteer | None = None,
    simplify_deg: float = 0.25,
    max_points: int = 4,
) -> str:
    """``OBSH/27S131E/YERN``-style description of a boundary line."""
    simple = line.simplify(simplify_deg, preserve_topology=False)
    coords = list(simple.coords)
    if is_closed(line) and len(coords) > 1 and coords[0] == coords[-1]:
        coords = coords[:-1]
    if is_closed(line) and len(coords) < 3:
        # Simplifying a small ring can leave two points, which enclose
        # nothing: take corners spread round the original ring instead.
        ring = list(line.coords)[:-1]
        idx = np.linspace(0, len(ring), max(max_points, 3), endpoint=False).astype(int)
        coords = [ring[i] for i in idx]
    if len(coords) > max_points:
        # Keep the end points and evenly spaced interior vertices.
        idx = np.linspace(0, len(coords) - 1, max_points).round().astype(int)
        coords = [coords[i] for i in idx]
    # A ring needs three distinct points to enclose anything, a line two.
    need = 3 if is_closed(line) else 2

    def label_all(gaz) -> list[str]:
        labels: list[str] = []
        for lon, lat in coords:
            loc = gaz.nearest(lon, lat) if gaz else None
            label = loc.name if loc else format_point(lon, lat)
            if not labels or labels[-1] != label:
                labels.append(label)
        return labels

    labels = label_all(gazetteer)
    if gazetteer is not None and len(set(labels)) < need:
        # Several corners snapped to the same named point (a small ring
        # round a low, say): "WITHIN YPPD" would describe no region, so
        # write the corners as coordinates instead.
        labels = label_all(None)
    return "/".join(labels)


def is_closed(line: LineString, tol: float = 1e-6) -> bool:
    """True when the line is a ring (e.g. an isobar around a low)."""
    (x0, y0), (x1, y1) = line.coords[0], line.coords[-1]
    return len(line.coords) > 3 and abs(x0 - x1) < tol and abs(y0 - y1) < tol


_COMPASS = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]


def side_of(line: LineString, region: BaseGeometry) -> str:
    """Compass side of ``line`` on which ``region`` lies (``N``, ``SE``, ...)."""
    target = region.representative_point() if not region.is_empty else Point(line.centroid)
    near = line.interpolate(line.project(target))
    dx = (target.x - near.x) * math.cos(math.radians(near.y))
    dy = target.y - near.y
    if dx == 0 and dy == 0:
        return "N"
    angle = math.degrees(math.atan2(dy, dx)) % 360
    return _COMPASS[int(((angle + 22.5) % 360) // 45)]
