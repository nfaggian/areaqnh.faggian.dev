"""Where to write a value or an area number inside a map region.

A centroid can fall outside a concave zone or a curved band, and a band can
be in several pieces. For every piece this finds the pole of inaccessibility
(the inside point furthest from the edge) and a few more inside points spread
across it, so a map can put the label wherever it fits without crossing into
a neighbour.

Longitude is scaled by cos(latitude) before measuring, so a radius reads as
degrees of latitude (about 111 km each) everywhere.
"""

from __future__ import annotations

import math

import shapely
import shapely.affinity
from shapely.geometry import Point, Polygon, mapping, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import polylabel

MIN_PIECE_AREA = 0.002
"""Pieces smaller than this (square degrees) get no label, unless there is no other piece."""
EXTRA_POINTS = 4
"""Inside points offered per piece after its pole."""


def _parts(geom: BaseGeometry) -> list[Polygon]:
    if isinstance(geom, Polygon):
        return [] if geom.is_empty else [geom]
    return [part for sub in getattr(geom, "geoms", []) for part in _parts(sub)]


def _best_pole(geom: BaseGeometry, tolerance: float) -> tuple[Point, float] | None:
    """The pole furthest from the edge of its own part of ``geom``, and how far that is."""
    best = None
    for part in _parts(geom):
        if part.area <= 0:
            continue
        pole = polylabel(part, tolerance=tolerance)
        radius = min(ring.distance(pole) for ring in (part.exterior, *part.interiors))
        if best is None or radius > best[1]:
            best = (pole, radius)
    return best


def piece_points(poly: Polygon) -> dict:
    """Label points for one polygon: ``{"at": [lon, lat], "r": radius, "alt": [[lon, lat, r], ...]}``.

    ``r`` is the distance from the point to the edge, and ``alt`` lists the
    other inside points in the order they were found.
    """
    x_scale = max(math.cos(math.radians(poly.centroid.y)), 0.05)
    local = shapely.affinity.scale(poly, xfact=x_scale, yfact=1.0, origin=(0, 0))
    edge = local.boundary
    tolerance = max(math.sqrt(local.area) / 200, 1e-4)
    pole, pole_radius = _best_pole(local, tolerance)
    found = [(pole, edge.distance(pole))]
    rest = local
    for _ in range(EXTRA_POINTS):
        point, radius = found[-1]
        rest = rest.difference(point.buffer(max(radius * 1.2, tolerance * 4), quad_segs=8))
        best = _best_pole(rest, tolerance)
        if best is None:
            break
        radius = edge.distance(best[0])
        if radius < max(pole_radius * 0.2, tolerance * 2):
            break
        found.append((best[0], radius))
    points = [[round(p.x / x_scale, 4), round(p.y, 4), round(r, 4)] for p, r in found]
    return {"at": points[0][:2], "r": points[0][2], "alt": points[1:]}


def region_points(geom: BaseGeometry) -> list[dict]:
    """Label points for each piece of a (multi)polygon, largest piece first.

    ``part`` is the index of the piece in the geometry's GeoJSON coordinates
    (0 for a plain Polygon).
    """
    parts = _parts(geom)
    by_size = sorted(enumerate(parts), key=lambda item: -item[1].area)
    return [
        {**piece_points(part), "part": i} for i, part in by_size if part.area >= MIN_PIECE_AREA or len(parts) == 1
    ]


def add_label_points(geojson: dict) -> dict:
    """Add ``labels`` (and ``label_at``, the main piece's pole) to each feature, in place."""
    for feature in geojson["features"]:
        points = region_points(shape(feature["geometry"]))
        if points:
            feature["properties"]["labels"] = points
            feature["properties"]["label_at"] = points[0]["at"]
    return geojson


def areas_geojson(areas) -> dict:
    """Outlines of the areas as GeoJSON, each with where its number goes."""
    features = [
        {"type": "Feature", "properties": {"id": area.id}, "geometry": mapping(area.polygon)} for area in areas
    ]
    return add_label_points({"type": "FeatureCollection", "features": features})
