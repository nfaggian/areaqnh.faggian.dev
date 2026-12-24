"""Where to write a value or an area number inside a map region.

A centroid can fall outside a concave zone or a curved band, and a band
can be in several pieces. For every piece of a region this module finds
its pole of inaccessibility (the inside point furthest from the edge) and
a few more inside points spread across the piece, so a map can put the
label wherever it fits without crossing into a neighbour.

Distances are worked out with longitude scaled by cos(latitude), so a
radius reads as degrees of latitude (about 111 km each) everywhere.
"""

from __future__ import annotations

import math

import shapely
import shapely.affinity
from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.ops import polylabel

#: Pieces smaller than this (square degrees of latitude) get no label point.
MIN_PIECE_AREA = 0.002
#: Extra inside points per piece, after the pole.
EXTRA_POINTS = 4


def _parts(geom) -> list[Polygon]:
    if isinstance(geom, Polygon):
        return [geom] if not geom.is_empty else []
    if isinstance(geom, MultiPolygon):
        return [g for g in geom.geoms if not g.is_empty]
    if hasattr(geom, "geoms"):
        return [g for sub in geom.geoms for g in _parts(sub)]
    return []


def _best_pole(geom, tol: float):
    """Pole of the piece of ``geom`` with the largest inner radius."""
    best = None
    for part in _parts(geom):
        if part.area <= 0:
            continue
        pt = polylabel(part, tolerance=tol)
        r = part.exterior.distance(pt)
        for ring in part.interiors:
            r = min(r, ring.distance(pt))
        if best is None or r > best[1]:
            best = (pt, r)
    return best


def piece_points(poly: Polygon, extra: int = EXTRA_POINTS) -> dict:
    """Label points for one polygon piece.

    Returns ``{"at": [lon, lat], "r": radius, "alt": [[lon, lat, r], ...]}``
    where ``r`` is the distance from the point to the piece's edge in
    degrees of latitude and ``alt`` lists other inside points, best first.
    """
    k = max(math.cos(math.radians(poly.centroid.y)), 0.05)
    local = shapely.affinity.scale(poly, xfact=k, yfact=1.0, origin=(0, 0))
    edge = local.boundary
    tol = max(math.sqrt(local.area) / 200, 1e-4)
    pole, r0 = _best_pole(local, tol)
    found = [(pole, edge.distance(pole))]
    rest = local
    for _ in range(extra):
        p, r = found[-1]
        rest = rest.difference(p.buffer(max(r * 1.2, tol * 4), quad_segs=8))
        if rest.is_empty:
            break
        nxt = _best_pole(rest, tol)
        if nxt is None:
            break
        q = nxt[0]
        rq = edge.distance(q)
        if rq < max(r0 * 0.2, tol * 2):
            break
        found.append((q, rq))
    out = [[round(p.x / k, 4), round(p.y, 4), round(r, 4)] for p, r in found]
    return {"at": out[0][:2], "r": out[0][2], "alt": out[1:]}


def region_points(geom) -> list[dict]:
    """Label points for each piece of a (multi)polygon, largest piece first.

    Each entry also carries ``part``, the index of the piece in the
    geometry's GeoJSON coordinates (0 for a plain Polygon).
    """
    parts = _parts(geom)
    out = []
    for i, part in enumerate(parts):
        if part.area < MIN_PIECE_AREA and len(parts) > 1:
            continue
        entry = piece_points(part)
        entry["part"] = i
        entry["_area"] = part.area
        out.append(entry)
    out.sort(key=lambda e: -e["_area"])
    for e in out:
        del e["_area"]
    return out


def add_label_points(geojson: dict) -> dict:
    """Add ``labels`` (and ``label_at``, the main piece's pole) to each feature."""
    for feat in geojson.get("features", []):
        g = shape(feat["geometry"]) if feat.get("geometry") else None
        if g is None or g.is_empty:
            continue
        pts = region_points(g)
        if not pts:
            continue
        feat["properties"]["labels"] = pts
        feat["properties"]["label_at"] = pts[0]["at"]
    return geojson


def areas_geojson(areas) -> dict:
    """Outlines of the areas as GeoJSON, each with where its number goes."""
    return add_label_points(
        {
            "type": "FeatureCollection",
            "features": [
                {"type": "Feature", "properties": {"id": a.id}, "geometry": mapping(a.polygon)}
                for a in areas
            ],
        }
    )
