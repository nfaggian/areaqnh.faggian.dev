"""Bundled reference data: Area QNH zones and named points.

``area_qnh_zones.geojson``
    The 31 Area QNH zones, traced by eye from the map in the Bureau of
    Meteorology's Area QNH education note
    (https://www.bom.gov.au/aviation/data/education/area-qnh.pdf) by
    ``tools/trace_area_qnh_zones.py``. Approximate: errors of tens of km.
    The official boundaries are in Airservices Australia's Planning Chart
    Australia (PCA).

``au_points.csv``
    Australian aerodromes (ICAO codes) and navigation aids from OurAirports
    (public domain), built by ``tools/build_points.py``. Used to name the
    points on split lines, as BoM messages do. Airservices' own geographic
    location codes and waypoints (e.g. MARR, MIKIS) are not openly licensed
    and are not included.
"""

from __future__ import annotations

import csv
import json
from functools import cache
from importlib import resources

import shapely
from shapely.geometry import shape

from .geometry import Gazetteer, Location
from .model import Area

DATA = resources.files("areaqnh") / "data"
DOMAIN = (110.0, -45.0, 161.0, -9.0)
"""West, south, east, north: the Australian domain the zones sit in, and all
that is kept of a download."""
ZONES_NOTE = (
    "Area QNH zones are approximate, traced from the map in the Bureau of "
    "Meteorology's Area QNH guide. Official boundaries are in Airservices "
    "Australia's Planning Chart Australia."
)
POINTS_NOTE = "Named points: aerodromes and navaids from OurAirports (public domain)."


def load_zones() -> list[Area]:
    """The 31 approximate Area QNH zones, in numeric order."""
    features = json.loads((DATA / "area_qnh_zones.geojson").read_text())["features"]
    areas = [Area(str(f["properties"]["id"]), shapely.make_valid(shape(f["geometry"]))) for f in features]
    return sorted(areas, key=lambda a: int(a.id))


@cache
def point_rows() -> tuple[dict[str, str], ...]:
    """The named points as CSV rows: ``name``, ``title``, ``lat``, ``lon``, ``kind``."""
    with (DATA / "au_points.csv").open(newline="") as fh:
        return tuple(csv.DictReader(fh))


def load_points() -> Gazetteer:
    """Aerodromes and navaids for naming the points of split lines."""
    return Gazetteer([Location(r["name"], float(r["lat"]), float(r["lon"])) for r in point_rows()], snap_km=25.0)
