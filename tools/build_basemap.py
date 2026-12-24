"""Build the bundled base map: land, country borders and Australian state lines.

Source: Natural Earth (https://www.naturalearthdata.com), public domain,
via https://github.com/nvkelso/natural-earth-vector. Countries come from
the 1:10m admin-0 layer, state lines from the 1:50m admin-1 lines layer.
Both are clipped to the region around Australia and simplified, so the
page can draw coastlines and borders even when map tiles can't load.

Run from the repo root:  python tools/build_basemap.py
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import shapely
from shapely.geometry import box, mapping, shape
from shapely.geometry.base import BaseGeometry

BASE = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"
OUT = Path(__file__).resolve().parents[1] / "src" / "areaqnh" / "static" / "basemap.json"
CLIP = box(100.0, -50.0, 170.0, 0.0)
SIMPLIFY_DEG = 0.02
PRECISION_DEG = 1e-3


def _features(name: str) -> list[dict]:
    with urllib.request.urlopen(BASE + name, timeout=300) as response:
        return json.loads(response.read())["features"]


def _slim(geom: BaseGeometry) -> BaseGeometry:
    return shapely.set_precision(geom.simplify(SIMPLIFY_DEG), PRECISION_DEG)


def main() -> None:
    countries = []
    for feature in _features("ne_10m_admin_0_countries.geojson"):
        outline = _slim(shapely.make_valid(shape(feature["geometry"])).intersection(CLIP))
        if not outline.is_empty:
            props = {"name": feature["properties"]["NAME"], "iso": feature["properties"]["ISO_A3"]}
            countries.append({"type": "Feature", "properties": props, "geometry": mapping(outline)})
    states = []
    for feature in _features("ne_50m_admin_1_states_provinces_lines.geojson"):
        if feature["properties"].get("ADM0_A3") != "AUS":
            continue
        line = _slim(shape(feature["geometry"]))
        if not line.is_empty:
            states.append({"type": "Feature", "properties": {}, "geometry": mapping(line)})
    doc = {
        "source": "Natural Earth (public domain), naturalearthdata.com",
        "countries": {"type": "FeatureCollection", "features": countries},
        "states": {"type": "FeatureCollection", "features": states},
    }
    OUT.write_text(json.dumps(doc, separators=(",", ":")))
    size_kb = OUT.stat().st_size // 1024
    print(f"wrote {len(countries)} countries and {len(states)} state lines to {OUT} ({size_kb} KB)")


if __name__ == "__main__":
    main()
