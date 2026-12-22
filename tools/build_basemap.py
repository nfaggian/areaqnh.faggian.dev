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

BASE = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"
OUT = Path(__file__).resolve().parents[1] / "src" / "areaqnh" / "static" / "basemap.json"
CLIP = box(100.0, -50.0, 170.0, 0.0)


def _get(name: str) -> dict:
    with urllib.request.urlopen(BASE + name, timeout=300) as resp:
        return json.loads(resp.read())


def _round(geom, nd=3):
    return shapely.set_precision(geom, 10**-nd)


def main() -> None:
    countries = []
    for f in _get("ne_10m_admin_0_countries.geojson")["features"]:
        g = shapely.make_valid(shape(f["geometry"])).intersection(CLIP)
        if g.is_empty:
            continue
        g = _round(g.simplify(0.02, preserve_topology=True))
        if g.is_empty:
            continue
        countries.append(
            {
                "type": "Feature",
                "properties": {"name": f["properties"]["NAME"], "iso": f["properties"]["ISO_A3"]},
                "geometry": mapping(g),
            }
        )
    states = []
    for f in _get("ne_50m_admin_1_states_provinces_lines.geojson")["features"]:
        if f["properties"].get("ADM0_A3") != "AUS":
            continue
        g = _round(shape(f["geometry"]).simplify(0.02))
        if not g.is_empty:
            states.append({"type": "Feature", "properties": {}, "geometry": mapping(g)})
    doc = {
        "source": "Natural Earth (public domain), naturalearthdata.com",
        "countries": {"type": "FeatureCollection", "features": countries},
        "states": {"type": "FeatureCollection", "features": states},
    }
    OUT.write_text(json.dumps(doc, separators=(",", ":")))
    print(f"wrote {len(countries)} countries and {len(states)} state lines to {OUT} "
          f"({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
