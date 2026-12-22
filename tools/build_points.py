"""Build the bundled list of named points used to label boundary lines.

Area QNH messages draw split lines through "coordinates or PCA locations":
aerodromes (ICAO codes such as YSMI), navigation aids, and Airservices'
geographic locations and waypoints (such as MARR or MIKIS).

Only the first two are openly available, from OurAirports, whose data is
"released to the Public Domain" (https://ourairports.com/data/). The
geographic location codes and waypoints come from Airservices Australia's
AIP (ERSA, DAH), which is copyright Airservices and has no open licence,
so they are not included.

Run from the repo root:  python tools/build_points.py
"""

from __future__ import annotations

import csv
import io
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/davidmegginson/ourairports-data/main/"
OUT = Path(__file__).resolve().parents[1] / "src" / "areaqnh" / "data" / "au_points.csv"
AIRPORT_TYPES = {"small_airport", "medium_airport", "large_airport"}
NAVAID_TYPES = {"VOR", "VOR-DME", "VORTAC", "NDB", "NDB-DME", "DME", "TACAN"}


def _rows(name: str):
    with urllib.request.urlopen(BASE + name, timeout=120) as resp:
        return list(csv.DictReader(io.StringIO(resp.read().decode("utf-8"))))


def main() -> None:
    out = []
    for r in _rows("airports.csv"):
        ident = r["ident"]
        if (
            r["iso_country"] == "AU"
            and r["type"] in AIRPORT_TYPES
            and len(ident) == 4
            and ident.startswith("Y")
            and ident.isalpha()
        ):
            out.append((ident, r["name"], float(r["latitude_deg"]), float(r["longitude_deg"]), "aerodrome"))
    seen = {o[0] for o in out}
    for r in _rows("navaids.csv"):
        ident = r["ident"]
        if r["iso_country"] == "AU" and r["type"] in NAVAID_TYPES and ident and ident not in seen:
            out.append((ident, r["name"], float(r["latitude_deg"]), float(r["longitude_deg"]), r["type"]))
            seen.add(ident)
    out.sort()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "title", "lat", "lon", "kind"])
        for ident, title, lat, lon, kind in out:
            w.writerow([ident, title, f"{lat:.4f}", f"{lon:.4f}", kind])
    print(f"wrote {len(out)} points to {OUT}")


if __name__ == "__main__":
    main()
