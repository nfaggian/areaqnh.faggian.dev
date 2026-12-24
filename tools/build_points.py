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


def _australian_rows(name: str) -> list[dict[str, str]]:
    with urllib.request.urlopen(BASE + name, timeout=120) as response:
        rows = csv.DictReader(io.StringIO(response.read().decode("utf-8")))
    return [row for row in rows if row["iso_country"] == "AU"]


def _has_icao_code(row: dict[str, str]) -> bool:
    ident = row["ident"]
    return len(ident) == 4 and ident.startswith("Y") and ident.isalpha()


def _point(row: dict[str, str], kind: str) -> tuple[str, str, float, float, str]:
    return row["ident"], row["name"], float(row["latitude_deg"]), float(row["longitude_deg"]), kind


def main() -> None:
    airports = [r for r in _australian_rows("airports.csv") if r["type"] in AIRPORT_TYPES and _has_icao_code(r)]
    points = {row["ident"]: _point(row, "aerodrome") for row in airports}
    for row in _australian_rows("navaids.csv"):
        if row["type"] in NAVAID_TYPES and row["ident"]:
            points.setdefault(row["ident"], _point(row, row["type"]))
    with open(OUT, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["name", "title", "lat", "lon", "kind"])
        for ident, title, lat, lon, kind in sorted(points.values()):
            writer.writerow([ident, title, f"{lat:.4f}", f"{lon:.4f}", kind])
    print(f"wrote {len(points)} points to {OUT}")


if __name__ == "__main__":
    main()
