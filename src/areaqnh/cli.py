"""Command line: ``areaqnh solve | verify | demo``."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from . import synthetic
from .geometry import Gazetteer
from .solver import Field, load_areas, solve
from .verify import verify, verify_files


def _write_obs(path: Path, obs) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["station", "time", "lon", "lat", "elev_ft", "qnh"])
        for o in obs:
            w.writerow([o.station, str(o.time) + "Z", o.lon, o.lat, round(o.elev_ft), o.qnh])


def _areas_geojson(areas) -> dict:
    from shapely.geometry import mapping

    return {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": {"id": a.id}, "geometry": mapping(a.polygon)}
            for a in areas
        ],
    }


def cmd_solve(args) -> int:
    fld = Field.load(args.field)
    areas = load_areas(args.areas)
    gaz = Gazetteer.from_csv(args.gazetteer) if args.gazetteer else None
    sol = solve(fld, areas, np.datetime64(args.window.rstrip("Z"), "m"), tol=5 - args.margin)
    print(sol.messages(gazetteer=gaz, amendment=args.amd))
    if args.geojson:
        Path(args.geojson).write_text(json.dumps(sol.to_geojson()))
    for c in sol.conflicts:
        print(f"WARNING: {c}", file=sys.stderr)
    for p in sol.pieces:
        for w in p.warnings:
            print(f"note: area {p.area_id} {p.period}: {w}", file=sys.stderr)
    return 0 if sol.ok else 2


def cmd_verify(args) -> int:
    report = verify_files(args.solution, args.obs)
    print(json.dumps(report.to_dict(), indent=2))
    return 0


def cmd_demo(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    areas = synthetic.areas()
    (out / "areas.geojson").write_text(json.dumps(_areas_geojson(areas)))
    window = synthetic.DAY + np.timedelta64(1, "h")
    for scenario in args.scenarios or synthetic.SCENARIOS:
        fld = synthetic.field(scenario)
        fld.save(out / f"{scenario}.npz")
        sol = solve(fld, areas, window, tol=5 - args.margin)
        text = sol.messages()
        (out / f"{scenario}.txt").write_text(text + "\n")
        geo = sol.to_geojson()
        (out / f"{scenario}.geojson").write_text(json.dumps(geo))
        obs = synthetic.observations(fld, seed=1)
        _write_obs(out / f"{scenario}-obs.csv", obs)
        report = verify(geo, obs)
        (out / f"{scenario}-verify.json").write_text(json.dumps(report.to_dict(), indent=2))
        print(f"== {scenario} ==")
        print(text)
        print("verification:", json.dumps(report.to_dict()["overall"]))
        for c in sol.conflicts:
            print(f"WARNING: {c}")
        print()
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="areaqnh", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("solve", help="issue Area QNH for one 3-hour window")
    s.add_argument("--field", required=True, help=".npz with lon, lat, times, qnh, elev_ft")
    s.add_argument("--areas", required=True, help="GeoJSON with an 'id' property per area")
    s.add_argument("--window", required=True, help="window start, e.g. 2026-12-22T01:00Z")
    s.add_argument("--gazetteer", help="CSV name,lat,lon used to label boundary lines")
    s.add_argument("--geojson", help="write band polygons and values here")
    s.add_argument("--amd", action="store_true", help="issue as an amendment")
    s.add_argument(
        "--margin",
        type=float,
        default=0.0,
        help="hPa of the ±5 budget to hold back for forecast error (solves to ±(5 - margin))",
    )
    s.set_defaults(func=cmd_solve)

    v = sub.add_parser("verify", help="score a solution against observed QNH")
    v.add_argument("--solution", required=True, help="GeoJSON from 'solve --geojson'")
    v.add_argument("--obs", required=True, help="CSV time,lon,lat,elev_ft,qnh[,station]")
    v.set_defaults(func=cmd_verify)

    d = sub.add_parser("demo", help="run the synthetic scenarios end to end")
    d.add_argument("--out", default="examples/output")
    d.add_argument("--margin", type=float, default=0.0, help="as for solve")
    d.add_argument("scenarios", nargs="*", help=f"any of {', '.join(synthetic.SCENARIOS)} (default: all)")
    d.set_defaults(func=cmd_demo)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
