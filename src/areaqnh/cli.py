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
    from .zones import load_points, load_zones

    fld = Field.load(args.field)
    areas = load_areas(args.areas) if args.areas else load_zones()

    if args.gazetteer:
        gaz = Gazetteer.from_csv(args.gazetteer)
    else:
        gaz = None if args.no_points else load_points()
    sol = solve(
        fld, areas, np.datetime64(args.window.rstrip("Z"), "m"), tol=5 - args.margin, points=gaz,
        weights=_weights(args),
    )
    print(sol.messages(gazetteer=gaz, amendment=args.amd))
    if args.geojson:
        Path(args.geojson).write_text(json.dumps(sol.to_geojson()))
    for c in sol.conflicts:
        print(f"WARNING: {c}", file=sys.stderr)
    for p in sol.pieces:
        for w in p.warnings:
            print(f"note: area {p.area_id} {p.period}: {w}", file=sys.stderr)
    return 0 if sol.ok else 2


def _weights(args):
    from .scoring import SplitWeights

    try:
        return SplitWeights.parse(getattr(args, "weights", None))
    except ValueError as exc:
        raise SystemExit(f"--weights: {exc}") from exc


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
    from .zones import load_points

    gaz = load_points()
    for scenario in args.scenarios or synthetic.SCENARIOS:
        fld = synthetic.field(scenario)
        fld.save(out / f"{scenario}.npz")
        sol = solve(fld, areas, window, tol=5 - args.margin, points=gaz, weights=_weights(args))
        text = sol.messages(gazetteer=gaz)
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


def cmd_serve(args) -> int:
    from .web import serve

    serve(args.host, args.port, verbose=args.verbose)
    return 0


def cmd_fetch_field(args) -> int:
    from . import sources

    from .zones import load_zones

    if args.bbox:
        bbox = tuple(float(v) for v in args.bbox.split(","))
    else:
        bbox = sources.bbox_of(load_areas(args.areas) if args.areas else load_zones())
    start = np.datetime64(args.window.rstrip("Z"), "m")
    end = start + np.timedelta64(3, "h")
    if args.provider == "open-meteo":
        fld = sources.fetch_open_meteo_field(bbox, start, end, res=args.res)
        credit = sources.OPEN_METEO_ATTRIBUTION
    else:
        fld = sources.fetch_ecmwf_field(bbox, start, end, source=args.mirror)
        credit = sources.ECMWF_ATTRIBUTION
        prov = fld.provenance
        name = sources.ECMWF_SOURCE_NAMES.get(prov["source"], "the local cache")
        print(f"ECMWF run {prov['run']} from {name}")
        for f in prov["failed"]:
            print(f"  skipped {f}")
    fld.save(args.out)
    print(f"wrote {args.out}: {fld.lat.size} x {fld.lon.size} grid, {fld.times.size} hours")
    print(credit)
    return 0


def cmd_fetch_obs(args) -> int:
    from . import sources

    obs = sources.fetch_bom_observations(args.states.split(","))
    added = sources.append_observations(args.out, obs)
    print(f"{len(obs)} stations reported QNH; {added} new rows in {args.out}")
    for f in getattr(obs, "failed", []):
        print(f"  could not fetch {f}")
    print(sources.BOM_ATTRIBUTION)
    return 0


def cmd_check_sources(args) -> int:
    """Try every forecast source and the BoM observations; report each."""
    from . import sources
    from .web import live_windows

    start = live_windows()[0]
    rows = sources.check_ecmwf_sources(start, start + np.timedelta64(3, "h"))
    for r in rows:
        mark = "ok  " if r["ok"] else "FAIL"
        print(f"{mark} {r['name']:<38} {r['seconds']:>5.1f}s  {r['detail']}")
    try:
        obs = sources.fetch_bom_observations(["VIC"])
        print(f"ok   BoM observations (anonymous FTP)        {len(obs)} Victorian stations")
        obs_ok = True
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL BoM observations (anonymous FTP)        {exc}")
        obs_ok = False
    good = sum(r["ok"] for r in rows)
    print(f"{good} of {len(rows)} forecast sources answered; the page tries them in this order.")
    return 0 if good and obs_ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="areaqnh", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("solve", help="issue Area QNH for one 3-hour window")
    s.add_argument("--field", required=True, help=".npz with lon, lat, times, qnh, elev_ft")
    s.add_argument(
        "--areas",
        help="GeoJSON with an 'id' property per area (default: the bundled approximate BoM zones)",
    )
    s.add_argument("--no-points", action="store_true", help="write split lines as coordinates only")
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
    s.add_argument(
        "--weights",
        help="how to choose among valid splits, e.g. 'mae=2,unnamed=0.5' "
        "(period, band, corner, unnamed, part, mae, bias, worst, value_worst, max_extra_bands, slack; "
        "see areaqnh.scoring)",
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
    d.add_argument(
        "--weights",
        help="how to choose among valid splits, e.g. 'mae=2,unnamed=0.5' "
        "(period, band, corner, unnamed, part, mae, bias, worst, value_worst, max_extra_bands, slack; "
        "see areaqnh.scoring)",
    )
    d.set_defaults(func=cmd_demo)

    w = sub.add_parser("serve", help="run the local web page")
    w.add_argument("--host", default="127.0.0.1")
    w.add_argument("--port", type=int, default=8000)
    w.add_argument("--verbose", action="store_true")
    w.set_defaults(func=cmd_serve)

    ff = sub.add_parser("fetch-field", help="ECMWF IFS forecast QNH (Australian domain)")
    ff.add_argument("--provider", choices=["ecmwf", "open-meteo"], default="ecmwf",
                    help="ECMWF open data 0.25° 3-hourly (default) or Open-Meteo 9 km hourly")
    ff.add_argument("--mirror", default="auto",
                    help="auto (default: ECMWF, then its Google, Amazon and Azure copies), or one of ecmwf, google, aws, azure")
    ff.add_argument("--window", required=True, help="window start, e.g. 2026-12-22T10:00Z")
    g = ff.add_mutually_exclusive_group()
    g.add_argument(
        "--areas",
        help="GeoJSON areas; the grid covers them, clipped to Australia (default: the BoM zones)",
    )
    g.add_argument("--bbox", help="west,south,east,north")
    ff.add_argument("--res", type=float, default=0.5, help="Open-Meteo grid spacing in degrees (default 0.5)")
    ff.add_argument("--out", required=True, help=".npz to write")
    ff.set_defaults(func=cmd_fetch_field)

    fo = sub.add_parser("fetch-obs", help="latest BoM station QNH (anonymous FTP, personal use)")
    fo.add_argument("--states", default="NSW,NT,QLD,SA,TAS,VIC,WA", help="comma-separated, e.g. VIC,NSW")
    fo.add_argument("--out", default=str(Path.home() / ".cache" / "areaqnh" / "bom-obs.csv"))
    fo.set_defaults(func=cmd_fetch_obs)

    cs = sub.add_parser("check-sources", help="try each forecast source and the BoM observations")
    cs.set_defaults(func=cmd_check_sources)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
