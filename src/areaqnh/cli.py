"""Command line: ``areaqnh solve | verify | demo | example | serve | fetch-field | fetch-obs | check-sources``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import examples, sources, synthetic, web, zones
from .bands import TOLERANCE_HPA
from .geometry import Gazetteer
from .labels import add_label_points, areas_geojson
from .live import OBSERVATIONS_CSV, WINDOW, live_windows
from .scoring import SplitWeights
from .solver import Area, Field, Solution, load_areas, solve
from .verify import verify, verify_files


def _margin(text: str) -> float:
    """``--margin``: hPa held back from the tolerance, which it can't add to or use up."""
    margin = float(text)
    if not 0 <= margin < TOLERANCE_HPA:
        raise argparse.ArgumentTypeError(f"must be at least 0 and below {TOLERANCE_HPA} hPa")
    return margin


def _weights(args) -> SplitWeights:
    try:
        return SplitWeights.parse(args.weights)
    except ValueError as exc:
        raise SystemExit(f"--weights: {exc}") from exc


def _window_start(args) -> np.datetime64:
    return np.datetime64(args.window.rstrip("Z"), "m")


def _areas(args) -> list[Area]:
    return load_areas(args.areas) if args.areas else zones.load_zones()


def cmd_solve(args) -> int:
    fld = Field.load(args.field)
    areas = _areas(args)
    if args.gazetteer:
        points = Gazetteer.from_csv(args.gazetteer)
    else:
        points = None if args.no_points else zones.load_points()
    sol = solve(fld, areas, _window_start(args), tol=TOLERANCE_HPA - args.margin, points=points, weights=_weights(args))
    print(sol.messages(gazetteer=points, amendment=args.amd))
    if args.geojson:
        Path(args.geojson).write_text(json.dumps(add_label_points(sol.to_geojson())))
    for conflict in sol.conflicts:
        print(f"WARNING: {conflict}", file=sys.stderr)
    for piece in sol.pieces:
        for warning in piece.warnings:
            print(f"note: area {piece.area_id} {piece.period}: {warning}", file=sys.stderr)
    return 0 if sol.ok else 2


def cmd_verify(args) -> int:
    print(json.dumps(verify_files(args.solution, args.obs).to_dict(), indent=2))
    return 0


def cmd_demo(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    areas = zones.load_zones()
    (out / "areas.geojson").write_text(json.dumps(areas_geojson(areas)))
    points = zones.load_points()
    start = synthetic.DAY + np.timedelta64(1, "h")
    for scenario in args.scenarios or synthetic.SCENARIOS:
        fld = synthetic.field(scenario)
        fld.save(out / f"{scenario}.npz")
        sol = solve(fld, areas, start, tol=TOLERANCE_HPA - args.margin, points=points, weights=_weights(args))
        text = sol.messages(gazetteer=points)
        (out / f"{scenario}.txt").write_text(text + "\n")
        geo = add_label_points(sol.to_geojson())
        (out / f"{scenario}.geojson").write_text(json.dumps(geo))
        observations = synthetic.observations(fld, seed=1)
        sources.write_observations(out / f"{scenario}-obs.csv", observations)
        report = verify(geo, observations).to_dict()
        (out / f"{scenario}-verify.json").write_text(json.dumps(report, indent=2))
        print(f"== {scenario} ==")
        print(text)
        print("verification:", json.dumps(report["overall"]))
        for conflict in sol.conflicts:
            print(f"WARNING: {conflict}")
        print()
    return 0


def example_report(name: str, margin: float = 0.0) -> str:
    """Solve a past event window by window and describe how it went."""
    example = examples.EXAMPLES[name]
    fld = examples.field(name)
    observations = examples.check_observations(name)
    areas = zones.load_zones()
    points = zones.load_points()
    lines = [
        f"== {example.name}: {example.title} ({example.when}) ==",
        f"Issued from the ECMWF {example.forecast_run}Z run; checked against the {example.check_run}Z run "
        "at aerodromes below 1,000 ft.",
        f"Lowest forecast QNH: {fld.qnh.min():.1f} hPa.",
    ]
    for start in example.window_starts:
        sol = solve(fld, areas, start, tol=TOLERANCE_HPA - margin, points=points)
        in_window = [o for o in observations if start <= o.time <= start + WINDOW]
        lines += ["", f"-- window {start}Z --", sol.messages(gazetteer=points)]
        lines += _forecast_fit(sol, example.areas)
        lines += _check_run_fit(verify(sol.to_geojson(), in_window).to_dict())
        lines += [f"conflict: {conflict}" for conflict in sol.conflicts]
    return "\n".join(lines)


def _forecast_fit(sol: Solution, areas: tuple[str, ...]) -> list[str]:
    """Which areas split in time, what the areas named got, and the worst error against the forecast."""
    pieces = [p for p in sol.pieces if p.bands]
    split = sorted({p.area_id for p in pieces if (p.start, p.end) != (sol.window_start, sol.window_end)})
    lines = ["time splits: " + (", ".join(split) or "none")]
    for area_id in areas:
        for piece in (p for p in sol.pieces if p.area_id == area_id):
            values = "/".join(str(b.value) for b in piece.bands) or "NIL"
            lines.append(
                f"  area {area_id} {piece.period}: {values} (worst {piece.max_error:.2f} hPa against the forecast)"
            )
    worst = max((p.max_error for p in pieces), default=0.0)
    lines.append(f"worst error against the forecast, high ground included: {worst:.2f} hPa")
    return lines


def _check_run_fit(report: dict) -> list[str]:
    overall = report["overall"]
    lines = [
        f"against the later run: {overall['hit_rate'] * 100:.1f}% within ±5 hPa "
        f"({overall['n']} aerodrome-hours), worst {overall['worst_hpa']:+.1f} hPa"
    ]
    for area_id, stats in report["by_area"].items():
        if stats["hit_rate"] < 1:
            lines.append(
                f"  area {area_id}: {stats['hit_rate'] * 100:.1f}% within, worst {stats['worst_hpa']:+.1f} hPa"
            )
    return lines


def cmd_example(args) -> int:
    for name in args.names or examples.NAMES:
        if name not in examples.EXAMPLES:
            print(f"unknown example {name!r}; pick from {', '.join(examples.NAMES)}", file=sys.stderr)
            return 1
        print(example_report(name, args.margin))
        if args.save_field:
            examples.field(name).save(Path(args.save_field) / f"{name}.npz")
        print()
    return 0


def cmd_serve(args) -> int:
    web.serve(args.host, args.port, verbose=args.verbose, grid=args.grid)
    return 0


def cmd_fetch_field(args) -> int:
    if args.bbox:
        bbox = tuple(float(v) for v in args.bbox.split(","))
    else:
        bbox = sources.bbox_of(_areas(args))
    start = _window_start(args)
    if args.provider == "open-meteo":
        fld = sources.fetch_open_meteo_field(bbox, start, start + WINDOW, res=args.res)
        credit = sources.OPEN_METEO_ATTRIBUTION
        if fld.provenance["source"] == "cache":
            print(f"Open-Meteo forecast saved on this machine at {fld.provenance['fetched']}")
            print(f"  delete {fld.provenance['path']} to fetch it afresh")
    else:
        fld = sources.fetch_ecmwf_field(bbox, start, start + WINDOW, source=args.mirror, grid=args.grid)
        credit = sources.ECMWF_ATTRIBUTION
        origin = sources.ECMWF_SOURCE_NAMES.get(fld.provenance["source"], "the local cache")
        print(f"ECMWF run {fld.provenance['run']} ({fld.provenance['grid']}° grid) from {origin}")
        for failure in fld.provenance["failed"]:
            print(f"  skipped {failure}")
    fld.save(args.out)
    print(f"wrote {args.out}: {fld.lat.size} x {fld.lon.size} grid, {fld.times.size} hours")
    print(credit)
    return 0


def cmd_fetch_obs(args) -> int:
    observations, failed = sources.fetch_bom_observations(args.states.split(","))
    added = sources.append_observations(args.out, observations)
    print(f"{len(observations)} stations reported QNH; {added} new rows in {args.out}")
    for failure in failed:
        print(f"  could not fetch {failure}")
    print(sources.BOM_ATTRIBUTION)
    return 0


def cmd_check_sources(_args) -> int:
    start = live_windows()[0]
    rows = sources.check_ecmwf_sources(start, start + WINDOW)
    for row in rows:
        mark = "ok  " if row["ok"] else "FAIL"
        print(f"{mark} {row['name']:<38} {row['seconds']:>5.1f}s  {row['detail']}")
    try:
        observations, _ = sources.fetch_bom_observations(["VIC"])
    except RuntimeError as exc:
        print(f"FAIL BoM observations (anonymous FTP)        {exc}")
        has_observations = False
    else:
        print(f"ok   BoM observations (anonymous FTP)        {len(observations)} Victorian stations")
        has_observations = True
    answered = sum(row["ok"] for row in rows)
    print(f"{answered} of {len(rows)} forecast sources answered; the page tries them in this order.")
    return 0 if answered and has_observations else 1


def _add_margin(command: argparse.ArgumentParser) -> None:
    command.add_argument("--margin", type=_margin, default=0.0, help="as for solve")


def _add_weights(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--weights",
        help="how to choose among valid splits, e.g. 'mae=2,unnamed=0.5' "
        "(period, band, corner, unnamed, part, mae, bias, worst, value_worst, max_extra_bands; "
        "see areaqnh.scoring)",
    )


def _add_solving_commands(commands) -> None:
    command = commands.add_parser("solve", help="issue Area QNH for one 3-hour window")
    command.set_defaults(func=cmd_solve)
    command.add_argument("--field", required=True, help=".npz with lon, lat, times, qnh, elev_ft")
    command.add_argument(
        "--areas", help="GeoJSON with an 'id' property per area (default: the bundled approximate BoM zones)"
    )
    command.add_argument("--no-points", action="store_true", help="write split lines as coordinates only")
    command.add_argument("--window", required=True, help="window start, e.g. 2026-12-22T01:00Z")
    command.add_argument("--gazetteer", help="CSV name,lat,lon used to label boundary lines")
    command.add_argument("--geojson", help="write band polygons and values here")
    command.add_argument("--amd", action="store_true", help="issue as an amendment")
    command.add_argument(
        "--margin",
        type=_margin,
        default=0.0,
        help="hPa of the ±5 budget to hold back for forecast error (solves to ±(5 - margin))",
    )
    _add_weights(command)

    command = commands.add_parser("verify", help="score a solution against observed QNH")
    command.set_defaults(func=cmd_verify)
    command.add_argument("--solution", required=True, help="GeoJSON from 'solve --geojson'")
    command.add_argument("--obs", required=True, help="CSV time,lon,lat,elev_ft,qnh[,station]")

    command = commands.add_parser("demo", help="run the synthetic scenarios end to end")
    command.set_defaults(func=cmd_demo)
    command.add_argument("--out", default="examples/output")
    _add_margin(command)
    command.add_argument("scenarios", nargs="*", help=f"any of {', '.join(synthetic.SCENARIOS)} (default: all)")
    _add_weights(command)

    command = commands.add_parser(
        "example", help="run the real past-event examples (cyclones, east coast low, troughs)"
    )
    command.set_defaults(func=cmd_example)
    command.add_argument("names", nargs="*", help="example names (default: all); see areaqnh.examples")
    _add_margin(command)
    command.add_argument("--save-field", metavar="DIR", help="also write each forecast as an .npz for 'solve --field'")

    command = commands.add_parser("serve", help="run the local web page")
    command.set_defaults(func=cmd_serve)
    command.add_argument("--host", default="127.0.0.1")
    command.add_argument("--port", type=int, default=8000)
    command.add_argument("--verbose", action="store_true")
    command.add_argument(
        "--grid",
        choices=["0.25", "0.1"],
        default="0.25",
        help="ECMWF open-data grid for live windows (0.1 falls back to 0.25 when missing)",
    )


def _add_data_commands(commands) -> None:
    command = commands.add_parser("fetch-field", help="ECMWF IFS forecast QNH (Australian domain)")
    command.set_defaults(func=cmd_fetch_field)
    command.add_argument(
        "--provider",
        choices=["ecmwf", "open-meteo"],
        default="ecmwf",
        help="ECMWF open data 3-hourly (default) or Open-Meteo 9 km hourly",
    )
    command.add_argument(
        "--grid",
        choices=["0.25", "0.1"],
        default="0.25",
        help="ECMWF open-data grid: 0.25° (default) or 0.1° with model orography, "
        "about 2 h later; 0.1 falls back to 0.25 when missing",
    )
    command.add_argument(
        "--mirror",
        default="auto",
        help="auto (default: ECMWF, then its Google, Amazon and Azure copies), or one of ecmwf, google, aws, azure",
    )
    command.add_argument("--window", required=True, help="window start, e.g. 2026-12-22T10:00Z")
    region = command.add_mutually_exclusive_group()
    region.add_argument(
        "--areas", help="GeoJSON areas; the grid covers them, clipped to Australia (default: the BoM zones)"
    )
    region.add_argument("--bbox", help="west,south,east,north")
    command.add_argument("--res", type=float, default=0.5, help="Open-Meteo grid spacing in degrees (default 0.5)")
    command.add_argument("--out", required=True, help=".npz to write")

    command = commands.add_parser("fetch-obs", help="latest BoM station QNH (anonymous FTP, personal use)")
    command.set_defaults(func=cmd_fetch_obs)
    command.add_argument("--states", default=",".join(sources.ALL_STATES), help="comma-separated, e.g. VIC,NSW")
    command.add_argument("--out", default=str(OBSERVATIONS_CSV))

    command = commands.add_parser("check-sources", help="try each forecast source and the BoM observations")
    command.set_defaults(func=cmd_check_sources)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="areaqnh", description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    _add_solving_commands(commands)
    _add_data_commands(commands)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
