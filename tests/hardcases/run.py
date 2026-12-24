"""Solve the hard cases, check them, and compare with the saved baselines.

    python tests/hardcases/run.py                    # every case, print a table
    python tests/hardcases/run.py --grid 0.25        # one grid
    python tests/hardcases/run.py today-22dec        # one case
    python tests/hardcases/run.py --update-baselines # save these numbers

The tests (``tests/test_hard_cases.py``) do the same and fail on a broken
rule or a large regression against ``baselines.json``. Update the
baselines in the same pull request as a solver change that moves them on
purpose, and say why.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from dataclasses import dataclass
from functools import cache, lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "tests"))

from areaqnh import examples, sources, synthetic, zones  # noqa: E402
from areaqnh.solver import Field, Solution, solve  # noqa: E402

from hardcases import rules  # noqa: E402
from hardcases.cases import CASES, Case, data_name  # noqa: E402

DATA = HERE / "data"
BASELINES = HERE / "baselines.json"
SUMS = HERE / "SHA256SUMS"

GROWTH = 1.25
"""How far total bands and message length may grow against the baseline, plus the slack."""
WATCH_GROWTH = 1.5
"""The same for the bands of a watched zone."""
BAND_SLACK = 2
CHAR_SLACK = 60


def params() -> list[tuple[str, str, str]]:
    """Every ``(case, grid, window)`` the test set solves."""
    return [(c.name, g, w) for c in CASES.values() for g in c.grids for w in c.windows]


def key(case: str, grid: str, window: str) -> str:
    return f"{case}|{grid}|{window}"


def checksums() -> dict[str, str]:
    """The SHA-256 each saved data file should have, by file name."""
    return {name: digest for digest, name in map(str.split, SUMS.read_text().splitlines())}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def raw_fields(case: Case, grid: str, with_orography: bool = True) -> dict:
    """The saved GRIB fields, as :func:`areaqnh.sources.read_grib_fields` gives them."""
    with np.load(DATA / data_name(case.name, grid)) as saved:
        data = dict(saved)
    lon, lat = data["lon"], data["lat"]
    fields = {}
    for step, msl, sp, t2 in zip(data["steps"].tolist(), data["msl"], data["sp"], data["t2"]):
        fields[("msl", step)] = (lon, lat, msl.astype(float))
        fields[("sp", step)] = (lon, lat, sp.astype(float))
        fields[("2t", step)] = (lon, lat, t2.astype(float) / 100.0 + 273.15)
    if with_orography and "z" in data:
        fields[("z", 0)] = (lon, lat, data["z"].astype(float))
    return fields


@lru_cache(maxsize=8)
def load_field(name: str, grid: str) -> Field:
    case = CASES[name]
    if case.kind == "synthetic":
        return synthetic.field(case.scenario)
    if case.kind == "example":
        return examples.field(case.scenario)
    start, end = case.span()
    return sources.field_from_ecmwf(raw_fields(case, grid), np.datetime64(case.run, "m"), start, end)


def window_start(case: Case, window: str) -> np.datetime64:
    if case.kind == "synthetic":
        return synthetic.DAY + np.timedelta64(int(window), "h")
    return np.datetime64(window, "m")


@cache
def all_zones():
    return {a.id: a for a in zones.load_zones()}


@cache
def gazetteer():
    return zones.load_points()


@dataclass
class Result:
    case: str
    grid: str
    window: str
    solution: Solution
    report: rules.Report
    metrics: dict


_SOLVED: list[Result] = []


def solved() -> list[Result]:
    """Every window solved so far in this process, in order."""
    return list(_SOLVED)


@cache
def result(name: str, grid: str, window: str) -> Result:
    """Solve one window of one case on one grid, as the web page would, and check it."""
    case = CASES[name]
    fld = load_field(name, grid)
    areas = [all_zones()[a] for a in case.area_ids()]
    began = time.perf_counter()
    solution = solve(fld, areas, window_start(case, window), points=gazetteer())
    seconds = time.perf_counter() - began
    report = rules.check(solution, fld, areas, gazetteer=gazetteer(), rings_allowed=case.rings_allowed)
    solved_window = Result(name, grid, window, solution, report, _metrics(case, solution, report, seconds))
    _SOLVED.append(solved_window)
    return solved_window


def _metrics(case: Case, solution: Solution, report: rules.Report, seconds: float) -> dict:
    bands = Counter()
    for piece in solution.pieces:
        bands[piece.area_id] += len(piece.bands)
    return {
        "bands": bands.total(),
        "pieces": len(solution.pieces),
        "chars": len(solution.messages(gazetteer=gazetteer())),
        "worst_error": round(report.worst_error, 3),
        "conflicts": len(solution.conflicts),
        "curved_splits": report.curved_parts,
        "rings": report.rings,
        "watch": {area_id: bands[area_id] for area_id in case.watch},
        "seconds": round(seconds, 1),
    }


def load_baselines() -> dict:
    return json.loads(BASELINES.read_text())


def regressions(metrics: dict, base: dict) -> list[str]:
    """What got worse than the baseline by more than the allowed margin."""
    worse = []
    if metrics["bands"] > base["bands"] * GROWTH + BAND_SLACK:
        worse.append(f"bands {base['bands']} -> {metrics['bands']}")
    if metrics["chars"] > base["chars"] * GROWTH + CHAR_SLACK:
        worse.append(f"message length {base['chars']} -> {metrics['chars']} characters")
    if metrics["conflicts"] > base["conflicts"]:
        worse.append(f"conflicts {base['conflicts']} -> {metrics['conflicts']}")
    if metrics["curved_splits"] > base["curved_splits"] + BAND_SLACK:
        worse.append(f"splits following the isobar {base['curved_splits']} -> {metrics['curved_splits']}")
    for area_id, bands in metrics["watch"].items():
        before = base["watch"][area_id]
        if bands > before * WATCH_GROWTH + BAND_SLACK:
            worse.append(f"area {area_id} bands {before} -> {bands}")
    return worse


def _delta(now: int, before: int | None) -> str:
    return f"{now}" if before in (None, now) else f"{now} ({now - before:+g})"


def table(rows: list[Result], baselines: dict) -> str:
    """A markdown table: each window's numbers and their change from the baseline."""
    lines = [
        "| Case | Grid | Window | Rules | Bands | Chars | Worst hPa | Curved splits | Rings | Seconds |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        base = baselines.get(key(row.case, row.grid, row.window), {})
        now = row.metrics
        cells = [
            row.case,
            row.grid,
            row.window[-5:] if len(row.window) > 2 else f"{row.window}h",
            "ok" if row.report.ok else row.report.summary(),
            _delta(now["bands"], base.get("bands")),
            _delta(now["chars"], base.get("chars")),
            f"{now['worst_error']:.2f}",
            _delta(now["curved_splits"], base.get("curved_splits")),
            now["rings"],
            now["seconds"],
        ]
        lines.append("| " + " | ".join(map(str, cells)) + " |")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help="case names (default: all)")
    parser.add_argument("--grid", choices=["0.25", "0.1"], help="only this grid")
    parser.add_argument("--update-baselines", action="store_true", help="save these numbers as the baselines")
    args = parser.parse_args(argv)
    baselines = load_baselines()
    rows = []
    for name, grid, window in params():
        if (args.names and name not in args.names) or (args.grid and grid != args.grid):
            continue
        r = result(name, grid, window)
        rows.append(r)
        print(f"{name} {grid} {window}: {r.report.summary()}, {r.metrics}", flush=True)
        for note in r.report.split_notes[:3]:
            print("   split:", note)
    print()
    print(table(rows, baselines))
    if args.update_baselines:
        for r in rows:
            baselines[key(r.case, r.grid, r.window)] = {k: v for k, v in r.metrics.items() if k != "seconds"}
        BASELINES.write_text(json.dumps(dict(sorted(baselines.items())), indent=1) + "\n")
        print(f"\nSaved {len(rows)} baselines to {BASELINES.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
