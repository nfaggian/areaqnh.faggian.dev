"""Solve the hard cases, check them, and compare with the saved baselines.

    python tests/hardcases/run.py                    # every case, print a table
    python tests/hardcases/run.py --grid 0.25        # one grid
    python tests/hardcases/run.py today-22dec        # one case
    python tests/hardcases/run.py --update-baselines # save today's numbers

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
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "tests"))

from areaqnh import examples, sources, synthetic, zones  # noqa: E402
from areaqnh.solver import Field, solve  # noqa: E402

from hardcases import rules  # noqa: E402
from hardcases.cases import CASES, Case, data_name  # noqa: E402

DATA = HERE / "data"
BASELINES = HERE / "baselines.json"
SUMS = HERE / "SHA256SUMS"

# How far a number may move against its baseline before a test fails.
GROWTH = 1.25
"""Total bands and message length may grow by up to 25% (plus a little slack)."""
BAND_SLACK = 2
CHAR_SLACK = 60
WATCH_GROWTH = 1.5
"""Bands in a watched zone may grow by up to 50% (plus BAND_SLACK)."""


def windows(case: Case) -> list[str]:
    return list(case.windows)


def params() -> list[tuple[str, str, str]]:
    """Every ``(case, grid, window)`` the test set solves."""
    return [(c.name, g, w) for c in CASES.values() for g in c.grids for w in c.windows]


def key(case: str, grid: str, window: str) -> str:
    return f"{case}|{grid}|{window}"


# --- data ----------------------------------------------------------------


def checksums() -> dict[str, str]:
    out = {}
    for line in SUMS.read_text().splitlines():
        if line.strip():
            digest, name = line.split()
            out[name] = digest
    return out


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def raw_fields(case: Case, grid: str, with_orography: bool = True) -> dict:
    """The saved GRIB fields, as :func:`areaqnh.sources.read_grib_fields` gives them."""
    with np.load(DATA / data_name(case.name, grid)) as d:
        lon, lat, steps = d["lon"], d["lat"], [int(s) for s in d["steps"]]
        fields = {}
        for k, s in enumerate(steps):
            fields[("msl", s)] = (lon, lat, d["msl"][k].astype(float))
            fields[("sp", s)] = (lon, lat, d["sp"][k].astype(float))
            fields[("2t", s)] = (lon, lat, d["t2"][k].astype(float) / 100.0 + 273.15)
        if with_orography and "z" in d.files:
            fields[("z", 0)] = (lon, lat, d["z"].astype(float))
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


@lru_cache(maxsize=1)
def all_zones():
    return {a.id: a for a in zones.load_zones()}


@lru_cache(maxsize=1)
def gazetteer():
    return zones.load_points()


# --- solving -------------------------------------------------------------


@dataclass
class Result:
    case: str
    grid: str
    window: str
    solution: object
    report: rules.Report
    metrics: dict


_SOLVED: list["Result"] = []


def solved() -> list["Result"]:
    """Every window solved so far in this process, in order."""
    return list(_SOLVED)


@lru_cache(maxsize=None)
def result(name: str, grid: str, window: str) -> Result:
    """Solve one window of one case on one grid, as the web page would, and check it."""
    case = CASES[name]
    fld = load_field(name, grid)
    areas = [all_zones()[a] for a in case.area_ids()]
    gaz = gazetteer()
    t0 = time.perf_counter()
    sol = solve(fld, areas, window_start(case, window), points=gaz)
    seconds = time.perf_counter() - t0
    rep = rules.check(sol, fld, areas, gazetteer=gaz, rings_allowed=case.rings_allowed)
    text = sol.messages(gazetteer=gaz)
    by_area: dict[str, int] = {}
    for p in sol.pieces:
        by_area[p.area_id] = by_area.get(p.area_id, 0) + len(p.bands)
    metrics = {
        "bands": sum(len(p.bands) for p in sol.pieces),
        "pieces": len(sol.pieces),
        "chars": len(text),
        "worst_error": round(rep.worst_error, 3),
        "conflicts": len(sol.conflicts),
        "violations": sum(len(v) for v in rep.violations.values()),
        "curved_splits": rep.curved_parts,
        "rings": rep.rings,
        "watch": {a: by_area.get(a, 0) for a in case.watch},
        "seconds": round(seconds, 1),
    }
    out = Result(name, grid, window, sol, rep, metrics)
    _SOLVED.append(out)
    return out


# --- baselines -----------------------------------------------------------


def load_baselines() -> dict:
    if BASELINES.exists():
        return json.loads(BASELINES.read_text())
    return {}


def regressions(metrics: dict, base: dict | None) -> list[str]:
    """What got worse than the baseline by more than the allowed margin."""
    if not base:
        return []
    out = []
    if metrics["bands"] > base["bands"] * GROWTH + BAND_SLACK:
        out.append(f"bands {base['bands']} -> {metrics['bands']}")
    if metrics["chars"] > base["chars"] * GROWTH + CHAR_SLACK:
        out.append(f"message length {base['chars']} -> {metrics['chars']} characters")
    if metrics["conflicts"] > base["conflicts"]:
        out.append(f"conflicts {base['conflicts']} -> {metrics['conflicts']}")
    if metrics["curved_splits"] > base["curved_splits"] + BAND_SLACK:
        out.append(f"splits following the isobar {base['curved_splits']} -> {metrics['curved_splits']}")
    for a, n in metrics["watch"].items():
        b = base.get("watch", {}).get(a)
        if b is not None and n > b * WATCH_GROWTH + BAND_SLACK:
            out.append(f"area {a} bands {b} -> {n}")
    return out


def table(rows: list[Result], baselines: dict) -> str:
    """A markdown table: each window's numbers and their change from the baseline."""

    def delta(now, then):
        if then is None or now == then:
            return f"{now}"
        return f"{now} ({'+' if now > then else ''}{now - then:g})"

    head = ("| Case | Grid | Window | Rules | Bands | Chars | Worst hPa | Curved splits | Rings | Seconds |\n"
            "|---|---|---|---|---|---|---|---|---|---|")
    lines = [head]
    for r in rows:
        b = baselines.get(key(r.case, r.grid, r.window), {})
        m = r.metrics
        lines.append(
            f"| {r.case} | {r.grid} | {r.window[-5:] if len(r.window) > 2 else r.window + 'h'} "
            f"| {'ok' if r.report.ok else r.report.summary()} "
            f"| {delta(m['bands'], b.get('bands'))} | {delta(m['chars'], b.get('chars'))} "
            f"| {m['worst_error']:.2f} | {delta(m['curved_splits'], b.get('curved_splits'))} "
            f"| {m['rings']} | {m['seconds']} |"
        )
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="case names (default: all)")
    ap.add_argument("--grid", choices=["0.25", "0.1"], help="only this grid")
    ap.add_argument("--update-baselines", action="store_true", help="save these numbers as the baselines")
    args = ap.parse_args(argv)
    chosen = [p for p in params() if (not args.names or p[0] in args.names)
              and (not args.grid or p[1] == args.grid)]
    baselines = load_baselines()
    rows = []
    for name, grid, window in chosen:
        r = result(name, grid, window)
        rows.append(r)
        print(f"{name} {grid} {window}: {r.report.summary()}, {r.metrics}", flush=True)
        for note in r.report.split_notes[:3]:
            print("   split:", note)
    print()
    print(table(rows, baselines))
    if args.update_baselines:
        for r in rows:
            m = dict(r.metrics)
            m.pop("seconds")
            m.pop("violations")
            baselines[key(r.case, r.grid, r.window)] = m
        BASELINES.write_text(json.dumps(dict(sorted(baselines.items())), indent=1) + "\n")
        print(f"\nSaved {len(rows)} baselines to {BASELINES.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
