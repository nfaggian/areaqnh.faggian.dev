"""Download and save the ECMWF data for the hard-case test set.

Each case in ``tests/hardcases/cases.py`` names an ECMWF IFS open-data run
and the windows to solve. This fetches that run's 3-hourly ``msl``, ``sp``
and ``2t`` (and, on the 0.1 degree grid, the model orography ``z``) from
ECMWF's copy on Google Cloud (no account needed), keeps only the box the
case needs, and writes ``tests/hardcases/data/<case>-<grid>.npz`` with the
raw fields rounded to:

* ``msl``, ``sp``: whole pascals (``int32``)
* ``2t``: hundredths of a degree (``int16``, °C)
* ``z``: whole m²/s² (``int32``), 0.1 degree only

The tests rebuild the hourly field with ``sources.field_from_ecmwf``, so
terrain recovery and the low-ground mask are tested too. It then updates
``tests/hardcases/SHA256SUMS``, which the tests check.

    python tools/build_hard_cases.py              # every case
    python tools/build_hard_cases.py today-22dec  # just one

The 0.1 degree open data starts on 21 October 2026; earlier cases are 0.25
degree only. Licence of the data: CC BY 4.0, © ECMWF.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from areaqnh import sources  # noqa: E402

from hardcases import cases  # noqa: E402

DATA = ROOT / "tests" / "hardcases" / "data"
SUMS = ROOT / "tests" / "hardcases" / "SHA256SUMS"


def fetch(case: cases.Case, grid: str, workdir: Path) -> dict:
    """GRIB fields for one case on one grid, cropped to the case's box."""
    from ecmwf.opendata import Client

    resol = sources.ECMWF_GRIDS[grid]
    run = np.datetime64(case.run, "h")
    steps = case.steps()
    when = run.astype(object)
    extra = {} if resol == "0p25" else {"levtype": "sfc"}
    client = Client(source="google", model="ifs", resol=resol)
    target = workdir / f"{case.name}-{resol}.grib2"
    if not target.exists():
        client.retrieve(
            date=when.strftime("%Y%m%d"), time=when.hour, type="fc",
            step=steps, param=sources.ECMWF_PARAMS, target=str(target), **extra,
        )
    fields = sources.read_grib_fields(target, case.bbox())
    if resol != "0p25":
        orog = workdir / f"{case.name}-{resol}-z.grib2"
        if not orog.exists():
            client.retrieve(
                date=when.strftime("%Y%m%d"), time=when.hour, type="fc",
                step=0, param="z", target=str(orog), **extra,
            )
        fields.update(sources.read_grib_fields(orog, case.bbox()))
    return fields


def encode(fields: dict, steps: list[int]) -> dict:
    lon, lat, _ = fields[("msl", steps[0])]
    out = {"lon": lon.astype(np.float64), "lat": lat.astype(np.float64), "steps": np.array(steps)}
    out["msl"] = np.stack([np.round(fields[("msl", s)][2]) for s in steps]).astype(np.int32)
    out["sp"] = np.stack([np.round(fields[("sp", s)][2]) for s in steps]).astype(np.int32)
    out["t2"] = np.stack(
        [np.round((fields[("2t", s)][2] - 273.15) * 100.0) for s in steps]
    ).astype(np.int16)
    z = next((v for (n, _), v in fields.items() if n == "z"), None)
    if z is not None:
        out["z"] = np.round(z[2]).astype(np.int32)
    return out


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_sums() -> None:
    lines = [f"{sha256(p)}  {p.name}" for p in sorted(DATA.glob("*.npz"))]
    SUMS.write_text("\n".join(lines) + "\n")


def build(case: cases.Case, grid: str, workdir: Path) -> Path:
    steps = case.steps()
    data = encode(fetch(case, grid, workdir), steps)
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / cases.data_name(case.name, grid)
    np.savez_compressed(path, **data)
    print(f"{path.name}: {path.stat().st_size / 1e3:.0f} kB, steps {steps}, "
          f"grid {data['lon'].size} x {data['lat'].size}")
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="case names (default: every ECMWF case)")
    ap.add_argument("--workdir", help="keep downloaded GRIB files here (default: a temporary folder)")
    args = ap.parse_args(argv)
    chosen = [c for c in cases.CASES.values() if c.kind == "ecmwf"]
    if args.names:
        chosen = [cases.CASES[n] for n in args.names]
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(args.workdir or tmp)
        work.mkdir(parents=True, exist_ok=True)
        for case in chosen:
            for grid in case.grids:
                build(case, grid, work)
    write_sums()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
