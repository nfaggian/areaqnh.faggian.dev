"""Download and save the ECMWF data for the hard-case test set.

Each case in ``tests/hardcases/cases.py`` names an ECMWF IFS open-data run
and the windows to solve. This writes the box the case needs to
``tests/hardcases/data/<case>-<grid>.npz``, as the raw fields rounded to:

* ``msl``, ``sp``: whole pascals (``int32``)
* ``t2``: hundredths of a degree (``int16``, °C)
* ``z``: whole m²/s² (``int32``), 0.1 degree only

The tests rebuild the hourly field with ``sources.field_from_ecmwf``, so
terrain recovery and the low-ground mask are tested too. It then updates
``tests/hardcases/SHA256SUMS``, which the tests check.

    python tools/build_hard_cases.py              # every case
    python tools/build_hard_cases.py today-22dec  # just one

Licence of the data: CC BY 4.0, © ECMWF.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np

from ecmwf_run import fetch_fields
from hardcases import run
from hardcases.cases import CASES, Case, data_name


def encode(fields: dict, steps: list[int]) -> dict[str, np.ndarray]:
    lon, lat, _ = fields[("msl", steps[0])]
    data = {
        "lon": lon.astype(np.float64),
        "lat": lat.astype(np.float64),
        "steps": np.array(steps),
        "msl": np.stack([np.round(fields[("msl", s)][2]) for s in steps]).astype(np.int32),
        "sp": np.stack([np.round(fields[("sp", s)][2]) for s in steps]).astype(np.int32),
        "t2": np.stack([np.round((fields[("2t", s)][2] - 273.15) * 100.0) for s in steps]).astype(np.int16),
    }
    if ("z", 0) in fields:
        data["z"] = np.round(fields[("z", 0)][2]).astype(np.int32)
    return data


def build(case: Case, grid: str, workdir: Path) -> None:
    steps = case.steps()
    data = encode(fetch_fields(np.datetime64(case.run, "h"), steps, grid, case.bbox(), workdir), steps)
    path = run.DATA / data_name(case.name, grid)
    np.savez_compressed(path, **data)
    print(
        f"{path.name}: {path.stat().st_size / 1e3:.0f} kB, steps {steps}, "
        f"grid {data['lon'].size} x {data['lat'].size}"
    )


def write_checksums() -> None:
    lines = [f"{run.sha256(path)}  {path.name}" for path in sorted(run.DATA.glob("*.npz"))]
    run.SUMS.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help="case names (default: every ECMWF case)")
    parser.add_argument("--workdir", help="keep downloaded GRIB files here (default: a temporary folder)")
    args = parser.parse_args()
    names = args.names or [case.name for case in CASES.values() if case.kind == "ecmwf"]
    with tempfile.TemporaryDirectory() as temporary:
        workdir = Path(args.workdir or temporary)
        workdir.mkdir(parents=True, exist_ok=True)
        for name in names:
            for grid in CASES[name].grids:
                build(CASES[name], grid, workdir)
    write_checksums()


if __name__ == "__main__":
    main()
