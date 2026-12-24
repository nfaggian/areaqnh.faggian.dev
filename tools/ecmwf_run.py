"""Download one run's fields from ECMWF's open data, for the scripts that build bundled forecasts."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from areaqnh import sources  # noqa: E402


def fetch_fields(run: np.datetime64, steps: list[int], grid: str, bbox, workdir: Path) -> dict:
    """The fields :func:`areaqnh.sources.field_from_ecmwf` needs, inside ``bbox``.

    They come from ECMWF's copy on Google Cloud, which keeps old runs and
    needs no account. A GRIB file already in ``workdir`` is not fetched again.
    """
    from ecmwf.opendata import Client

    resol = sources.ECMWF_GRIDS[grid]
    client = Client(source="google", model="ifs", resol=resol)
    when = np.datetime64(run, "h").astype(object)
    extra = {"levtype": "sfc"} if grid == "0.1" else {}

    def fetch(name: str, step, param) -> dict:
        target = workdir / f"{when:%Y%m%dT%H}-{resol}-{name}.grib2"
        if not target.exists():
            client.retrieve(
                date=when.strftime("%Y%m%d"), time=when.hour, type="fc",
                step=step, param=param, target=str(target), **extra,
            )
        return sources.read_grib_fields(target, bbox)

    fields = fetch(f"{steps[0]}-{steps[-1]}", steps, sources.ECMWF_PARAMS)
    if grid == "0.1":
        fields.update(fetch("z", 0, "z"))
    return fields
