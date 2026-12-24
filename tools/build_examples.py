"""Download and save the past events in ``areaqnh.examples``.

Each needs two ECMWF IFS open-data runs: the one the values are issued from
and the later one used to check them. Writes
``src/areaqnh/data/examples/<name>.npz``.

    python tools/build_examples.py            # every example
    python tools/build_examples.py tc-zelia   # just one

Licence of the data: CC BY 4.0, © ECMWF.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import shapely

from areaqnh import examples, sources, zones
from areaqnh.solver import LOW_LEVEL_FT, Field

from ecmwf_run import ROOT, fetch_fields

OUT = ROOT / "src" / "areaqnh" / "data" / "examples"


def fetch_field(run: str, start: np.datetime64, end: np.datetime64, workdir: Path) -> Field:
    """Hourly forecast QNH over ``[start, end]`` from one run, on the zones' domain."""
    base_time = np.datetime64(run, "h")
    steps = sources.forecast_steps(base_time, start, end)
    return sources.field_from_ecmwf(
        fetch_fields(base_time, steps, "0.25", zones.DOMAIN, workdir), base_time, start, end
    )


def _bilinear(fld, lon, lat, values):
    """``values[..., lat, lon]`` at points, bilinear on the regular grid."""
    fx = (lon - fld.lon[0]) / (fld.lon[1] - fld.lon[0])
    fy = (lat - fld.lat[0]) / (fld.lat[1] - fld.lat[0])
    i0 = np.clip(np.floor(fx).astype(int), 0, fld.lon.size - 2)
    j0 = np.clip(np.floor(fy).astype(int), 0, fld.lat.size - 2)
    wx, wy = fx - i0, fy - j0
    return (
        values[..., j0, i0] * (1 - wx) * (1 - wy)
        + values[..., j0, i0 + 1] * wx * (1 - wy)
        + values[..., j0 + 1, i0] * (1 - wx) * wy
        + values[..., j0 + 1, i0 + 1] * wx * wy
    )


def check_points(fld: Field):
    """Name, lon, lat and height of the aerodromes inside the zones whose model terrain is below 1,000 ft."""
    aerodromes = [r for r in zones.point_rows() if r["kind"] == "aerodrome"]
    names = np.array([r["name"] for r in aerodromes])
    lon = np.array([float(r["lon"]) for r in aerodromes])
    lat = np.array([float(r["lat"]) for r in aerodromes])
    elev_ft = _bilinear(fld, lon, lat, fld.elev_ft)
    all_zones = shapely.unary_union([a.polygon for a in zones.load_zones()])
    keep = shapely.contains_xy(all_zones, lon, lat) & (elev_ft < LOW_LEVEL_FT)
    return names[keep], lon[keep], lat[keep], elev_ft[keep]


def _centi_above_1000(qnh: np.ndarray) -> np.ndarray:
    return np.round((qnh - 1000.0) * 100.0).astype(np.int16)


def build(example: examples.Example, workdir: Path) -> None:
    start = example.window_starts[0]
    end = example.window_starts[-1] + np.timedelta64(3, "h")
    forecast = fetch_field(example.forecast_run, start, end, workdir)
    check = fetch_field(example.check_run, start, end, workdir)
    names, lon, lat, elev_ft = check_points(forecast)
    path = OUT / f"{example.name}.npz"
    np.savez_compressed(
        path,
        lon=forecast.lon.astype(np.float32),
        lat=forecast.lat.astype(np.float32),
        times=forecast.times,
        qnh_c=_centi_above_1000(forecast.qnh),
        elev_ft=np.round(forecast.elev_ft).astype(np.int16),
        check_name=names,
        check_lon=lon.astype(np.float32),
        check_lat=lat.astype(np.float32),
        check_elev_ft=np.round(elev_ft).astype(np.int16),
        check_qnh_c=_centi_above_1000(_bilinear(check, lon, lat, check.qnh).T),
    )
    print(
        f"{example.name}: {path.stat().st_size / 1e3:.0f} kB, lowest QNH {forecast.qnh.min():.1f} hPa, "
        f"{len(names)} check aerodromes"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help=f"any of {', '.join(examples.NAMES)} (default: all)")
    parser.add_argument("--workdir", help="keep downloaded GRIB files here (default: a temporary folder)")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temporary:
        workdir = Path(args.workdir or temporary)
        workdir.mkdir(parents=True, exist_ok=True)
        for name in args.names or examples.NAMES:
            build(examples.EXAMPLES[name], workdir)


if __name__ == "__main__":
    main()
