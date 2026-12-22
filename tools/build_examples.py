"""Download and save the named examples in ``areaqnh.examples``.

For each example this fetches two ECMWF IFS open-data runs from ECMWF's
copy on Google Cloud (no account needed): the run the values are issued
from, and the later run used to check them. Only ``msl``, ``sp`` and ``2t``
are downloaded, by byte range. It writes
``src/areaqnh/data/examples/<name>.npz``.

    python tools/build_examples.py            # every example
    python tools/build_examples.py tc-zelia   # just one

Licence of the data: CC BY 4.0, © ECMWF.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from areaqnh import examples, sources, zones  # noqa: E402

OUT = ROOT / "src" / "areaqnh" / "data" / "examples"


def fetch_run(run: np.datetime64, start: np.datetime64, end: np.datetime64, workdir: Path):
    """Hourly forecast QNH over ``[start, end]`` from one run, on the zones' domain."""
    from ecmwf.opendata import Client

    run = np.datetime64(run, "h")
    s0 = int((np.datetime64(start, "h") - run).astype(int)) // 3 * 3
    s1 = -(-int((np.datetime64(end, "h") - run).astype(int)) // 3) * 3
    steps = list(range(s0, s1 + 1, 3))
    when = run.astype(object)
    target = workdir / f"{str(run).replace(':', '')}-{s0}-{s1}.grib2"
    if not target.exists():
        Client(source="google", model="ifs", resol="0p25").retrieve(
            date=when.strftime("%Y%m%d"), time=when.hour, type="fc",
            step=steps, param=sources.ECMWF_PARAMS, target=str(target),
        )
    return sources.field_from_ecmwf(sources.read_grib_fields(target, zones.DOMAIN), run, start, end)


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


def check_points(fld):
    """Aerodromes inside the zones whose model terrain is below 1,000 ft."""
    import shapely

    rows = [r for r in zones.point_rows() if r["kind"] == "aerodrome"]
    lon = np.array([float(r["lon"]) for r in rows])
    lat = np.array([float(r["lat"]) for r in rows])
    names = np.array([r["name"] for r in rows])
    union = shapely.unary_union([a.polygon for a in zones.load_zones()])
    keep = shapely.contains_xy(union, lon, lat)
    elev = _bilinear(fld, lon, lat, fld.elev_ft)
    keep &= elev < 1000
    return names[keep], lon[keep], lat[keep], elev[keep]


def build(ex: examples.Example, workdir: Path) -> Path:
    start = ex.window_starts[0]
    end = ex.window_starts[-1] + np.timedelta64(3, "h")
    fc = fetch_run(np.datetime64(ex.forecast_run, "h"), start, end, workdir)
    chk = fetch_run(np.datetime64(ex.check_run, "h"), start, end, workdir)
    names, lon, lat, elev = check_points(fc)
    chk_q = _bilinear(chk, lon, lat, chk.qnh).T  # (station, time)

    def centi(q):
        return np.round((q - 1000.0) * 100.0).astype(np.int16)

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{ex.name}.npz"
    np.savez_compressed(
        path,
        lon=fc.lon.astype(np.float32),
        lat=fc.lat.astype(np.float32),
        times=fc.times,
        qnh_c=centi(fc.qnh),
        elev_ft=np.round(fc.elev_ft).astype(np.int16),
        check_name=names,
        check_lon=lon.astype(np.float32),
        check_lat=lat.astype(np.float32),
        check_elev_ft=np.round(elev).astype(np.int16),
        check_qnh_c=centi(chk_q),
    )
    lo = fc.qnh.min()
    print(f"{ex.name}: {path.stat().st_size / 1e3:.0f} kB, lowest QNH {lo:.1f} hPa, "
          f"{len(names)} check aerodromes")
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help=f"any of {', '.join(examples.NAMES)} (default: all)")
    ap.add_argument("--workdir", help="keep downloaded GRIB files here (default: a temporary folder)")
    args = ap.parse_args(argv)
    names = args.names or list(examples.NAMES)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(args.workdir or tmp)
        work.mkdir(parents=True, exist_ok=True)
        for name in names:
            build(examples.EXAMPLES[name], work)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
