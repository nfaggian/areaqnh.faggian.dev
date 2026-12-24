"""Real data sources.

Forecast pressure (default): ECMWF open data
    The ECMWF IFS deterministic forecast, downloaded directly from ECMWF's
    open-data service with the ``ecmwf-opendata`` client (only the
    ``msl``, ``sp`` and ``2t`` fields, by byte range). Two grids are open:
    0.25 degree (the default) and, since 20 October 2026, 0.1 degree,
    interpolated from the same 9 km model and published about two hours
    after the 0.25 degree files. The 0.1 degree files also carry the
    model's own orography (surface geopotential ``z`` at step 0), which
    is used instead of the inferred terrain below. Steps are 3-hourly to
    144 h; the solver interpolates linearly to hourly values so every
    window has its start, end and the hours between. Licence: CC BY 4.0
    (attribution: ECMWF). The Bureau of Meteorology does not publish its
    own forecast pressure field openly (ACCESS model output is for paid
    Registered Users), which is why an open model is used. Only the
    Australian domain is kept.

    QNH at each grid point is computed from the model's surface pressure
    and the model terrain height with the ICAO standard atmosphere, which
    is how QNH is defined. The terrain height is recovered from the model's
    own surface pressure, mean sea level pressure and 2 m temperature by
    inverting ECMWF's reduction to mean sea level, since the open data has
    no orography field at 0.25 degree. At 0.1 degree the model orography is
    read directly.

Forecast pressure (alternative): Open-Meteo
    Open-Meteo's forecast API with the ECMWF IFS HRES 9 km model
    (``models=ecmwf_ifs``, hourly). CC BY 4.0, free for non-commercial use,
    rate limited (600 calls a minute, 5,000 an hour, 10,000 a day).

Station observations
    Bureau of Meteorology latest-observation XML files on the anonymous
    FTP service (``ftp://ftp.bom.gov.au/anon/gen/fwo/IDx60920.xml``, one per
    state, updated every 10 minutes). Under the anonymous FTP terms this
    material is for personal, non-commercial use and may not be supplied to
    anyone else, so observations are only cached locally and never written
    into anything meant for publishing. Source: Bureau of Meteorology,
    © Commonwealth of Australia.
"""

from __future__ import annotations

import contextlib
import contextvars
import csv
import hashlib
import json
import math
import os
import re
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from . import progress
from .solver import Field
from .verify import Observation

FT_PER_M = 3.28084
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_MODEL = "ecmwf_ifs"
OPEN_METEO_ATTRIBUTION = "Weather data by Open-Meteo.com (CC BY 4.0), ECMWF IFS model"
BOM_FTP = "ftp://ftp.bom.gov.au/anon/gen/fwo/"
BOM_STATES = {
    "NT": "IDD60920",
    "NSW": "IDN60920",
    "ACT": "IDN60920",
    "QLD": "IDQ60920",
    "SA": "IDS60920",
    "TAS": "IDT60920",
    "VIC": "IDV60920",
    "WA": "IDW60920",
}
BOM_ATTRIBUTION = (
    "Observations: Bureau of Meteorology, © Commonwealth of Australia. "
    "Anonymous FTP data, personal non-commercial use only; not for redistribution."
)
USER_AGENT = "areaqnh/0.1 (+https://github.com/nfaggian/areaqnh.faggian.dev)"
CACHE_DIR = Path.home() / ".cache" / "areaqnh"
AUSTRALIA_BBOX = (110.0, -45.0, 161.0, -9.0)
"""West, south, east, north: the Australian domain fetches are limited to."""


# ---------------------------------------------------------------- physics


def qnh_from_station_pressure(p_hpa, elev_m):
    """QNH (hPa) from station pressure and elevation, ICAO standard atmosphere.

    ``QNH = (p^0.190263 + 8.417286e-5 * h)^(1 / 0.190263)`` with ``p`` in hPa
    and ``h`` in metres.
    """
    n = 0.190263
    p = np.asarray(p_hpa, dtype=float)
    h = np.asarray(elev_m, dtype=float)
    return (p**n + 8.417286e-5 * h) ** (1.0 / n)


# ---------------------------------------------------------------- ECMWF open data

ECMWF_ATTRIBUTION = "Forecast: ECMWF IFS open data (CC BY 4.0), © ECMWF"
ECMWF_PARAMS = ["msl", "sp", "2t"]
ECMWF_GRIDS = {"0.25": "0p25", "0.1": "0p1"}
"""Open-data grid spacing (degrees, as text) to the ``ecmwf-opendata`` resolution."""
ECMWF_PUBLISH_LAG_H = {"0p25": 8, "0p1": 10}
"""Hours after base time to wait before asking for a run (0.1 degree comes ~2 h later)."""
RD = 287.05  # J/(kg K), dry air
G0 = 9.80665
LAPSE = 0.0065


T_COLD = 255.0
T_WARM = 290.5


def ecmwf_reduction_exponent(z_m, t_star_k):
    """``ln(msl / sp)`` of the IFS reduction to mean sea level.

    ECMWF does not reduce with a plain standard lapse rate. Following
    Trenberth et al. (1993), as documented for the IFS: with ``T*`` the
    surface temperature, ``gamma`` = 0.0065 K/m and ``T0 = T* + gamma z``,

    * a cold surface is warmed: ``T* < 255`` gives ``T* = (T* + 255) / 2``;
    * a warm sea-level temperature is capped: when ``T0 > 290.5``, either
      ``T* > 290.5`` and then ``gamma = 0`` and ``T* = (290.5 + T*) / 2``, or
      ``gamma = (290.5 - T*) / z``;

    then ``x = gamma z / T*`` and
    ``msl = sp * exp(g z / (R T*) * (1 - x / 2 + x^2 / 3))``.
    """
    z = np.asarray(z_m, dtype=float)
    t_star = np.asarray(t_star_k, dtype=float)
    t0 = t_star + LAPSE * z
    ts = np.where(t_star < T_COLD, 0.5 * (t_star + T_COLD), t_star)
    hot = (t0 > T_WARM) & (t_star > T_WARM)
    capped = (t0 > T_WARM) & ~hot
    gamma_z = np.where(hot, 0.0, np.where(capped, T_WARM - ts, LAPSE * z))
    ts = np.where(hot, 0.5 * (T_WARM + ts), ts)
    x = gamma_z / ts
    return G0 * z / (RD * ts) * (1 - x / 2 + x**2 / 3)


def terrain_from_pressures(sp_hpa, msl_hpa, t2_k, iterations: int = 48):
    """Model terrain height (m) from surface pressure, MSLP and 2 m temperature.

    Inverts the IFS reduction to mean sea level (see
    :func:`ecmwf_reduction_exponent`) by bisection on the height, so the
    height is the one that turns ``sp`` into ``msl`` under ECMWF's own
    rule. A plain standard-lapse hypsometric inversion overestimates the
    height in hot weather (about 11 m at 300 m and 310 K), which would put
    QNH about 1.3 hPa too high.

    Assumption: the 2 m temperature stands in for ``T*``. ECMWF derives
    ``T*`` from the lowest model level, which the open data does not
    carry, so a residual height error remains where the two differ (about
    0.35% of the height per kelvin).
    """
    sp = np.asarray(sp_hpa, dtype=float)
    msl = np.asarray(msl_hpa, dtype=float)
    t2 = np.asarray(t2_k, dtype=float)
    target = np.log(msl / sp)
    shape = np.broadcast(sp, msl, t2).shape
    t2 = np.broadcast_to(t2, shape)
    lo = np.full(shape, -1000.0)
    hi = np.full(shape, 9000.0)
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        above = ecmwf_reduction_exponent(mid, t2) > target
        hi = np.where(above, mid, hi)
        lo = np.where(above, lo, mid)
    return 0.5 * (lo + hi)


_LOW_GROUND_CACHE: dict = {}


def _low_ground():
    """The bundled 0.02 degree mask of ground below 1,000 ft, or ``None``."""
    if "mask" in _LOW_GROUND_CACHE:
        return _LOW_GROUND_CACHE["mask"]
    from importlib import resources

    path = resources.files("areaqnh") / "data" / "low_ground.npz"
    try:
        with path.open("rb") as fh, np.load(fh) as data:
            low = np.unpackbits(data["low"], axis=1, count=int(data["ncols"])).astype(bool)
            out = (data["lon"], data["lat"], low)
            _LOW_GROUND_CACHE["mask"] = out
            return out
    except FileNotFoundError:
        return None


def low_level_heights(lon, lat, elev_ft, limit_ft: float = 1000.0, mask=None):
    """Heights for the low-level test, corrected with real terrain.

    The Area QNH rule applies at ground below 1,000 ft. A model grid node
    carries the average height of its cell, which hides valleys and plains
    inside higher cells and can put a plateau edge below the limit. Each
    node's cell (half a grid step either way) is looked up in the bundled
    terrain mask: a cell that holds any ground below the limit gets a
    height just under it (or its own height if lower); a cell with none
    gets at least the limit. Nodes outside the mask keep their height.
    """
    elev_ft = np.asarray(elev_ft, dtype=float)
    mask = _low_ground() if mask is None else mask
    if mask is None or limit_ft != 1000.0:
        return elev_ft
    mlon, mlat, low = mask
    sat_hit = _LOW_GROUND_CACHE.get(("sat", id(low)))
    if sat_hit is not None and sat_hit[0] is low:
        sat = sat_hit[1]
    else:
        sat = np.zeros((low.shape[0] + 1, low.shape[1] + 1), dtype=np.int64)
        sat[1:, 1:] = low.cumsum(0).cumsum(1)
        if mask is _LOW_GROUND_CACHE.get("mask"):
            _LOW_GROUND_CACHE[("sat", id(low))] = (low, sat)
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    hx = 0.5 * float(np.abs(np.diff(lon)).min()) if lon.size > 1 else 0.0
    hy = 0.5 * float(np.abs(np.diff(lat)).min()) if lat.size > 1 else 0.0
    x0 = np.searchsorted(mlon, lon - hx, "left")
    x1 = np.searchsorted(mlon, lon + hx, "right")
    y0 = np.searchsorted(mlat, lat - hy, "left")
    y1 = np.searchsorted(mlat, lat + hy, "right")
    inside_x = (lon - hx >= mlon[0] - 0.02) & (lon + hx <= mlon[-1] + 0.02)
    inside_y = (lat - hy >= mlat[0] - 0.02) & (lat + hy <= mlat[-1] + 0.02)
    count = (
        sat[y1[:, None], x1[None, :]]
        - sat[y0[:, None], x1[None, :]]
        - sat[y1[:, None], x0[None, :]]
        + sat[y0[:, None], x0[None, :]]
    )
    known = inside_y[:, None] & inside_x[None, :] & (x1 > x0)[None, :] & (y1 > y0)[:, None]
    out = elev_ft.copy()
    has_low = known & (count > 0)
    out[has_low] = np.minimum(elev_ft[has_low], limit_ft - 1.0)
    none_low = known & (count == 0)
    out[none_low] = np.maximum(elev_ft[none_low], limit_ft)
    return out


def read_grib_fields(path, bbox):
    """``{(shortName, step_h): (lon, lat, values[lat, lon])}`` inside ``bbox``.

    Latitudes come back ascending (south to north). Needs ``eccodes``.
    """
    import eccodes

    west, south, east, north = bbox
    out = {}
    with open(path, "rb") as fh:
        while True:
            gid = eccodes.codes_grib_new_from_file(fh)
            if gid is None:
                break
            try:
                name = eccodes.codes_get(gid, "shortName")
                step = int(eccodes.codes_get(gid, "endStep"))
                ni = eccodes.codes_get(gid, "Ni")
                nj = eccodes.codes_get(gid, "Nj")
                vals = eccodes.codes_get_values(gid).reshape(nj, ni)
                lats = eccodes.codes_get_array(gid, "latitudes").reshape(nj, ni)[:, 0]
                lons = eccodes.codes_get_array(gid, "longitudes").reshape(nj, ni)[0, :]
            finally:
                eccodes.codes_release(gid)
            lons = np.where(lons > 180, lons - 360, lons)
            order_x = np.argsort(lons)
            lons, vals = lons[order_x], vals[:, order_x]
            order_y = np.argsort(lats)
            lats, vals = lats[order_y], vals[order_y]
            xs = (lons >= west - 1e-6) & (lons <= east + 1e-6)
            ys = (lats >= south - 1e-6) & (lats <= north + 1e-6)
            out[(name, step)] = (lons[xs], lats[ys], vals[np.ix_(ys, xs)])
    return out


QNH_STEP_HPA = 1e-3
ELEV_STEP_FT = 1e-2


def steady_field(fld: Field) -> Field:
    """``fld`` with QNH rounded to 0.001 hPa and heights to 0.01 ft.

    numpy works out powers, exponentials and logarithms with whatever
    vector instructions the processor has, and different processors give
    answers that differ in the last few bits (about 1e-12 hPa here). The
    solver's choices can turn on such differences where two options are
    equal, so the same forecast could come out differently on different
    machines. Rounding the field far above that noise, and far below what
    the forecast resolves (GRIB packs pressure to about 0.01 hPa), gives
    every machine the same numbers.
    """
    fld.qnh = np.round(fld.qnh / QNH_STEP_HPA) * QNH_STEP_HPA
    fld.elev_ft = np.round(fld.elev_ft / ELEV_STEP_FT) * ELEV_STEP_FT
    return fld


def field_from_ecmwf(fields: dict, run: np.datetime64, start, end) -> Field:
    """Hourly :class:`Field` over ``[start, end]`` from 3-hourly GRIB fields.

    When ``fields`` holds the model orography (``z``, surface geopotential,
    as in the 0.1 degree files) on the same grid, terrain heights come from
    it; otherwise they are recovered from the pressures.
    """
    run = np.datetime64(run, "m")
    orography = next((v for (n, _), v in fields.items() if n == "z"), None)
    steps = sorted({s for (n, s) in fields if n in ECMWF_PARAMS})
    for name in ECMWF_PARAMS:
        missing = [s for s in steps if (name, s) not in fields]
        if missing:
            raise ValueError(f"ECMWF data is missing {name} at steps {missing}")
    lon, lat, _ = fields[("msl", steps[0])]
    step_times = np.array([run + np.timedelta64(s * 60, "m") for s in steps])

    def stack(name, scale=1.0):
        return np.stack([fields[(name, s)][2] * scale for s in steps])

    msl = stack("msl", 0.01)  # Pa -> hPa
    sp = stack("sp", 0.01)
    t2 = stack("2t")
    hours = np.arange(
        np.datetime64(start, "h"), np.datetime64(end, "h") + np.timedelta64(1, "h"), np.timedelta64(1, "h")
    ).astype("datetime64[m]")
    if hours[0] < step_times[0] or hours[-1] > step_times[-1]:
        raise ValueError("ECMWF steps do not cover the window")
    x = (step_times - step_times[0]).astype(float)
    xi = (hours - step_times[0]).astype(float)

    def interp(a):
        if x.size == 1:
            return np.broadcast_to(a[0:1], (xi.size,) + a.shape[1:]).copy()
        idx = np.clip(np.searchsorted(x, xi, side="right") - 1, 0, x.size - 2)
        w = ((xi - x[idx]) / (x[idx + 1] - x[idx]))[:, None, None]
        return a[idx] * (1.0 - w) + a[idx + 1] * w

    if orography is not None and orography[2].shape == msl.shape[1:]:
        elev_m = orography[2] / G0  # geopotential (m2/s2) to metres
    else:
        # Terrain is a model constant: average the estimate over the steps.
        elev_m = terrain_from_pressures(sp, msl, t2).mean(axis=0)
    qnh = qnh_from_station_pressure(interp(sp), np.clip(elev_m, -100, None)[None])
    return steady_field(Field(lon, lat, hours, qnh, low_level_heights(lon, lat, elev_m * FT_PER_M)))


def ecmwf_run_and_steps(start, end, now=None, lag_hours: int = 8):
    """Candidate runs (newest first) and the 3-hourly steps covering the window.

    A run is a candidate when its base time is at or before the window
    start and at least ``lag_hours`` old (open data appears some hours
    after base time). The caller falls back to older runs if a download
    fails.
    """
    start = np.datetime64(start, "h")
    end = np.datetime64(end, "h")
    now = np.datetime64("now", "h") if now is None else np.datetime64(now, "h")
    latest = min(now - np.timedelta64(lag_hours, "h"), start)
    day = latest.astype("datetime64[D]").astype("datetime64[h]")
    run = day + np.timedelta64((int((latest - day).astype(int)) // 6) * 6, "h")
    out = []
    for k in range(4):
        r = run - np.timedelta64(6 * k, "h")
        s0 = int((start - r).astype(int)) // 3 * 3
        s1 = -(-int((end - r).astype(int)) // 3) * 3
        if s1 <= 144:
            out.append((r, list(range(s0, s1 + 1, 3))))
    return out


# ECMWF's own server first, then the copies ECMWF publishes on public
# clouds. Google's copy was the quickest and steadiest in testing; Amazon's
# throttles bursts of the byte-range requests the client makes.
ECMWF_SOURCES = ("ecmwf", "google", "aws", "azure")
ECMWF_SOURCE_NAMES = {
    "ecmwf": "ECMWF's own server",
    "google": "ECMWF's copy on Google Cloud",
    "aws": "ECMWF's copy on Amazon Web Services",
    "azure": "ECMWF's copy on Microsoft Azure",
}


class SourceUnavailable(RuntimeError):
    """A whole source failed (unreachable, throttled or erroring)."""


def _default_client(source: str):
    from ecmwf.opendata import Client

    # Few, short retries: a run that isn't published yet should fall back
    # to the previous run quickly rather than wait for minutes.
    kwargs = {"source": source, "model": "ifs", "resol": "0p25", "maximum_retries": 2, "retry_after": 5}
    if not progress.active():
        return Client(**kwargs)

    from requests import RequestException
    from requests.adapters import HTTPAdapter

    class ReportingClient(Client):
        expected_bytes = 0

        # The index says how many bytes are wanted before any are fetched.
        # Added up: at 0.1 degree the terrain is a second, small request.
        def _get_urls(self, *args, **kw):
            result = super()._get_urls(*args, **kw)
            with contextlib.suppress(TypeError, ValueError):
                self.expected_bytes += sum(length for _, parts in result.urls for _, length in parts)
            return result

    class ReportingAdapter(HTTPAdapter):
        def send(self, request, **kw):
            try:
                return super().send(request, **kw)
            except RequestException:
                # The client waits a few seconds and tries once more.
                progress.emit("detail", text=f"No answer yet from {ECMWF_SOURCE_NAMES[source]}")
                raise

    client = ReportingClient(**kwargs)
    client.session.hooks["response"].append(_report_response)
    client.session.mount("https://", ReportingAdapter())
    return client


def _report_response(r, *args, **kwargs):
    """Say what an ``ecmwf-opendata`` request is for, from the file it names."""
    name = urllib.parse.urlsplit(r.url).path.rsplit("/", 1)[-1]
    step = re.search(r"-(\d+)h-", name)
    ahead = ""
    if step:
        ahead = f" for {int(step[1])} hours ahead" if int(step[1]) else " for the start of the run"
    if r.status_code == 429 or r.status_code >= 500:
        progress.emit("note", text=f"The server answered {r.status_code}{ahead}; the download tries again.")
    elif r.ok and name.endswith(".index"):
        progress.emit("detail", text=f"Reading the list of fields{ahead}")
    elif r.ok and r.request.method == "GET":
        progress.emit("detail", text=f"Downloading the forecast{ahead}")
    return r


@contextlib.contextmanager
def _counting_bytes(client, target: Path):
    """Report how much of a download has arrived, from the size of its file.

    Read off the disk because the client doesn't say: it fetches the parts
    of a file in several requests, some outside its own HTTP session.
    """
    if not progress.active():
        yield
        return
    last, done_with_it = 0, threading.Event()

    def report() -> None:
        nonlocal last
        got = 0
        for path in (target, _orography_path(target)):
            with contextlib.suppress(OSError):
                got += path.stat().st_size
        total = getattr(client, "expected_bytes", 0) or None
        if total is not None:
            got = min(got, total)  # the terrain is in both files while it is added
        if got > last:
            last = got
            progress.emit("bytes", done=got, total=total)

    def watch() -> None:
        with contextlib.suppress(progress.Cancelled):  # the download itself stops at its own next event
            while not done_with_it.wait(0.1):
                report()

    watcher = threading.Thread(target=contextvars.copy_context().run, args=(watch,), daemon=True)
    watcher.start()
    try:
        yield
    finally:
        done_with_it.set()
        watcher.join()
    report()


def _orography_path(target: Path) -> Path:
    return target.with_name(target.stem + "-z.grib2")


def fetch_ecmwf_field(
    bbox: tuple[float, float, float, float],
    start: np.datetime64,
    end: np.datetime64,
    res: float | None = None,
    source: str = "auto",
    cache_dir: Path | None = CACHE_DIR,
    client=None,
    now=None,
    make_client=None,
    grid: str = "0.25",
) -> Field:
    """Forecast QNH over ``bbox`` from ECMWF IFS open data.

    ``grid`` is ``"0.25"`` (default) or ``"0.1"``. The 0.1 degree grid
    is about 9 km, carries the model orography, and comes about two hours
    later; when no source can supply it the 0.25 degree grid is used
    instead, and ``provenance["failed"]`` says why.

    ``source`` is ``auto`` (try :data:`ECMWF_SOURCES` in turn, moving on
    when one is unreachable, throttled or failing) or one ``ecmwf-opendata``
    source: ``ecmwf``, ``google``, ``aws`` or ``azure``. Every source serves
    the same files, so a download cached from one is used for all. The
    returned field carries ``provenance``: the source, run and grid used,
    and what failed on the way. ``res`` is ignored (the grid is the
    model's); it is accepted so the call matches
    :func:`fetch_open_meteo_field`.
    """
    if str(grid) not in ECMWF_GRIDS:
        raise ValueError(f"unknown ECMWF grid {grid!r}; use one of {tuple(ECMWF_GRIDS)}")
    grid = str(grid)
    resol = ECMWF_GRIDS[grid]
    if source == "auto":
        names = ECMWF_SOURCES
    elif source in ECMWF_SOURCES:
        names = (source,)
    else:
        raise ValueError(f"unknown ECMWF source {source!r}; use auto or one of {ECMWF_SOURCES}")
    if client is not None:
        make_client = lambda _name: client  # noqa: E731
    make_client = make_client or _default_client

    runs = ecmwf_run_and_steps(start, end, now=now, lag_hours=ECMWF_PUBLISH_LAG_H[resol])
    # A run already downloaded needs no network at all.
    for run, steps in runs:
        cache = _cache_path(cache_dir, run, steps, resol)
        if cache is not None and cache.exists():
            fld = field_from_ecmwf(read_grib_fields(cache, bbox), run, start, end)
            fld.provenance = {"source": "cache", "run": str(run) + "Z", "grid": grid, "failed": []}
            progress.emit("detail", text=f"Using the {_run_name(run)} run already saved on this machine")
            return fld

    failed = []
    for name in names:
        try:
            fld = _fetch_from(make_client(name), name, runs, bbox, start, end, cache_dir, resol)
        except SourceUnavailable as exc:
            failed.append(f"{ECMWF_SOURCE_NAMES[name]}: {exc}")
            progress.emit("note", text=_sentence(failed[-1]))
            continue
        fld.provenance["failed"] = failed
        fld.provenance["grid"] = grid
        return fld
    if grid != "0.25":
        # The finer grid comes later and from fewer copies: fall back.
        progress.emit("note", text=f"No source has the {grid}° grid for this window, so using the 0.25° grid.")
        fld = fetch_ecmwf_field(
            bbox, start, end, source=source, cache_dir=cache_dir, now=now,
            make_client=make_client, grid="0.25",
        )
        fld.provenance["failed"] = [f"{grid}° grid: " + "; ".join(failed)] + fld.provenance["failed"]
        return fld
    raise RuntimeError("could not reach ECMWF open data from any source (" + "; ".join(failed) + ")")


def _run_name(run) -> str:
    """``00Z 24 Dec`` for a run's base time."""
    when = np.datetime64(run, "m").astype(object)
    return f"{when:%H}Z {when.day} {when:%b}"


def _sentence(text: str) -> str:
    return text[:1].upper() + text[1:].rstrip(".") + "."


def _cache_path(cache_dir, run, steps, resol="0p25"):
    if cache_dir is None:
        return None
    tag = "" if resol == "0p25" else f"-{resol}"
    return Path(cache_dir) / f"ecmwf{tag}-{str(run).replace(':', '')}-{steps[0]}-{steps[-1]}.grib2"


def _fetch_from(client, name, runs, bbox, start, end, cache_dir, resol="0p25") -> Field:
    """Newest published run from one source; older runs when one is missing."""
    errors = []
    # The 0.1 degree files are split into surface and pressure-level
    # files; asking for the surface level reads only the surface index.
    extra = {} if resol == "0p25" else {"resol": resol, "levtype": "sfc"}
    for run, steps in runs:
        cache = _cache_path(cache_dir, run, steps, resol)
        # Downloaded under a name of its own and moved into the cache once
        # it is complete and readable: another solve may look for the same
        # file meanwhile, and this one may be cancelled part-way.
        whole = cache or Path(tempfile_name(f"ecmwf-{resol}-{str(run).replace(':', '')}"))
        target = whole.with_name(f"{whole.stem}.{os.getpid()}-{threading.get_ident()}.part")
        target.parent.mkdir(parents=True, exist_ok=True)
        when = run.astype(object)
        progress.emit("detail", text=f"Asking {ECMWF_SOURCE_NAMES.get(name, name)} for the {_run_name(run)} run")
        try:
            try:
                with _counting_bytes(client, target):
                    client.retrieve(
                        date=when.strftime("%Y%m%d"),
                        time=when.hour,
                        type="fc",
                        step=steps,
                        param=ECMWF_PARAMS,
                        target=str(target),
                        **extra,
                    )
                    if resol != "0p25":
                        _append_orography(client, when, target, extra)
            except Exception as exc:  # noqa: BLE001 - classify, then move on
                if _is_network_failure(exc):
                    raise SourceUnavailable("could not connect") from exc
                if _is_server_failure(exc):
                    raise SourceUnavailable(f"server error ({_short(exc)})") from exc
                errors.append(f"{run}Z: {_short(exc)}")  # not published yet: older run
                progress.emit("note", text=f"The {_run_name(run)} run isn't there yet, so trying the one before it.")
                continue
            progress.emit("detail", text="Reading the pressure fields")
            try:
                fld = field_from_ecmwf(read_grib_fields(target, bbox), run, start, end)
            except Exception as exc:  # noqa: BLE001 - a broken file is the source's fault
                raise SourceUnavailable(f"unreadable file for {run}Z ({_short(exc)})") from exc
            if cache is not None:
                os.replace(target, cache)
        finally:
            target.unlink(missing_ok=True)
        fld.provenance = {"source": name, "run": str(run) + "Z", "failed": []}
        return fld
    raise SourceUnavailable("no published run covers this window yet (" + "; ".join(errors) + ")")


def _append_orography(client, when, target: Path, extra: dict) -> None:
    """Add the run's surface geopotential (step 0 only) to ``target``."""
    orog = _orography_path(target)
    try:
        client.retrieve(
            date=when.strftime("%Y%m%d"), time=when.hour, type="fc", step=0,
            param="z", target=str(orog), **extra,
        )
        with open(target, "ab") as out:
            out.write(orog.read_bytes())
    except Exception as exc:  # noqa: BLE001
        # Without it the terrain is inferred from the pressures, as at
        # 0.25 degree; only an unreachable source is worth failing over.
        if _is_network_failure(exc) or _is_server_failure(exc):
            raise
    finally:
        orog.unlink(missing_ok=True)


def _short(exc: BaseException) -> str:
    return str(exc).splitlines()[0][:120] if str(exc) else type(exc).__name__


def _is_server_failure(exc: BaseException) -> bool:
    """True for throttling or server errors (HTTP 429 or 5xx)."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status is not None and (status == 429 or status >= 500):
            return True
        if re.search(r"\b(429|50[0-4])\b|SlowDown|Service Unavailable", str(exc)):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def _is_network_failure(exc: BaseException) -> bool:
    """True when the error means the server couldn't be reached at all."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        name = type(exc).__name__
        if any(k in name for k in ("ConnectionError", "ProxyError", "Timeout", "NameResolution")):
            return True
        if isinstance(exc, (ConnectionError, TimeoutError)):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def check_ecmwf_sources(start, end, make_client=None, now=None) -> list[dict]:
    """Try a small download (one step of MSL pressure) from every source.

    Returns one row per source: name, ok, seconds and the run or error.
    """
    import time as _time

    make_client = make_client or _default_client
    run, steps = ecmwf_run_and_steps(start, end, now=now)[-1]  # oldest: surely published
    rows = []
    for name in ECMWF_SOURCES:
        t0 = _time.monotonic()
        target = Path(tempfile_name(f"check-{name}"))
        when = run.astype(object)
        try:
            make_client(name).retrieve(
                date=when.strftime("%Y%m%d"), time=when.hour, type="fc",
                step=steps[0], param="msl", target=str(target),
            )
            ok, detail = True, f"run {run}Z"
        except Exception as exc:  # noqa: BLE001
            ok, detail = False, _short(exc)
        finally:
            target.unlink(missing_ok=True)
        rows.append(
            {"source": name, "name": ECMWF_SOURCE_NAMES[name], "ok": ok,
             "seconds": round(_time.monotonic() - t0, 1), "detail": detail}
        )
    return rows


def tempfile_name(stem: str) -> str:
    import tempfile

    return str(Path(tempfile.gettempdir()) / f"{stem}.grib2")


# ---------------------------------------------------------------- Open-Meteo


def _grid(bbox, res):
    west, south, east, north = bbox
    lon = np.round(np.arange(west, east + res / 2, res), 4)
    lat = np.round(np.arange(south, north + res / 2, res), 4)
    return lon, lat


def _http_json(url: str, timeout: float = 60.0):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def parse_open_meteo(batches: list, lon: np.ndarray, lat: np.ndarray) -> Field:
    """Assemble Open-Meteo multi-location responses into a :class:`Field`.

    ``batches`` are the decoded JSON responses in request order; together
    they hold one entry per grid point in row-major (lat, lon) order.
    """
    points = []
    for b in batches:
        points.extend(b if isinstance(b, list) else [b])
    ny, nx = lat.size, lon.size
    if len(points) != ny * nx:
        raise ValueError(f"expected {ny * nx} points, got {len(points)}")
    times = np.array(points[0]["hourly"]["time"], dtype="datetime64[m]")
    nt = times.size
    sp = np.full((nt, ny * nx), np.nan)
    elev = np.full(ny * nx, np.nan)
    for i, p in enumerate(points):
        if list(p["hourly"]["time"]) != list(points[0]["hourly"]["time"]):
            raise ValueError("Open-Meteo points returned different time axes")
        vals = p["hourly"].get("surface_pressure")
        if vals is None:
            raise ValueError("Open-Meteo response has no surface_pressure")
        sp[:, i] = np.array([np.nan if v is None else v for v in vals], dtype=float)
        elev[i] = p.get("elevation", 0.0) or 0.0
    qnh = qnh_from_station_pressure(sp, elev[None, :]).reshape(nt, ny, nx)
    if np.isnan(qnh).any():
        # Fill the odd missing value from its neighbours in time.
        for t in range(nt):
            bad = np.isnan(qnh[t])
            if bad.any():
                ref = qnh[t - 1] if t > 0 else qnh[t + 1]
                qnh[t][bad] = ref[bad]
    return steady_field(Field(lon, lat, times, qnh, (elev * FT_PER_M).reshape(ny, nx)))


def fetch_open_meteo_field(
    bbox: tuple[float, float, float, float],
    start: np.datetime64,
    end: np.datetime64,
    res: float = 0.5,
    model: str = OPEN_METEO_MODEL,
    batch: int = 100,
    cache_dir: Path | None = CACHE_DIR,
    max_calls_per_minute: int = 500,
    fetch=_http_json,
) -> Field:
    """Forecast QNH on a regular grid over ``bbox`` (west, south, east, north).

    Requests go out in batches of ``batch`` locations and are paced to stay
    under Open-Meteo's free-tier per-minute limit. The assembled field is
    cached on disk so repeat runs for the same window cost nothing.
    """
    lon, lat = _grid(bbox, res)
    start = np.datetime64(start, "h")
    end = np.datetime64(end, "h")
    key = hashlib.sha1(
        json.dumps([list(map(float, bbox)), res, model, str(start), str(end)]).encode()
    ).hexdigest()[:16]
    if cache_dir is not None:
        cache = Path(cache_dir) / f"openmeteo-{key}.npz"
        if cache.exists():
            return Field.load(cache)

    yy, xx = np.meshgrid(lat, lon, indexing="ij")
    flat_lat, flat_lon = yy.ravel(), xx.ravel()
    batches = []
    calls_this_minute, minute_start = 0, time.monotonic()
    for i in range(0, flat_lat.size, batch):
        n = min(batch, flat_lat.size - i)
        if calls_this_minute + n > max_calls_per_minute:
            wait = 60 - (time.monotonic() - minute_start)
            if wait > 0:
                time.sleep(wait)
            calls_this_minute, minute_start = 0, time.monotonic()
        query = {
            "latitude": ",".join(f"{v:.4f}" for v in flat_lat[i : i + n]),
            "longitude": ",".join(f"{v:.4f}" for v in flat_lon[i : i + n]),
            "hourly": "surface_pressure,pressure_msl",
            "models": model,
            "start_hour": str(start)[:13] + ":00",
            "end_hour": str(end)[:13] + ":00",
            "timezone": "GMT",
        }
        batches.append(fetch(OPEN_METEO_URL + "?" + urllib.parse.urlencode(query)))
        calls_this_minute += n
    fld = parse_open_meteo(batches, lon, lat)
    fld.elev_ft = low_level_heights(fld.lon, fld.lat, fld.elev_ft)
    if cache_dir is not None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        fld.save(cache)
    return fld


# ---------------------------------------------------------------- BoM obs


def _float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def parse_bom_observations(xml_bytes: bytes) -> list[Observation]:
    """Stations' latest QNH from a BoM ``IDx60920.xml`` observations file.

    Uses ``qnh_pres`` only (the actual QNH); stations that don't report it
    are skipped. Station height (``stn-height``, metres) becomes ``elev_ft``;
    a station with no height gets ``nan``, which verification does not score
    (it cannot tell whether the station is low-level).
    """
    root = ET.fromstring(xml_bytes)
    out = []
    for stn in root.iter("station"):
        lat, lon = _float(stn.get("lat")), _float(stn.get("lon"))
        height = _float(stn.get("stn-height"))
        name = stn.get("description") or stn.get("stn-name") or stn.get("wmo-id") or ""
        wmo = stn.get("wmo-id") or ""
        if lat is None or lon is None:
            continue
        for period in stn.iter("period"):
            t = period.get("time-utc")
            if not t:
                continue
            qnh = None
            for el in period.iter("element"):
                if el.get("type") == "qnh_pres":
                    qnh = _float(el.text)
            if qnh is None:
                continue
            when = np.datetime64(t[:16], "m")
            out.append(
                Observation(
                    when,
                    lon,
                    lat,
                    float("nan") if height is None else height * FT_PER_M,
                    qnh,
                    f"{wmo} {name}".strip(),
                )
            )
    return out


def _ftp_bytes(url: str, timeout: float = 60.0) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read()


ALL_STATES = ("NSW", "NT", "QLD", "SA", "TAS", "VIC", "WA")


class Observations(list):
    """Observations plus the products that could not be fetched."""

    failed: list


def fetch_bom_observations(states=ALL_STATES, fetch=_ftp_bytes, tries: int = 2):
    """Latest QNH observations for the given states from the BoM anonymous FTP.

    Each state's product is tried ``tries`` times; a state that still fails
    is listed in ``.failed`` and the others are kept. Raises only when every
    product fails. For personal, non-commercial use only (BoM anonymous FTP
    terms).
    """
    products = sorted({BOM_STATES[s.upper()] for s in states})
    obs = Observations()
    obs.failed = []
    for i, pid in enumerate(products, 1):
        where = " and ".join(s for s, p in BOM_STATES.items() if p == pid)
        progress.emit("detail", text=f"Fetching the Bureau's latest observations for {where} ({i} of {len(products)})")
        for attempt in range(tries):
            try:
                obs.extend(parse_bom_observations(fetch(f"{BOM_FTP}{pid}.xml")))
                break
            except Exception as exc:  # noqa: BLE001 - keep the other states
                if attempt == tries - 1:
                    obs.failed.append(f"{pid}: {_short(exc)}")
                    progress.emit("note", text=f"The Bureau's file for {where} didn't come through.")
    if products and len(obs.failed) == len(products):
        raise RuntimeError("could not fetch BoM observations (" + "; ".join(obs.failed) + ")")
    return obs


OBS_COLUMNS = ["station", "time", "lon", "lat", "elev_ft", "qnh"]


def append_observations(path: str | Path, obs: list[Observation]) -> int:
    """Add observations to a local CSV, skipping (station, time) repeats.

    Returns the number of new rows. BoM data stays on this machine.
    """
    path = Path(path)
    seen = set()
    if path.exists():
        with open(path, newline="") as fh:
            seen = {(r["station"], r["time"]) for r in csv.DictReader(fh)}
    new = [o for o in obs if (o.station, str(o.time) + "Z") not in seen]
    write_header = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="") as fh:
        w = csv.writer(fh)
        if write_header:
            w.writerow(OBS_COLUMNS)
        for o in new:
            w.writerow(
                [
                    o.station,
                    str(o.time) + "Z",
                    o.lon,
                    o.lat,
                    "nan" if math.isnan(o.elev_ft) else round(o.elev_ft),
                    round(o.qnh, 1),
                ]
            )
    return len(new)


def bbox_of(areas, pad: float = 0.5, domain=AUSTRALIA_BBOX):
    """Bounding box of the areas (padded), clipped to the Australian domain."""
    import shapely

    minx, miny, maxx, maxy = shapely.unary_union([a.polygon for a in areas]).bounds
    west = max(math.floor((minx - pad) * 4) / 4, domain[0])
    south = max(math.floor((miny - pad) * 4) / 4, domain[1])
    east = min(math.ceil((maxx + pad) * 4) / 4, domain[2])
    north = min(math.ceil((maxy + pad) * 4) / 4, domain[3])
    if west >= east or south >= north:
        raise ValueError("the areas lie outside the Australian domain (110-161E, 9-45S)")
    return (west, south, east, north)
