"""ECMWF IFS open data: which run and steps to use, and QNH from the fields.

QNH comes from the model's surface pressure and terrain height with the
ICAO standard atmosphere, which is how QNH is defined. The 0.1 degree files
carry the model's orography (surface geopotential ``z`` at step 0). The 0.25
degree files don't, so there the height is worked out from the pressures.

Fields travel as ``{(shortName, step in hours): (lon, lat, values[lat, lon])}``.
"""

from __future__ import annotations

import threading

import numpy as np

from ..model import Field
from .shared import FT_PER_M, qnh_from_station_pressure, steady_field
from .terrain import GRAVITY, low_level_heights, terrain_from_pressures

ECMWF_ATTRIBUTION = "Forecast: ECMWF IFS open data (CC BY 4.0), © ECMWF"
ECMWF_PARAMS = ["msl", "sp", "2t"]
ECMWF_GRIDS = {"0.25": "0p25", "0.1": "0p1"}
"""Grid spacing (degrees, as text) to the ``ecmwf-opendata`` resolution."""
MAX_STEP_H = 144
"""The last 3-hourly step."""
CANDIDATE_RUNS = 4

HOUR = np.timedelta64(1, "h")

_reading = threading.Lock()
"""Held while a GRIB file is read: ecCodes is only safe to use from several
threads when it was built for that, and not every copy is."""


def forecast_steps(run: np.datetime64, start: np.datetime64, end: np.datetime64) -> list[int]:
    """The 3-hourly steps (hours after ``run``) that cover ``[start, end]``."""
    run = np.datetime64(run, "h")
    first = int((np.datetime64(start, "h") - run).astype(int)) // 3 * 3
    last = -(-int((np.datetime64(end, "h") - run).astype(int)) // 3) * 3
    return list(range(first, last + 1, 3))


def ecmwf_run_and_steps(start, end, lag_hours: int, now=None) -> list[tuple[np.datetime64, list[int]]]:
    """Runs that could forecast ``[start, end]``, newest first, each with its steps.

    A run qualifies when it started at or before the window and at least
    ``lag_hours`` ago, since open data appears some hours after base time.
    """
    now = np.datetime64("now", "h") if now is None else np.datetime64(now, "h")
    latest = min(now - np.timedelta64(lag_hours, "h"), np.datetime64(start, "h"))
    day = latest.astype("datetime64[D]").astype("datetime64[h]")
    newest = day + np.timedelta64((int((latest - day).astype(int)) // 6) * 6, "h")
    runs = [newest - np.timedelta64(6 * k, "h") for k in range(CANDIDATE_RUNS)]
    candidates = [(run, forecast_steps(run, start, end)) for run in runs]
    return [(run, steps) for run, steps in candidates if steps[-1] <= MAX_STEP_H]


def read_grib_fields(path, bbox) -> dict:
    """The fields of a GRIB file inside ``bbox``, both axes ascending. Needs ``eccodes``."""
    import eccodes

    fields = {}
    grids = {}
    with _reading, open(path, "rb") as fh:
        while (message := eccodes.codes_grib_new_from_file(fh)) is not None:
            try:
                name = eccodes.codes_get(message, "shortName")
                step = int(eccodes.codes_get(message, "endStep"))
                shape = eccodes.codes_get(message, "Nj"), eccodes.codes_get(message, "Ni")
                values = eccodes.codes_get_values(message).reshape(shape)
                # Asking for the coordinates takes as long as unpacking the
                # values, and a file's fields share a grid (GRIB section 3).
                grid = eccodes.codes_get(message, "md5Section3")
                if grid not in grids:
                    lat = eccodes.codes_get_array(message, "latitudes").reshape(shape)[:, 0]
                    lon = eccodes.codes_get_array(message, "longitudes").reshape(shape)[0, :]
                    grids[grid] = _axes_inside(lon, lat, bbox)
            finally:
                eccodes.codes_release(message)
            lon, lat, inside = grids[grid]
            fields[(name, step)] = (lon, lat, values[inside])
    return fields


def _axes_inside(lon: np.ndarray, lat: np.ndarray, bbox) -> tuple[np.ndarray, np.ndarray, tuple]:
    """Both axes inside ``bbox``, ascending, and the index that takes the same part of ``values[lat, lon]``."""
    west, south, east, north = bbox
    lon = np.where(lon > 180, lon - 360, lon)
    order_x, order_y = np.argsort(lon), np.argsort(lat)
    lon, lat = lon[order_x], lat[order_y]
    xs = (lon >= west - 1e-6) & (lon <= east + 1e-6)
    ys = (lat >= south - 1e-6) & (lat <= north + 1e-6)
    return lon[xs], lat[ys], np.ix_(order_y[ys], order_x[xs])


def _interpolate_hourly(values: np.ndarray, step_times: np.ndarray, hours: np.ndarray) -> np.ndarray:
    """``values[step, ...]`` at ``hours``, linear between steps."""
    x = (step_times - step_times[0]).astype(float)
    xi = (hours - step_times[0]).astype(float)
    idx = np.clip(np.searchsorted(x, xi, side="right") - 1, 0, x.size - 2)
    w = ((xi - x[idx]) / (x[idx + 1] - x[idx]))[:, None, None]
    return values[idx] * (1.0 - w) + values[idx + 1] * w


def field_from_ecmwf(fields: dict, run: np.datetime64, start, end) -> Field:
    """Hourly :class:`Field` over ``[start, end]`` from one run's 3-hourly fields."""
    run = np.datetime64(run, "m")
    orography = next((v for (name, _), v in fields.items() if name == "z"), None)
    steps = sorted({step for name, step in fields if name in ECMWF_PARAMS})
    for name in ECMWF_PARAMS:
        missing = [s for s in steps if (name, s) not in fields]
        if missing:
            raise ValueError(f"ECMWF data is missing {name} at steps {missing}")
    lon, lat, _ = fields[("msl", steps[0])]
    step_times = np.array([run + np.timedelta64(s * 60, "m") for s in steps])
    hours = np.arange(np.datetime64(start, "h"), np.datetime64(end, "h") + HOUR, HOUR).astype("datetime64[m]")
    if hours[0] < step_times[0] or hours[-1] > step_times[-1]:
        raise ValueError("ECMWF steps do not cover the window")

    msl = np.stack([fields[("msl", s)][2] * 0.01 for s in steps])  # Pa to hPa
    sp = np.stack([fields[("sp", s)][2] * 0.01 for s in steps])
    if orography is not None and orography[2].shape == msl.shape[1:]:
        elev_m = orography[2] / GRAVITY  # geopotential (m2/s2) to metres
    else:
        # Terrain is a model constant: average the estimate over the steps.
        t2 = np.stack([fields[("2t", s)][2] for s in steps])
        elev_m = terrain_from_pressures(sp, msl, t2).mean(axis=0)
    qnh = qnh_from_station_pressure(_interpolate_hourly(sp, step_times, hours), np.clip(elev_m, -100, None)[None])
    return steady_field(Field(lon, lat, hours, qnh, low_level_heights(lon, lat, elev_m * FT_PER_M)))
