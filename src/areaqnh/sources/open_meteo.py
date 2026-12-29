"""Forecast pressure from Open-Meteo's API: ECMWF IFS HRES, hourly."""

from __future__ import annotations

import hashlib
import json
import time
import urllib.parse
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from ..model import Field
from .shared import CACHE_DIR, FT_PER_M, qnh_from_station_pressure, steady_field
from .terrain import low_level_heights

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_MODEL = "ecmwf_ifs"
OPEN_METEO_ATTRIBUTION = "Weather data by Open-Meteo.com (CC BY 4.0), ECMWF IFS model"
USER_AGENT = "areaqnh/0.1 (+https://github.com/nfaggian/areaqnh.faggian.dev)"
MAX_CALLS_PER_MINUTE = 500
"""The free tier allows 600; each location in a request counts as a call."""


def _http_json(url: str, timeout: float = 60.0):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def parse_open_meteo(batches: list, lon: np.ndarray, lat: np.ndarray) -> Field:
    """A :class:`Field` from decoded multi-location responses.

    ``batches`` come in request order and together hold one entry per grid
    point, row by row (``lat`` then ``lon``).
    """
    points = []
    for batch in batches:
        points.extend(batch if isinstance(batch, list) else [batch])
    ny, nx = lat.size, lon.size
    if len(points) != ny * nx:
        raise ValueError(f"expected {ny * nx} points, got {len(points)}")
    time_axis = list(points[0]["hourly"]["time"])
    times = np.array(time_axis, dtype="datetime64[m]")
    sp = np.full((times.size, ny * nx), np.nan)
    elev = np.full(ny * nx, np.nan)
    for i, point in enumerate(points):
        if list(point["hourly"]["time"]) != time_axis:
            raise ValueError("Open-Meteo points returned different time axes")
        pressures = point["hourly"].get("surface_pressure")
        if pressures is None:
            raise ValueError("Open-Meteo response has no surface_pressure")
        sp[:, i] = np.array([np.nan if v is None else v for v in pressures], dtype=float)
        elev[i] = point.get("elevation", 0.0) or 0.0
    qnh = qnh_from_station_pressure(sp, elev[None, :]).reshape(times.size, ny, nx)
    _fill_missing_hours(qnh)
    return steady_field(Field(lon, lat, times, qnh, (elev * FT_PER_M).reshape(ny, nx)))


def _fill_missing_hours(qnh: np.ndarray) -> None:
    """Replace the odd missing value with the hour before it (the hour after, at the start)."""
    for t in range(qnh.shape[0]):
        missing = np.isnan(qnh[t])
        if missing.any():
            nearby = qnh[t - 1] if t > 0 else qnh[t + 1]
            qnh[t][missing] = nearby[missing]
    if np.isnan(qnh).any():
        raise ValueError("Open-Meteo has no surface pressure for part of this window")


def fetch_open_meteo_field(
    bbox: tuple[float, float, float, float],
    start: np.datetime64,
    end: np.datetime64,
    *,
    res: float = 0.5,
    batch: int = 100,
    cache_dir: Path = CACHE_DIR,
    fetch=_http_json,
) -> Field:
    """Forecast QNH over ``bbox`` (west, south, east, north) every ``res`` degrees.

    Asks for ``batch`` locations at a time, pausing to stay under Open-Meteo's
    limit, and keeps the finished field in ``cache_dir``. A field kept for the
    same request is used again, however old: ``provenance`` says when it was
    fetched, and deleting its ``path`` fetches it afresh.
    """
    west, south, east, north = bbox
    lon = np.round(np.arange(west, east + res / 2, res), 4)
    lat = np.round(np.arange(south, north + res / 2, res), 4)
    start, end = np.datetime64(start, "h"), np.datetime64(end, "h")
    request = [list(map(float, bbox)), res, OPEN_METEO_MODEL, str(start), str(end)]
    digest = hashlib.sha1(json.dumps(request).encode()).hexdigest()[:16]
    cache = Path(cache_dir) / f"openmeteo-{digest}.npz"
    if cache.exists():
        fld = Field.load(cache)
        fld.provenance = _provenance("cache", cache)
        return fld
    fld = parse_open_meteo([fetch(url) for url in _paced_urls(lon, lat, start, end, batch)], lon, lat)
    fld.elev_ft = low_level_heights(fld.lon, fld.lat, fld.elev_ft)
    cache.parent.mkdir(parents=True, exist_ok=True)
    fld.save(cache)
    fld.provenance = _provenance("open-meteo", cache)
    return fld


def _provenance(source: str, cache: Path) -> dict:
    fetched = np.datetime64(int(cache.stat().st_mtime), "s").astype("datetime64[m]")
    return {"source": source, "fetched": f"{fetched}Z", "path": str(cache)}


def _paced_urls(lon, lat, start, end, batch: int) -> Iterator[str]:
    """The requests that cover the grid, each held back until the limit allows it."""
    yy, xx = np.meshgrid(lat, lon, indexing="ij")
    lats, lons = yy.ravel(), xx.ravel()
    calls_this_minute, minute_start = 0, time.monotonic()
    for i in range(0, lats.size, batch):
        calls = min(batch, lats.size - i)
        if calls_this_minute + calls > MAX_CALLS_PER_MINUTE:
            wait = 60 - (time.monotonic() - minute_start)
            if wait > 0:
                time.sleep(wait)
            calls_this_minute, minute_start = 0, time.monotonic()
        query = {
            "latitude": ",".join(f"{v:.4f}" for v in lats[i : i + calls]),
            "longitude": ",".join(f"{v:.4f}" for v in lons[i : i + calls]),
            "hourly": "surface_pressure",
            "models": OPEN_METEO_MODEL,
            "start_hour": str(start)[:13] + ":00",
            "end_hour": str(end)[:13] + ":00",
            "timezone": "GMT",
        }
        yield OPEN_METEO_URL + "?" + urllib.parse.urlencode(query)
        calls_this_minute += calls
