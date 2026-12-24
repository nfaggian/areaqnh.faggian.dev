"""The map layers the web page draws from the forecast field: isobars and coloured grids.

Grids travel as one base64 string per hour, one byte per grid point, row by
row (``lat`` then ``lon``).
"""

from __future__ import annotations

import base64

import numpy as np
import shapely
from contourpy import LineType, contour_generator
from shapely.geometry import mapping, shape

from .model import LOW_LEVEL_FT, Field

ISOBAR_STEP_HPA = 2.0
ISOBAR_DETAIL_DEG = 0.05

ERROR_SCALE = 20
"""Steps per hPa of the error grid: 0.05 hPa each, up to 6.3 hPa either way."""
ERROR_LIMIT = 126
ERROR_HIGH_GROUND = -127
ERROR_NO_VALUE = -128

QNH_LEVELS = 254
QNH_NO_VALUE = 255


def _hour_index(fld: Field, when: np.datetime64) -> int:
    """The time step nearest ``when``."""
    return int(np.argmin(np.abs(fld.times - when)))


def _hour_starts(window: np.datetime64, hours: int) -> list[np.datetime64]:
    """Each whole hour from the window's start to its end, both included."""
    return [window + np.timedelta64(h, "h") for h in range(hours + 1)]


def _isobars(fld: Field, qnh: np.ndarray, bbox) -> dict:
    clip = shapely.box(*bbox)
    lines = contour_generator(x=fld.lon, y=fld.lat, z=qnh, line_type=LineType.Separate)
    lowest = np.floor(np.nanmin(qnh) / ISOBAR_STEP_HPA) * ISOBAR_STEP_HPA
    highest = np.ceil(np.nanmax(qnh) / ISOBAR_STEP_HPA) * ISOBAR_STEP_HPA
    features = []
    for level in np.arange(lowest, highest + ISOBAR_STEP_HPA / 2, ISOBAR_STEP_HPA):
        for points in lines.lines(float(level)):
            if len(points) < 2:
                continue
            line = shapely.LineString(points).simplify(ISOBAR_DETAIL_DEG).intersection(clip)
            if not line.is_empty:
                features.append(
                    {"type": "Feature", "geometry": mapping(line), "properties": {"level": int(round(level))}}
                )
    return {"type": "FeatureCollection", "features": features}


def mean_isobars(fld: Field, start: np.datetime64, end: np.datetime64, bbox) -> dict:
    """Isobars of the forecast averaged over ``[start, end]``."""
    return _isobars(fld, fld.qnh[fld.period_slice(start, end)].mean(axis=0), bbox)


def hourly_isobars(fld: Field, window: np.datetime64, hours: int, bbox) -> list[dict]:
    """Isobars at each whole hour from the window's start to its end."""
    hourly = []
    for when in _hour_starts(window, hours):
        k = _hour_index(fld, when)
        hourly.append({**_isobars(fld, fld.qnh[k], bbox), "time": str(fld.times[k]) + "Z"})
    return hourly


def _axes(fld: Field) -> dict:
    return {
        "lon": [float(fld.lon[0]), float(fld.lon[-1])],
        "lat": [float(fld.lat[0]), float(fld.lat[-1])],
        "nx": int(fld.lon.size),
        "ny": int(fld.lat.size),
    }


def _encode(codes: np.ndarray) -> str:
    return base64.b64encode(codes.tobytes()).decode()


def error_grid(fld: Field, solution_geojson: dict, window: np.datetime64, hours: int) -> dict:
    """Issued Area QNH minus forecast QNH at every grid point, hour by hour.

    Each byte is an ``int8``: ``round(error * ERROR_SCALE)``, clipped to
    ``ERROR_LIMIT``, or a code for a point outside every area
    (``ERROR_NO_VALUE``) or on ground at or above 1,000 ft, where the ±5 hPa
    rule doesn't apply (``ERROR_HIGH_GROUND``). At an hour the window is
    split on, the later period's value is used.
    """
    bands = [_band_mask(fld, feature) for feature in solution_geojson["features"]]
    low = fld.elev_ft < LOW_LEVEL_FT
    window_end = window + np.timedelta64(hours, "h")
    hourly, worst = [], 0.0
    for when in _hour_starts(window, hours):
        issued = np.full(low.shape, np.nan)
        for start, end, value, inside in bands:
            if start <= when < end or when == end == window_end:
                issued[inside] = value
        error = issued - fld.qnh[_hour_index(fld, when)]
        high_ground = np.isfinite(error) & ~low
        error[~low] = np.nan
        scored = np.isfinite(error)
        if scored.any():
            worst = max(worst, float(np.nanmax(np.abs(error))))
        steps = np.clip(np.round(error * ERROR_SCALE), -ERROR_LIMIT, ERROR_LIMIT)
        codes = np.where(scored, steps, ERROR_NO_VALUE)
        codes[high_ground] = ERROR_HIGH_GROUND
        hourly.append(_encode(codes.astype(np.int8)))
    return {
        **_axes(fld),
        "scale": ERROR_SCALE,
        "hours": hourly,
        "max_abs_hpa": round(worst, 2),
        "low_level_ft": LOW_LEVEL_FT,
    }


def _band_mask(fld: Field, feature: dict) -> tuple[np.datetime64, np.datetime64, int, np.ndarray]:
    """One issued band's period, value and the grid points inside it."""
    lon, lat = np.meshgrid(fld.lon, fld.lat)
    polygon = shape(feature["geometry"])
    west, south, east, north = polygon.bounds
    box = (lon >= west) & (lon <= east) & (lat >= south) & (lat <= north)
    inside = np.zeros(box.shape, bool)
    inside[box] = shapely.contains_xy(polygon, lon[box], lat[box])
    props = feature["properties"]
    start, end = (np.datetime64(props[key].rstrip("Z"), "m") for key in ("start", "end"))
    return start, end, props["value"], inside


def qnh_grid(fld: Field, window: np.datetime64, hours: int) -> dict | None:
    """Forecast QNH at every grid point, hour by hour, for the coloured layer.

    Each byte is a ``uint8``: ``round((qnh - base) / step)``, or
    ``QNH_NO_VALUE``. ``base`` and ``step`` are shared by every hour of the
    window, so a colour means the same pressure throughout it. The page's
    colours stop at ``p02_hpa`` and ``p98_hpa`` (2nd and 98th percentiles), so
    a deep low over the sea doesn't flatten the colours over the areas.
    """
    qnh = fld.qnh[[_hour_index(fld, when) for when in _hour_starts(window, hours)]]
    known = np.isfinite(qnh)
    if not known.any():
        return None
    lowest, highest = float(qnh[known].min()), float(qnh[known].max())
    step = max((highest - lowest) / QNH_LEVELS, 0.01)
    levels = np.clip(np.round((qnh - lowest) / step), 0, QNH_LEVELS)
    codes = np.where(known, levels, QNH_NO_VALUE).astype(np.uint8)
    return {
        **_axes(fld),
        "base": lowest,
        "step": step,
        "min_hpa": round(lowest, 2),
        "max_hpa": round(highest, 2),
        "p02_hpa": round(float(np.percentile(qnh[known], 2)), 2),
        "p98_hpa": round(float(np.percentile(qnh[known], 98)), 2),
        "hours": [_encode(hour) for hour in codes],
    }
