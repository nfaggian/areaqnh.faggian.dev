"""Made-up pressure fields and observations, over the real zones, for demos and tests."""

from __future__ import annotations

import numpy as np
import shapely

from .model import LOW_LEVEL_FT, Area, Field
from .verify import Observation
from .zones import DOMAIN, load_zones

DAY = np.datetime64("2026-12-22T00:00", "m")
SCENARIOS = ("calm", "front", "deepening-low")
GRID_STEP_DEG = 0.25
TIME_STEP_MIN = 30
HOURS = 7
STATIONS = 80
FORECAST_ERROR_HPA = 1.5
OBSERVATION_NOISE_HPA = 0.5


def areas() -> list[Area]:
    """The 31 approximate Area QNH zones."""
    return load_zones()


def terrain(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Made-up terrain (ft): an eastern range, central ranges and a western plateau."""
    xx, yy = np.meshgrid(lon, lat)
    east = 3500.0 * np.exp(-(((xx - 149.0 + 0.12 * (yy + 30)) / 1.0) ** 2)) * (yy < -16)
    central = 2200.0 * np.exp(-(((xx - 133.0) / 3.0) ** 2 + ((yy + 23.5) / 1.2) ** 2))
    west = 1400.0 * np.exp(-(((xx - 120.0) / 4.0) ** 2 + ((yy + 25.0) / 4.0) ** 2))
    return 150.0 + east + central + west


def _blob(xx, yy, x0, y0, sx, sy=None):
    """A bell-shaped bump of height 1 at ``(x0, y0)``."""
    sy = sx if sy is None else sy
    return np.exp(-(((xx - x0) / sx) ** 2 + ((yy - y0) / sy) ** 2) / 2)


def field(scenario: str) -> Field:
    """One scenario's forecast, half-hourly from 00Z to 07Z on :data:`DAY`."""
    west, south, east, north = DOMAIN
    lon = np.round(np.arange(west, east + GRID_STEP_DEG / 2, GRID_STEP_DEG), 6)
    lat = np.round(np.arange(south, north + GRID_STEP_DEG / 2, GRID_STEP_DEG), 6)
    xx, yy = np.meshgrid(lon, lat)
    minutes = np.arange(0, HOURS * 60 + 1, TIME_STEP_MIN)
    times = DAY + minutes.astype("timedelta64[m]")
    t = (minutes / 60.0)[:, None, None]

    if scenario == "calm":
        q = 1014.0 + 0.15 * (xx - 135) - 0.12 * (yy + 27) + 0.4 * np.sin(t / 3)
    elif scenario == "front":
        # A high over the Bight, a heat low over the Pilbara and a cold front
        # (trough line tilted NW-SE) crossing the south-east, moving east.
        d = (xx - 141.0 - 0.6 * t) * 0.8 - (yy + 34.0) * 0.6
        q = (
            1010.0
            + 14.0 * _blob(xx, yy, 124.0, -38.0, 7.0, 5.0)
            - 7.0 * _blob(xx, yy, 120.0, -22.0, 5.0)
            - 9.0 * np.exp(-(d**2) / (2 * 2.2**2)) * (yy < -26)
            + 1.5 * np.tanh(d / 3.0)
            - 0.3 * t
        )
    elif scenario == "deepening-low":
        # An east coast low off New South Wales deepening fast, so some
        # points fall more than 10 hPa in 3 hours.
        depth = 3.0 + 4.5 * t
        q = 1016.0 + 0.1 * (xx - 135) - depth * _blob(xx, yy, 155.0, -31.8, 1.1)
    else:
        raise ValueError(f"unknown scenario {scenario!r}; pick one of {SCENARIOS}")
    return Field(lon, lat, times, q, terrain(lon, lat))


def observations(fld: Field, seed: int = 0) -> list[Observation]:
    """Hourly observations at random low-level points inside the zones.

    The "truth" is the forecast plus an error that varies smoothly over the
    domain, and noise of its own at each reading.
    """
    rng = np.random.default_rng(seed)
    xx, yy = np.meshgrid(fld.lon, fld.lat)
    phase = rng.uniform(0, 2 * np.pi, 2)
    error = FORECAST_ERROR_HPA * np.sin(xx / 2.0 + phase[0]) * np.cos(yy / 2.0 + phase[1])
    inside = shapely.contains_xy(shapely.unary_union([a.polygon for a in areas()]), xx, yy)
    low = np.argwhere((fld.elev_ft < LOW_LEVEL_FT) & inside)
    stations = low[rng.choice(len(low), size=STATIONS, replace=False)]
    on_the_hour = np.nonzero(fld.times == fld.times.astype("datetime64[h]"))[0]
    readings = []
    for k, (j, i) in enumerate(stations):
        for h in on_the_hour:
            truth = fld.qnh[h, j, i] + error[j, i] + rng.normal(0, OBSERVATION_NOISE_HPA)
            readings.append(
                Observation(
                    fld.times[h],
                    float(fld.lon[i]),
                    float(fld.lat[j]),
                    float(fld.elev_ft[j, i]),
                    round(float(truth), 1),
                    f"STN{k:03d}",
                )
            )
    return readings
