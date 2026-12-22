"""Synthetic pressure fields and observations for demos and tests.

The pressure fields are made up. The areas are the approximate Area QNH
zones traced from the BoM guide (see :mod:`areaqnh.zones`).
"""

from __future__ import annotations

import numpy as np
import shapely

from .solver import Area, Field
from .zones import DOMAIN, load_zones

DAY = np.datetime64("2026-12-22T00:00", "m")
SCENARIOS = ("calm", "front", "deepening-low")


def grid(step: float = 0.25):
    west, south, east, north = DOMAIN
    lon = np.round(np.arange(west, east + step / 2, step), 6)
    lat = np.round(np.arange(south, north + step / 2, step), 6)
    return lon, lat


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
    sy = sx if sy is None else sy
    return np.exp(-(((xx - x0) / sx) ** 2 + ((yy - y0) / sy) ** 2) / 2)


def field(scenario: str = "front", step_minutes: int = 30, day=DAY) -> Field:
    lon, lat = grid()
    times = day + np.arange(0, 7 * 60 + 1, step_minutes).astype("timedelta64[m]")
    hours = (times - day).astype(float) / 60.0
    xx, yy = np.meshgrid(lon, lat)
    t = hours[:, None, None]

    if scenario == "calm":
        q = 1014.0 + 0.15 * (xx - 135) - 0.12 * (yy + 27) + 0.4 * np.sin(t / 3) + 0 * t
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
        q = (
            1016.0
            + 0.1 * (xx - 135)
            - depth * _blob(xx, yy, 155.0, -31.8, 1.1)
            + 0 * t
        )
    else:
        raise ValueError(f"unknown scenario {scenario!r}; pick one of {SCENARIOS}")
    return Field(lon, lat, times, q, terrain(lon, lat))


def observations(
    fld: Field,
    n_stations: int = 80,
    forecast_error_sd: float = 1.5,
    noise_sd: float = 0.5,
    seed: int = 0,
):
    """Station observations from a perturbed copy of the forecast field.

    The "truth" is the forecast plus a smooth error field (bias that varies
    over the domain) and independent noise, sampled hourly at random
    low-level stations.
    """
    from .verify import Observation

    rng = np.random.default_rng(seed)
    xx, yy = np.meshgrid(fld.lon, fld.lat)
    phase = rng.uniform(0, 2 * np.pi, 2)
    smooth = forecast_error_sd * np.sin(xx / 2.0 + phase[0]) * np.cos(yy / 2.0 + phase[1])
    inside = shapely.contains_xy(shapely.unary_union([a.polygon for a in areas()]), xx, yy)
    low = np.argwhere((fld.elev_ft < 1000) & inside)
    picks = low[rng.choice(len(low), size=n_stations, replace=False)]
    hourly = [i for i, t in enumerate(fld.times) if int((t - t.astype("datetime64[h]")).astype(int)) == 0]
    obs = []
    for k, (iy, ix) in enumerate(picks):
        for it in hourly:
            truth = fld.qnh[it, iy, ix] + smooth[iy, ix] + rng.normal(0, noise_sd)
            obs.append(
                Observation(
                    fld.times[it],
                    float(fld.lon[ix]),
                    float(fld.lat[iy]),
                    float(fld.elev_ft[iy, ix]),
                    round(float(truth), 1),
                    f"STN{k:03d}",
                )
            )
    return obs
