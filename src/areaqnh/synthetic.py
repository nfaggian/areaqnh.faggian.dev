"""Synthetic areas, pressure fields and observations for demos and tests.

None of this is real PCA geometry or real weather. The four areas S1-S4
are made-up polygons over south-east Australia.
"""

from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon

from .solver import Area, Field

DAY = np.datetime64("2026-12-22T00:00", "m")
SCENARIOS = ("calm", "front", "deepening-low")


def grid(step: float = 0.1):
    lon = np.round(np.arange(140.0, 152.0 + step / 2, step), 6)
    lat = np.round(np.arange(-40.0, -30.0 + step / 2, step), 6)
    return lon, lat


def areas() -> list[Area]:
    """Four irregular synthetic areas sharing boundaries."""
    shared_ns = [(146.3, -31.0), (146.8, -33.5), (146.4, -35.2), (146.9, -38.0)]
    shared_ew_w = [(141.0, -34.8), (143.5, -35.3), (146.4, -35.2)]
    shared_ew_e = [(146.4, -35.2), (148.8, -34.9), (151.0, -35.5)]
    s1 = Polygon([(141.0, -31.0), *shared_ns[:3], *reversed(shared_ew_w)])
    s2 = Polygon([*shared_ns[:3], *shared_ew_e[1:], (151.0, -31.0)])
    s3 = Polygon([*shared_ew_w, shared_ns[3], (141.0, -38.0)])
    s4 = Polygon([*shared_ew_e, (151.0, -38.0), shared_ns[3]])
    return [Area("S1", s1), Area("S2", s2), Area("S3", s3), Area("S4", s4)]


def terrain(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """A north-south range near 148.5E with peaks above 1,000 ft."""
    xx, yy = np.meshgrid(lon, lat)
    ridge = np.exp(-(((xx - 148.6 - 0.15 * np.sin(yy * 1.3)) / 0.5) ** 2))
    return 3500.0 * ridge * (0.6 + 0.4 * np.cos(yy * 2.1)) + 150.0


def field(scenario: str = "front", step_minutes: int = 30, day=DAY) -> Field:
    lon, lat = grid()
    times = day + np.arange(0, 7 * 60 + 1, step_minutes).astype("timedelta64[m]")
    hours = (times - day).astype(float) / 60.0
    xx, yy = np.meshgrid(lon, lat)
    t = hours[:, None, None]

    if scenario == "calm":
        q = 1016.0 + 0.35 * (xx - 146) - 0.3 * (yy + 35) + 0.4 * np.sin(t / 3)
    elif scenario == "front":
        # A trough line tilted NW-SE moving east, pressure rising behind it.
        d = (xx - 144.5 - 0.4 * t) * 0.8 - (yy + 35) * 0.6
        q = 1008.0 + 1.9 * np.abs(d) + 1.2 * (yy + 35) - 0.3 * t
    elif scenario == "deepening-low":
        # A low off the south-east coast deepening fast (explosive
        # cyclogenesis), so some points fall more than 10 hPa in 3 hours.
        r2 = (xx - 150.0) ** 2 + (yy + 37.5) ** 2
        depth = 3.0 + 4.5 * t
        q = 1014.0 - depth * np.exp(-r2 / (2 * 1.1**2)) + 0.25 * (xx - 146)
    else:
        raise ValueError(f"unknown scenario {scenario!r}; pick one of {SCENARIOS}")
    return Field(lon, lat, times, q, terrain(lon, lat))


def observations(
    fld: Field,
    n_stations: int = 60,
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
    low = np.argwhere(fld.elev_ft < 1000)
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
