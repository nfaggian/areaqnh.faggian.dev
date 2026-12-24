"""Ground heights: the model's own, and which ground is really below 1,000 ft."""

from __future__ import annotations

import functools
from dataclasses import dataclass
from importlib import resources

import numpy as np

from ..model import LOW_LEVEL_FT

GAS_CONSTANT = 287.05
"""Dry air, J/(kg K)."""
GRAVITY = 9.80665
LAPSE_RATE = 0.0065
"""K/m."""
T_COLD = 255.0
T_WARM = 290.5
MASK_STEP_DEG = 0.02
BISECTIONS = 48
"""Halvings of the 10 km search range: down to the last bits of a height."""


def ecmwf_reduction_exponent(z_m, t_star_k):
    """``ln(msl / sp)`` of the IFS reduction to mean sea level.

    ECMWF doesn't use a plain standard lapse rate. Following Trenberth et
    al. (1993), as documented for the IFS, with ``T*`` the surface
    temperature, ``gamma`` = 0.0065 K/m and ``T0 = T* + gamma z``:

    * a cold surface is warmed: ``T* < 255`` gives ``T* = (T* + 255) / 2``;
    * a warm sea-level temperature is capped: when ``T0 > 290.5``, either
      ``T* > 290.5`` and then ``gamma = 0`` and ``T* = (290.5 + T*) / 2``, or
      ``gamma = (290.5 - T*) / z``;

    then ``x = gamma z / T*`` and
    ``msl = sp * exp(g z / (R T*) * (1 - x / 2 + x^2 / 3))``.
    """
    z = np.asarray(z_m, dtype=float)
    t_star = np.asarray(t_star_k, dtype=float)
    t0 = t_star + LAPSE_RATE * z
    ts = np.where(t_star < T_COLD, 0.5 * (t_star + T_COLD), t_star)
    hot = (t0 > T_WARM) & (t_star > T_WARM)
    capped = (t0 > T_WARM) & ~hot
    gamma_z = np.where(hot, 0.0, np.where(capped, T_WARM - ts, LAPSE_RATE * z))
    ts = np.where(hot, 0.5 * (T_WARM + ts), ts)
    x = gamma_z / ts
    return GRAVITY * z / (GAS_CONSTANT * ts) * (1 - x / 2 + x**2 / 3)


def terrain_from_pressures(sp_hpa, msl_hpa, t2_k):
    """Model terrain height (m) from surface pressure, MSLP and 2 m temperature.

    Finds, by bisection, the height at which ECMWF's own reduction turns
    ``sp`` into ``msl``. A plain standard-lapse inversion overestimates it in
    hot weather (about 11 m at 300 m and 310 K, or 1.3 hPa of QNH).

    The 2 m temperature stands in for ``T*``, which ECMWF takes from the
    lowest model level and the open data doesn't carry. Where the two differ
    the height is out by about 0.35% per kelvin, or half that in hot weather.
    """
    sp = np.asarray(sp_hpa, dtype=float)
    msl = np.asarray(msl_hpa, dtype=float)
    t2 = np.asarray(t2_k, dtype=float)
    target = np.log(msl / sp)
    shape = np.broadcast(sp, msl, t2).shape
    t2 = np.broadcast_to(t2, shape)
    lo = np.full(shape, -1000.0)
    hi = np.full(shape, 9000.0)
    for _ in range(BISECTIONS):
        mid = 0.5 * (lo + hi)
        above = ecmwf_reduction_exponent(mid, t2) > target
        hi = np.where(above, mid, hi)
        lo = np.where(above, lo, mid)
    return 0.5 * (lo + hi)


@dataclass(frozen=True, eq=False)
class LowGroundMask:
    """Where real ground lies below 1,000 ft, on a 0.02 degree grid of cell centres."""

    lon: np.ndarray
    lat: np.ndarray
    low: np.ndarray

    @functools.cached_property
    def counts(self) -> np.ndarray:
        """How many low cells lie south and west of each cell corner."""
        table = np.zeros((self.low.shape[0] + 1, self.low.shape[1] + 1), dtype=np.int64)
        table[1:, 1:] = self.low.cumsum(0).cumsum(1)
        return table


@functools.cache
def low_ground_mask() -> LowGroundMask:
    """The bundled mask, built by ``tools/build_low_ground.py``."""
    path = resources.files("areaqnh") / "data" / "low_ground.npz"
    with path.open("rb") as fh, np.load(fh) as data:
        low = np.unpackbits(data["low"], axis=1, count=int(data["ncols"])).astype(bool)
        return LowGroundMask(data["lon"], data["lat"], low)


def _half_step(axis: np.ndarray) -> float:
    return 0.5 * float(np.abs(np.diff(axis)).min()) if axis.size > 1 else 0.0


def low_level_heights(lon, lat, elev_ft, mask: LowGroundMask | None = None) -> np.ndarray:
    """Model heights (ft), corrected so that "below 1,000 ft" is true of real ground.

    A model node carries its cell's average height, which hides valleys and
    plains inside higher cells and can put a plateau edge below the limit. A
    node whose cell (half a grid step either way) holds any low ground gets a
    height just under the limit, or its own if lower; one whose cell holds
    none gets at least the limit. Nodes outside the mask keep their height.
    """
    mask = mask or low_ground_mask()
    elev_ft = np.asarray(elev_ft, dtype=float)
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    west, east = lon - _half_step(lon), lon + _half_step(lon)
    south, north = lat - _half_step(lat), lat + _half_step(lat)
    x0 = np.searchsorted(mask.lon, west, "left")
    x1 = np.searchsorted(mask.lon, east, "right")
    y0 = np.searchsorted(mask.lat, south, "left")
    y1 = np.searchsorted(mask.lat, north, "right")
    low_cells = (
        mask.counts[y1[:, None], x1[None, :]]
        - mask.counts[y0[:, None], x1[None, :]]
        - mask.counts[y1[:, None], x0[None, :]]
        + mask.counts[y0[:, None], x0[None, :]]
    )
    known_x = (west >= mask.lon[0] - MASK_STEP_DEG) & (east <= mask.lon[-1] + MASK_STEP_DEG) & (x1 > x0)
    known_y = (south >= mask.lat[0] - MASK_STEP_DEG) & (north <= mask.lat[-1] + MASK_STEP_DEG) & (y1 > y0)
    known = known_y[:, None] & known_x[None, :]
    corrected = elev_ft.copy()
    has_low = known & (low_cells > 0)
    corrected[has_low] = np.minimum(elev_ft[has_low], LOW_LEVEL_FT - 1.0)
    none_low = known & (low_cells == 0)
    corrected[none_low] = np.maximum(elev_ft[none_low], LOW_LEVEL_FT)
    return corrected
