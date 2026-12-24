"""What every source needs: QNH from station pressure, rounding, the cache and the domain."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import shapely

from ..model import Area, Field
from ..zones import DOMAIN

FT_PER_M = 3.28084
CACHE_DIR = Path.home() / ".cache" / "areaqnh"

QNH_STEP_HPA = 1e-3
ELEV_STEP_FT = 1e-2


def qnh_from_station_pressure(p_hpa, elev_m):
    """QNH (hPa) from station pressure (hPa) and elevation (m), ICAO standard atmosphere."""
    n = 0.190263
    p = np.asarray(p_hpa, dtype=float)
    h = np.asarray(elev_m, dtype=float)
    return (p**n + 8.417286e-5 * h) ** (1.0 / n)


def steady_field(fld: Field) -> Field:
    """Round ``fld`` in place to 0.001 hPa and 0.01 ft, and return it.

    Processors differ in the last bits of powers and exponentials (about
    1e-12 hPa here), and the solver's choices can turn on those bits where
    two options tie. Rounding far above that noise, and far below the 0.01
    hPa that GRIB packs pressure to, gives every machine the same forecast.
    """
    fld.qnh = np.round(fld.qnh / QNH_STEP_HPA) * QNH_STEP_HPA
    fld.elev_ft = np.round(fld.elev_ft / ELEV_STEP_FT) * ELEV_STEP_FT
    return fld


def bbox_of(areas: list[Area], pad: float = 0.5) -> tuple[float, float, float, float]:
    """West, south, east, north of the padded areas, on quarter degrees, inside the Australian domain."""
    minx, miny, maxx, maxy = shapely.unary_union([a.polygon for a in areas]).bounds
    west = max(math.floor((minx - pad) * 4) / 4, DOMAIN[0])
    south = max(math.floor((miny - pad) * 4) / 4, DOMAIN[1])
    east = min(math.ceil((maxx + pad) * 4) / 4, DOMAIN[2])
    north = min(math.ceil((maxy + pad) * 4) / 4, DOMAIN[3])
    if west >= east or south >= north:
        raise ValueError("the areas lie outside the Australian domain (110-161E, 9-45S)")
    return (west, south, east, north)


def short_error(exc: BaseException) -> str:
    """The first line of an error, at most 120 characters, or its type when it has no text."""
    return str(exc).splitlines()[0][:120] if str(exc) else type(exc).__name__
