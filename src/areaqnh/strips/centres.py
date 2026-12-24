"""Centres for circles: the lows on or near an area, and places close by that suit it better."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from shapely.geometry.base import BaseGeometry

from .. import native
from ..circles import CIRCLE_STEP_NM, NM_KM, km_to_deg
from ..model import Field
from .planning import PlanPoints

REACH_DEG = 8.0
"""How far beyond the area a low is looked for."""
LOWEST_WITHIN_DEG = 1.5
"""A low is lower than everything this close to it."""
MOST_LOWS = 3

MOST_POINTS = 12_000
"""Centres are compared on about this many points."""
SPARE_HPA = 1.0
"""Room left below the tolerance when centres are compared."""

SEARCH_MINUTES = 15
"""How far from the low, each way, :func:`searched_centres` looks."""

Centre = tuple[float, float]


def low_centres(fld: Field, area: BaseGeometry, start, end) -> list[Centre]:
    """Local minima of the mean QNH over the period, on or near ``area``, deepest first."""
    west, south, east, north = area.bounds
    cols = np.flatnonzero((fld.lon >= west - REACH_DEG) & (fld.lon <= east + REACH_DEG))
    rows = np.flatnonzero((fld.lat >= south - REACH_DEG) & (fld.lat <= north + REACH_DEG))
    if cols.size < 3 or rows.size < 3:
        return []
    q = fld.qnh[fld.period_slice(start, end)][:, rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1].mean(axis=0)
    reach = max(int(round(LOWEST_WITHIN_DEG / float(abs(fld.lon[1] - fld.lon[0])))), 1)
    low = native.low_centres(q, reach) if native.kernels is not None else _low_centres(q, reach)
    j, i = np.nonzero(low)
    deepest = np.argsort(q[j, i], kind="stable")[:MOST_LOWS]
    return [(float(fld.lon[cols[0] + i[k]]), float(fld.lat[rows[0] + j[k]])) for k in deepest]


def _low_centres(q: np.ndarray, reach: int) -> np.ndarray:
    ny, nx = q.shape
    padded = np.pad(q, reach, constant_values=np.inf)
    low = np.ones_like(q, dtype=bool)
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            low &= q <= padded[reach + dy:reach + dy + ny, reach + dx:reach + dx + nx]
    low[0, :] = low[-1, :] = low[:, 0] = low[:, -1] = False  # it may fall further beyond the edge
    return low


def tuned_centres(
    lon: float, lat: float, points: PlanPoints, tol: float, grid_step: float, keep: int = 2
) -> list[Centre]:
    """Centres near a low round which the QNH is most nearly the same along each circle.

    The low is at a grid node of the mean field, and one that moves has no
    single centre. Places within half a degree are compared, then the best
    is moved by a minute or two at a time. The grid node itself comes first
    in the answer, then that best, then up to ``keep`` of the others.
    """
    thin = slice(None, None, max(points.x.size // MOST_POINTS, 1))
    few = points.x[thin], points.y[thin], points.hi[thin], points.lo[thin]

    def ranked(offsets: range, place: Callable[[int, int], Centre]) -> list[Centre]:
        """The places at each pair of offsets, best first."""
        steps = [(i, j) for j in offsets for i in offsets]
        centres = [place(i, j) for i, j in steps]
        scores = _centre_scores(centres, few, 2 * tol - SPARE_HPA)
        order = sorted(zip(scores, (abs(i) + abs(j) for i, j in steps), centres))
        return [centre for _, _, centre in order]

    apart = 0.125 if grid_step >= 0.2 else 0.1
    coarse = ranked(range(-4, 5), lambda i, j: (lon + i * apart, lat + j * apart))
    x, y = coarse[0]
    fine = ranked(range(-3, 4), lambda i, j: (round(x * 60 + 1.5 * i) / 60, round(y * 60 + 1.5 * j) / 60))
    return list(dict.fromkeys([(lon, lat), fine[0], *coarse[:keep]]))


def _centre_scores(centres: list[Centre], points: tuple[np.ndarray, ...], room: float) -> list[tuple[int, int, float]]:
    """For each centre, lower being better.

    How many rings one radius step wide span more than ``room``, how many
    strips a simple cover needs, and the widest span.
    """
    ring_km = CIRCLE_STEP_NM * NM_KM
    if native.kernels is not None:
        wide, strips, span = native.centre_scores(centres, *points, room, ring_km)
        return [(int(a), int(b), round(float(c), 3)) for a, b, c in zip(wide, strips, span)]
    x, y, hi, lo = points
    out = []
    for lon, lat in centres:
        dx, dy = km_to_deg(lat)
        ring = (np.hypot((x - lon) / dx, (y - lat) / dy) / ring_km).astype(int)
        highest, lowest = np.full(ring.max() + 1, -np.inf), np.full(ring.max() + 1, np.inf)
        np.maximum.at(highest, ring, hi)
        np.minimum.at(lowest, ring, lo)
        span = (highest - lowest)[np.isfinite(highest)]
        strips, top, bottom = 1, -np.inf, np.inf
        for h, low in zip(highest.tolist(), lowest.tolist()):
            if max(top, h) - min(bottom, low) > room:
                strips, top, bottom = strips + 1, h, low
            else:
                top, bottom = max(top, h), min(bottom, low)
        out.append((int((span > room).sum()), strips, round(float(span.max()), 3)))
    return out


def searched_centres(lon: float, lat: float, misfit: Callable[[float, float], tuple], keep: int = 4) -> list[Centre]:
    """The ``keep`` centres near a low with the least ``misfit(lon, lat)``, best first.

    Round a cyclone the QNH can change by the whole tolerance within a few
    miles, so whether circles fit can turn on a minute of the centre, less
    than :func:`tuned_centres` can tell apart. Every third minute is judged,
    then every minute round the best of those.
    """
    x0, y0 = round(lon * 60), round(lat * 60)
    judged: dict[tuple[int, int], tuple] = {}

    def judge(i: int, j: int) -> None:
        if (i, j) not in judged:
            judged[i, j] = misfit((x0 + i) / 60, (y0 + j) / 60)

    def best() -> list[tuple[int, int]]:
        return sorted(judged, key=lambda at: (judged[at], abs(at[0]) + abs(at[1]), at))[:keep]

    for j in range(-SEARCH_MINUTES, SEARCH_MINUTES + 1, 3):
        for i in range(-SEARCH_MINUTES, SEARCH_MINUTES + 1, 3):
            judge(i, j)
    for i, j in best():
        for dj in (-1, 0, 1):
            for di in (-1, 0, 1):
                judge(i + di, j + dj)
    return [((x0 + i) / 60, (y0 + j) / 60) for i, j in best()]
