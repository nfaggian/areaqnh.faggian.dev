"""Split lines drawn as circles, ``30NM OF YSSY``: for isobars that close round a cyclone."""

from __future__ import annotations

import bisect
import functools
import math
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.geometry.base import BaseGeometry

from . import native
from .cells import LowPoints
from .geometry import Gazetteer, format_point, haversine_km, is_closed
from .lines import SplitPart
from .model import Settings

NM_KM = 1.852
KM_PER_DEG = 111.195
"""Kilometres to a degree of latitude."""
CIRCLE_STEP_NM = 5
"""Circle radii are tried in steps of this many nautical miles first; a fit can go down to one."""
EXTRA_CIRCLES = 3
"""Circles a fit may have beyond the closed isobars it starts from."""
EXTRA_CIRCLE_COST = 50.0
"""What one more circle (or one fewer) costs a fit, in NM of radius."""


def km_to_deg(lat: float) -> tuple[float, float]:
    """Degrees of longitude and of latitude in one kilometre at ``lat``."""
    dlat = 1.0 / KM_PER_DEG
    return dlat / max(math.cos(math.radians(lat)), 0.05), dlat


@functools.lru_cache(maxsize=16384)
def circle_ring(lon: float, lat: float, radius_km: float, corners: int = 48) -> LineString:
    """A circle on the ground as a closed ring."""
    dx, dy = km_to_deg(lat)
    t = np.linspace(0, 2 * math.pi, corners, endpoint=False)
    xy = np.empty((corners + 1, 2))
    xy[:-1, 0] = lon + radius_km * dx * np.cos(t)
    xy[:-1, 1] = lat + radius_km * dy * np.sin(t)
    xy[-1] = xy[0]
    return shapely.linestrings(xy)


def circle_part(ring: LineString, radius_nm: int, centre: str, zone: BaseGeometry, **fitted) -> SplitPart | None:
    """The split line for a circle, or ``None`` when it misses ``zone``."""
    cutter = shapely.make_valid(ring.intersection(zone))
    if cutter.is_empty:
        return None
    return SplitPart(ring, [centre], f"{radius_nm}NM OF {centre}", cutter, ring, **fitted)


def enclosed(ring: LineString) -> BaseGeometry:
    return shapely.make_valid(Polygon(ring))


def named_centre(lon: float, lat: float, points: Gazetteer | None, radius_km: float) -> tuple[float, float, str]:
    """``(lon, lat, label)``: the nearest named point within ``radius_km``, or the place itself."""
    named = points.nearest(lon, lat, radius_km) if points is not None and radius_km > 0 else None
    return (named.lon, named.lat, named.name) if named else (lon, lat, format_point(lon, lat))


def ring_centres(guides: list[LineString]) -> dict[int, tuple[float, float]]:
    """For each closed guide line, the middle of the innermost one inside it.

    Rings round one cyclone therefore share a centre.
    """
    regions = {n: enclosed(g) for n, g in enumerate(guides) if is_closed(g)}
    out = {}
    for n, region in regions.items():
        within = [
            q for q in regions.values()
            if not q.is_empty and region.covers(q.representative_point()) and q.area <= region.area
        ]
        core = min(within, key=lambda q: q.area, default=region)
        out[n] = (core.centroid.x, core.centroid.y)
    return out


def circle_like(
    ring: LineString, centre: tuple[float, float], points: Gazetteer | None, radius_km: float, zone: BaseGeometry
) -> SplitPart | None:
    """The circle round ``centre`` that differs least from the region ``ring`` encloses."""
    region = enclosed(ring)
    if region.is_empty or region.area <= 0:
        return None
    lon, lat, label = named_centre(*centre, points, radius_km)
    far_nm = int(max(haversine_km(lat, lon, y, x) for x, y in ring.coords) / NM_KM)

    def miss(nm: int) -> float:
        return Polygon(circle_ring(lon, lat, nm * NM_KM)).symmetric_difference(region).area

    best = min(range(CIRCLE_STEP_NM, far_nm + 2 * CIRCLE_STEP_NM, CIRCLE_STEP_NM), key=miss)
    return circle_part(circle_ring(lon, lat, best * NM_KM), best, label, zone)


@dataclass
class Fit:
    """What :class:`CircleFit` found."""

    circles: dict[int, SplitPart | None]
    """By closed guide line; ``None`` for one that no circle stands in for."""
    extra: list[SplitPart]
    values: list[int]
    """The values as chosen again; any past the original ones are for ``extra``."""


@dataclass(eq=False)
class _Rings:
    """The closed guide lines round one centre, innermost first, and the bands they separate."""

    centre: tuple[float, float]
    members: list[int]
    inner: list[int]
    """Index of the band just inside each ring."""
    outer: int
    """Index of the band outside them all."""
    scope: BaseGeometry


@dataclass(eq=False)
class _Bins:
    """The extremes of the low points by distance from a centre, on a grid of radii."""

    radii_nm: np.ndarray
    hi: np.ndarray
    lo: np.ndarray
    tail_hi: np.ndarray
    """Highest QNH from each radius out to the outermost ring: past the last
    circle these points take the value outside the rings."""
    tail_lo: np.ndarray
    pad: int
    """Radii to one sample spacing: a circle can pass that far from a sample point."""
    targets: list[float]
    """For each ring, the radius of the circle with its area."""


class CircleFit:
    """Circles for nested closed isobars, fitted to the low-level points.

    A cyclone moves during the period, so the points at one distance from
    its centre span a wider range than the isobars suggest, and circles that
    copy the isobars often break the tolerance. A dynamic programme over the
    radii finds circles where every ring-shaped zone between two of them has
    a whole-hPa value within the tolerance of all its points, each within
    the neighbour limit of the next, as near the isobars as it can. The
    values are then chosen again, as close as possible to those they
    replace. A circle that crosses the area's edge keeps the value it
    replaces, which the neighbouring areas were reconciled with.
    """

    def __init__(
        self, guides: list[LineString], polygons: list[BaseGeometry], values: list[int], cells: LowPoints,
        area: BaseGeometry, zone: BaseGeometry, settings: Settings,
    ):
        self.guides = guides
        self.values = values
        self.cells = cells
        self.area = area
        self.zone = zone
        self.settings = settings
        self._kept: dict[tuple, object] = {}
        self.rings = self._group(polygons)

    def _once(self, key: tuple, make):
        if key not in self._kept:
            self._kept[key] = make()
        return self._kept[key]

    def _group(self, polygons: list[BaseGeometry]) -> list[_Rings] | None:
        """The rings by centre; ``None`` when some ring holds no band."""

        def band_of(region: BaseGeometry) -> int | None:
            overlap = [region.intersection(p).area for p in polygons]
            k = int(np.argmax(overlap))
            return k if overlap[k] > 0 else None

        by_centre: dict[tuple[float, float], list[int]] = {}
        for n, centre in ring_centres(self.guides).items():
            by_centre.setdefault(centre, []).append(n)
        out = []
        for centre, members in by_centre.items():
            members.sort(key=lambda n: Polygon(self.guides[n]).area)
            regions = [enclosed(self.guides[n]) for n in members]
            inner = [band_of(regions[0]), *(band_of(b.difference(a)) for a, b in zip(regions[:-1], regions[1:]))]
            scope = regions[-1].buffer(0.1)
            outer = band_of(scope.difference(regions[-1]))
            if outer is None or None in inner:
                return None
            out.append(_Rings(centre, members, inner, outer, scope))
        return out

    def fit(self, radius_km: float, step_nm: int, lines: BaseGeometry | None) -> Fit | None:
        """Circles round centres moved to a named point within ``radius_km``, on radii ``step_nm`` apart.

        No circle may cross ``lines``, the other split lines as drawn: the
        region between would touch values too far apart.
        """
        if not self.rings:
            return None
        if lines is None:
            first = self.rings[0].members
            others = [g for n, g in enumerate(self.guides) if n not in first]
            lines = shapely.unary_union(others) if others else None
        circles: dict[int, SplitPart | None] = {}
        extra: list[SplitPart] = []
        changed: dict[int, int] = {}
        n_values = len(self.values)
        for rings in self.rings:
            lon, lat, label = named_centre(*rings.centre, self.settings.points, radius_km)
            chain = self._chain(rings, lon, lat, step_nm, lines)
            if chain is None:
                return None
            for n in rings.members[len(chain):]:
                circles[n] = None
            for i, (radius_nm, value) in enumerate(chain):
                on_ring = i < len(rings.members)
                j = rings.inner[i] if on_ring else n_values + len(extra)
                if changed.setdefault(j, value) != value:
                    return None
                part = self._part(lon, lat, label, radius_nm, j, rings)
                if part is None:
                    return None
                if on_ring:
                    circles[rings.members[i]] = part
                else:
                    extra.append(part)
        values = [changed.get(j, v) for j, v in enumerate(self.values)]
        return Fit(circles, extra, values + [changed[n_values + i] for i in range(len(extra))])

    def _part(self, lon, lat, label, radius_nm: int, inside: int, rings: _Rings) -> SplitPart | None:
        return self._once(("part", lon, lat, label, radius_nm, inside, rings), lambda: circle_part(
            circle_ring(lon, lat, radius_nm * NM_KM), radius_nm, label, self.zone, inside=inside, scope=rings.scope
        ))

    def _chain(self, rings: _Rings, lon: float, lat: float, step_nm: int, lines) -> list[tuple[int, int]] | None:
        """``(radius in NM, value inside)`` of each circle, innermost first."""
        bins = self._once(("bins", rings, lon, lat, step_nm), lambda: self._bins(rings, lon, lat, step_nm))
        radii_km = [float(max(r, step_nm) * NM_KM) for r in bins.radii_nm]
        within, crosses = self._fits_area(lon, lat, radii_km), self._crosses(lon, lat, radii_km, lines)
        return self._once(
            ("chain", rings, lon, lat, step_nm, within, crosses),
            lambda: self._cheapest_chain(rings, bins, within, crosses),
        )

    def _bins(self, rings: _Rings, lon: float, lat: float, step_nm: int) -> _Bins:
        cells = self.cells
        dx, dy = km_to_deg(lat)
        outermost = self.guides[rings.members[-1]]
        distance_nm = np.hypot((cells.x - lon) / dx, (cells.y - lat) / dy) / NM_KM
        far_nm = 1.3 * max(haversine_km(lat, lon, y, x) for x, y in outermost.coords) / NM_KM
        n = int(far_nm // step_nm) + 2
        bin_of = np.minimum((distance_nm // step_nm).astype(int), n)
        in_rings = (bin_of < n) & shapely.contains_xy(enclosed(outermost), cells.x, cells.y)

        def extremes(some: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
            hi, lo = np.full(size, -np.inf), np.full(size, np.inf)
            np.maximum.at(hi, bin_of[some], cells.hi[some])
            np.minimum.at(lo, bin_of[some], cells.lo[some])
            return hi, lo

        hi, lo = extremes(bin_of < n, n)
        tail_hi, tail_lo = extremes(in_rings, n + 1)
        gaps = np.diff(np.unique(np.round(cells.x, 9)))
        spacing_nm = float(gaps.min()) / dx / NM_KM if gaps.size else step_nm
        return _Bins(
            radii_nm=np.arange(n) * step_nm,
            hi=hi,
            lo=lo,
            tail_hi=np.maximum.accumulate(tail_hi[::-1])[::-1],
            tail_lo=np.minimum.accumulate(tail_lo[::-1])[::-1],
            pad=max(1, math.ceil(spacing_nm / step_nm)),
            targets=[math.sqrt(enclosed(self.guides[n]).area / (dx * dy) / math.pi) / NM_KM for n in rings.members],
        )

    def _fits_area(self, lon: float, lat: float, radii_km: list[float]) -> tuple[bool, ...]:
        """Whether the circle of each radius lies within the area."""

        def sticks_out(km: float) -> bool:
            return self._once(
                ("sticks out", lon, lat, km), lambda: not Polygon(circle_ring(lon, lat, km)).within(self.area)
            )

        n = bisect.bisect_left(radii_km, True, key=sticks_out)
        return (True,) * n + (False,) * (len(radii_km) - n)

    def _crosses(self, lon: float, lat: float, radii_km: list[float], lines) -> tuple[bool, ...]:
        """Whether the circle of each radius crosses ``lines``."""
        if lines is None or lines.is_empty:
            return (False,) * len(radii_km)
        shapely.prepare(lines)
        # Only circles between the nearest and the furthest corner of the
        # lines' box can cross them.
        dx, dy = km_to_deg(lat)
        west, south, east, north = lines.bounds
        near = math.hypot(max(west - lon, lon - east, 0.0) / dx, max(south - lat, lat - north, 0.0) / dy) - 1e-3
        far_x, far_y = max(abs(lon - west), abs(lon - east)), max(abs(lat - south), abs(lat - north))
        far = math.hypot(far_x / dx, far_y / dy) + 1e-3
        key = lines.wkb

        def crosses(km: float) -> bool:
            return self._once(("crosses", lon, lat, km, key), lambda: lines.intersects(circle_ring(lon, lat, km)))

        return tuple(near <= km <= far and crosses(km) for km in radii_km)

    def _cheapest_chain(self, rings: _Rings, bins: _Bins, within, crosses) -> list[tuple[int, int]] | None:
        s = self.settings
        search = native.circle_chain if native.kernels is not None else _circle_chain
        chain = search(
            bins.hi, bins.lo, bins.radii_nm, bins.targets, within, crosses, self.values, rings.inner,
            bins.tail_hi, bins.tail_lo, EXTRA_CIRCLES, bins.pad, rings.outer, s.max_diff, s.tol, EXTRA_CIRCLE_COST,
        )
        if chain is None:
            return None
        wanted = [self.values[j] for j in rings.inner[: len(chain)]]
        chosen = _nearest_values([c[2:] for c in chain], wanted, self.values[rings.outer], s.max_diff)
        if chosen is None:
            return None
        return [(int(bins.radii_nm[c[1]]), value) for c, value in zip(chain, chosen)]


def _nearest_values(intervals, wanted: list[int], outside: int, max_diff: int) -> list[int] | None:
    """A value in each interval, as near the one wanted as the next ones allow, the last beside ``outside``.

    Intervals past the end of ``wanted`` take their middle.
    """
    bounds = [*intervals, (outside, outside)]
    for i in range(len(intervals) - 1, -1, -1):
        low, high = bounds[i + 1]
        bounds[i] = max(bounds[i][0], low - max_diff), min(bounds[i][1], high + max_diff)
        if bounds[i][0] > bounds[i][1]:
            return None
    chosen: list[int] = []
    for i, (low, high) in enumerate(bounds[:-1]):
        if chosen:
            low, high = max(low, chosen[-1] - max_diff), min(high, chosen[-1] + max_diff)
        if low > high:
            return None
        want = wanted[i] if i < len(wanted) else (low + high) // 2
        chosen.append(int(min(max(want, low), high)))
    return chosen


ANY_VALUE = 10**6
"""Bound on the value of a zone with no points in it."""


def _circle_chain(
    ring_hi, ring_lo, radii_nm, targets, within, crosses, values, inner, tail_hi, tail_lo,
    extra, pad, outer, max_diff, tol, extra_cost,
) -> list[tuple[int, int, int, int]] | None:
    """The cheapest chain of circles: ``(circle, index of its radius, lowest value, highest value)`` each.

    ``best[i][b]`` is the cheapest way to have circle ``i`` at radius
    ``b``: ``(cost, radius of the circle inside it, values allowed)``.
    """
    n_rings, n_radii = len(inner), len(radii_nm)
    best: list[dict[int, tuple[float, int, tuple[int, int]]]] = []
    starts = {0: (0.0, -1, (-ANY_VALUE, ANY_VALUE))}
    for i in range(n_rings + extra):
        here: dict[int, tuple[float, int, tuple[int, int]]] = {}
        for a, (cost_a, _, (low_a, high_a)) in starts.items():
            before = slice(max(a - pad, 0), a)
            hi, lo = ring_hi[before].max(initial=-np.inf), ring_lo[before].min(initial=np.inf)
            for b in range(a + 1, n_radii):
                zone = slice(b - 1, min(b + pad, n_radii))
                hi, lo = max(hi, ring_hi[zone].max()), min(lo, ring_lo[zone].min())
                low = math.ceil(hi - tol - 1e-9) if hi > -np.inf else -ANY_VALUE
                high = math.floor(lo + tol + 1e-9) if lo < np.inf else ANY_VALUE
                if low > high or crosses[b]:
                    break
                if not within[b]:
                    if i >= n_rings:
                        continue
                    low, high = max(low, values[inner[i]]), min(high, values[inner[i]])
                if i > 0:
                    low, high = max(low, low_a - max_diff), min(high, high_a + max_diff)
                if low > high:
                    continue
                cost = cost_a + (abs(radii_nm[b] - targets[i]) if i < n_rings else extra_cost)
                if b not in here or cost < here[b][0]:
                    here[b] = (cost, a, (low, high))
        best.append(here)
        starts = here

    outside = values[outer]
    ends = []
    for i, here in enumerate(best):
        for b, (cost, _, (low, high)) in here.items():
            k = max(b - pad, 0)
            tail_fits = tail_hi[k] - outside <= tol + 1e-9 and outside - tail_lo[k] <= tol + 1e-9
            if tail_fits and low - max_diff <= outside <= high + max_diff:
                left_out = max(n_rings - 1 - i, 0)
                ends.append((cost + left_out * extra_cost, i, b))
    if not ends:
        return None
    _, i, b = min(ends)
    chain = []
    while i >= 0:
        _, a, (low, high) = best[i][b]
        chain.append((i, b, low, high))
        i, b = i - 1, a
    return chain[::-1]
