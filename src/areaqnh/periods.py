"""Bands for one area on its own, before its neighbours are considered.

The window is split in time only when that scores lower, and each period is
cut into bands along its isobars. The polygons drawn here are provisional:
they say which bands touch, so that neighbours can be reconciled. The
issued shapes come from :mod:`areaqnh.isobars` and :mod:`areaqnh.splits`.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np
import shapely

from . import progress, trace
from .bands import Band, banding_options, best_value, feasible_interval, preferred_value
from .geometry import band_polygons
from .grid import AreaGrid
from .message import period_label
from .model import HIGH_GROUND_SPLIT, NO_LOW_GROUND, IssuedBand, Piece, Settings, time_partitions
from .scoring import Complexity, Score, SplitWeights, piece_errors

FREE_RANGE_HPA = 30
"""How far from its median QNH ground above the low levels may be set."""
MOST_LOW_GROUND = 0.5
"""High ground is split off only when no more of the area than this is low."""
LEAST_HIGH_GROUND = 0.1
"""High ground is split off only when it covers at least this much of the area."""


@dataclass
class BandedPeriod:
    start: np.datetime64
    end: np.datetime64
    bands: list[Band]
    mid: np.ndarray
    """Mid-period QNH at every sample point."""

    @property
    def cuts(self) -> list[float]:
        """The mid-period QNH half way between consecutive bands."""
        return [(a.m_max + b.m_min) / 2 for a, b in zip(self.bands[:-1], self.bands[1:])]


class AreaBands:
    """The bandings of one area, each worked out once.

    ``tighten`` bands to a tolerance that many hPa stricter. The bands come
    out narrower, so each accepts more values under the real tolerance: the
    neighbour step uses that room when areas would otherwise clash.
    """

    def __init__(self, grid: AreaGrid, start: np.datetime64, end: np.datetime64, settings: Settings):
        self.grid = grid
        self.start, self.end = start, end
        self.settings = settings
        self._periods: dict[tuple, list[tuple[Score, BandedPeriod]] | None] = {}
        self._pieces: dict[tuple[float, bool], list[Piece]] = {}

    def pieces(self, tighten: float = 0, split_high: bool = False) -> list[Piece]:
        """One piece per period, for reading only.

        With ``split_high`` the high ground is a band of its own, if every
        period allows that (see :func:`split_high_ground`).
        """
        key = (tighten, split_high)
        if key not in self._pieces:
            with progress.region(self.grid.area.id, "values"):
                self._pieces[key] = self._split_high(tighten) if split_high else self._banded(tighten)
        return self._pieces[key]

    def _split_high(self, tighten: float) -> list[Piece]:
        whole = self.pieces(tighten)
        split = [split_high_ground(self.grid, p) for p in whole]
        return whole if None in split else split

    def _banded(self, tighten: float) -> list[Piece]:
        grid = self.grid
        area = grid.area
        if not grid.cells.any():
            return [Piece(area.id, self.start, self.end, [], [], ["no grid points in this area"])]
        if grid.no_low_ground:
            return [_free_piece(grid, self.start, self.end)]
        chosen, time_splits = self._best_partition(tighten)
        if chosen is None:
            note = "no feasible forecast even with hourly time splits"
            return [Piece(area.id, self.start, self.end, [], [], [note])]
        # Every second sample point is close enough to say which bands touch.
        coarse = slice(None, None, 2 if grid.factor >= 2 and min(grid.x.size, grid.y.size) >= 5 else 1)
        pieces = []
        for period in chosen:
            by = coarse if period.cuts else slice(None)
            polygons = band_polygons(grid.x[by], grid.y[by], period.mid[by, by], period.cuts, area.polygon)
            bands = [IssuedBand(b.value, b, polygon) for b, polygon in zip(period.bands, polygons)]
            record = None if time_splits is None else {"time_splits": time_splits, "tighten": tighten}
            pieces.append(Piece(area.id, period.start, period.end, bands, [], trace=record))
        return pieces

    def _best_partition(self, tighten: float) -> tuple[list[BandedPeriod] | None, list[dict] | None]:
        """The time split with the lowest total score, and every one tried when tracing."""
        w = self.settings.weights
        tried = [] if trace.active() is not None else None
        whole = self._options(self.start, self.end, tighten)
        one_value = whole is not None and any(len(p.bands) == 1 for _, p in whole)
        best, best_key = None, None
        for partition in time_partitions(self.start, self.end):
            if one_value and len(partition) > 1:
                break
            if tried is None and best_key is not None and w.period * (len(partition) - 1) >= best_key[0]:
                break  # the extra periods alone cost more than the best split
            options = [self._options(s, e, tighten) for s, e in partition]
            total = None
            if None not in options:
                total = sum((o[0][0] for o in options), Score()).total(w)
            if tried is not None:
                tried.append(_time_split_record(partition, options, total, w))
            if total is not None and (best_key is None or (total, len(partition)) < best_key):
                best, best_key = [o[0][1] for o in options], (total, len(partition))
                if tried is not None:
                    for row in tried:
                        row["chosen"] = row is tried[-1]
        return best, tried

    def _options(self, start, end, tighten: float) -> list[tuple[Score, BandedPeriod]] | None:
        """Bandings of one period, best score first; ``None`` when none meets the tolerance."""
        key = (start, end, tighten)
        if key not in self._periods:
            self._periods[key] = self._band_period(start, end, tighten)
        return self._periods[key]

    def _band_period(self, start, end, tighten: float) -> list[tuple[Score, BandedPeriod]] | None:
        grid, s, w = self.grid, self.settings, self.settings.weights
        hi, lo = grid.hi_lo(start, end)
        samples = grid.samples(start, end)
        found = banding_options(
            hi[grid.cells], lo[grid.cells], samples, s.tol - tighten, s.max_diff, s.bin_width,
            extra=w.max_extra_bands, worst_weight=w.value_worst,
        )
        if not found:
            return None
        mid = (hi + lo) / 2
        cell_mid = mid[grid.cells]
        out = []
        for banding in found.values():
            bands = banding.bands
            if tighten:
                bands = [_widened(b, s.tol, samples, cell_mid, w) for b in bands]
            period = BandedPeriod(start, end, bands, mid)
            cell_band = np.searchsorted(np.asarray(period.cuts), cell_mid)
            errors = piece_errors([b.preferred for b in bands], cell_band, samples)
            out.append((Score([Complexity(len(bands))], errors), period))
        return sorted(out, key=lambda option: option[0].total(w))


def _widened(band: Band, tol: float, samples: np.ndarray, cell_mid: np.ndarray, w: SplitWeights) -> Band:
    """A band found under a stricter tolerance, with the values it accepts under ``tol``."""
    lower, upper = feasible_interval(band.hi, band.lo, tol)
    held = (cell_mid >= band.m_min - 1e-9) & (cell_mid <= band.m_max + 1e-9)
    if held.any():
        preferred = best_value(samples[held], band.hi, band.lo, lower, upper, w.value_worst)
    else:
        preferred = preferred_value(band.hi, band.lo, lower, upper)
    return dataclasses.replace(band, lower=lower, upper=upper, preferred=preferred)


def _time_split_record(partition, options, total: float | None, w: SplitWeights) -> dict:
    """One time split as scored, for the trace."""
    labels = [period_label(s, e) for s, e in partition]
    detail = []
    for label, found in zip(labels, options):
        if found is None:
            detail.append({"period": label, "bands": None, "options": 0})
            continue
        score, period = found[0]
        detail.append({
            "period": label,
            "bands": len(period.bands),
            "options": len(found),
            "score": round(float(score.total(w)), 4),
            "values": [int(b.preferred) for b in period.bands],
            "mae": round(float(score.errors.mae), 3),
        })
    return {
        "periods": labels,
        "detail": detail,
        "score": None if total is None else round(float(total), 4),
        "chosen": False,
    }


# --- ground the accuracy rule doesn't reach ----------------------------------


def _free_band(hi: np.ndarray, lo: np.ndarray) -> Band:
    """A band for high ground: any value within :data:`FREE_RANGE_HPA` of its median QNH.

    Over a hot plateau the QNH reduced from high ground runs well below the
    lowland around it. Holding the band to the tolerance of that would make
    it clash with every neighbour.
    """
    mid = (hi + lo) / 2
    centre = int(round(float(np.median(mid))))
    return Band(
        value=centre,
        lower=centre - FREE_RANGE_HPA,
        upper=centre + FREE_RANGE_HPA,
        preferred=centre,
        hi=float(hi.max()),
        lo=float(lo.min()),
        m_min=float(mid.min()),
        m_max=float(mid.max()),
        n_cells=int(hi.size),
    )


def _free_piece(grid: AreaGrid, start, end) -> Piece:
    """One value for an area with no low ground at all."""
    hi, lo = grid.hi_lo(start, end)
    band = _free_band(hi[grid.cells], lo[grid.cells])
    return Piece(grid.area.id, start, end, [IssuedBand(band.value, band, grid.area.polygon)], [], [NO_LOW_GROUND])


def split_high_ground(grid: AreaGrid, piece: Piece) -> Piece | None:
    """Split an area's high ground off from its low ground, or ``None``.

    When the low ground is a small part of an area (a valley in one corner
    of a plateau), one value for the whole area is tied to that corner, and
    can clash with neighbours that touch only the high ground. This draws
    the smallest rotated rectangle round the low sample points, grown by one
    grid step. The rectangle keeps the banded value; the rest becomes a band
    that follows its neighbours. Four corners are few enough to write.

    Only for a piece whose low ground took one value.
    """
    if len(piece.bands) != 1:
        return None
    area = grid.area.polygon
    in_area = shapely.contains_xy(area, grid.xx, grid.yy)
    if grid.cells.sum() > MOST_LOW_GROUND * max(int(in_area.sum()), 1):
        return None
    low_points = shapely.MultiPoint(np.column_stack([grid.xx[grid.cells], grid.yy[grid.cells]]))
    box = shapely.minimum_rotated_rectangle(low_points.convex_hull.buffer(grid.step))
    low_part = shapely.make_valid(area.intersection(box))
    high_part = shapely.make_valid(area.difference(box))
    if high_part.is_empty or high_part.area < LEAST_HIGH_GROUND * area.area:
        return None
    in_high = shapely.contains_xy(high_part, grid.xx, grid.yy) & ~grid.low
    edge = shapely.make_valid(box.exterior.intersection(area))
    lines = [g for g in shapely.get_parts(edge) if g.geom_type == "LineString" and g.length > 0]
    if not in_high.any() or not lines:
        return None
    hi, lo = grid.hi_lo(piece.start, piece.end)
    low, free = piece.bands[0], _free_band(hi[in_high], lo[in_high])
    north = high_part.centroid.y > low_part.centroid.y
    east = high_part.centroid.x > low_part.centroid.x
    side = ("N" if north else "S") + ("E" if east else "W")
    return dataclasses.replace(
        piece,
        bands=[IssuedBand(low.value, low.band, low_part), IssuedBand(free.value, free, high_part)],
        lines=[lines[0] if len(lines) == 1 else shapely.MultiLineString(lines)],
        warnings=[*piece.warnings, HIGH_GROUND_SPLIT.format(side=side)],
        high_ground_split=True,
        trace=None,
    )
