"""Cutting one area's cells into bands, each with one whole-hPa value.

Each low-level cell has the highest (``hi``) and lowest (``lo``) forecast
QNH over the period, and accepts a value ``v`` when ``max(hi - v, v - lo)``
is within the tolerance. The cells are put in order of their mid-period
value, half way between ``hi`` and ``lo``, and cut into runs, the bands.
Consecutive bands have to be within the neighbour limit of each other.

:func:`banding_options` finds the fewest bands that do, and among those the
values with the least mean absolute error, by dynamic programming over cells
gathered into narrow bins.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import native

TOLERANCE_HPA = 5
MAX_NEIGHBOUR_DIFF_HPA = 5

TIE_HPA = 1e-9
"""Costs closer than this are equal. Rounding, about 1e-11 here, must not pick between them."""


@dataclass(frozen=True)
class Band:
    """The cells that take one value, and the values they accept."""

    value: int
    lower: int
    """Lowest whole value that every cell accepts."""
    upper: int
    """Highest whole value that every cell accepts."""
    preferred: int
    """The best value between ``lower`` and ``upper``."""
    hi: float
    lo: float
    m_min: float
    """Lowest mid-period value of any cell."""
    m_max: float
    """Highest mid-period value of any cell."""
    n_cells: int

    def error(self, value: int | None = None) -> float:
        """Worst error of ``value`` (default: the band's own) at any cell."""
        v = self.value if value is None else value
        return max(self.hi - v, v - self.lo)


@dataclass(frozen=True)
class Banding:
    bands: list[Band]
    """In increasing order of mid-period QNH."""
    abs_err: float
    """Sum over cells of the cell's mean absolute error over the period."""


def feasible_interval(hi: float, lo: float, tol: float = TOLERANCE_HPA) -> tuple[int, int]:
    """Lowest and highest whole value within ``tol`` of all of ``lo`` to ``hi``."""
    return math.ceil(hi - tol - 1e-9), math.floor(lo + tol + 1e-9)


def preferred_value(hi: float, lo: float, lower: int, upper: int) -> int:
    """The value from ``lower`` to ``upper`` with the smallest worst-case error."""
    return int(min(max(round((hi + lo) / 2), lower), upper))


def best_value(
    samples: np.ndarray, hi: float, lo: float, lower: int, upper: int, worst_weight: float = 0.0
) -> int:
    """The value from ``lower`` to ``upper`` with the least mean absolute error over ``samples``.

    ``worst_weight`` is the mean error worth giving up for 1 hPa less of
    worst-case error. It pulls the value towards the middle of the band's
    range, which leaves more room for forecast error.
    """
    if lower > upper:
        raise ValueError("empty interval")
    n = len(samples)
    errors = bin_value_costs(samples, np.zeros(n, dtype=np.int64), 1, lower, upper - lower + 1)[0] / n
    return _least_cost(np.arange(lower, upper + 1), errors, hi, lo, worst_weight)


def _least_cost(values: np.ndarray, mean_errors: np.ndarray, hi: float, lo: float, worst_weight: float) -> int:
    worst = np.maximum(hi - values, values - lo)
    cost = mean_errors + worst_weight * worst
    best = np.flatnonzero(cost <= cost.min() + TIE_HPA)
    return int(values[best[np.argmin(worst[best])]])


def banding_options(
    hi: np.ndarray,
    lo: np.ndarray,
    samples: np.ndarray | None = None,
    tol: float = TOLERANCE_HPA,
    max_diff: int = MAX_NEIGHBOUR_DIFF_HPA,
    bin_width: float = 0.1,
    extra: int = 1,
    worst_weight: float = 0.0,
) -> dict[int, Banding] | None:
    """The best banding with the fewest bands, and with up to ``extra`` more, by band count.

    The best has the least total mean absolute error against ``samples``,
    the QNH of each cell at each time step (``hi`` and ``lo`` when left out).
    Cells whose mid-period values share a bin of ``bin_width`` stay together.
    ``None`` when no banding meets the tolerance and the neighbour limit.
    """
    hi, lo = (np.asarray(a, dtype=float).ravel() for a in (hi, lo))
    if hi.size == 0:
        return {}
    if np.any(lo > hi):
        raise ValueError("lo must not exceed hi")
    if samples is None:
        samples = np.stack([hi, lo], axis=1)
    samples = np.asarray(samples, dtype=float).reshape(hi.size, -1)
    mid = (hi + lo) / 2

    first, last = feasible_interval(hi.max(), lo.min(), tol)
    one_will_do = extra == 0 and first <= last
    if one_will_do:
        n_bins, bin_of = 1, np.zeros(hi.size, dtype=np.int64)
    else:
        keys, bin_of = _unique_keys(np.floor(mid / bin_width).astype(np.int64))
        n_bins = keys.size
        first, last = math.floor(lo.min() - tol) - 1, math.ceil(hi.max() + tol) + 1
    bins = _Bins(bin_of, n_bins, hi, lo, mid)
    values = np.arange(first, last + 1)
    costs = bin_value_costs(samples, bin_of, n_bins, first, values.size)
    # prefix[e] - prefix[s] is the cost of bins s to e - 1 at each value.
    prefix = np.vstack([np.zeros((1, values.size)), np.cumsum(costs, axis=0)])

    if one_will_do:
        v = int(_first_least(prefix[1]))
        found = {1: (prefix[1, v], [(0, 1, v)])}
    else:
        search = native.cheapest_bandings if native.kernels is not None else _cheapest_bandings
        found = search(bins.hi, bins.lo, prefix, tol, first, max_diff, extra)
    if found is None:
        return None

    def band(start: int, end: int, v: int) -> Band:
        band_hi, band_lo, m_min, m_max, n_cells = bins.join(start, end)
        lower, upper = feasible_interval(band_hi, band_lo, tol)
        accepted = slice(lower - first, upper - first + 1)
        errors = (prefix[end, accepted] - prefix[start, accepted]) / n_cells
        preferred = _least_cost(values[accepted], errors, band_hi, band_lo, worst_weight)
        return Band(int(values[v]), lower, upper, preferred, band_hi, band_lo, m_min, m_max, n_cells)

    return {k: Banding([band(*b) for b in bands], float(cost)) for k, (cost, bands) in found.items()}


class _Bins:
    """Cells gathered into bins, none of them empty: the extremes and the count of each."""

    def __init__(self, bin_of: np.ndarray, n: int, hi: np.ndarray, lo: np.ndarray, mid: np.ndarray):
        self.count = np.bincount(bin_of, minlength=n)
        # A stable sort of 16-bit keys is a radix sort.
        order = np.argsort(bin_of.astype(np.uint16) if n <= 65536 else bin_of, kind="stable")
        starts = np.cumsum(self.count) - self.count
        self.hi = np.maximum.reduceat(hi[order], starts)
        self.lo = np.minimum.reduceat(lo[order], starts)
        self.m_min = np.minimum.reduceat(mid[order], starts)
        self.m_max = np.maximum.reduceat(mid[order], starts)

    def join(self, start: int, end: int) -> tuple[float, float, float, float, int]:
        """Extremes and count of bins ``start`` to ``end - 1`` together."""
        s = slice(start, end)
        return (
            float(self.hi[s].max()), float(self.lo[s].min()), float(self.m_min[s].min()), float(self.m_max[s].max()),
            int(self.count[s].sum()),
        )


def _unique_keys(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``np.unique(keys, return_inverse=True)``, by counting instead of sorting where the keys span a small range."""
    first = int(keys.min())
    span = int(keys.max()) - first + 1
    if span > 4 * keys.size + 1024:
        unique, inverse = np.unique(keys, return_inverse=True)
        return unique, inverse.ravel()
    offset = keys - first
    present = np.bincount(offset, minlength=span) > 0
    return np.flatnonzero(present) + first, (np.cumsum(present) - 1)[offset]


def bin_value_costs(samples: np.ndarray, bin_of: np.ndarray, n_bins: int, first: int, n_values: int) -> np.ndarray:
    """For each bin, the summed mean absolute error of its cells at the values ``first``, ``first + 1``, ...

    Every value is a whole hPa, so a sample ``q`` is above value ``v``
    exactly when ``floor(q) >= v``. Counts and sums of the samples by
    ``floor(q)`` therefore give ``sum |q - v|`` for every value at once.
    """
    samples = np.asarray(samples, dtype=float).reshape(len(samples), -1)
    if native.kernels is not None and n_bins > 0 and n_values > 0:
        return native.bin_value_costs(samples, bin_of, n_bins, first, n_values)
    # Offsets from the first value keep the sums small, and rounding with them.
    q = (samples - first).ravel()
    whole = np.floor(q).astype(np.int64)
    if whole.size and (whole.min() < 0 or whole.max() >= n_values):
        # Work on a range that holds every sample, then keep the values asked for.
        below = int(min(whole.min(), 0))
        n_wide = int(max(whole.max() + 1, n_values)) - below
        return bin_value_costs(samples, bin_of, n_bins, first + below, n_wide)[:, -below:-below + n_values]
    at = np.repeat(np.asarray(bin_of, dtype=np.int64), samples.shape[1]) * n_values + whole
    size = n_bins * n_values
    count = np.bincount(at, minlength=size).reshape(n_bins, n_values).astype(float)
    total = np.bincount(at, weights=q, minlength=size).reshape(n_bins, n_values)
    n_above, sum_above = (np.cumsum(a[:, ::-1], axis=1)[:, ::-1] for a in (count, total))
    v = np.arange(n_values, dtype=float)
    above = sum_above - v * n_above
    below = v * (n_above[:, :1] - n_above) - (sum_above[:, :1] - sum_above)
    return (above + below) / samples.shape[1]


# --- the search without the C code -------------------------------------------


def _first_least(a: np.ndarray, axis: int | None = None):
    """Index of the first entry that ties with the least; 0 when all are ``inf``."""
    least = np.min(a, axis=axis, keepdims=axis is not None)
    return np.argmax(a <= least + TIE_HPA, axis=axis)


def _cheapest_bandings(
    bin_hi: np.ndarray, bin_lo: np.ndarray, prefix: np.ndarray, tol: float, first_value: int, max_diff: int,
    extra: int,
) -> dict[int, tuple[float, list[tuple[int, int, int]]]] | None:
    """``{band count: (cost, [(first bin, end bin, value index), ...])}``, or ``None`` when no banding holds."""
    n_bins, n_values = bin_hi.size, prefix.shape[1]
    # With as many bins to a band as one value allows, from the low end, the
    # first i bands end no later than reach[i]. The same from the high end
    # says how late the last i bands may start.
    reach = _furthest(bin_hi, bin_lo, tol)
    if reach is None:
        return None
    back = _furthest(bin_hi[::-1], bin_lo[::-1], tol)
    least = len(reach) - 1
    found = {}
    for k in range(least, n_bins + 1):
        # Band i of k ends between earliest[i] and latest[i].
        latest = [reach[min(i, least)] for i in range(k)] + [n_bins]
        earliest = [0] + [max(n_bins - back[min(k - i, least)], i) for i in range(1, k)] + [n_bins]
        cost = np.zeros((1, n_values))
        steps = []
        for i in range(1, k + 1):
            before, value_before = (cost, np.full((1, n_values), -1)) if i == 1 else _cheapest_before(cost, max_diff)
            cost, step = _add_band(
                bin_hi, bin_lo, prefix, tol, first_value, before, value_before,
                range(earliest[i - 1], latest[i - 1] + 1), earliest[i], latest[i],
            )
            steps.append(step)
            if not np.isfinite(cost).any():
                break
        if np.isfinite(cost[-1]).any() and len(steps) == k:
            v = int(_first_least(cost[-1]))
            found[k] = float(cost[-1, v]), _read_bands(steps, earliest, n_bins, v)
        if found and k >= min(found) + extra:
            break
    return found or None


def _furthest(bin_hi: np.ndarray, bin_lo: np.ndarray, tol: float) -> list[int] | None:
    """How many bins 0, 1, 2, ... bands can cover from the first; ``None`` when no value fits some bin."""
    hi, lo = bin_hi.tolist(), bin_lo.tolist()
    reach, end = [0], 0
    while end < len(hi):
        start, band_hi, band_lo = end, -math.inf, math.inf
        while end < len(hi):
            band_hi, band_lo = max(band_hi, hi[end]), min(band_lo, lo[end])
            lower, upper = feasible_interval(band_hi, band_lo, tol)
            if lower > upper:
                break
            end += 1
        if end == start:
            return None
        reach.append(end)
    return reach


def _cheapest_before(cost: np.ndarray, max_diff: int) -> tuple[np.ndarray, np.ndarray]:
    """For each value of the next band, the least cost of a value within ``max_diff`` of it, and which that is."""
    n_values = cost.shape[1]
    beside = np.arange(n_values) + np.arange(-max_diff, max_diff + 1)[:, None]
    exists = (beside >= 0) & (beside < n_values)
    beside = np.clip(beside, 0, n_values - 1)
    candidates = np.where(exists, cost[:, beside], np.inf)
    pick = _first_least(candidates, axis=1)
    return np.take_along_axis(candidates, pick[:, None, :], axis=1)[:, 0, :], beside[pick, np.arange(n_values)]


def _add_band(
    bin_hi: np.ndarray, bin_lo: np.ndarray, prefix: np.ndarray, tol: float, first_value: int, before: np.ndarray,
    value_before: np.ndarray, starts: range, earliest: int, latest: int,
) -> tuple[np.ndarray, np.ndarray]:
    """The least cost with one band more, by where it ends and its value, and the ``(start, value before)`` of each."""
    n_values = prefix.shape[1]
    values = first_value + np.arange(n_values)
    cost = np.full((latest - earliest + 1, n_values), np.inf)
    step = np.full((latest - earliest + 1, n_values, 2), -1, dtype=np.int64)
    for start, cost_before, v_before in zip(starts, before, value_before):
        end = max(earliest, start + 1)
        if end > latest or not np.isfinite(cost_before).any():
            continue
        # Every end from here to the last, until no value fits the band.
        band_hi = np.maximum.accumulate(bin_hi[start:latest])[end - start - 1:]
        band_lo = np.minimum.accumulate(bin_lo[start:latest])[end - start - 1:]
        lower, upper = np.ceil(band_hi - tol - 1e-9), np.floor(band_lo + tol + 1e-9)
        n = int(np.logical_and.accumulate(lower <= upper).sum())
        accepted = (values >= lower[:n, None]) & (values <= upper[:n, None])
        total = np.where(accepted, cost_before + (prefix[end:end + n] - prefix[start]), np.inf)
        rows = slice(end - earliest, end - earliest + n)
        better = total < cost[rows] - TIE_HPA
        cost[rows][better] = total[better]
        step[rows, :, 0][better] = start
        step[rows, :, 1][better] = np.broadcast_to(v_before, total.shape)[better]
    return cost, step


def _read_bands(steps: list[np.ndarray], earliest: list[int], end: int, v: int) -> list[tuple[int, int, int]]:
    """The bands behind the cost of the last step at bin ``end`` and value index ``v``."""
    bands = []
    for i in range(len(steps), 0, -1):
        start, before = steps[i - 1][end - earliest[i], v].tolist()
        bands.append((start, end, v))
        end, v = start, before
    return bands[::-1]
