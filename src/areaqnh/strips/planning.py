"""Where to cut a row of strips, and what value each takes.

The places a line may go divide the area into slabs, and a strip is a run
of slabs. A dynamic programme over (slabs covered, value of the last strip)
finds the fewest strips, with the least mean error among those.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from .. import native
from .shapes import Shape

VALUE_COST = 0.02
"""Cost of 1 hPa of mean error, against one more strip."""

Moves = tuple[int, ...]
"""From a strip's value to those the strip before it may have."""


def rising(max_diff: int) -> Moves:
    return tuple(-d for d in range(1, max_diff + 1))


def falling(max_diff: int) -> Moves:
    return tuple(range(1, max_diff + 1))


def ladder(step: int) -> Moves:
    """Up or down by exactly ``step``: for a trough or a ridge across the strips.

    Strips side by side then always carry consecutive values of the piece,
    which the message needs.
    """
    return -step, step


@dataclass(frozen=True, eq=False)
class PlanPoints:
    """The low-level points strips are planned on, finer than the sample points."""

    x: np.ndarray
    y: np.ndarray
    hi: np.ndarray
    lo: np.ndarray
    mid: np.ndarray
    margin: float
    """In degrees. A point on a line is no further than this from the points its value lies between."""


@dataclass(eq=False)
class Slabs:
    """What the points say about the slabs between consecutive levels of a shape."""

    hi: np.ndarray
    lo: np.ndarray
    count: np.ndarray
    total: np.ndarray
    """Sum of the mid-period values."""

    def bounds(self, tol: float) -> tuple[np.ndarray, np.ndarray]:
        """Lowest and highest whole value within ``tol`` of every point of each slab."""
        return np.ceil(self.hi - tol - 1e-9), np.floor(self.lo + tol + 1e-9)


@dataclass(eq=False)
class Limits:
    """Per slab, the values that the bands of other areas beside it allow."""

    low: np.ndarray
    high: np.ndarray


@dataclass(eq=False)
class Block:
    """Slabs that have to lie in one strip, and what that strip costs more, by value: circles are drawn inside it."""

    first: int
    last: int
    cost: np.ndarray


def slab_stats(shape: Shape, across: np.ndarray, points: PlanPoints, depth=None, max_depth: int = 0) -> Slabs:
    """The extremes and sums of the points in each slab of ``shape``.

    A point counts for the extremes of every slab within the margin of it,
    as the lines are checked where they run between points.

    With ``depth`` (0 to ``max_depth``, for each point) the arrays have
    ``max_depth`` rows, and row ``q`` is for the points deeper than ``q``.
    """
    n = shape.levels.size + 1
    rows = 1 if depth is None else max_depth + 1
    margin = (points.margin + shape.slack) * shape.margin_scale
    args = across, points.hi, points.lo, points.mid, depth, shape.levels[0], shape.width, margin, n, rows
    table = native.slab_stats(*args) if native.kernels is not None else _slab_table(*args)
    if depth is None:
        return Slabs(*table[:, 0])
    ops = np.maximum, np.minimum, np.add, np.add
    return Slabs(*(op.accumulate(a[::-1], axis=0)[::-1][1:] for op, a in zip(ops, table)))


def _slab_table(across, hi, lo, mid, depth, first, width, margin, n: int, rows: int) -> np.ndarray:
    def slab(a: np.ndarray) -> np.ndarray:
        return np.clip(np.floor((a - first) / width).astype(int) + 1, 0, n - 1)

    row = 0 if depth is None else depth * n
    at, start, end = slab(across), slab(across - margin), slab(across + margin)
    highest, lowest = np.full(rows * n, -np.inf), np.full(rows * n, np.inf)
    for d in range(int((end - start).max(initial=-1)) + 1):
        beside = row + np.minimum(start + d, end)
        np.maximum.at(highest, beside, hi)
        np.minimum.at(lowest, beside, lo)
    count = np.bincount(row + at, minlength=rows * n).astype(float)
    total = np.bincount(row + at, weights=mid, minlength=rows * n)
    return np.stack([highest, lowest, count, total]).reshape(4, rows, n)


def value_range(hi: float, lo: float, tol: float, max_diff: int) -> np.ndarray:
    """The whole values a strip could take when the QNH runs from ``lo`` to ``hi``."""
    return np.arange(int(np.floor(lo - tol)) - max_diff, int(np.ceil(hi + tol)) + max_diff + 1)


class StripTable:
    """The cheapest strips over the first ``j`` slabs, for each value of the last strip.

    ``cost[j, v]`` is what they cost: one a strip, and
    :data:`VALUE_COST` for each hPa of mean error. ``start[j, v]`` is the
    slab the last of them starts at.
    """

    def __init__(self, slabs: Slabs, limits: Limits, tol: float, values: np.ndarray, moves: Moves,
                 n_points: float, block: Block | None = None):
        self.values = values
        self.moves = moves
        if native.kernels is not None:
            blocked = None if block is None else (block.first, block.last, block.cost)
            self.cost, self.start = native.strip_table(
                slabs.hi, slabs.lo, slabs.count, slabs.total, limits.low, limits.high, tol, moves,
                values[0], values.size, n_points, VALUE_COST, blocked,
            )
        else:
            self.cost, self.start = _strip_table(slabs, limits, tol, values, moves, n_points, block)

    def best(self) -> tuple[float, int] | None:
        """``(cost, value index)`` of the cheapest strips over every slab."""
        v = int(np.argmin(self.cost[-1]))
        return (float(self.cost[-1, v]), v) if np.isfinite(self.cost[-1, v]) else None

    def cheapest_before(self, end: int) -> np.ndarray:
        """What the strips over the first ``end`` slabs cost at least, for each value of the strip after them."""
        return _cheapest_before(self.cost[end], self.moves)

    def strips(self, end: int, v: int) -> tuple[list[int], list[int]]:
        """The strips behind ``cost[end, v]``: the slab each ends before, and its value."""
        cuts, values = [], []
        while end > 0:
            cuts.append(end)
            values.append(int(self.values[v]))
            end = int(self.start[end, v])
            if end > 0:
                v = self.value_before(end, v)
        return cuts[::-1], values[::-1]

    def value_before(self, end: int, v: int) -> int:
        """The cheapest value for the strip that ends at ``end``, before one of value ``v``."""
        return min((v + d for d in self.moves if 0 <= v + d < self.values.size), key=lambda i: (self.cost[end, i], i))


def _cheapest_before(cost: np.ndarray, moves: Moves) -> np.ndarray:
    out = np.full(cost.shape, np.inf)
    for d in moves:
        to, of = (slice(-d, None), slice(None, d)) if d < 0 else (slice(None, -d), slice(d, None))
        out[to] = np.minimum(out[to], cost[of])
    return out


def _strip_table(slabs, limits, tol, values, moves, n_points, block) -> tuple[np.ndarray, np.ndarray]:
    n_slabs, n_values = slabs.hi.size, values.size
    counts, totals = (np.concatenate([[0.0], np.cumsum(a)]) for a in (slabs.count, slabs.total))
    cost = np.full((n_slabs + 1, n_values), np.inf)
    start = np.full((n_slabs + 1, n_values), -1)
    # The cheapest strips before a cut, for each value of the strip after it.
    before = np.full((n_slabs + 1, n_values), np.inf)
    before[0] = 0.0
    low, high = slabs.bounds(tol)
    low, high = np.maximum(low, limits.low), np.minimum(high, limits.high)
    for j in range(1, n_slabs + 1):
        if block is not None and block.first < j <= block.last:
            continue
        # The last strip is slabs i to j - 1, for every i at once.
        lowest = np.maximum.accumulate(low[:j][::-1])[::-1]
        highest = np.minimum.accumulate(high[:j][::-1])[::-1]
        possible = np.flatnonzero(lowest <= highest)
        if not possible.size:
            continue
        i = np.arange(possible[0], j)
        n = counts[j] - counts[i]
        mean = np.where(n > 0, (totals[j] - totals[i]) / np.maximum(n, 1.0), 0.0)
        here = before[i] + 1.0 + VALUE_COST * (n / n_points)[:, None] * np.abs(values - mean[:, None])
        if block is not None and j > block.last:
            here[i <= block.first] += block.cost
        here[(values < lowest[i, None]) | (values > highest[i, None])] = np.inf
        best = np.argmin(here, axis=0)
        cost[j] = here[best, np.arange(n_values)]
        start[j] = i[best]
        before[j] = _cheapest_before(cost[j], moves)
    return cost, start


@dataclass
class StripPlan:
    """A row of strips of one shape: the slab each ends before, and its value."""

    cost: float
    cuts: list[int]
    values: list[int]


def plan_strips(
    shape: Shape, across: np.ndarray, points: PlanPoints, limits: Limits, tol: float, max_diff: int
) -> list[StripPlan]:
    """The best strips of one shape for each way the value may change, cheapest first.

    A trough or ridge is tried only when neither rising nor falling values hold.
    """
    slabs = slab_stats(shape, across, points)
    low, high = slabs.bounds(tol)
    if (low > high).any():
        return []  # no whole value fits some slab
    filled = np.isfinite(slabs.hi)
    if not filled.any():
        return []
    values = value_range(slabs.hi[filled].max(), slabs.lo[filled].min(), tol, max_diff)
    n_points = max(float(slabs.count.sum()), 1.0)

    def best_of(ways: Iterable[Moves]) -> list[StripPlan]:
        plans: list[StripPlan] = []
        for moves in ways:
            table = StripTable(slabs, limits, tol, values, moves, n_points)
            if (best := table.best()) is None:
                continue
            cuts, chosen = table.strips(slabs.hi.size, best[1])
            if all((cuts, chosen) != (p.cuts, p.values) for p in plans):
                plans.append(StripPlan(best[0], cuts, chosen))
        return sorted(plans, key=lambda p: p.cost)

    return best_of([rising(max_diff), falling(max_diff)]) or best_of(ladder(d) for d in range(max_diff, 0, -1))
