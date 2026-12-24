"""How the solver chooses among splittings that all meet the rules.

Every candidate the solver scores already meets the ±5 hPa rule at every
low-level point and keeps neighbouring bands within 5 hPa; the score only
decides which of those valid splittings to issue. Lower is better:

    score = period  x (time periods - 1)
          + band    x (bands - 1, summed over periods)
          + corner  x (corners in the split lines)
          + unnamed x (corners written as coordinates, not named points)
          + part    x (extra separate pieces of a band)
          + mae     x (mean absolute error, hPa)
          + bias    x |mean error| (hPa)
          + worst   x (worst error, hPa)

Errors are issued value minus forecast QNH, over the area's low-level grid
points and every time step of the window. Complexity is counted in "bands":
an extra band costs 1, an extra time period 1.5 (it repeats every band in a
second message block), and each corner of a split line 0.1, plus 0.25 more
when it has to be written as a coordinate rather than a named point. Error
is counted in hPa of mean absolute error (weight 1).

By default each period keeps the fewest bands (the BoM rule: split only
when one value can't meet the tolerance), and the score chooses the time
partition, where the cuts fall, each band's value and the shape of each
split line. Set ``max_extra_bands`` to let one more band in when it cuts
the area's mean error by more than its cost.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field, fields

import numpy as np
from shapely.geometry.base import BaseGeometry

if os.environ.get("AREAQNH_NATIVE", "1") == "0":
    _fast = None
else:
    try:
        from . import _fast
    except ImportError:  # pragma: no cover - pure-Python fallback
        _fast = None

_COORD = re.compile(r"^\d{2,4}[NS]\d{3,5}[EW]$")


@dataclass(frozen=True)
class SplitWeights:
    """Weights of the split score (see the module docstring)."""

    period: float = 1.5
    band: float = 1.0
    corner: float = 0.1
    unnamed: float = 0.25
    part: float = 0.5
    mae: float = 1.0
    bias: float = 0.5
    worst: float = 0.05
    value_worst: float = 0.25
    """When picking each band's value: hPa of mean error traded per hPa of
    worst-case error. 0 picks the value with the least mean error; a large
    value picks the middle of the band's range (the most room for forecast
    error)."""
    max_extra_bands: int = 0
    """How many bands beyond the fewest to consider in each period."""

    @classmethod
    def parse(cls, text: str | dict | None) -> "SplitWeights":
        """From ``"band=1,mae=2"`` or a dict; unknown names raise ``ValueError``."""
        if text is None or text == "":
            return cls()
        if isinstance(text, SplitWeights):
            return text
        if isinstance(text, str):
            items = {}
            for part in text.split(","):
                if not part.strip():
                    continue
                if "=" not in part:
                    raise ValueError(f"expected name=value, got {part!r}")
                k, v = part.split("=", 1)
                items[k.strip()] = v.strip()
        else:
            items = dict(text)
        names = {f.name: f for f in fields(cls)}
        kw = {}
        for k, v in items.items():
            if k not in names:
                raise ValueError(f"unknown split weight {k!r}; pick from {', '.join(names)}")
            kw[k] = int(v) if k == "max_extra_bands" else float(v)
            if kw[k] < 0:
                raise ValueError(f"split weight {k} must not be negative")
        return cls(**kw)


@dataclass
class ErrorStats:
    """Sums of issued-minus-forecast errors over points and time steps."""

    abs_sum: float = 0.0
    signed_sum: float = 0.0
    worst: float = 0.0
    n: int = 0

    @classmethod
    def of(cls, err: np.ndarray) -> "ErrorStats":
        err = np.asarray(err, dtype=float).ravel()
        if err.size == 0:
            return cls()
        size = np.abs(err)
        return cls(float(size.sum()), float(err.sum()), float(size.max()), int(err.size))

    def __add__(self, other: "ErrorStats") -> "ErrorStats":
        return ErrorStats(
            self.abs_sum + other.abs_sum,
            self.signed_sum + other.signed_sum,
            max(self.worst, other.worst),
            self.n + other.n,
        )

    @property
    def mae(self) -> float:
        return self.abs_sum / self.n if self.n else 0.0

    @property
    def bias(self) -> float:
        return self.signed_sum / self.n if self.n else 0.0


@dataclass
class Complexity:
    bands: int = 1
    corners: int = 0
    unnamed: int = 0
    extra_parts: int = 0

    def cost(self, w: SplitWeights) -> float:
        return (
            w.band * (self.bands - 1)
            + w.corner * self.corners
            + w.unnamed * self.unnamed
            + w.part * self.extra_parts
        )


@dataclass
class Score:
    complexity: list[Complexity] = field(default_factory=list)
    errors: ErrorStats = field(default_factory=ErrorStats)

    def total(self, w: SplitWeights) -> float:
        periods = len(self.complexity)
        e = self.errors
        return (
            w.period * max(periods - 1, 0)
            + sum(c.cost(w) for c in self.complexity)
            + w.mae * e.mae
            + w.bias * abs(e.bias)
            + w.worst * e.worst
        )

    def __add__(self, other: "Score") -> "Score":
        return Score(self.complexity + other.complexity, self.errors + other.errors)


def is_coordinate(label: str) -> bool:
    """True for a corner written as ``2730S13115E`` rather than a name."""
    return bool(_COORD.match(label))


def line_complexity(labels: list[list[str]]) -> tuple[int, int]:
    corners = sum(len(names) for names in labels)
    unnamed = sum(is_coordinate(n) for names in labels for n in names)
    return corners, unnamed


def extra_parts(polygons: list[BaseGeometry], min_area: float) -> int:
    """Separate pieces beyond one per band, ignoring slivers under ``min_area``."""
    extra = 0
    for g in polygons:
        if g.is_empty:
            continue
        parts = getattr(g, "geoms", [g])
        n = sum(1 for p in parts if p.geom_type == "Polygon" and p.area >= min_area)
        extra += max(n - 1, 0)
    return extra


def piece_errors(values: list[int], cell_band: np.ndarray, samples: np.ndarray) -> ErrorStats:
    """Errors of a piece's values at its low-level cells (``samples``: cells x times)."""
    if _fast is not None and values and samples.size > 0:
        samp2d = samples[:, None] if samples.ndim == 1 else samples
        vals_arr = np.asarray(values, dtype=np.int64)
        cb_arr = np.ascontiguousarray(cell_band, dtype=np.int64)
        samp_c = np.ascontiguousarray(samp2d, dtype=np.float64)
        abs_sum, signed_sum, worst, n = _fast.piece_error_stats(
            vals_arr, int(vals_arr.size), cb_arr, samp_c, int(samp_c.shape[0]), int(samp_c.shape[1])
        )
        return ErrorStats(abs_sum, signed_sum, worst, int(n))
    out = ErrorStats()
    for j, v in enumerate(values):
        sel = cell_band == j
        if sel.all():
            # Every cell: the same numbers in the same order, without a copy.
            out = out + ErrorStats.of(v - samples)
        elif sel.any():
            out = out + ErrorStats.of(v - samples[sel])
    return out
