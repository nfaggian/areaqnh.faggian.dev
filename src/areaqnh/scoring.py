"""How the solver chooses among splits that all meet the rules.

Every candidate scored already meets the ±5 hPa rule at every low-level
point and keeps neighbouring bands within 5 hPa; the score only decides
which of them to issue. Lower is better:

    score = period  x (time periods - 1)
          + band    x (bands - 1, summed over periods)
          + corner  x (corners in the split lines)
          + unnamed x (corners written as coordinates, not named points)
          + part    x (extra separate pieces of a band)
          + mae     x (mean absolute error, hPa)
          + bias    x |mean error| (hPa)
          + worst   x (worst error, hPa)

Errors are issued value minus forecast QNH, over the area's low-level sample
points and every time step of the window. An extra period costs more than an
extra band because it repeats every band in a second message block.

By default each period keeps the fewest bands (the BoM rule: split only when
one value can't meet the tolerance). ``max_extra_bands`` lets one more band
in when it cuts the area's mean error by more than its cost.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, fields

import numpy as np
from shapely.geometry.base import BaseGeometry

from . import native

_COORDINATE = re.compile(r"^\d{2,4}[NS]\d{3,5}[EW]$")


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
    def parse(cls, text: str | dict | SplitWeights | None) -> SplitWeights:
        """From ``"band=1,mae=2"`` or a dict; unknown names raise ``ValueError``."""
        if isinstance(text, SplitWeights):
            return text
        if text is None:
            return cls()
        given = _parse_pairs(text) if isinstance(text, str) else dict(text)
        names = [f.name for f in fields(cls)]
        weights = {}
        for name, value in given.items():
            if name not in names:
                raise ValueError(f"unknown split weight {name!r}; pick from {', '.join(names)}")
            weights[name] = int(value) if name == "max_extra_bands" else float(value)
            if weights[name] < 0:
                raise ValueError(f"split weight {name} must not be negative")
        return cls(**weights)


def _parse_pairs(text: str) -> dict[str, str]:
    pairs = {}
    for part in text.split(","):
        if not part.strip():
            continue
        if "=" not in part:
            raise ValueError(f"expected name=value, got {part!r}")
        name, value = part.split("=", 1)
        pairs[name.strip()] = value.strip()
    return pairs


@dataclass
class ErrorStats:
    """Sums of issued-minus-forecast errors over points and time steps."""

    abs_sum: float = 0.0
    signed_sum: float = 0.0
    worst: float = 0.0
    n: int = 0

    @classmethod
    def of(cls, err: np.ndarray) -> ErrorStats:
        err = np.asarray(err, dtype=float).ravel()
        if err.size == 0:
            return cls()
        size = np.abs(err)
        return cls(float(size.sum()), float(err.sum()), float(size.max()), int(err.size))

    def __add__(self, other: ErrorStats) -> ErrorStats:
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
    """What makes one period's message long."""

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

    def __add__(self, other: Score) -> Score:
        return Score(self.complexity + other.complexity, self.errors + other.errors)


def is_coordinate(label: str) -> bool:
    """True for a corner written as ``2730S13115E`` rather than a name."""
    return bool(_COORDINATE.match(label))


def line_complexity(labels: list[list[str]]) -> tuple[int, int]:
    """Corners in all the lines, and how many are written as coordinates."""
    corners = sum(len(names) for names in labels)
    unnamed = sum(is_coordinate(n) for names in labels for n in names)
    return corners, unnamed


def extra_parts(polygons: list[BaseGeometry], min_area: float) -> int:
    """Separate pieces beyond one per band, ignoring slivers under ``min_area``."""
    extra = 0
    for polygon in polygons:
        parts = getattr(polygon, "geoms", [polygon])
        n = sum(p.geom_type == "Polygon" and p.area >= min_area for p in parts)
        extra += max(n - 1, 0)
    return extra


def band_errors(value: int, cell_band: np.ndarray, band: int, samples: np.ndarray) -> ErrorStats:
    """Errors of one band's value at the points it holds.

    ``cell_band`` is the band each point falls in, and ``samples`` the
    forecast QNH there (points x times, or points alone).
    """
    if native.kernels is not None and samples.size:
        return ErrorStats(*native.band_error_sums(value, cell_band, band, samples))
    return ErrorStats.of(value - samples[cell_band == band])


def piece_errors(values: list[int], cell_band: np.ndarray, samples: np.ndarray) -> ErrorStats:
    """Errors of all of a piece's values, each at the points of its own band."""
    return sum((band_errors(v, cell_band, j, samples) for j, v in enumerate(values)), ErrorStats())
