"""What goes into a solve and what comes out: fields, areas, pieces and solutions."""

from __future__ import annotations

import dataclasses
import itertools
import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from shapely.geometry import mapping, shape
from shapely.geometry.base import BaseGeometry

from .bands import MAX_NEIGHBOUR_DIFF_HPA, TOLERANCE_HPA, Band
from .geometry import Gazetteer
from .message import Clause, format_messages, period_label
from .scoring import SplitWeights

LOW_LEVEL_FT = 1000.0
"""The accuracy rule holds at points below this height."""
WINDOW_HOURS = 3

NO_LOW_GROUND = (
    "no ground below 1,000 ft: the accuracy rule has no points here, so the "
    "value follows the area's QNH and its neighbours"
)
HIGH_GROUND_SPLIT = (
    "high ground split off: the accuracy rule has no low-level points in the "
    "{side} part, so its value follows the neighbouring areas"
)
STRIP_SPLIT = (
    "split drawn as parallel straight lines or circles round one centre: no "
    "line or circle along the isobars kept every low-level point within the tolerance"
)
CURVED_SPLIT = (
    "split lines kept as isobars: no straight line, ring or circle kept every "
    "low-level point within the tolerance"
)
NO_STRAIGHT_SPLIT = (
    "no split of straight lines (at most three points) or circles meets the "
    "rules here; no forecast issued, for a forecaster to set"
)


@dataclass
class Field:
    """Forecast QNH on a regular lon/lat grid.

    ``qnh`` has shape ``(time, lat, lon)``; ``elev_ft`` has shape
    ``(lat, lon)``; ``times`` are ``numpy.datetime64`` in UTC.
    ``provenance`` says where a downloaded or saved forecast came from. It is
    empty for any other field, and :meth:`save` leaves it out.
    """

    lon: np.ndarray
    lat: np.ndarray
    times: np.ndarray
    qnh: np.ndarray
    elev_ft: np.ndarray
    provenance: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.lon = np.asarray(self.lon, dtype=float)
        self.lat = np.asarray(self.lat, dtype=float)
        self.times = np.asarray(self.times, dtype="datetime64[m]")
        self.qnh = np.asarray(self.qnh, dtype=float)
        self.elev_ft = np.asarray(self.elev_ft, dtype=float)
        nt, ny, nx = self.qnh.shape
        if (nt, ny, nx) != (self.times.size, self.lat.size, self.lon.size):
            raise ValueError("qnh must have shape (len(times), len(lat), len(lon))")
        if self.elev_ft.shape != (ny, nx):
            raise ValueError("elev_ft must have shape (len(lat), len(lon))")

    @classmethod
    def load(cls, path: str | Path) -> Field:
        """Load an ``.npz`` with arrays ``lon, lat, times, qnh, elev_ft``."""
        with np.load(path) as data:
            return cls(data["lon"], data["lat"], data["times"], data["qnh"], data["elev_ft"])

    def save(self, path: str | Path) -> None:
        np.savez_compressed(path, lon=self.lon, lat=self.lat, times=self.times, qnh=self.qnh, elev_ft=self.elev_ft)

    def period_slice(self, start: np.datetime64, end: np.datetime64) -> np.ndarray:
        """Indices of the time steps in ``[start, end]``, both ends included."""
        idx = np.nonzero((self.times >= start) & (self.times <= end))[0]
        if idx.size == 0:
            raise ValueError(f"field has no time steps between {start} and {end}")
        return idx


@dataclass
class Area:
    id: str
    polygon: BaseGeometry


def load_areas(path: str | Path) -> list[Area]:
    """Read areas from GeoJSON; each feature needs an ``id`` property."""
    data = json.loads(Path(path).read_text())
    return [Area(str(f["properties"]["id"]), shape(f["geometry"])) for f in data["features"]]


@dataclass(frozen=True)
class Settings:
    """The rules a solve works to, and how it scores a split."""

    tol: float = TOLERANCE_HPA
    """hPa a value may be out at a low-level point."""
    max_diff: int = MAX_NEIGHBOUR_DIFF_HPA
    """hPa between touching bands."""
    bin_width: float = 0.1
    """hPa of mid-period QNH in one bin of the banding."""
    points: Gazetteer | None = None
    """Named points that split lines may be moved onto."""
    weights: SplitWeights = SplitWeights()


@dataclass
class IssuedBand:
    value: int
    band: Band
    polygon: BaseGeometry
    checked_error: float | None = None
    """Worst error at the low-level points of the check grid inside
    ``polygon``; ``None`` until the final check has run."""

    @property
    def max_error(self) -> float:
        """Worst error of ``value``: at grid cells and, once checked, between them."""
        err = self.band.error(self.value)
        if self.checked_error is not None:
            err = max(err, self.checked_error)
        return err


@dataclass
class Piece:
    """The forecast for one area over the window, or over one part of it."""

    area_id: str
    start: np.datetime64
    end: np.datetime64
    bands: list[IssuedBand]
    lines: list[BaseGeometry | None]
    """Boundary between ``bands[j]`` and ``bands[j + 1]``: a
    ``MultiLineString`` when it crosses the area more than once."""
    warnings: list[str] = field(default_factory=list)
    line_labels: list[list[str]] | None = None
    """Names or coordinates of each line's corners."""
    high_ground_split: bool = False
    """The high ground is a band of its own. The geometry is then final."""
    part_texts: dict[bytes, str] = field(default_factory=dict)
    """How the message writes each split line, by the line's WKB:
    ``A/B/C`` for a line, ``30NM OF YSSY`` for a circle."""
    part_cutters: dict[bytes, BaseGeometry] = field(default_factory=dict)
    """Where each split line cuts the area, by the line's WKB: an open line
    runs straight on past its end corners to the area's edge."""
    clauses: list[Clause] | None = None
    """The parts of the message, for a piece drawn as strips."""
    trace: dict | None = field(default=None, compare=False, repr=False)
    """What the solver tried, while :func:`areaqnh.trace.recording` is on."""

    @property
    def period(self) -> str:
        return period_label(self.start, self.end)

    @property
    def max_error(self) -> float:
        return max((b.max_error for b in self.bands), default=0.0)

    @property
    def values(self) -> list[int]:
        """The distinct values issued, lowest first."""
        return sorted({int(b.value) for b in self.bands})

    @property
    def curved(self) -> bool:
        """Whether its lines follow the isobars, which no message can write."""
        return CURVED_SPLIT in self.warnings

    def overlaps(self, other: Piece) -> bool:
        """Whether the two hold at some time in common."""
        return self.start < other.end and other.start < self.end

    def copy(self) -> Piece:
        """A copy whose bands, lines, labels and warnings can be changed freely."""
        return dataclasses.replace(
            self,
            bands=[dataclasses.replace(b) for b in self.bands],
            lines=list(self.lines),
            warnings=list(self.warnings),
            line_labels=None if self.line_labels is None else [list(names) for names in self.line_labels],
        )


@dataclass
class Solution:
    window_start: np.datetime64
    window_end: np.datetime64
    pieces: list[Piece]
    conflicts: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.conflicts and all(p.bands for p in self.pieces)

    def messages(self, gazetteer: Gazetteer | None = None, amendment: bool = False) -> str:
        return format_messages(self, gazetteer=gazetteer, amendment=amendment)

    def to_geojson(self) -> dict:
        features = [
            {
                "type": "Feature",
                "geometry": mapping(b.polygon),
                "properties": {
                    "area_id": p.area_id,
                    "start": str(p.start) + "Z",
                    "end": str(p.end) + "Z",
                    "period": p.period,
                    "band": j,
                    "value": b.value,
                    "accepts": [b.band.lower, b.band.upper],
                    "max_error_hpa": round(b.max_error, 2),
                    "low_level_cells": b.band.n_cells,
                },
            }
            for p in self.pieces
            for j, b in enumerate(p.bands)
        ]
        return {"type": "FeatureCollection", "features": features}


def window_for(start: np.datetime64, hours: int = WINDOW_HOURS) -> tuple[np.datetime64, np.datetime64]:
    """The start and end of the validity window that begins at ``start``."""
    start = np.datetime64(start, "m")
    return start, start + np.timedelta64(hours * 60, "m")


def time_partitions(start: np.datetime64, end: np.datetime64, step_h: int = 1) -> Iterator[list[tuple]]:
    """Every split of ``[start, end]`` on whole hours, fewest periods first."""
    n = int((end - start) / np.timedelta64(step_h, "h"))
    cuts = [start + np.timedelta64(i * step_h, "h") for i in range(1, n)]
    for k in range(len(cuts) + 1):
        for chosen in itertools.combinations(cuts, k):
            bounds = [start, *chosen, end]
            yield list(zip(bounds[:-1], bounds[1:]))
