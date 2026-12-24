"""Score an issued Area QNH forecast against observed station QNH."""

from __future__ import annotations

import csv
import itertools
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry

from .bands import MAX_NEIGHBOUR_DIFF_HPA, TOLERANCE_HPA
from .model import LOW_LEVEL_FT


@dataclass
class Observation:
    time: np.datetime64
    lon: float
    lat: float
    elev_ft: float
    """Station height in feet; ``nan`` when it is not known."""
    qnh: float
    station: str = ""


def parse_observation(row: dict[str, str]) -> Observation:
    """One CSV row; an empty or ``nan`` ``elev_ft`` means the height is not known."""
    return Observation(
        np.datetime64(row["time"].strip().rstrip("Z"), "m"),
        float(row["lon"]),
        float(row["lat"]),
        float(row["elev_ft"].strip() or "nan"),
        float(row["qnh"]),
        row.get("station") or "",
    )


def load_observations(path: str | Path) -> list[Observation]:
    """CSV with columns ``time,lon,lat,elev_ft,qnh`` and optional ``station``."""
    with open(path, newline="") as fh:
        return [parse_observation(row) for row in csv.DictReader(fh)]


@dataclass
class Stats:
    n: int = 0
    hits: int = 0
    errors: list[float] = field(default_factory=list)

    def add(self, err: float, tol: float) -> None:
        self.n += 1
        self.hits += abs(err) <= tol
        self.errors.append(err)

    def summary(self) -> dict:
        if not self.n:
            return {"n": 0}
        errors = np.asarray(self.errors)
        return {
            "n": self.n,
            "hit_rate": round(self.hits / self.n, 4),
            "bias_hpa": round(float(errors.mean()), 2),
            "mae_hpa": round(float(np.abs(errors).mean()), 2),
            "worst_hpa": round(float(errors[np.argmax(np.abs(errors))]), 2),
        }


@dataclass
class Report:
    overall: Stats = field(default_factory=Stats)
    by_area: dict[str, Stats] = field(default_factory=dict)
    unmatched: int = 0
    """Low-level observations outside every issued area or period."""
    neighbour_violations: list[str] = field(default_factory=list)
    misses: list[dict] = field(default_factory=list)
    no_height: int = 0
    """Observations left out because the station height is not known."""

    def to_dict(self) -> dict:
        return {
            "overall": self.overall.summary(),
            "by_area": {k: v.summary() for k, v in sorted(self.by_area.items())},
            "unmatched_low_level_obs": self.unmatched,
            "no_height_obs": self.no_height,
            "neighbour_violations": self.neighbour_violations,
            "misses": self.misses,
        }


@dataclass(frozen=True, eq=False)
class _Issued:
    """One band of the issued solution."""

    area: str
    period: str
    start: np.datetime64
    end: np.datetime64
    value: int
    polygon: BaseGeometry
    grown: BaseGeometry
    """The polygon with a hair's breadth added, so that points on a shared
    edge and polygons that only touch still count."""

    @classmethod
    def from_feature(cls, feature: dict) -> _Issued:
        props = feature["properties"]
        polygon = shape(feature["geometry"])
        if not polygon.is_valid:
            polygon = shapely.make_valid(polygon)
        return cls(
            area=str(props["area_id"]),
            period=props.get("period", ""),
            start=np.datetime64(props["start"].rstrip("Z"), "m"),
            end=np.datetime64(props["end"].rstrip("Z"), "m"),
            value=int(props["value"]),
            polygon=polygon,
            grown=polygon.buffer(1e-6, quad_segs=2),
        )

    def __str__(self) -> str:
        return f"area {self.area} {self.period} ({self.value})"


def verify(
    solution_geojson: dict,
    observations: list[Observation],
    tol: float = TOLERANCE_HPA,
    max_diff: int = MAX_NEIGHBOUR_DIFF_HPA,
    low_level_ft: float = LOW_LEVEL_FT,
) -> Report:
    """Score a solution; error is issued minus observed, and a hit is within ``tol``.

    Only stations known to be below ``low_level_ft`` are scored. Stations with
    no height are counted in ``no_height``.
    """
    issued = [_Issued.from_feature(f) for f in solution_geojson["features"]]
    report = Report(neighbour_violations=_neighbour_violations(issued, max_diff))
    report.no_height = sum(math.isnan(ob.elev_ft) for ob in observations)
    scored = [ob for ob in observations if ob.elev_ft < low_level_ft]
    for ob, bands in zip(scored, _bands_at(issued, scored)):
        if not bands:
            report.unmatched += 1
            continue
        # A point on a shared boundary may be served by either value; score
        # the worse one, since a pilot could be given either.
        band = max(bands, key=lambda b: abs(b.value - ob.qnh))
        err = band.value - ob.qnh
        report.overall.add(err, tol)
        report.by_area.setdefault(band.area, Stats()).add(err, tol)
        if abs(err) > tol:
            report.misses.append(
                {
                    "station": ob.station,
                    "time": str(ob.time) + "Z",
                    "area": band.area,
                    "period": band.period,
                    "issued": band.value,
                    "observed": ob.qnh,
                    "error_hpa": round(err, 2),
                }
            )
    return report


def _bands_at(issued: list[_Issued], observations: list[Observation]) -> list[list[_Issued]]:
    """For each observation, the bands that cover it at its time, in issued order."""
    points = shapely.points([ob.lon for ob in observations], [ob.lat for ob in observations])
    tree = shapely.STRtree([b.grown for b in issued])
    found: list[list[_Issued]] = [[] for _ in observations]
    for k, j in sorted(zip(*tree.query(points, predicate="covered_by").tolist())):
        if issued[j].start <= observations[k].time <= issued[j].end:
            found[k].append(issued[j])
    return found


def _neighbour_violations(issued: list[_Issued], max_diff: int) -> list[str]:
    return [
        f"{a} touches {b}"
        for a, b in itertools.combinations(issued, 2)
        if abs(a.value - b.value) > max_diff
        and a.start < b.end
        and b.start < a.end
        and a.grown.intersects(b.polygon)
    ]


def verify_files(solution_path: str | Path, obs_path: str | Path) -> Report:
    return verify(json.loads(Path(solution_path).read_text()), load_observations(obs_path))
