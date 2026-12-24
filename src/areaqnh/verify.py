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

from .bands import MAX_NEIGHBOUR_DIFF_HPA, TOLERANCE_HPA
from .solver import LOW_LEVEL_FT


@dataclass
class Observation:
    time: np.datetime64
    lon: float
    lat: float
    elev_ft: float
    """Station height in feet; ``nan`` when it is not known."""
    qnh: float
    station: str = ""


def load_observations(path: str | Path) -> list[Observation]:
    """CSV with columns ``time,lon,lat,elev_ft,qnh`` and optional ``station``.

    An empty or ``nan`` ``elev_ft`` means the station height is not known.
    """
    out = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            out.append(
                Observation(
                    np.datetime64(row["time"].rstrip("Z"), "m"),
                    float(row["lon"]),
                    float(row["lat"]),
                    float(row["elev_ft"].strip() or "nan"),
                    float(row["qnh"]),
                    row.get("station", ""),
                )
            )
    return out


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
        e = np.asarray(self.errors)
        return {
            "n": self.n,
            "hit_rate": round(self.hits / self.n, 4),
            "bias_hpa": round(float(e.mean()), 2),
            "mae_hpa": round(float(np.abs(e).mean()), 2),
            "worst_hpa": round(float(e[np.argmax(np.abs(e))]), 2),
        }


@dataclass
class Report:
    overall: Stats
    by_area: dict[str, Stats]
    unmatched: int
    neighbour_violations: list[str]
    misses: list[dict]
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


def verify(
    solution_geojson: dict,
    observations: list[Observation],
    tol: float = TOLERANCE_HPA,
    max_diff: int = MAX_NEIGHBOUR_DIFF_HPA,
    low_level_ft: float = LOW_LEVEL_FT,
) -> Report:
    """Error is issued minus observed; a hit is within ``tol``.

    Only stations known to be below ``low_level_ft`` are scored. A station
    with no height (``nan``) is counted in ``no_height`` and not scored.
    """
    feats = []
    for f in solution_geojson["features"]:
        p = f["properties"]
        geom = shape(f["geometry"])
        if not geom.is_valid:
            geom = shapely.make_valid(geom)
        grown = geom.buffer(1e-6, quad_segs=2)
        shapely.prepare(grown)
        feats.append(
            {
                "area": str(p["area_id"]),
                "start": np.datetime64(p["start"].rstrip("Z"), "m"),
                "end": np.datetime64(p["end"].rstrip("Z"), "m"),
                "value": int(p["value"]),
                "geom": geom,
                "grown": grown,
                "bounds": grown.bounds,
                "period": p.get("period", ""),
            }
        )

    overall, by_area, unmatched, misses = Stats(), {}, 0, []
    no_height = 0
    for ob in observations:
        if ob.elev_ft is None or math.isnan(ob.elev_ft):
            no_height += 1
            continue
        if ob.elev_ft >= low_level_ft:
            continue
        ox, oy = float(ob.lon), float(ob.lat)
        pt = None
        match = []
        for f in feats:
            if not (f["start"] <= ob.time <= f["end"]):
                continue
            b = f["bounds"]
            if not b or ox < b[0] or ox > b[2] or oy < b[1] or oy > b[3]:
                continue
            if pt is None:
                pt = shapely.Point(ox, oy)
            if f["grown"].covers(pt):
                match.append(f)
        if not match:
            unmatched += 1
            continue
        # A point on a shared boundary may be served by either value; score
        # the worse one, since a pilot could be given either.
        f = max(match, key=lambda m: abs(m["value"] - ob.qnh))
        err = f["value"] - ob.qnh
        overall.add(err, tol)
        by_area.setdefault(f["area"], Stats()).add(err, tol)
        if abs(err) > tol:
            misses.append(
                {
                    "station": ob.station,
                    "time": str(ob.time) + "Z",
                    "area": f["area"],
                    "period": f["period"],
                    "issued": f["value"],
                    "observed": ob.qnh,
                    "error_hpa": round(err, 2),
                }
            )

    violations = []
    for a, b in itertools.combinations(feats, 2):
        if not (a["start"] < b["end"] and b["start"] < a["end"]):
            continue
        if abs(a["value"] - b["value"]) <= max_diff:
            continue
        ab, bb = a["bounds"], b["bounds"]
        if not ab or not bb or bb[0] > ab[2] or bb[2] < ab[0] or bb[1] > ab[3] or bb[3] < ab[1]:
            continue
        if a["grown"].intersects(b["geom"]):
            violations.append(
                f"area {a['area']} {a['period']} ({a['value']}) touches "
                f"area {b['area']} {b['period']} ({b['value']})"
            )
    return Report(overall, by_area, unmatched, violations, misses, no_height)


def verify_files(solution_path: str | Path, obs_path: str | Path, **kw) -> Report:
    return verify(json.loads(Path(solution_path).read_text()), load_observations(obs_path), **kw)
