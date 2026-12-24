"""How the solver reached each area's forecast, step by step, for the page's Solver tab.

For every area :func:`explain` lays out what the solver saw and chose:

1. **points**: the low-level sample points the accuracy rule holds at, with
   the highest and lowest forecast QNH over the window;
2. **one value**: the whole-hPa values every point accepts, and whether one
   value would do for the whole area;
3. **time splits**: each way of splitting the window, its bands and score,
   and the one chosen;
4. **bands**: each issued band, the values its points accept and its forecast
   range;
5. **split lines**: the isobar the solver started from, the straight lines and
   circles it tried, and why the winner won;
6. **neighbours**: each touching band of another area, the difference against
   the 5 hPa limit, and what the neighbour rule made the solver change;
7. **issued**: the values, their worst error and the rule checks.

It only reads the solution, the field and the record; nothing here goes back
into the solver.
"""

from __future__ import annotations

import math

import numpy as np
import shapely
from shapely.geometry.base import BaseGeometry

from .bands import MAX_NEIGHBOUR_DIFF_HPA
from .grid import AreaGrid
from .model import STRIP_SPLIT, Area, Field, IssuedBand, Piece, Solution
from .trace import Trace, coords

MAX_DOTS = 320
"""Sample points sent per area for the map (thinned evenly)."""
TOP_HELD = 5
"""Runners-up shown per split drawing."""
DROPPED_PER_REASON = 3
"""Dropped drawings shown per reason."""
RANKED = ("held", "scored no better")
"""Outcomes of drawings that broke no rule. A drawing whose score can't beat
the best so far isn't checked to the end."""


def explain(sol: Solution, fld: Field, areas: list[Area], record: Trace, tol: float) -> dict[str, dict]:
    """Every area's steps, keyed by area id (see the module docstring).

    ``record`` is what :func:`areaqnh.trace.recording` gave for the solve, and
    ``tol`` the tolerance (hPa) it worked to.
    """
    flagged = {c.split()[1] for c in sol.conflicts if c.startswith("area ")}
    return {area.id: _area_steps(sol, fld, area, record, tol, area.id in flagged) for area in areas}


def _area_steps(sol: Solution, fld: Field, area: Area, record: Trace, tol: float, flagged: bool) -> dict:
    grid = AreaGrid(fld, area)
    points, one_value = _points(grid, sol.window_start, sol.window_end, tol)
    map_clip = area.polygon.buffer(0.02, quad_segs=2)
    pieces = [_piece_steps(p, map_clip) for p in sol.pieces if p.area_id == area.id]
    neighbours = _neighbours(sol, area.id)
    worst = max((p["worst"] for p in pieces if p["bands"]), default=0.0)
    recorded = record.areas.get(area.id, {})
    return {
        "area": area.id,
        "tolerance": tol,
        "max_diff": MAX_NEIGHBOUR_DIFF_HPA,
        "points": points,
        "one_value": one_value,
        "time_splits": recorded.get("time_splits"),
        "tighten": recorded.get("tighten", 0.0),
        "split_high": recorded.get("split_high", False),
        "pieces": pieces,
        "neighbours": neighbours,
        "events": [e for e in record.events if e["area"] == area.id],
        "checks": {
            "accuracy": bool(points.get("no_low_ground") or worst <= tol + 1e-6),
            "neighbours": all(n["ok"] for n in neighbours),
            "issued": bool(pieces) and all(p["bands"] for p in pieces),
            "flagged": flagged,
            "worst": worst,
        },
    }


def _round(x: float, digits: int = 2) -> float:
    return round(float(x), digits)


def _points(grid: AreaGrid, start: np.datetime64, end: np.datetime64, tol: float) -> tuple[dict, dict]:
    """Steps 1 and 2: the points, and the values that suit them all."""
    field_hi, field_lo = grid.hi_lo(start, end)
    x, y = grid.xx[grid.cells], grid.yy[grid.cells]
    hi, lo = field_hi[grid.cells], field_lo[grid.cells]
    if not hi.size:
        return {"n": 0}, {"fits": None}
    mid = (hi + lo) / 2
    dots = np.lexsort((x, y))[:: max(1, math.ceil(hi.size / MAX_DOTS))]
    highest, lowest = int(np.argmax(hi)), int(np.argmin(lo))
    lower = math.ceil(float(hi.max()) - tol - 1e-9)
    upper = math.floor(float(lo.min()) + tol + 1e-9)
    points = {
        "n": int(hi.size),
        "no_low_ground": bool(grid.no_low_ground),
        "qnh_min": _round(lo.min(), 1),
        "qnh_max": _round(hi.max(), 1),
        "swing_max": _round((hi - lo).max(), 1),
        "highest": [_round(x[highest], 3), _round(y[highest], 3), _round(hi[highest], 1)],
        "lowest": [_round(x[lowest], 3), _round(y[lowest], 3), _round(lo[lowest], 1)],
        "dots": [[_round(x[i], 3), _round(y[i], 3), _round(mid[i], 1)] for i in dots],
    }
    one_value = {
        "lower": lower,
        "upper": upper,
        "fits": lower <= upper,
        "gap": max(lower - upper, 0),
        "spread": _round(hi.max() - lo.min(), 1),
    }
    return points, one_value


def _piece_steps(piece: Piece, map_clip: BaseGeometry) -> dict:
    """Steps 3 to 5 for one period: its bands and how they were drawn."""
    drawn = piece.trace or {}
    bands = [_band_step(b) for b in piece.bands]
    return {
        "period": piece.period,
        "start": f"{piece.start}Z",
        "end": f"{piece.end}Z",
        "bands": bands,
        "drawn_from": drawn.get("drawn_from"),
        "isobar_lines": drawn.get("isobar_lines") or [],
        "issued_lines": [
            part
            for line in piece.lines
            if line is not None
            for part in coords(line.intersection(map_clip), tolerance=0.005)
        ],
        "split": _drawings(drawn.get("snaps") or []),
        "strips": STRIP_SPLIT in piece.warnings,
        "high_ground_split": piece.high_ground_split,
        "warnings": list(piece.warnings),
        "worst": max((b["worst"] for b in bands), default=0.0),
    }


def _band_step(issued: IssuedBand) -> dict:
    band = issued.band
    return {
        "value": int(issued.value),
        "accepts": [int(band.lower), int(band.upper)],
        "range": [_round(band.lo, 1), _round(band.hi, 1)],
        "points": int(band.n_cells),
        "worst": _round(issued.max_error if issued.checked_error is None else issued.checked_error),
    }


def _drawings(logs: list[dict]) -> dict | None:
    """The drawings worth showing from each :class:`~areaqnh.trace.SnapLog`, and which log won."""
    if not logs:
        return None
    attempts = [_attempt(log) for log in logs]
    return {"attempts": attempts, "won": next((i for i, a in enumerate(attempts) if a["chosen"]), None)}


def _attempt(log: dict) -> dict:
    """The winner, the runners-up and a few dropped drawings of one log."""
    chosen = log["chosen"] if log["chosen"] is not None and log["chosen"] >= 0 else None
    others = [drawing for i, drawing in enumerate(log["tried"]) if i != chosen]
    held = [d for d in others if d["outcome"] in RANKED and d["score"] is not None]
    dropped, shown = [], {}
    for drawing in others:
        reason = drawing["outcome"]
        if reason not in RANKED and shown.get(reason, 0) < DROPPED_PER_REASON:
            shown[reason] = shown.get(reason, 0) + 1
            dropped.append(drawing)
    return {
        "guide": log["guide"],
        "guide_lines": log["guide_lines"],
        "tried": sum(log["counts"].values()),
        "counts": log["counts"],
        "chosen": None if chosen is None else log["tried"][chosen],
        "runners_up": sorted(held, key=lambda d: d["score"])[:TOP_HELD],
        "dropped": dropped,
    }


def _neighbours(sol: Solution, area_id: str) -> list[dict]:
    """Step 6: the touching bands of other areas over the same time, widest difference first."""
    others = [(q, c) for q in sol.pieces if q.area_id != area_id for c in q.bands]
    touching = []
    for piece in sol.pieces:
        if piece.area_id != area_id:
            continue
        rivals = [(q, c) for q, c in others if q.start < piece.end and piece.start < q.end]
        for band in piece.bands:
            grown = band.polygon.buffer(1e-6, quad_segs=2)
            shapely.prepare(grown)
            for other, other_band in rivals:
                if grown.intersects(other_band.polygon):
                    diff = abs(int(band.value) - int(other_band.value))
                    touching.append({
                        "period": piece.period,
                        "value": int(band.value),
                        "other_area": other.area_id,
                        "other_period": other.period,
                        "other_value": int(other_band.value),
                        "diff": diff,
                        "ok": diff <= MAX_NEIGHBOUR_DIFF_HPA,
                    })
    touching.sort(key=lambda n: (-n["diff"], n["other_area"], n["period"]))
    # Two bands of one value can both touch the same neighbour.
    return list({tuple(n.values()): n for n in touching}.values())
