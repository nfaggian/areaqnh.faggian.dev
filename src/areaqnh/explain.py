"""How the solver reached each area's forecast, step by step, for the page.

:func:`explain` takes a :class:`~areaqnh.solver.Solution` solved with
:func:`areaqnh.trace.recording` on, and the same field and areas, and lays
out for every area what the solver saw and chose at each stage:

1. **points**: the low-level sample points the accuracy rule holds at,
   with the highest and lowest forecast QNH over the window;
2. **one value**: the whole-hPa values every point accepts, and whether
   one value would do for the whole area;
3. **time splits**: each way of splitting the window in time, its bands
   and score, and the one chosen;
4. **bands**: each issued band, the values its points accept and its
   forecast range;
5. **split lines**: the isobar the solver started from, every straight
   line or circle it tried, and why the winner won;
6. **neighbours**: each touching band of another area and the difference
   against the 5 hPa limit, and what the neighbour rule made it change;
7. **issued**: the values, their worst error and the rule checks.

It only reads: the solution, the field and the record. Nothing here goes
back into the solver, so the forecast is the one the page shows.
"""

from __future__ import annotations

import math

import numpy as np
import shapely

from .bands import MAX_NEIGHBOUR_DIFF_HPA, TOLERANCE_HPA
from .solver import LOW_LEVEL_FT, REFINE, STRIP_SPLIT, Area, Field, Solution, _AreaGrid
from .trace import Trace, coords

MAX_DOTS = 320
"""Sample points sent per area for the map (thinned evenly)."""
TOP_HELD = 5
"""Runners-up shown per split drawing."""
DROPPED_PER_REASON = 3
"""Dropped drawings shown per reason."""


def _r(x: float, d: int = 2) -> float:
    return round(float(x), d)


def _worst(b) -> float:
    """Worst error at the low-level points the rule holds at (the final check's)."""
    return float(b.checked_error) if b.checked_error is not None else float(b.max_error)


def _points(grid: _AreaGrid, start, end, tol: float) -> tuple[dict, dict]:
    hi, lo = grid.hi_lo(start, end)
    cells = grid.cells
    x, y = grid.xx[cells], grid.yy[cells]
    h, low = hi[cells], lo[cells]
    if not h.size:
        return {"n": 0}, {"fits": None}
    mid = (h + low) / 2
    step = max(1, math.ceil(h.size / MAX_DOTS))
    order = np.lexsort((x, y))[::step]
    i_hi, i_lo = int(np.argmax(h)), int(np.argmin(low))
    lower = math.ceil(float(h.max()) - tol - 1e-9)
    upper = math.floor(float(low.min()) + tol + 1e-9)
    points = {
        "n": int(h.size),
        "no_low_ground": bool(grid.no_low_ground),
        "qnh_min": _r(low.min(), 1),
        "qnh_max": _r(h.max(), 1),
        "swing_max": _r((h - low).max(), 1),
        "highest": [_r(x[i_hi], 3), _r(y[i_hi], 3), _r(h[i_hi], 1)],
        "lowest": [_r(x[i_lo], 3), _r(y[i_lo], 3), _r(low[i_lo], 1)],
        "dots": [[_r(x[i], 3), _r(y[i], 3), _r(mid[i], 1)] for i in order],
    }
    one = {
        "lower": int(lower),
        "upper": int(upper),
        "fits": bool(lower <= upper),
        "gap": int(max(lower - upper, 0)),
        "spread": _r(h.max() - low.min(), 1),
    }
    return points, one


def _snap_summary(snaps: list[dict]) -> dict | None:
    """The drawings worth showing: the winner, runners-up and a few dropped ones."""
    if not snaps:
        return None
    out = []
    for s in snaps:
        tried = s["tried"]
        chosen = s["chosen"]
        # Runners-up held every rule checked so far, but scored no lower
        # than the best: a drawing that can't win isn't checked to the end.
        ranked = ("held", "scored no better")
        held = sorted(
            (i for i, t in enumerate(tried) if t["outcome"] in ranked and i != chosen and t["score"] is not None),
            key=lambda i: tried[i]["score"],
        )[:TOP_HELD]
        dropped, per = [], {}
        for i, t in enumerate(tried):
            if t["outcome"] in ranked or i == chosen:
                continue
            if per.get(t["outcome"], 0) < DROPPED_PER_REASON:
                per[t["outcome"]] = per.get(t["outcome"], 0) + 1
                dropped.append(i)
        out.append({
            "guide": s["guide"],
            "guide_lines": s["guide_lines"],
            "tried": sum(s["counts"].values()),
            "counts": s["counts"],
            "chosen": tried[chosen] if chosen is not None and chosen >= 0 else None,
            "runners_up": [tried[i] for i in held],
            "dropped": [tried[i] for i in dropped],
        })
    return {"attempts": out, "won": next((i for i, a in enumerate(out) if a["chosen"]), None)}


def _neighbours(sol: Solution, aid: str, max_diff: int, grown_cache: dict | None = None) -> list[dict]:
    mine = [p for p in sol.pieces if p.area_id == aid and p.bands]
    others = [p for p in sol.pieces if p.area_id != aid and p.bands]
    out = []
    for p in mine:
        for b in p.bands:
            if b.polygon.is_empty:
                continue
            bb = b.polygon.bounds
            grown = None
            for q in others:
                if not (q.start < p.end and p.start < q.end):
                    continue
                for c in q.bands:
                    if c.polygon.is_empty:
                        continue
                    cb = c.polygon.bounds
                    if cb[0] > bb[2] + 2e-6 or cb[2] < bb[0] - 2e-6 or cb[1] > bb[3] + 2e-6 or cb[3] < bb[1] - 2e-6:
                        continue
                    if grown is None:
                        if grown_cache is not None and id(b.polygon) in grown_cache:
                            grown = grown_cache[id(b.polygon)]
                        else:
                            grown = b.polygon.buffer(1e-6, quad_segs=2)
                            shapely.prepare(grown)
                            if grown_cache is not None:
                                grown_cache[id(b.polygon)] = grown
                    if not shapely.intersects(grown, c.polygon):
                        continue
                    diff = abs(int(b.value) - int(c.value))
                    out.append({
                        "period": p.period,
                        "value": int(b.value),
                        "other_area": q.area_id,
                        "other_period": q.period,
                        "other_value": int(c.value),
                        "diff": diff,
                        "ok": diff <= max_diff,
                    })
    seen, uniq = set(), []
    for n in sorted(out, key=lambda n: (-n["diff"], n["other_area"], n["period"])):
        k = tuple(sorted(n.items()))
        if k not in seen:
            seen.add(k)
            uniq.append(n)
    return uniq


def explain(
    sol: Solution,
    fld: Field,
    areas: list[Area],
    record: Trace | None,
    tol: float = TOLERANCE_HPA,
    max_diff: int = MAX_NEIGHBOUR_DIFF_HPA,
    low_level_ft: float = LOW_LEVEL_FT,
    refine_factor: int = REFINE,
) -> dict:
    """Every area's steps, keyed by area id (see the module docstring)."""
    record = record or Trace()
    start, end = sol.window_start, sol.window_end
    out = {}
    grown_cache: dict = {}
    conflict_areas = {c.split()[1] for c in sol.conflicts if c.startswith("area ")}
    for area in areas:
        grid = _AreaGrid(fld, area, low_level_ft, refine_factor)
        clip = area.polygon.buffer(0.02, quad_segs=2)
        points, one = _points(grid, start, end, tol)
        info = record.areas.get(area.id, {})
        pieces = []
        for p in (q for q in sol.pieces if q.area_id == area.id):
            tr = p.trace or {}
            pieces.append({
                "period": p.period,
                "start": str(p.start) + "Z",
                "end": str(p.end) + "Z",
                "bands": [
                    {
                        "value": int(b.value),
                        "accepts": [int(b.band.lower), int(b.band.upper)],
                        "range": [_r(b.band.lo, 1), _r(b.band.hi, 1)],
                        "points": int(b.band.n_cells),
                        "worst": _r(_worst(b), 2),
                    }
                    for b in p.bands
                ],
                "drawn_from": tr.get("drawn_from"),
                "isobar_lines": tr.get("isobar_lines") or [],
                "issued_lines": [
                    c for ln in p.lines if ln is not None
                    for c in coords(ln.intersection(clip), tolerance=0.005)
                ],
                "split": _snap_summary(tr.get("snaps") or []),
                "strips": STRIP_SPLIT in p.warnings,
                "high_ground_split": bool(p.high_ground_split),
                "warnings": list(p.warnings),
                "worst": _r(max((_worst(b) for b in p.bands), default=0.0), 2),
            })
        issued = [pc for pc in pieces if pc["bands"]]
        worst = max((pc["worst"] for pc in issued), default=0.0)
        neighbours = _neighbours(sol, area.id, max_diff, grown_cache)
        out[area.id] = {
            "area": area.id,
            "tolerance": tol,
            "max_diff": max_diff,
            "points": points,
            "one_value": one,
            "time_splits": info.get("time_splits"),
            "tighten": info.get("tighten", 0.0),
            "split_high": info.get("split_high", False),
            "pieces": pieces,
            "neighbours": neighbours,
            "events": [e for e in record.events if e["area"] == area.id],
            "checks": {
                "accuracy": bool(points.get("no_low_ground") or worst <= tol + 1e-6),
                "neighbours": all(n["ok"] for n in neighbours),
                "issued": bool(pieces) and all(pc["bands"] for pc in pieces),
                "flagged": area.id in conflict_areas,
                "worst": worst,
            },
        }
    return out


__all__ = ["explain"]
