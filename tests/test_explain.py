"""Unit tests for areaqnh.explain (points, snap summaries, neighbours, and full explain)."""

from __future__ import annotations

import dataclasses

import numpy as np
from shapely.geometry import Polygon, box

from areaqnh import synthetic, trace
from areaqnh.bands import Band
from areaqnh.explain import DROPPED_PER_REASON, MAX_DOTS, TOP_HELD, _neighbours, _points, _snap_summary, explain
from areaqnh.solver import STRIP_SPLIT, Area, IssuedBand, Piece, Solution, _AreaGrid, solve

WINDOW = synthetic.DAY + np.timedelta64(1, "h")


def test_points_handles_empty_thinning_and_infeasible_single_value():
    fld = synthetic.field("front")
    start, end = WINDOW, WINDOW + np.timedelta64(3, "h")

    # Area outside the field -> zero cells -> empty points summary.
    outside = Area("OUT", box(0.0, 0.0, 1.0, 1.0))
    grid_empty = _AreaGrid(fld, outside, 1000.0)
    pts, one = _points(grid_empty, start, end, 5.0)
    assert pts == {"n": 0}
    assert one == {"fits": None}

    # Area with many low-level cells -> thinned to <= MAX_DOTS + 1 and positive gap on steep gradient.
    area = next(a for a in synthetic.areas() if a.id == "41")
    grid = _AreaGrid(fld, area, 1000.0, refine_factor=4)
    pts, one = _points(grid, start, end, 0.5)
    assert pts["n"] > MAX_DOTS
    assert len(pts["dots"]) <= MAX_DOTS + 1
    assert one["fits"] is False and one["gap"] > 0

    # High-elevation plateau -> no_low_ground=True still returns points.
    high_fld = dataclasses.replace(fld, elev_ft=np.full_like(fld.elev_ft, 5000.0))
    grid_high = _AreaGrid(high_fld, area, 1000.0)
    pts_h, _ = _points(grid_high, start, end, 5.0)
    assert pts_h["no_low_ground"] is True and pts_h["n"] > 0


def test_snap_summary_ranks_runners_up_and_caps_dropped():
    assert _snap_summary([]) is None

    tried = [
        {"outcome": "held", "score": 3.0, "text": ["A"]},
        *[{"outcome": "scored no better", "score": 4.0 + i, "text": [f"R{i}"]} for i in range(TOP_HELD + 3)],
        *[{"outcome": "accuracy or neighbour rule", "score": None, "text": [f"D{i}"]} for i in range(6)],
        *[{"outcome": "message could not describe it", "score": None, "text": [f"M{i}"]} for i in range(5)],
    ]
    snaps = [
        {
            "guide": "isobars",
            "guide_lines": [],
            "counts": {"held": 1, "scored no better": TOP_HELD + 3, "accuracy or neighbour rule": 6},
            "chosen": None,
            "tried": tried[1:],
        },
        {
            "guide": "margin",
            "guide_lines": [],
            "counts": {"held": 1, "scored no better": TOP_HELD + 3, "accuracy or neighbour rule": 6},
            "chosen": 0,
            "tried": tried,
        },
    ]
    summary = _snap_summary(snaps)
    assert summary["won"] == 1
    first, second = summary["attempts"]
    assert first["chosen"] is None
    assert second["chosen"]["text"] == ["A"]
    assert len(second["runners_up"]) == TOP_HELD
    assert [r["score"] for r in second["runners_up"]] == sorted(r["score"] for r in second["runners_up"])
    assert len(second["dropped"]) == 2 * DROPPED_PER_REASON


def test_neighbours_filters_time_empty_distance_and_deduplicates():
    t0 = WINDOW
    t1 = WINDOW + np.timedelta64(1, "h")
    t2 = WINDOW + np.timedelta64(2, "h")
    t3 = WINDOW + np.timedelta64(3, "h")

    def _band(v, poly):
        return IssuedBand(v, Band(v, v, v, float(v), float(v), float(v), float(v), 10), poly)

    p1 = Piece("A", t0, t2, [_band(1010, box(0, 0, 1, 1)), _band(1010, Polygon())], [])
    p2 = Piece("B", t1, t3, [_band(1018, box(1, 0, 2, 1))], [])  # overlaps in time & touches -> diff 8 (violation)
    p3 = Piece("C", t2, t3, [_band(1025, box(1, 0, 2, 1))], [])  # does NOT overlap [t0, t2)
    p4 = Piece("D", t0, t2, [_band(1012, box(5, 5, 6, 6))], [])  # far away
    sol = Solution(t0, t3, [p1, p2, p3, p4], [])

    cache: dict = {}
    nb = _neighbours(sol, "A", max_diff=5, grown_cache=cache)
    assert len(nb) == 1
    assert nb[0]["other_area"] == "B"
    assert nb[0]["diff"] == 8 and nb[0]["ok"] is False
    assert cache  # grown polygon was cached and reused
    assert _neighbours(sol, "A", max_diff=5, grown_cache=cache) == nb


def test_explain_without_record_and_with_conflicts_and_strip_warnings():
    fld, areas = synthetic.field("calm"), synthetic.areas()
    sol = solve(fld, areas, WINDOW)

    # Calling explain with record=None still produces complete per-area output.
    res = explain(sol, fld, areas, record=None)
    assert set(res) == {a.id for a in areas}
    for aid, info in res.items():
        assert info["area"] == aid
        assert info["checks"]["accuracy"] is True
        assert info["checks"]["neighbours"] is True
        assert info["checks"]["issued"] is True
        assert info["checks"]["flagged"] is False

    # Flagged conflict + empty-band unissued piece + strip warning flags.
    p0 = dataclasses.replace(sol.pieces[0], bands=[], warnings=[STRIP_SPLIT])
    flagged_sol = Solution(
        sol.window_start,
        sol.window_end,
        [p0, *sol.pieces[1:]],
        conflicts=[f"area {p0.area_id} {p0.period}: test conflict"],
    )
    with trace.recording() as rec:
        rec.events.append({"area": p0.area_id, "kind": "note", "text": "demo event"})
    res2 = explain(flagged_sol, fld, areas, rec)
    a0 = res2[p0.area_id]
    assert a0["checks"]["flagged"] is True
    assert a0["checks"]["issued"] is False
    assert a0["pieces"][0]["strips"] is True
    assert a0["events"] == [{"area": p0.area_id, "kind": "note", "text": "demo event"}]
