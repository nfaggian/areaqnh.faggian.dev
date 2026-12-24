import dataclasses

import numpy as np
from shapely.geometry import Polygon, box

from areaqnh import synthetic, trace
from areaqnh.bands import Band
from areaqnh.explain import DROPPED_PER_REASON, MAX_DOTS, TOP_HELD, _drawings, _neighbours, explain
from areaqnh.solver import STRIP_SPLIT, Area, IssuedBand, Piece, Solution, solve

WINDOW = synthetic.DAY + np.timedelta64(1, "h")
WINDOW_END = WINDOW + np.timedelta64(3, "h")


def _steps(fld, area, tol=5.0):
    """What is shown for an area with nothing issued."""
    return explain(Solution(WINDOW, WINDOW_END, []), fld, [area], trace.Trace(), tol=tol)[area.id]


def _area(area_id):
    return next(a for a in synthetic.areas() if a.id == area_id)


def test_points_are_thinned_and_the_gap_is_named_when_no_value_fits():
    steps = _steps(synthetic.field("front"), _area("41"), tol=0.5)
    assert steps["points"]["n"] > MAX_DOTS >= len(steps["points"]["dots"])
    one = steps["one_value"]
    assert one["fits"] is False and one["gap"] == one["lower"] - one["upper"] > 0
    assert steps["checks"]["issued"] is False


def test_points_without_low_ground_or_without_a_forecast():
    fld = synthetic.field("front")
    plateau = dataclasses.replace(fld, elev_ft=np.full_like(fld.elev_ft, 5000.0))
    points = _steps(plateau, _area("41"))["points"]
    assert points["no_low_ground"] is True and points["n"] > 0
    outside = _steps(fld, Area("OUT", box(0.0, 0.0, 1.0, 1.0)))
    assert outside["points"] == {"n": 0} and outside["one_value"] == {"fits": None}


def test_drawings_show_the_winner_the_best_runners_up_and_a_few_dropped():
    def drawing(outcome, score=None):
        return {"outcome": outcome, "score": score}

    beaten = [drawing("scored no better", 20.0 - i) for i in range(TOP_HELD + 3)]
    off = [drawing("accuracy or neighbour rule") for _ in range(6)]
    unwritten = [drawing("message could not describe it") for _ in range(5)]
    winner = drawing("held", 3.0)
    first = {"guide": "isobars", "guide_lines": [], "counts": {"accuracy or neighbour rule": 6}, "chosen": None}
    second = {"guide": "middle", "guide_lines": [], "counts": {"held": 1, "scored no better": 8}, "chosen": 8}
    shown = _drawings([{**first, "tried": off}, {**second, "tried": [*beaten, winner, *off, *unwritten]}])
    assert shown["won"] == 1
    lost, won = shown["attempts"]
    assert lost["chosen"] is None and lost["tried"] == 6
    assert won["chosen"] is winner and won["tried"] == 9
    assert [d["score"] for d in won["runners_up"]] == sorted(d["score"] for d in beaten)[:TOP_HELD]
    assert len(won["dropped"]) == 2 * DROPPED_PER_REASON
    assert _drawings([]) is None


def test_neighbours_are_touching_bands_over_the_same_time():
    t0, t1, t2, t3 = (WINDOW + np.timedelta64(h, "h") for h in range(4))

    def band(value, polygon):
        return IssuedBand(value, Band(value, value, value, value, *[float(value)] * 4, 10), polygon)

    solution = Solution(t0, t3, [
        Piece("A", t0, t2, [band(1010, box(0, 0, 1, 1)), band(1010, Polygon())], []),
        Piece("TOUCHES", t1, t3, [band(1018, box(1, 0, 2, 1))], []),
        Piece("LATER", t2, t3, [band(1025, box(1, 0, 2, 1))], []),
        Piece("FAR", t0, t2, [band(1012, box(5, 5, 6, 6))], []),
    ])
    (touching,) = _neighbours(solution, "A")
    assert touching["other_area"] == "TOUCHES"
    assert touching["diff"] == 8 and touching["ok"] is False


def test_checks_follow_what_was_issued():
    fld, areas = synthetic.field("calm"), synthetic.areas()
    sol = solve(fld, areas, WINDOW)
    record = trace.Trace()
    for steps in explain(sol, fld, areas, record, tol=5).values():
        checks = steps["checks"]
        assert checks["accuracy"] and checks["neighbours"] and checks["issued"] and not checks["flagged"]

    first = dataclasses.replace(sol.pieces[0], bands=[], warnings=[STRIP_SPLIT])
    record.event(first.area_id, "note", "an event")
    flagged = Solution(
        sol.window_start,
        sol.window_end,
        [first, *sol.pieces[1:]],
        conflicts=[f"area {first.area_id} {first.period}: a clash"],
    )
    steps = explain(flagged, fld, areas, record, tol=5)[first.area_id]
    assert steps["checks"]["flagged"] is True and steps["checks"]["issued"] is False
    assert steps["pieces"][0]["strips"] is True
    assert steps["events"] == [{"area": first.area_id, "kind": "note", "text": "an event"}]
