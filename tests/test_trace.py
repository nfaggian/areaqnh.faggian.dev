"""The solver view's record: on or off, the forecast is the same.

The record (``areaqnh.trace``) and the steps built from it
(``areaqnh.explain``) feed the page's solver view. These tests check that
writing the record changes nothing the solver issues, and that the steps
agree with the forecast. The same checks run on every hard case in
``tests/test_hard_cases.py``.
"""

import json

import numpy as np

from areaqnh import synthetic, trace, web, zones
from areaqnh.explain import explain
from areaqnh.solver import solve


def _same(a, b):
    assert a.messages() == b.messages()
    assert json.dumps(a.to_geojson(), sort_keys=True) == json.dumps(b.to_geojson(), sort_keys=True)
    assert a.conflicts == b.conflicts
    assert [p.warnings for p in a.pieces] == [p.warnings for p in b.pieces]


def test_tracing_is_off_unless_asked():
    assert trace.active() is None
    with trace.recording() as t:
        assert trace.active() is t
    assert trace.active() is None


def test_record_leaves_the_forecast_unchanged():
    fld, areas = synthetic.field("front"), synthetic.areas()
    start = synthetic.DAY + np.timedelta64(1, "h")
    gaz = zones.load_points()
    plain = solve(fld, areas, start, points=gaz)
    assert all(p.trace is None for p in plain.pieces)
    with trace.recording() as t:
        traced = solve(fld, areas, start, points=gaz)
    _same(plain, traced)
    assert set(t.areas) == {a.id for a in areas}


def test_steps_agree_with_the_forecast():
    fld, areas = synthetic.field("front"), synthetic.areas()
    start = synthetic.DAY + np.timedelta64(1, "h")
    gaz = zones.load_points()
    with trace.recording() as t:
        sol = solve(fld, areas, start, points=gaz)
    steps = explain(sol, fld, areas, t)
    check_steps(sol, steps)


def check_steps(sol, steps, tol=5.0):
    """What the solver view shows is what was issued (used by the hard cases too)."""
    for p in sol.pieces:
        a = steps[p.area_id]
        shown = [q for q in a["pieces"] if q["period"] == p.period]
        assert len(shown) == 1
        q = shown[0]
        assert [b["value"] for b in q["bands"]] == [b.value for b in p.bands]
        for b in q["bands"]:
            lo, up = b["accepts"]
            assert b["worst"] <= tol + 1e-6 or a["points"].get("no_low_ground") or a["checks"]["flagged"]
        if q["split"] and q["split"]["won"] is not None:
            won = q["split"]["attempts"][q["split"]["won"]]["chosen"]
            assert won["outcome"] == "held"
            assert sorted(won["text"]) == sorted(p.part_texts.values())
        elif len(p.bands) > 1 and not p.high_ground_split:
            assert q["strips"], f"area {p.area_id}: a split with no record of how it was drawn"
    for _aid, a in steps.items():
        one = a["one_value"]
        if one.get("fits"):
            assert one["lower"] <= one["upper"]
        rows = a["time_splits"] or []
        assert sum(r["chosen"] for r in rows) <= 1
        strips = any(q["strips"] for q in a["pieces"])
        if rows and any(r["chosen"] for r in rows) and not a["split_high"] and not strips:
            chosen = next(r for r in rows if r["chosen"])
            assert chosen["periods"] == [q["period"] for q in a["pieces"]]
        assert a["checks"]["neighbours"] == all(n["ok"] for n in a["neighbours"])


def test_page_gets_the_steps_for_every_area():
    out = web.run({"scenario": "front"})
    assert set(out["solver"]) == {a.id for a in synthetic.areas()}
    a = next(v for v in out["solver"].values() if len(v["pieces"][0]["bands"]) > 1)
    assert a["points"]["n"] > 0 and a["points"]["dots"]
    assert a["time_splits"] and any(r["chosen"] for r in a["time_splits"])
    split = a["pieces"][0]["split"]
    assert split and split["attempts"][split["won"]]["chosen"]["lines"]
    json.dumps(out["solver"])  # it all goes to the page as JSON
