"""The solver's record and the Solver tab's steps: on or off, the forecast is the same."""

import json

import numpy as np

from areaqnh import synthetic, trace, web, zones
from areaqnh.explain import explain
from areaqnh.solver import solve

from helpers import assert_same_forecast, check_steps


def test_recording_is_off_unless_asked():
    assert trace.active() is None
    with trace.recording() as record:
        assert trace.active() is record
    assert trace.active() is None


def test_steps_agree_with_a_forecast_the_record_left_unchanged():
    fld, areas = synthetic.field("front"), synthetic.areas()
    start = synthetic.DAY + np.timedelta64(1, "h")
    points = zones.load_points()
    plain = solve(fld, areas, start, points=points)
    assert all(p.trace is None for p in plain.pieces)
    with trace.recording() as record:
        recorded = solve(fld, areas, start, points=points)
    assert_same_forecast(plain, recorded)
    assert set(record.areas) == {a.id for a in areas}
    check_steps(recorded, explain(recorded, fld, areas, record, tol=5))


def test_page_gets_the_steps_for_every_area():
    steps = web.run({"scenario": "front"})["solver"]
    assert set(steps) == {a.id for a in synthetic.areas()}
    area = next(a for a in steps.values() if len(a["pieces"][0]["bands"]) > 1)
    assert area["points"]["n"] > 0 and area["points"]["dots"]
    assert any(row["chosen"] for row in area["time_splits"])
    split = area["pieces"][0]["split"]
    assert split["attempts"][split["won"]]["chosen"]["lines"]
    json.dumps(steps)
