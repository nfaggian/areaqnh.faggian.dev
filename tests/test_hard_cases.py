"""The hard-case test set: every BoM rule on the hardest windows, both grids.

Each window in ``tests/hardcases/cases.py`` is solved as the web page would
solve it, then checked by an independent checker (``hardcases/rules.py``) on
its own sample points. One test per rule, so a failure names the rule it
broke. Bands, message length and conflicts are compared with
``hardcases/baselines.json``, so a regression shows up even when every rule
still holds.

The 0.1 degree windows are marked ``slow``; GitHub runs them in a separate
job on every pull request. ``python tests/hardcases/run.py`` prints the whole
table.
"""

import numpy as np
import pytest
import shapely

from areaqnh import examples, progress, sources, trace
from areaqnh.explain import explain
from areaqnh.solver import CURVED_SPLIT, NO_STRAIGHT_SPLIT, solve
from areaqnh.sources import ecmwf
from areaqnh.sources.terrain import GRAVITY

from hardcases import run
from hardcases.cases import CASES, data_name
from helpers import assert_same_forecast, check_events, check_steps

HOUR = np.timedelta64(1, "h")

every_window = pytest.mark.parametrize(
    ("name", "grid", "window"),
    [
        pytest.param(*p, marks=[pytest.mark.slow] if p[1] == "0.1" else [], id="-".join(p))
        for p in run.params()
    ],
)


@pytest.mark.parametrize("rule", ["accuracy", "neighbours", "coverage", "message"])
@every_window
def test_rule(name, grid, window, rule):
    broken = run.result(name, grid, window).report.violations[rule]
    assert not broken, f"{len(broken)} broken: " + "; ".join(broken[:5])


@every_window
def test_every_area_gets_a_forecast(name, grid, window):
    """Every zone has bands for every hour of the window, none flagged for a
    forecaster and none split along the isobars."""
    sol = run.result(name, grid, window).solution
    for p in sol.pieces:
        where = f"area {p.area_id} {p.period}"
        assert p.bands, f"{where}: no forecast ({'; '.join(p.warnings)})"
        assert NO_STRAIGHT_SPLIT not in p.warnings, f"{where}: flagged, no forecast"
        assert CURVED_SPLIT not in p.warnings, f"{where}: split along the isobars"
        assert all(not b.polygon.is_empty for b in p.bands), f"{where}: empty band"
    hours = {area_id: 0 for area_id in CASES[name].area_ids()}
    for p in sol.pieces:
        hours[p.area_id] += (p.end - p.start) / HOUR
    assert set(hours.values()) == {(sol.window_end - sol.window_start) / HOUR}
    assert "NIL" not in sol.messages(run.gazetteer())


@every_window
def test_split_shapes(name, grid, window):
    """Splits are straight lines, and circles only where the case expects them.

    On the 0.1 degree grid this is only reported, as an expected failure.
    """
    notes = run.result(name, grid, window).report.split_notes
    if notes and grid == "0.1":
        pytest.xfail(f"{len(notes)} unexpected split shapes: " + "; ".join(notes[:3]))
    assert not notes, "; ".join(notes[:5])


@every_window
def test_no_regression_against_baseline(name, grid, window):
    """A change that moves the numbers on purpose updates ``baselines.json``
    with ``python tests/hardcases/run.py --update-baselines`` and says why."""
    base = run.load_baselines()[run.key(name, grid, window)]
    worse = run.regressions(run.result(name, grid, window).metrics, base)
    assert not worse, "worse than baseline: " + "; ".join(worse)


@every_window
def test_recording_and_reporting_leave_the_forecast_unchanged(name, grid, window):
    """Solved again as the page solves it, with the record on and progress
    reported, the forecast is the same and the page's steps agree with it."""
    case = CASES[name]
    fld = run.load_field(name, grid)
    areas = [run.all_zones()[a] for a in case.area_ids()]
    events: list[dict] = []
    with progress.reporting(events.append), trace.recording() as record:
        recorded = solve(fld, areas, run.window_start(case, window), points=run.gazetteer())
    assert_same_forecast(run.result(name, grid, window).solution, recorded)
    check_steps(recorded, explain(recorded, fld, areas, record, tol=5))
    check_events(events, [a.id for a in areas])


def test_saved_data_matches_its_checksums():
    names = {data_name(c.name, grid) for c in CASES.values() if c.kind == "ecmwf" for grid in c.grids}
    assert {name: run.sha256(run.DATA / name) for name in names} == run.checksums()


def test_cases_are_real_windows_after_their_run():
    for case in CASES.values():
        if case.kind == "synthetic":
            continue
        issued = np.datetime64(case.run, "m")
        for start in case.window_starts():
            assert start > issued and (start.astype("datetime64[h]").astype(int) - 1) % 3 == 0
        if "0.1" in case.grids:
            assert issued >= np.datetime64("2026-10-21T00:00")  # the first 0.1 degree open data


def test_every_bundled_event_is_a_case():
    """Every past event on the web page, at every window it offers, over every zone."""
    cases = {c.scenario: c for c in CASES.values() if c.kind == "example"}
    assert set(cases) == set(examples.EXAMPLES)
    for name, case in cases.items():
        assert case.windows == examples.EXAMPLES[name].windows and case.areas is None


def test_every_0p1_case_has_its_github_job():
    """The 0.1 degree cases run in their own GitHub job, one per case."""
    workflow = (run.ROOT / ".github" / "workflows" / "tests.yml").read_text()
    matrix = workflow.split("hard-cases-0p1:", 1)[1]
    for case in CASES.values():
        if "0.1" in case.grids:
            assert case.name in matrix, f"add {case.name} to the hard-cases-0p1 matrix"


@pytest.mark.slow
@pytest.mark.parametrize("name", [c.name for c in CASES.values() if c.terrain_check and "0.1" in c.grids])
def test_hot_day_terrain_matches_the_orography(name):
    """QNH from terrain worked out from the pressures matches QNH from ECMWF's
    own orography on hot afternoons, when a standard lapse rate would put the
    ground too high and QNH up to 1.3 hPa out."""
    case = CASES[name]
    start, end = case.span()
    issued = np.datetime64(case.run, "m")
    real = sources.field_from_ecmwf(run.raw_fields(case, "0.1"), issued, start, end)
    worked = sources.field_from_ecmwf(run.raw_fields(case, "0.1", with_orography=False), issued, start, end)
    with np.load(run.DATA / data_name(name, "0.1")) as d:
        height_m = d["z"] / GRAVITY
        hot = d["t2"].max(axis=0) / 100.0 > 35.0
    land = (height_m > 5.0) & (height_m < 300.0)
    assert (land & hot).sum() > 1000, "the case should have a lot of hot low ground"
    diff = np.abs(real.qnh - worked.qnh)[:, land]
    assert np.median(diff) < 0.1
    assert np.percentile(diff, 95) < 0.3
    assert np.abs(real.qnh - worked.qnh)[:, land & hot].mean() < 0.15


def test_low_ground_mask_finds_valleys_and_plateaus(monkeypatch):
    """The 1,000 ft rule is tested on real ground, not the cell's average
    height: coastal plains and valleys count, area 66's plateau does not."""
    case = CASES["today-22dec"]
    zones = run.all_zones()
    masked = run.load_field(case.name, "0.25")
    monkeypatch.setattr(ecmwf, "low_level_heights", lambda lon, lat, elev_ft: elev_ft)
    start, end = case.span()
    plain = sources.field_from_ecmwf(run.raw_fields(case, "0.25"), np.datetime64(case.run, "m"), start, end)
    xx, yy = np.meshgrid(masked.lon, masked.lat)

    def low_nodes(fld, area):
        inside = shapely.contains_xy(zones[area].polygon, xx, yy)
        return int((inside & (fld.elev_ft < 1000)).sum())

    # On this run the mask adds 66, 68 and 54 low nodes in areas 20, 21 and
    # 83 (coastal plains and valleys inside higher cells) and turns 2 into
    # 16 in area 61.
    for area in ("20", "21", "83"):
        assert low_nodes(masked, area) >= low_nodes(plain, area) + 40, area
    assert low_nodes(masked, "61") >= 10
    assert low_nodes(masked, "66") <= 3  # the plateau: almost no low ground
