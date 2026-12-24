"""The hard-case test set: every BoM rule on the hardest windows, both grids.

Each window in ``tests/hardcases/cases.py`` is solved as the web page
would solve it, then checked by an independent checker
(``tests/hardcases/rules.py``) on its own, finer sample points. One test
per rule, so a failure names the rule it broke. The numbers (bands,
message length, splits) are compared with ``tests/hardcases/baselines.json``
so a regression shows up even when every rule still holds.

The 0.1 degree windows are marked ``slow``; GitHub runs them in a separate
job on every pull request. ``python tests/hardcases/run.py`` prints the
whole table.
"""

import numpy as np
import pytest
import shapely

from areaqnh import examples, sources

from hardcases import rules, run
from hardcases.cases import CASES, data_name

RULES = ("accuracy", "neighbours", "coverage", "message")


def _params(per_rule: bool):
    out = []
    for name, grid, window in run.params():
        case = CASES[name]
        marks = [pytest.mark.slow] if grid in case.slow else []
        for rule in RULES if per_rule else (None,):
            m = list(marks)
            reason = case.known.get((grid, window, rule)) if rule else None
            if reason:
                # strict: once the solver is fixed this passes, and the
                # test fails until the known-failure note is removed.
                m.append(pytest.mark.xfail(strict=True, reason=reason))
            label = f"{name}-{grid}-{window}" + (f"-{rule}" if rule else "")
            out.append(pytest.param(name, grid, window, *(rule,) if per_rule else (), marks=m, id=label))
    return out


@pytest.mark.parametrize(("name", "grid", "window", "rule"), _params(per_rule=True))
def test_rule(name, grid, window, rule):
    r = run.result(name, grid, window)
    broken = r.report.violations[rule]
    assert not broken, f"{len(broken)} broken: " + "; ".join(broken[:5])


@pytest.mark.parametrize(("name", "grid", "window"), _params(per_rule=False))
def test_every_area_gets_a_forecast(name, grid, window):
    """No area is left unforecast: every zone, every hour of the window, has
    bands, none flagged for a forecaster and no split along the isobars."""
    from areaqnh.solver import CURVED_SPLIT, NO_STRAIGHT_SPLIT

    sol = run.result(name, grid, window).solution
    for p in sol.pieces:
        assert p.bands, f"area {p.area_id} {p.period}: no forecast ({'; '.join(p.warnings)})"
        assert NO_STRAIGHT_SPLIT not in p.warnings, f"area {p.area_id} {p.period}: flagged, no forecast"
        assert CURVED_SPLIT not in p.warnings, f"area {p.area_id} {p.period}: split along the isobars"
        assert all(not b.polygon.is_empty for b in p.bands), f"area {p.area_id} {p.period}: empty band"
    hours = int((sol.window_end - sol.window_start) / np.timedelta64(1, "h"))
    for aid in CASES[name].area_ids():
        mine = sorted((p for p in sol.pieces if p.area_id == aid), key=lambda p: p.start)
        assert mine, f"area {aid}: no forecast"
        covered = sum(int((p.end - p.start) / np.timedelta64(1, "h")) for p in mine)
        assert mine[0].start == sol.window_start and mine[-1].end == sol.window_end and covered == hours, (
            f"area {aid}: forecast does not cover the window"
        )
    assert "NIL" not in sol.messages(run.gazetteer())


def test_the_forecast_test_covers_every_case():
    """Every case, on each of its grids and windows, is in the test above."""
    covered = {(p.values[0], p.values[1], p.values[2]) for p in _params(per_rule=False)}
    for case in CASES.values():
        for grid in case.grids:
            for window in case.windows:
                assert (case.name, grid, window) in covered
    for case in CASES.values():
        assert not any(rule == "coverage" for _, _, rule in case.known), (
            f"{case.name}: no case may be known to leave an area unforecast"
        )


@pytest.mark.parametrize(("name", "grid", "window"), _params(per_rule=False))
def test_split_shapes(name, grid, window):
    """Splits are straight lines; closed splits only where needed.

    Reported (as an expected failure with the details) while
    ``rules.SPLIT_SHAPES_ENFORCED`` is False.
    """
    r = run.result(name, grid, window)
    notes = r.report.split_notes
    if notes and not rules.SPLIT_SHAPES_ENFORCED:
        pytest.xfail(f"{len(notes)} split(s) not yet straight: " + "; ".join(notes[:3]))
    assert not notes, "; ".join(notes[:5])


@pytest.mark.parametrize(("name", "grid", "window"), _params(per_rule=False))
def test_no_regression_against_baseline(name, grid, window):
    """Bands, message length, conflicts and isobar splits stay near the baseline.

    A change that moves them on purpose updates ``baselines.json`` with
    ``python tests/hardcases/run.py --update-baselines`` and says why.
    """
    base = run.load_baselines().get(run.key(name, grid, window))
    assert base is not None, "no baseline: run tests/hardcases/run.py --update-baselines"
    worse = run.regressions(run.result(name, grid, window).metrics, base)
    assert not worse, "worse than baseline: " + "; ".join(worse)


@pytest.mark.parametrize(("name", "grid", "window"), _params(per_rule=False))
def test_solver_view_leaves_the_forecast_unchanged(name, grid, window):
    """Solved again as the page solves it, with the solver view's record on
    (``areaqnh.trace``) and its progress reported (``areaqnh.progress``), the
    window gives the same forecast, and what the page shows agrees with it."""
    from areaqnh import progress, trace
    from areaqnh.explain import explain
    from areaqnh.solver import solve

    from test_progress import check_events
    from test_trace import _same, check_steps

    case = CASES[name]
    plain = run.result(name, grid, window).solution
    fld = run.load_field(name, grid)
    areas = [run.all_zones()[a] for a in case.area_ids()]
    events: list[dict] = []
    with progress.reporting(events.append), trace.recording() as record:
        traced = solve(fld, areas, run.window_start(case, window), points=run.gazetteer())
    _same(plain, traced)
    check_steps(traced, explain(traced, fld, areas, record))
    check_events(events, [a.id for a in areas])


def test_saved_data_matches_its_checksums():
    sums = run.checksums()
    for case in CASES.values():
        if case.kind != "ecmwf":
            continue
        for grid in case.grids:
            name = data_name(case.name, grid)
            assert name in sums, f"{name} is not in SHA256SUMS"
            assert run.sha256(run.DATA / name) == sums[name], f"{name} has changed"


def test_cases_cover_what_they_should():
    names = set(CASES)
    assert {"tc-zelia", "tc-alfred", "ecl-july-2025", "troughs-dec-2025", "today-22dec"} <= names
    for case in CASES.values():
        assert case.why and case.title and case.windows
        for grid in case.slow:
            assert grid in case.grids
        for grid, window, rule in case.known:
            assert grid in case.grids and window in case.windows and rule in RULES
        if case.kind in ("ecmwf", "example"):
            run_t = np.datetime64(case.run, "m")
            for w in case.window_starts():
                assert w > run_t and (w.astype("datetime64[h]").astype(int) - 1) % 3 == 0
            if any(g == "0.1" for g in case.grids):
                assert run_t >= np.datetime64("2026-10-21T00:00")  # 0.1 degree open data starts


def test_every_bundled_event_is_a_case():
    """Every past event on the web page, at every window it offers, over every zone."""
    cases = {c.scenario: c for c in CASES.values() if c.kind == "example"}
    assert set(cases) == set(examples.EXAMPLES)
    for name, case in cases.items():
        assert case.windows == examples.EXAMPLES[name].windows and case.areas is None


def test_every_slow_case_has_its_github_job():
    """The 0.1 degree cases run in their own GitHub job, one per case."""
    workflow = (run.ROOT / ".github" / "workflows" / "tests.yml").read_text()
    matrix = workflow.split("hard-cases-0p1:", 1)[1]
    for case in CASES.values():
        if case.slow:
            assert case.name in matrix, f"add {case.name} to the hard-cases-0p1 matrix"
    for name, grid, _ in run.params():
        assert grid in CASES[name].slow or grid == "0.25", f"{name} {grid} should be slow"


@pytest.mark.slow
@pytest.mark.parametrize("name", [c.name for c in CASES.values() if c.terrain_check and "0.1" in c.grids])
def test_hot_day_terrain_matches_the_orography(name):
    """QNH from terrain worked out from the pressures matches QNH from ECMWF's
    own orography on hot afternoons. Before the reduction was inverted the
    worked-out ground was too high in heat, putting QNH up to 1.3 hPa out."""
    case = CASES[name]
    start, end = case.span()
    run_t = np.datetime64(case.run, "m")
    real = sources.field_from_ecmwf(run.raw_fields(case, "0.1"), run_t, start, end)
    worked = sources.field_from_ecmwf(run.raw_fields(case, "0.1", with_orography=False), run_t, start, end)
    with np.load(run.DATA / data_name(name, "0.1")) as d:
        height_m = d["z"] / sources.G0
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
    monkeypatch.setattr(sources, "_low_ground", lambda: None)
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
