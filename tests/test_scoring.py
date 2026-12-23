import itertools
import math

import numpy as np
import pytest

from areaqnh import synthetic
from areaqnh.bands import banding_options, best_value, feasible_interval, solve_bands
from areaqnh.scoring import Complexity, ErrorStats, Score, SplitWeights, extra_parts, is_coordinate
from areaqnh.solver import _AreaGrid, solve, solve_area, window_for
from areaqnh.zones import load_points

WINDOW = synthetic.DAY + np.timedelta64(1, "h")


def _brute_force_by_count(samples, tol=5, max_diff=5):
    """Least total mean absolute error for each band count (contiguous in mid order)."""
    hi, lo = samples.max(axis=1), samples.min(axis=1)
    order = np.argsort((hi + lo) / 2, kind="stable")
    samples, hi, lo = samples[order], hi[order], lo[order]
    n = len(hi)
    best = {}
    for k in range(1, n + 1):
        for cuts in itertools.combinations(range(1, n), k - 1):
            bounds = [0, *cuts, n]
            groups = list(zip(bounds, bounds[1:]))
            ranges = [feasible_interval(hi[a:b].max(), lo[a:b].min(), tol) for a, b in groups]
            if any(x > y for x, y in ranges):
                continue
            for vals in itertools.product(*[range(x, y + 1) for x, y in ranges]):
                if any(abs(v2 - v1) > max_diff for v1, v2 in zip(vals, vals[1:])):
                    continue
                cost = sum(
                    np.abs(samples[a:b] - v).mean(axis=1).sum() for (a, b), v in zip(groups, vals)
                )
                if k not in best or cost < best[k] - 1e-9:
                    best[k] = cost
    return best


@pytest.mark.parametrize("seed", range(20))
def test_banding_options_match_brute_force(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 6))
    mid = np.sort(rng.choice(np.arange(9960, 10200, 3), n, replace=False)) / 10
    drift = rng.uniform(-2, 2, n)
    samples = mid[:, None] + drift[:, None] * np.linspace(-0.5, 0.5, 4)[None, :]
    hi, lo = samples.max(axis=1), samples.min(axis=1)
    opts = banding_options(hi, lo, samples, extra=1)
    expected = _brute_force_by_count(samples)
    if not expected:
        assert opts is None
        return
    kmin = min(expected)
    assert min(opts) == kmin == len(solve_bands(hi, lo))
    for k, banding in opts.items():
        assert math.isclose(banding.abs_err, expected[k], abs_tol=1e-6)


def test_banding_options_meet_the_rules_on_random_fields():
    rng = np.random.default_rng(7)
    for _ in range(20):
        mid = rng.uniform(995, 1030, 600)
        samples = mid[:, None] + rng.uniform(-3, 3, 600)[:, None] * np.linspace(-0.5, 0.5, 4)
        hi, lo = samples.max(axis=1), samples.min(axis=1)
        opts = banding_options(hi, lo, samples, extra=1)
        fewest = min(opts)
        assert fewest == len(solve_bands(hi, lo))
        for banding in opts.values():
            bands = banding.bands
            assert sum(b.n_cells for b in bands) == 600
            for a, b in zip(bands, bands[1:]):
                assert abs(b.value - a.value) <= 5
                assert a.m_max <= b.m_min
            for b in bands:
                assert b.lower <= b.value <= b.upper
                assert b.lower <= b.preferred <= b.upper
                assert b.error(b.preferred) <= 5 + 1e-9
        # Fewest bands, least error: never worse than the old worst-case pick.
        old = solve_bands(hi, lo)
        mids = (hi + lo) / 2
        old_err = sum(
            np.abs(samples[(mids >= b.m_min) & (mids <= b.m_max)] - b.value).mean(axis=1).sum()
            for b in old
        )
        assert opts[fewest].abs_err <= old_err + 1e-6


def test_best_value_trades_mean_error_for_room():
    # Most cells sit low, one sits high: least mean error is low, the middle is higher.
    samples = np.array([[1010.0]] * 9 + [[1018.0]])
    lower, upper = feasible_interval(1018.0, 1010.0)
    assert best_value(samples, 1018.0, 1010.0, lower, upper) == 1013
    assert best_value(samples, 1018.0, 1010.0, lower, upper, worst_weight=10) == 1014


def test_split_weights_parse():
    w = SplitWeights.parse("mae=2, unnamed=0.5,max_extra_bands=1")
    assert (w.mae, w.unnamed, w.max_extra_bands, w.band) == (2.0, 0.5, 1, 1.0)
    assert SplitWeights.parse({"period": 3}).period == 3
    assert SplitWeights.parse(None) == SplitWeights()
    with pytest.raises(ValueError):
        SplitWeights.parse("nope=1")
    with pytest.raises(ValueError):
        SplitWeights.parse("mae=-1")
    with pytest.raises(ValueError):
        SplitWeights.parse("mae")


def test_score_adds_up():
    w = SplitWeights()
    one = Score([Complexity(bands=2, corners=3, unnamed=1)], ErrorStats.of(np.array([1.0, -1.0])))
    two = Score([Complexity(bands=1)], ErrorStats.of(np.array([3.0])))
    both = one + two
    assert both.errors.n == 3 and both.errors.worst == 3.0
    expected = w.period + w.band + 3 * w.corner + w.unnamed + w.mae * 5 / 3 + w.bias * 1 + w.worst * 3
    assert math.isclose(both.total(w), expected)


def test_coordinate_labels():
    assert is_coordinate("2730S13115E") and is_coordinate("27S131E")
    assert not is_coordinate("YMML") and not is_coordinate("TIB")


def test_extra_parts_ignores_slivers():
    from shapely.geometry import MultiPolygon, box

    two = MultiPolygon([box(0, 0, 1, 1), box(2, 0, 3, 1), box(4, 0, 4.01, 0.01)])
    assert extra_parts([two, box(0, 0, 1, 1)], min_area=0.01) == 1


def _issued_errors(fld, sol):
    """Issued minus forecast at every low-level node covered by a band, each hour."""
    import shapely

    lon2, lat2 = np.meshgrid(fld.lon, fld.lat)
    low = fld.elev_ft < 1000
    out = []
    for p in sol.pieces:
        idx = np.nonzero((fld.times >= p.start) & (fld.times <= p.end))[0]
        for b in p.bands:
            inside = shapely.contains_xy(b.polygon, lon2, lat2) & low
            for k in idx:
                out.append(b.value - fld.qnh[k][inside])
    return np.concatenate(out)


@pytest.mark.parametrize("scenario", synthetic.SCENARIOS)
def test_scored_solutions_meet_both_rules(scenario):
    fld = synthetic.field(scenario)
    sol = solve(fld, synthetic.areas(), WINDOW, points=load_points())
    from areaqnh.solver import NO_STRAIGHT_SPLIT

    assert all(NO_STRAIGHT_SPLIT in c for c in sol.conflicts), sol.conflicts
    err = _issued_errors(fld, sol)
    assert np.abs(err).max() <= 5 + 1e-9
    for p in sol.pieces:
        vals = [b.value for b in p.bands]
        assert all(abs(b - a) <= 5 for a, b in zip(vals, vals[1:]))


def test_default_keeps_the_fewest_bands():
    fld = synthetic.field("front")
    start, end = window_for(WINDOW)
    for area in synthetic.areas():
        grid = _AreaGrid(fld, area, 1000.0)
        hi, lo = grid.hi_lo(start, end)
        fewest = solve_bands(hi[grid.cells], lo[grid.cells])
        pieces = solve_area(fld, area, start, end, points=load_points())
        assert len(pieces) == 1
        # Bands whose final values match merge, so never more than the fewest.
        assert 1 <= len(pieces[0].bands) <= len(fewest)


def test_mean_error_drops_against_midrange_values():
    fld = synthetic.field("front")
    gaz = load_points()
    midrange = solve(fld, synthetic.areas(), WINDOW, points=gaz, weights="mae=0,bias=0,value_worst=100")
    scored = solve(fld, synthetic.areas(), WINDOW, points=gaz)
    assert np.abs(_issued_errors(fld, scored)).mean() < np.abs(_issued_errors(fld, midrange)).mean()


def test_extra_band_only_when_it_pays():
    fld = synthetic.field("front")
    start, end = window_for(WINDOW)
    area = next(a for a in synthetic.areas() if a.id == "41")
    base = solve_area(fld, area, start, end)
    eager = solve_area(fld, area, start, end, weights="max_extra_bands=1,band=0,corner=0,unnamed=0,mae=5")
    strict = solve_area(fld, area, start, end, weights="max_extra_bands=1,band=50,period=100")
    assert len(strict[0].bands) == len(base[0].bands)
    assert len(eager[0].bands) == len(base[0].bands) + 1


def test_time_split_preferred_when_bands_are_dear():
    # With bands made costly, the same area is issued as single values in time.
    fld = synthetic.field("front")
    start, end = window_for(WINDOW)
    area = next(a for a in synthetic.areas() if a.id == "41")
    pieces = solve_area(fld, area, start, end, weights="band=50")
    assert len(pieces) > 1 and all(len(p.bands) == 1 for p in pieces)


def test_web_and_cli_take_weights(tmp_path):
    from areaqnh import cli, web

    with pytest.raises(web.BadRequest, match="split_weights"):
        web.run({"scenario": "calm", "split_weights": {"nope": 1}})
    assert web.run({"scenario": "calm", "split_weights": "mae=2"})["ok"]
    fld = synthetic.field("calm")
    path = tmp_path / "calm.npz"
    fld.save(path)
    with pytest.raises(SystemExit):
        cli.main(["solve", "--field", str(path), "--window", "2026-12-22T01:00Z", "--weights", "nope=1"])
    assert cli.main(["solve", "--field", str(path), "--window", "2026-12-22T01:00Z", "--weights", "mae=2"]) == 0

