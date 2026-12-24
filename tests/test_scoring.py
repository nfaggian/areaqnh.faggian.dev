import math

import numpy as np
import pytest
import shapely
from shapely.geometry import MultiPolygon, box

from areaqnh import synthetic, web
from areaqnh.grid import AreaGrid
from areaqnh.scoring import Complexity, ErrorStats, Score, SplitWeights, extra_parts, is_coordinate
from areaqnh.solver import solve, solve_area, window_for
from areaqnh.zones import load_points

from helpers import fewest_bands

WINDOW = synthetic.DAY + np.timedelta64(1, "h")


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


def test_scores_of_two_periods_add_up():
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
    two = MultiPolygon([box(0, 0, 1, 1), box(2, 0, 3, 1), box(4, 0, 4.01, 0.01)])
    assert extra_parts([two, box(0, 0, 1, 1)], min_area=0.01) == 1


def _issued_errors(fld, sol):
    """Issued minus forecast at every low-level node covered by a band, each hour."""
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
    assert sol.ok, sol.conflicts
    err = _issued_errors(fld, sol)
    assert np.abs(err).max() <= 5 + 1e-9
    for p in sol.pieces:
        vals = [b.value for b in p.bands]
        assert all(abs(b - a) <= 5 for a, b in zip(vals, vals[1:]))


def test_default_keeps_the_fewest_bands():
    fld = synthetic.field("front")
    start, end = window_for(WINDOW)
    for area in synthetic.areas():
        grid = AreaGrid(fld, area)
        hi, lo = grid.hi_lo(start, end)
        fewest = fewest_bands(hi[grid.cells], lo[grid.cells])
        pieces = solve_area(fld, area, start, end, points=load_points())
        assert len(pieces) == 1
        # Bands whose final values match merge, so never more than the fewest.
        assert 1 <= len(pieces[0].bands) <= len(fewest)


def test_mean_error_drops_against_midrange_values():
    fld = synthetic.field("front")
    points = load_points()
    midrange = solve(fld, synthetic.areas(), WINDOW, points=points, weights="mae=0,bias=0,value_worst=100")
    scored = solve(fld, synthetic.areas(), WINDOW, points=points)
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
    fld = synthetic.field("front")
    start, end = window_for(WINDOW)
    area = next(a for a in synthetic.areas() if a.id == "41")
    pieces = solve_area(fld, area, start, end, weights="band=50")
    assert len(pieces) > 1 and all(len(p.bands) == 1 for p in pieces)


def test_web_takes_weights():
    with pytest.raises(web.BadRequest, match="split_weights"):
        web.run({"scenario": "calm", "split_weights": {"nope": 1}})
    assert web.run({"scenario": "calm", "split_weights": "mae=2"})["ok"]


def test_split_score_orders_pieces_then_periods_then_error():
    w = SplitWeights()

    def plan(bands_per_period, err):
        return Score([Complexity(n) for n in bands_per_period], ErrorStats(err, 0.0, err, 1)).total(w)

    # With equal error, fewer message pieces win, then fewer periods.
    three_periods = plan([1, 1, 1], 1.0)
    two_periods_four_pieces = plan([1, 3], 1.0)
    two_periods_three_pieces = plan([1, 2], 1.0)
    assert three_periods < two_periods_four_pieces
    assert two_periods_three_pieces < three_periods
    assert plan([2], 1.0) < plan([2], 2.0)
