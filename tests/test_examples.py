"""The past events shipped with the package, and the forecasts they get.

The checks hold whatever banding the solver chooses. Each solves only the
zones an event affects most.
"""

import numpy as np
import pytest

from areaqnh import examples, sources, web, zones
from areaqnh.solver import solve, solve_area
from areaqnh.sources.terrain import low_level_heights
from areaqnh.verify import verify


@pytest.fixture(scope="module")
def all_zones():
    return {a.id: a for a in zones.load_zones()}


def test_runs_and_windows_are_ones_a_forecaster_would_have_had():
    for ex in examples.EXAMPLES.values():
        assert np.datetime64(ex.check_run) > np.datetime64(ex.forecast_run)
        # Published before the first window starts.
        assert np.datetime64(ex.forecast_run) + np.timedelta64(8, "h") <= ex.window_starts[0]
        for w in ex.window_starts:
            assert (w.astype("datetime64[h]").astype(int) - 1) % 3 == 0  # 01, 04, 07 ... UTC


@pytest.mark.parametrize("name", examples.NAMES)
def test_saved_data_covers_the_windows_and_the_domain(name):
    ex = examples.EXAMPLES[name]
    fld = examples.field(name)
    assert fld.lon[0] == zones.DOMAIN[0] and fld.lat[-1] == zones.DOMAIN[3]
    assert np.diff(fld.lon).max() == pytest.approx(0.25)
    assert fld.times[0] == ex.window_starts[0]
    assert fld.times[-1] == ex.window_starts[-1] + np.timedelta64(3, "h")
    assert np.all(np.diff(fld.times) == np.timedelta64(60, "m"))
    assert 940 < fld.qnh.min() < fld.qnh.max() < 1050
    assert fld.provenance["source"] == "example"
    obs = examples.check_observations(name)
    assert len(obs) > 1000
    assert all(o.elev_ft <= 1000 for o in obs)  # stored to the nearest foot
    assert {o.time for o in obs} == set(fld.times)


@pytest.mark.parametrize("name", examples.NAMES)
def test_saved_heights_use_real_ground(name):
    """Without the low-ground mask, valleys inside higher cells would go unchecked."""
    fld = examples.field(name)
    np.testing.assert_array_equal(fld.elev_ft, np.round(low_level_heights(fld.lon, fld.lat, fld.elev_ft)))


def test_each_event_is_where_it_should_be():
    def low_at(name):
        fld = examples.field(name)
        k, j, i = np.unravel_index(np.argmin(fld.qnh), fld.qnh.shape)
        return fld.qnh.min(), fld.lon[i], fld.lat[j]

    q, lon, lat = low_at("tc-zelia")  # on the Pilbara coast
    assert q < 980 and 117 < lon < 121 and -22 < lat < -19
    q, lon, lat = low_at("tc-alfred")  # off south-east Queensland
    assert q < 996 and 152 < lon < 157 and -30 < lat < -25
    q, lon, lat = low_at("ecl-july-2025")  # off the NSW coast
    assert q < 988 and 151 < lon < 156 and -36 < lat < -31


@pytest.mark.parametrize("name", examples.NAMES)
def test_event_zones_meet_the_rules(name, all_zones):
    """Every band is within ±5 hPa and within 5 hPa of the next, and an area
    with no value is reported, never silently dropped."""
    ex = examples.EXAMPLES[name]
    fld = examples.field(name)
    areas = [all_zones[a] for a in ex.areas]
    for start in ex.window_starts:
        sol = solve(fld, areas, start)
        for p in sol.pieces:
            if not p.bands:
                assert any(p.area_id in c for c in sol.conflicts)
                continue
            # An area with no ground below 1,000 ft has no points for the
            # ±5 hPa rule to hold at; its value follows its neighbours.
            if not any(w.startswith("no ground below 1,000 ft") for w in p.warnings):
                assert p.max_error <= 5 + 1e-9, (name, p.area_id, p.period)
            for a, b in zip(p.bands, p.bands[1:]):
                assert abs(a.value - b.value) <= 5


@pytest.mark.parametrize(
    ("name", "area", "start"),
    [
        ("tc-zelia", "68", "2025-02-14T04:00"),
        ("tc-zelia", "68", "2025-02-14T07:00"),
        ("tc-alfred", "40", "2025-03-07T07:00"),
        ("ecl-july-2025", "20", "2025-07-01T10:00"),
        ("ecl-july-2025", "21", "2025-07-01T10:00"),
    ],
)
def test_the_hardest_zones_have_a_forecast_on_their_own(name, area, start, all_zones):
    """The cyclone and east coast low zones need several bands (and for
    Zelia a time split), but a valid forecast exists for each."""
    fld = examples.field(name)
    s = np.datetime64(start, "m")
    pieces = solve_area(fld, all_zones[area], s, s + np.timedelta64(3, "h"))
    assert all(p.bands for p in pieces)
    assert max(p.max_error for p in pieces) <= 5 + 1e-9
    assert max(len(p.bands) for p in pieces) >= 3


def test_troughs_need_few_bands(all_zones):
    """Weak troughs are a few hPa deep: half the zones they cross take one value."""
    ex = examples.EXAMPLES["troughs-dec-2025"]
    fld = examples.field(ex.name)
    sol = solve(fld, [all_zones[a] for a in ex.areas], ex.window_starts[0])
    assert sol.ok
    assert sum(len(p.bands) == 1 for p in sol.pieces) >= len(ex.areas) // 2
    assert all(len(p.bands) <= 3 for p in sol.pieces)  # 63's low ground spans 13 hPa


def test_check_run_scores_the_east_coast_low(all_zones):
    ex = examples.EXAMPLES["ecl-july-2025"]
    fld = examples.field(ex.name)
    start = ex.window_starts[0]
    areas = [all_zones[a] for a in ex.areas]
    obs = [o for o in examples.check_observations(ex.name) if start <= o.time <= start + np.timedelta64(3, "h")]
    report = verify(solve(fld, areas, start).to_geojson(), obs).to_dict()
    assert report["overall"]["n"] > 200
    assert report["overall"]["hit_rate"] > 0.9


def test_web_serves_examples():
    out = web.run({"example": "troughs-dec-2025"})
    assert out["source"] == "example"
    assert out["example"]["name"] == "troughs-dec-2025"
    assert out["windows"] == ["2025-12-20T04:00Z", "2025-12-20T07:00Z"]
    assert out["window"] == "2025-12-20T04:00Z"
    assert "Past event, not the live forecast" in out["provenance"]
    assert sources.ECMWF_ATTRIBUTION in out["attribution"]
    assert out["verification"]["overall"]["n"] > 1000
    assert out["synthetic"] is False
    out = web.run({"example": "troughs-dec-2025", "window": "2025-12-20T07:00Z"})
    assert out["messages"].startswith("AREA QNH 07/10")
    with pytest.raises(web.BadRequest):
        web.run({"example": "nope"})
    with pytest.raises(web.BadRequest):
        web.run({"example": "troughs-dec-2025", "window": "2026-12-22T01:00Z"})


def test_catalogue_for_the_page():
    cat = examples.catalogue()
    assert [c["name"] for c in cat] == list(examples.NAMES)
    assert all(c["windows"] and c["title"] and c["summary"] and len(c["focus"]) == 4 for c in cat)
