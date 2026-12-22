import numpy as np
from shapely.geometry import box, mapping

from areaqnh.verify import Observation, verify


def _feature(area, value, geom, start="2026-12-22T01:00Z", end="2026-12-22T04:00Z"):
    return {
        "type": "Feature",
        "geometry": mapping(geom),
        "properties": {"area_id": area, "start": start, "end": end, "period": "01/04", "value": value},
    }


def test_hits_misses_and_neighbours():
    sol = {
        "type": "FeatureCollection",
        "features": [
            _feature("1", 1015, box(0, 0, 1, 1)),
            _feature("2", 1021, box(1, 0, 2, 1)),
        ],
    }
    t = np.datetime64("2026-12-22T02:00")
    obs = [
        Observation(t, 0.5, 0.5, 100, 1013.0, "A"),   # error +2, hit
        Observation(t, 1.5, 0.5, 100, 1027.0, "B"),   # error -6, miss
        Observation(t, 1.5, 0.5, 2000, 1000.0, "C"),  # above 1,000 ft, ignored
        Observation(t, 5.0, 5.0, 100, 1000.0, "D"),   # outside every area
        Observation(np.datetime64("2026-12-22T06:00"), 0.5, 0.5, 100, 1000.0, "E"),  # outside period
    ]
    r = verify(sol, obs).to_dict()
    assert r["overall"]["n"] == 2
    assert r["overall"]["hit_rate"] == 0.5
    assert r["unmatched_low_level_obs"] == 2
    assert r["misses"][0]["station"] == "B"
    assert len(r["neighbour_violations"]) == 1


def test_station_with_no_height_is_counted_not_scored():
    sol = {"type": "FeatureCollection", "features": [_feature("1", 1015, box(0, 0, 1, 1))]}
    t = np.datetime64("2026-12-22T02:00")
    obs = [
        Observation(t, 0.5, 0.5, 100, 1013.0, "A"),
        Observation(t, 0.5, 0.5, float("nan"), 1030.0, "NOHEIGHT"),  # would be a miss
    ]
    r = verify(sol, obs).to_dict()
    assert r["overall"]["n"] == 1
    assert r["no_height_obs"] == 1
    assert r["misses"] == []
