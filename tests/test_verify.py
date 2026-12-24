import json
import math

import numpy as np
from shapely.geometry import Polygon, box, mapping

from areaqnh.verify import Observation, load_observations, verify, verify_files


def _feature(area, value, geom, start="2026-12-22T01:00Z", end="2026-12-22T04:00Z"):
    return {
        "type": "Feature",
        "geometry": mapping(geom),
        "properties": {"area_id": area, "start": start, "end": end, "period": "01/04", "value": value},
    }


def test_scores_low_stations_inside_an_area_and_its_period():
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


def test_files_with_an_unknown_height_and_a_station_on_a_shared_boundary(tmp_path):
    observations = tmp_path / "obs.csv"
    observations.write_text(
        "station,time,lon,lat,elev_ft,qnh\n"
        "YMML,2026-12-22T02:00Z,1.0,0.5,100,1013.0\n"
        "NOHT,2026-12-22T02:00Z,0.5,0.5,,1010.0\n"
    )
    assert math.isnan(load_observations(observations)[1].elev_ft)
    bowtie = Polygon([(0, 0), (1, 1), (1, 0), (0, 1)])  # invalid, so it has to be repaired
    features = [
        _feature("1", 1014, box(0, 0, 1, 1)),
        _feature("2", 1020, box(1, 0, 2, 1)),
        _feature("3", 1000, bowtie, start="2026-12-22T05:00Z", end="2026-12-22T08:00Z"),
    ]
    solution = tmp_path / "sol.geojson"
    solution.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    report = verify_files(solution, observations).to_dict()
    assert report["overall"]["n"] == 1 and report["no_height_obs"] == 1
    # A pilot on the boundary could be given either value: the worse one is scored.
    assert report["overall"]["worst_hpa"] == 7.0
    assert [miss["issued"] for miss in report["misses"]] == [1020]
    # Area 3 is issued for a later time, so only 1 and 2 clash.
    assert report["neighbour_violations"] == ["area 1 01/04 (1014) touches area 2 01/04 (1020)"]


def test_nothing_to_score():
    assert verify({"features": [_feature("1", 1015, box(0, 0, 1, 1))]}, []).to_dict()["overall"] == {"n": 0}
