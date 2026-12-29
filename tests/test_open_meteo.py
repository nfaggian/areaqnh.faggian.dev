from urllib.parse import parse_qs, urlparse

import numpy as np
import pytest

from areaqnh.sources import fetch_open_meteo_field


def _answer(url):
    """What Open-Meteo would answer: MSLP rising eastward and with time, ground at 100 m."""
    query = parse_qs(urlparse(url).query)
    lats = [float(v) for v in query["latitude"][0].split(",")]
    lons = [float(v) for v in query["longitude"][0].split(",")]
    start, end = np.datetime64(query["start_hour"][0]), np.datetime64(query["end_hour"][0])
    times = np.arange(start, end + np.timedelta64(1, "h"), np.timedelta64(1, "h"))
    points = []
    for lat, lon in zip(lats, lons):
        msl = 1010 + 0.5 * (lon - 145) + 0.2 * np.arange(times.size)
        points.append({
            "latitude": lat,
            "longitude": lon,
            "elevation": 100.0,
            "hourly": {
                "time": [str(t)[:16] for t in times],
                "surface_pressure": list(msl * (1 - 2.25577e-5 * 100.0) ** 5.25588),
            },
        })
    return points if len(points) > 1 else points[0]


def test_batches_make_one_grid_and_are_cached(tmp_path):
    urls = []

    def fetch(url):
        urls.append(url)
        return _answer(url)

    def field():
        start = np.datetime64("2026-12-22T10:00")
        return fetch_open_meteo_field(
            (144.0, -38.0, 146.0, -37.0), start, start + np.timedelta64(3, "h"),
            res=0.5, batch=7, cache_dir=tmp_path, fetch=fetch,
        )

    fld = field()
    assert fld.qnh.shape == (4, 3, 5)
    assert len(urls) == 3  # 15 points: 7, 7 and 1
    assert all("models=ecmwf_ifs" in url for url in urls)
    expected = 1010 + 0.5 * (fld.lon - 145) + 0.2 * np.arange(4)[:, None, None]
    np.testing.assert_allclose(fld.qnh, np.broadcast_to(expected, fld.qnh.shape), atol=0.05)
    assert fld.provenance["source"] == "open-meteo"
    again = field()
    assert len(urls) == 3
    assert again.provenance == {**fld.provenance, "source": "cache"}
    np.testing.assert_allclose(again.qnh, fld.qnh)


def test_a_missing_hour_takes_the_value_before_it(tmp_path):
    def fetch(url):
        answer = _answer(url)
        answer[0]["hourly"]["surface_pressure"][2] = None
        return answer

    start = np.datetime64("2026-12-22T10:00")
    fld = fetch_open_meteo_field(
        (144.0, -38.0, 145.0, -37.5), start, start + np.timedelta64(3, "h"), cache_dir=tmp_path, fetch=fetch
    )
    assert fld.qnh[2, 0, 0] == fld.qnh[1, 0, 0]
    assert pytest.approx(0.2, abs=0.05) == fld.qnh[2, 0, 1] - fld.qnh[1, 0, 1]


def test_a_point_with_no_pressure_is_refused(tmp_path):
    """Hours missing one after another can't be filled, and must not reach the solver as nan."""

    def fetch(url):
        answer = _answer(url)
        answer[0]["hourly"]["surface_pressure"] = [None] * 4
        return answer

    start = np.datetime64("2026-12-22T10:00")
    with pytest.raises(ValueError, match="no surface pressure"):
        fetch_open_meteo_field(
            (144.0, -38.0, 145.0, -37.5), start, start + np.timedelta64(3, "h"), cache_dir=tmp_path, fetch=fetch
        )
    assert not list(tmp_path.iterdir())
