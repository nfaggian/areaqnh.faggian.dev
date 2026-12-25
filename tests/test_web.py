import base64
import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest
import shapely
from shapely.geometry import shape

from areaqnh import examples, layers, sources, synthetic, web
from areaqnh.live import LiveData, live_windows
from areaqnh.verify import Observation

SYNTHETIC_WINDOW = np.datetime64("2026-12-22T01:00", "m")


def test_scenario_request_returns_everything_the_page_needs():
    out = web.run({"scenario": "front"})
    assert out["ok"]
    assert out["messages"].startswith("AREA QNH 01/04")
    assert out["window"] == "2026-12-22T01:00Z"
    assert "2026-12-22T04:00Z" in out["windows"]
    assert out["solution"]["features"] and out["isobars"]["features"]
    assert all("label_at" in f["properties"] for f in out["solution"]["features"])
    assert out["verification"]["overall"]["n"] > 0
    assert out["observations"]


def test_margin_and_amendment():
    out = web.run({"scenario": "calm", "margin": 1, "amendment": True})
    assert out["tolerance_hpa"] == 4
    assert out["messages"].startswith("AMD AREA QNH")


def test_bad_requests():
    with pytest.raises(web.BadRequest):
        web.run({"scenario": "nope"})
    with pytest.raises(web.BadRequest):
        web.run({})
    with pytest.raises(web.BadRequest):
        web.run({"scenario": "calm", "margin": 6})


def test_live_windows_follow_the_01_utc_cycle():
    ws = live_windows(np.datetime64("2026-12-22T09:38"))
    assert [str(w) for w in ws] == ["2026-12-22T07:00", "2026-12-22T10:00", "2026-12-22T13:00"]
    ws = live_windows(np.datetime64("2026-12-22T00:30"))
    assert str(ws[0]) == "2026-12-21T22:00"


@pytest.fixture()
def feed(monkeypatch):
    """Live forecasts answered by a made-up field for whichever window is asked."""
    asked = {}

    def fetch_field(bbox, start, end, grid, **_options):
        asked.update(bbox=bbox, grid=grid)
        fld = synthetic.field("front")
        fld.times = fld.times + (start - SYNTHETIC_WINDOW)
        fld.provenance = {
            "source": "google", "run": "2026-12-22T00Z", "grid": grid,
            "failed": ["ECMWF's own server: could not connect"],
        }
        return fld

    monkeypatch.setattr(sources, "fetch_ecmwf_field", fetch_field)
    return asked


def _station(window):
    return Observation(window + np.timedelta64(30, "m"), 145.0, -36.0, 100.0, 1012.0, "STN")


def test_live_request_names_its_sources(feed):
    out = web.run({"source": "live"}, LiveData("0.1"))
    assert out["source"] == "live" and out["synthetic"] is False
    assert out["verification"] is None and out["observations"] == []
    assert out["provenance"] == (
        "ECMWF run 2026-12-22T00Z (0.1° grid), from ECMWF's copy on Google Cloud. "
        "Skipped: ECMWF's own server: could not connect."
    )
    assert sources.ECMWF_ATTRIBUTION in out["attribution"] and sources.BOM_ATTRIBUTION in out["attribution"]
    west, south, east, north = feed["bbox"]
    assert 110 <= west and east <= 161 and -45 <= south and north <= -9


def test_a_solve_never_waits_for_observations(server, feed, monkeypatch):
    fetching, answer = threading.Event(), threading.Event()

    def slow(_states):
        fetching.set()
        assert answer.wait(60)
        return [_station(window)], ["IDT60920: timed out"]

    monkeypatch.setattr(sources, "fetch_bom_observations", slow)
    notes = []
    asking = threading.Thread(target=lambda: notes.append(_ask(server, "observations", {})["note"]))
    asking.start()
    assert fetching.wait(10)
    out = _ask(server, "solve", {"source": "live"})  # answered while the download hangs
    window = np.datetime64(out["window"].rstrip("Z"), "m")
    assert out["ok"] and out["verification"] is None and not notes
    answer.set()
    asking.join(10)
    assert notes == ["Added 1 new BoM observations to the local cache. Missing: IDT60920: timed out."]

    # Scoring that answer again gives what a new solve would.
    score = _ask(server, "verify", {"window": out["window"], "solution": out["solution"]})
    assert score["verification"]["overall"]["n"] == 1
    assert [o["station"] for o in score["observations"]] == ["STN"]
    again = _ask(server, "solve", {"source": "live", "window": out["window"]})
    assert score == {key: again[key] for key in score}


def test_the_observations_server_can_be_out_of_reach(server, monkeypatch):
    def unreachable(_states):
        raise RuntimeError("could not fetch BoM observations")

    monkeypatch.setattr(sources, "fetch_bom_observations", unreachable)
    assert _ask(server, "observations", {}) == {"note": "Could not reach the BoM observations server."}


@pytest.mark.parametrize("req", [{}, {"window": "2026-12-22T01:00Z"}, {"window": "x", "solution": {"features": []}}])
def test_only_a_solution_can_be_verified(req):
    data = LiveData()
    data.observations.path.write_text("station,time,lon,lat,elev_ft,qnh\nSTN,2026-12-22T01:00Z,145,-36,100,1012\n")
    with pytest.raises(web.BadRequest, match="not a solution"):
        web.check_again(req, data)


def test_live_request_reports_a_bad_row_in_the_cache(feed):
    data = LiveData()
    data.observations.path.write_text("station,time,lon,lat,elev_ft,qnh\nSTN,2026-12-22T01:00Z,x,-36,100,1012\n")
    with pytest.raises(web.BadRequest, match="observations CSV: bad row .*could not convert string to float: 'x'"):
        web.run({"source": "live"}, data)


def test_live_reports_fetch_failure(monkeypatch):
    def broken(*_args, **_kwargs):
        raise OSError("network down")

    monkeypatch.setattr(sources, "fetch_ecmwf_field", broken)
    with pytest.raises(web.BadRequest, match="Live forecast unavailable: network down"):
        web.run({"source": "live"})


@pytest.fixture()
def url(server):
    host, port = server.server_address
    return f"http://{host}:{port}"


def _ask(server, what, req):
    host, port = server.server_address
    body = json.dumps(req).encode()
    with urllib.request.urlopen(urllib.request.Request(f"http://{host}:{port}/api/{what}", data=body)) as res:
        return json.loads(res.read())


def _post(url, body):
    req = urllib.request.Request(url + "/api/solve", data=body, headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req)


def test_http_serves_page_and_api(url):
    html = urllib.request.urlopen(url + "/").read().decode()
    assert "Area QNH" in html and 'id="map"' in html
    css = urllib.request.urlopen(url + "/app.css").read().decode()
    assert "--accent" in css
    font = urllib.request.urlopen(url + "/geist-latin.woff2")
    assert font.headers["Content-Type"] == "font/woff2"
    assert json.loads(_post(url, b'{"scenario": "calm"}').read())["ok"]


@pytest.mark.parametrize("body", [b'{"scenario": "nope"}', b"not JSON"])
def test_http_refuses_a_bad_request(url, body):
    with pytest.raises(urllib.error.HTTPError) as err:
        _post(url, body)
    assert err.value.code == 400


@pytest.mark.parametrize("path", ["/static/../pyproject.toml", "/..", "/.hidden", "/missing.js"])
def test_http_serves_nothing_outside_the_static_folder(url, path):
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(url + path)
    assert err.value.code == 404


def _decode(grid, hour, dtype):
    return np.frombuffer(base64.b64decode(grid["hours"][hour]), dtype).reshape(grid["ny"], grid["nx"])


def _time_index(fld, when):
    return int(np.argmin(np.abs(fld.times - when)))


def test_error_grid_is_issued_minus_forecast():
    out = web.run({"scenario": "front"})
    grid = out["error_grid"]
    assert len(grid["hours"]) == 4
    fld = synthetic.field("front")
    codes = _decode(grid, 0, np.int8)
    scored = codes > layers.ERROR_HIGH_GROUND
    high = fld.elev_ft >= 1000
    assert scored.sum() > 1000 and not scored[high].any()
    assert (codes == layers.ERROR_HIGH_GROUND).any() and (codes[~high] != layers.ERROR_HIGH_GROUND).all()
    errors = codes / grid["scale"]
    assert np.abs(errors[scored]).max() <= 5.0 + 0.5 / grid["scale"]
    # At one point in the middle, error plus forecast is the value of the band there.
    j, i = np.argwhere(scored)[scored.sum() // 2]
    issued = errors[j, i] + fld.qnh[_time_index(fld, SYNTHETIC_WINDOW), j, i]
    assert abs(issued - round(issued)) < 0.05
    covering = [
        f["properties"]["value"]
        for f in out["solution"]["features"]
        if f["properties"]["start"] == "2026-12-22T01:00Z"
        and shapely.contains_xy(shape(f["geometry"]), fld.lon[i], fld.lat[j])
    ]
    assert covering == [round(issued)]


def test_qnh_grid_is_the_forecast_field_hour_by_hour():
    out = web.run({"example": "tc-alfred"})
    grid = out["qnh_grid"]
    fld = examples.field("tc-alfred")
    window = np.datetime64(out["window"].rstrip("Z"))
    assert len(grid["hours"]) == 4
    for hour in range(4):
        forecast = fld.qnh[_time_index(fld, window + np.timedelta64(hour, "h"))]
        codes = _decode(grid, hour, np.uint8)
        assert (codes < layers.QNH_NO_VALUE).all()
        # One base and step for the whole window: a colour means the same at every hour.
        assert np.abs(grid["base"] + codes * grid["step"] - forecast).max() <= grid["step"] / 2 + 1e-9
        assert grid["min_hpa"] <= forecast.min() + 0.005 and grid["max_hpa"] >= forecast.max() - 0.005
    assert grid["step"] < 0.25


def test_qnh_grid_marks_missing_values():
    fld = synthetic.field("calm")
    fld.qnh[:, 0, 0] = np.nan
    codes = _decode(layers.qnh_grid(fld, SYNTHETIC_WINDOW, 3), 0, np.uint8)
    assert codes[0, 0] == layers.QNH_NO_VALUE and (codes.ravel()[1:] < layers.QNH_NO_VALUE).all()


def test_page_serves_the_base_map(url):
    base = json.loads(urllib.request.urlopen(url + "/basemap.json").read())
    assert "Natural Earth" in base["source"]
    countries = {f["properties"].get("iso") for f in base["countries"]["features"]}
    assert "AUS" in countries and "PNG" in countries
    assert base["states"]["features"]


def test_map_tiles_need_no_api_key(url):
    app = urllib.request.urlopen(url + "/app.js").read().decode()
    assert "apikey" not in app.lower()
    assert "tiles.openfreemap.org/styles/dark" in app and "tiles.openfreemap.org/styles/positron" in app
    for name in ("maplibre-gl.js", "leaflet-maplibre-gl.js", "maplibre-gl.css"):
        assert len(urllib.request.urlopen(f"{url}/{name}").read()) > 1000
    html = urllib.request.urlopen(url + "/").read().decode()
    assert 'id="tiles-msg"' in html
