import base64
import io
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from areaqnh import synthetic, web
from areaqnh.cli import _areas_geojson
from areaqnh.verify import Observation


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


def test_upload_request():
    fld = synthetic.field("calm")
    buf = io.BytesIO()
    np.savez_compressed(
        buf, lon=fld.lon, lat=fld.lat, times=fld.times, qnh=fld.qnh, elev_ft=fld.elev_ft
    )
    out = web.run(
        {
            "field_npz_b64": base64.b64encode(buf.getvalue()).decode(),
            "areas_geojson": json.dumps(_areas_geojson(synthetic.areas())),
            "obs_csv": "time,lon,lat,elev_ft,qnh\n2026-12-22T02:00Z,145.0,-36.0,100,1015.0\n",
            "gazetteer_csv": "name,lat,lon\nYAAA,-35,145\n",
        }
    )
    assert out["ok"] and out["source"] == "upload"
    assert out["verification"]["overall"]["n"] == 1


def test_live_windows_follow_the_01_utc_cycle():
    ws = web.live_windows(np.datetime64("2026-12-22T09:38"))
    assert [str(w) for w in ws] == ["2026-12-22T07:00", "2026-12-22T10:00", "2026-12-22T13:00"]
    ws = web.live_windows(np.datetime64("2026-12-22T00:30"))
    assert str(ws[0]) == "2026-12-21T22:00"


def test_live_request_with_fake_feeds(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "LIVE_OBS_CSV", tmp_path / "obs.csv")
    calls = {}

    def fake_field(bbox, start, end, res=0.5):
        calls["bbox"] = bbox
        f = synthetic.field("front")
        # Re-time the synthetic field so it covers the requested window.
        f.times = f.times + (np.datetime64(start, "m") - np.datetime64("2026-12-22T01:00", "m"))
        return f

    def fake_obs(states):
        calls["states"] = states
        w = web.live_windows()[0]
        return [Observation(w + np.timedelta64(30, "m"), 145.0, -36.0, 100.0, 1012.0, "STN")]

    out = web.run({"source": "live", "refresh_obs": True}, fetch_field=fake_field, fetch_obs=fake_obs)
    assert out["source"] == "live"
    assert any("ECMWF" in a for a in out["attribution"])
    assert any("FTP" in a and "Bureau of Meteorology" in a for a in out["attribution"])
    assert "Added 1" in out["obs_note"]
    assert out["verification"]["overall"]["n"] == 1
    west, south, east, north = calls["bbox"]
    assert 110 <= west and east <= 161 and -45 <= south and north <= -9


def test_live_reports_fetch_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(web, "LIVE_OBS_CSV", tmp_path / "obs.csv")

    def broken(*a, **k):
        raise OSError("network down")

    with pytest.raises(web.BadRequest, match="Live forecast unavailable"):
        web.run({"source": "live"}, fetch_field=broken)


@pytest.fixture()
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), web.Handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def test_http_serves_page_and_api(server):
    html = urllib.request.urlopen(server + "/").read().decode()
    assert "Area QNH" in html and "id=\"map\"" in html
    css = urllib.request.urlopen(server + "/app.css").read().decode()
    assert "--accent" in css
    font = urllib.request.urlopen(server + "/geist-latin.woff2")
    assert font.headers["Content-Type"] == "font/woff2"
    req = urllib.request.Request(
        server + "/api/solve",
        data=json.dumps({"scenario": "calm"}).encode(),
        headers={"Content-Type": "application/json"},
    )
    assert json.loads(urllib.request.urlopen(req).read())["ok"]
    bad = urllib.request.Request(
        server + "/api/solve", data=b'{"scenario": "nope"}', headers={"Content-Type": "application/json"}
    )
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(bad)
    assert err.value.code == 400
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(server + "/static/../pyproject.toml")
    assert err.value.code == 404


def _decode(grid, h):
    a = np.frombuffer(base64.b64decode(grid["hours"][h]), np.int8)
    return a.reshape(grid["ny"], grid["nx"])


def test_error_grid_is_issued_minus_forecast():
    out = web.run({"scenario": "front"})
    grid = out["error_grid"]
    assert len(grid["hours"]) == 4
    fld = synthetic.field("front")
    window = np.datetime64("2026-12-22T01:00")
    k = int(np.argmin(np.abs(fld.times - window)))
    a = _decode(grid, 0)
    valid = a > -127
    assert valid.sum() > 1000
    # High ground is marked, not scored.
    assert not valid[fld.elev_ft >= 1000].any()
    assert (a == -127).any() and (a[fld.elev_ft < 1000] != -127).all()
    # Every low point is within the tolerance, and the values match a band.
    err = a[valid] / grid["scale"]
    assert np.abs(err).max() <= 5.0 + 0.5 / grid["scale"]
    j, i = np.argwhere(valid)[len(err) // 2]
    issued = err[len(err) // 2] + fld.qnh[k, j, i]
    assert abs(issued - round(issued)) < 0.05
    import shapely
    from shapely.geometry import shape

    hits = [
        f["properties"]["value"]
        for f in out["solution"]["features"]
        if f["properties"]["start"] == "2026-12-22T01:00Z"
        and shapely.contains_xy(shape(f["geometry"]), fld.lon[i], fld.lat[j])
    ]
    assert hits == [round(issued)]


def test_qnh_grid_is_the_forecast_field_hour_by_hour():
    out = web.run({"example": "tc-alfred"})
    grid = out["qnh_grid"]
    assert len(grid["hours"]) == 4
    from areaqnh import examples

    fld = examples.field("tc-alfred")
    window = np.datetime64(out["window"].rstrip("Z"))
    for h in range(4):
        k = int(np.argmin(np.abs(fld.times - (window + np.timedelta64(h, "h")))))
        a = np.frombuffer(base64.b64decode(grid["hours"][h]), np.uint8).reshape(grid["ny"], grid["nx"])
        assert (a < 255).all()  # the example field has a value everywhere
        qnh = grid["base"] + a * grid["step"]
        assert np.abs(qnh - fld.qnh[k]).max() <= grid["step"] / 2 + 1e-9
    # One scale for the whole window, so colours mean the same at every hour.
    assert grid["min_hpa"] <= fld.qnh[k].min() and grid["max_hpa"] >= fld.qnh[k].max()
    assert grid["step"] < 0.25


def test_qnh_grid_marks_missing_values():
    fld = synthetic.field("calm")
    fld.qnh = fld.qnh.copy()
    fld.qnh[:, 0, 0] = np.nan
    grid = web.qnh_grid(fld, np.datetime64("2026-12-22T01:00"), 3)
    a = np.frombuffer(base64.b64decode(grid["hours"][0]), np.uint8).reshape(grid["ny"], grid["nx"])
    assert a[0, 0] == 255 and (a.ravel()[1:] < 255).all()


def test_live_request_names_the_source_used(monkeypatch, tmp_path):
    monkeypatch.setattr(web, "LIVE_OBS_CSV", tmp_path / "obs.csv")
    fld = synthetic.field("calm")

    def fake_field(bbox, start, end, res=None):
        out = synthetic.field("calm")
        out.times = out.times + (start - np.datetime64("2026-12-22T01:00"))
        out.provenance = {"source": "google", "run": "2026-12-22T00Z",
                          "failed": ["ECMWF's own server: could not connect"]}
        return out

    window = web.live_windows()[0]
    out = web.run({"source": "live", "window": str(window) + "Z"}, fetch_field=fake_field)
    assert "Google Cloud" in out["provenance"] and "could not connect" in out["provenance"]
    assert fld.qnh.shape  # fixture sanity


def test_page_serves_the_base_map(server):
    base = json.loads(urllib.request.urlopen(server + "/basemap.json").read())
    assert "Natural Earth" in base["source"]
    isos = {f["properties"].get("iso") for f in base["countries"]["features"]}
    assert "AUS" in isos and "PNG" in isos
    assert base["states"]["features"]


def test_map_tiles_need_no_api_key(server):
    """The base map tiles come from a keyless source, with MapLibre bundled."""
    app = urllib.request.urlopen(server + "/app.js").read().decode()
    assert "cartocdn" not in app and "apikey" not in app.lower()
    assert "tiles.openfreemap.org/styles/dark" in app and "tiles.openfreemap.org/styles/positron" in app
    for name in ("maplibre-gl.js", "leaflet-maplibre-gl.js", "maplibre-gl.css"):
        r = urllib.request.urlopen(server + "/" + name)
        assert r.status == 200 and len(r.read()) > 1000
    html = urllib.request.urlopen(server + "/").read().decode()
    assert 'id="tiles-msg"' in html
