import os

import numpy as np
import pytest

from areaqnh import sources
from areaqnh.synthetic import areas

BOM_XML = b"""<?xml version="1.0"?>
<product>
 <observations>
  <station wmo-id="94866" bom-id="086282" stn-name="MELBOURNE AIRPORT" stn-height="113.40"
           type="AWS" lat="-37.6655" lon="144.8321" description="Melbourne Airport">
   <period index="0" time-utc="2026-12-22T09:30:00+00:00" time-local="2026-12-22T20:30:00+11:00">
    <level index="0" type="surface">
     <element units="Celsius" type="air_temperature">18.4</element>
     <element units="hPa" type="pres">1012.3</element>
     <element units="hPa" type="msl_pres">1012.3</element>
     <element units="hPa" type="qnh_pres">1012.6</element>
    </level>
   </period>
  </station>
  <station wmo-id="95936" stn-name="NO QNH" stn-height="5" lat="-37.8" lon="144.9" description="No QNH">
   <period index="0" time-utc="2026-12-22T09:30:00+00:00">
    <level index="0" type="surface"><element units="hPa" type="msl_pres">1012.0</element></level>
   </period>
  </station>
 </observations>
</product>"""


def test_qnh_formula_recovers_isa_sea_level():
    assert sources.qnh_from_station_pressure(1013.25, 0) == pytest.approx(1013.25)
    # ISA pressure at 1,000 m is 898.75 hPa.
    assert sources.qnh_from_station_pressure(898.75, 1000) == pytest.approx(1013.25, abs=0.05)


def test_parse_bom_observations_reads_qnh_only():
    obs = sources.parse_bom_observations(BOM_XML)
    assert len(obs) == 1
    o = obs[0]
    assert o.qnh == 1012.6
    assert o.time == np.datetime64("2026-12-22T09:30")
    assert o.elev_ft == pytest.approx(113.4 * 3.28084)
    assert o.station.startswith("94866")


def test_append_observations_dedupes(tmp_path):
    obs = sources.parse_bom_observations(BOM_XML)
    path = tmp_path / "obs.csv"
    assert sources.append_observations(path, obs) == 1
    assert sources.append_observations(path, obs) == 0
    assert path.read_text().count("\n") == 2


def test_fetch_bom_observations_uses_state_products():
    seen = []

    def fake(url):
        seen.append(url)
        return BOM_XML

    obs = sources.fetch_bom_observations(["vic", "NSW", "ACT"], fetch=fake)
    assert sorted(seen) == [
        "ftp://ftp.bom.gov.au/anon/gen/fwo/IDN60920.xml",
        "ftp://ftp.bom.gov.au/anon/gen/fwo/IDV60920.xml",
    ]
    assert len(obs) == 2


def _fake_open_meteo(urls):
    from urllib.parse import parse_qs, urlparse

    def fetch(url):
        urls.append(url)
        q = parse_qs(urlparse(url).query)
        lats = [float(v) for v in q["latitude"][0].split(",")]
        lons = [float(v) for v in q["longitude"][0].split(",")]
        start = np.datetime64(q["start_hour"][0])
        end = np.datetime64(q["end_hour"][0])
        times = np.arange(start, end + np.timedelta64(1, "h"), np.timedelta64(1, "h"))
        out = []
        for la, lo in zip(lats, lons):
            elev = 100.0 if lo > 147 else 0.0
            msl = 1010 + 0.5 * (lo - 145) + 0.2 * np.arange(times.size)
            sp = msl * (1 - 2.25577e-5 * elev) ** 5.25588
            out.append(
                {
                    "latitude": la,
                    "longitude": lo,
                    "elevation": elev,
                    "hourly": {
                        "time": [str(t)[:16] for t in times],
                        "surface_pressure": list(map(float, sp)),
                        "pressure_msl": list(map(float, msl)),
                    },
                }
            )
        return out if len(out) > 1 else out[0]

    return fetch


def test_fetch_open_meteo_field_assembles_grid(tmp_path):
    urls = []
    start = np.datetime64("2026-12-22T10:00")
    fld = sources.fetch_open_meteo_field(
        (144.0, -38.0, 146.0, -37.0), start, start + np.timedelta64(3, "h"),
        res=0.5, batch=4, cache_dir=tmp_path, fetch=_fake_open_meteo(urls),
    )
    assert fld.qnh.shape == (4, 3, 5)
    assert len(urls) == 4  # 15 points in batches of 4
    assert all("models=ecmwf_ifs" in u for u in urls)
    # QNH recovered from surface pressure matches the MSLP used to build it.
    assert fld.qnh[0, 0, 0] == pytest.approx(1010 + 0.5 * (144 - 145), abs=0.05)
    # Cached: a second call makes no requests.
    again = sources.fetch_open_meteo_field(
        (144.0, -38.0, 146.0, -37.0), start, start + np.timedelta64(3, "h"),
        res=0.5, batch=4, cache_dir=tmp_path, fetch=_fake_open_meteo(urls),
    )
    assert len(urls) == 4
    np.testing.assert_allclose(again.qnh, fld.qnh)


def test_bbox_is_clipped_to_australia():
    west, south, east, north = sources.bbox_of(areas())
    assert 110 <= west < east <= 161 and -45 <= south < north <= -9
    from shapely.geometry import box

    from areaqnh.solver import Area

    with pytest.raises(ValueError):
        sources.bbox_of([Area("X", box(0, 0, 1, 1))])


def _write_grib(path, run, steps, bbox=(140.0, -40.0, 142.0, -38.0)):
    """Small 0.25° GRIB2 file with msl, sp and 2t at the given steps."""
    eccodes = pytest.importorskip("eccodes")
    west, south, east, north = bbox
    ni = int(round((east - west) / 0.25)) + 1
    nj = int(round((north - south) / 0.25)) + 1
    lon = west + 0.25 * np.arange(ni)
    lat = north - 0.25 * np.arange(nj)  # scanned north to south, like ECMWF
    xx, yy = np.meshgrid(lon, lat)
    elev = np.where(xx > 141, 500.0, 0.0)  # metres
    with open(path, "wb") as fh:
        for step in steps:
            t2 = 290.0 + 0 * xx
            msl = 101000.0 + 100.0 * (xx - 140) + 30.0 * step  # Pa
            # Surface pressure consistent with the hypsometric equation.
            tbar = t2 + 0.5 * 0.0065 * elev
            sp = msl * np.exp(-9.80665 * elev / (287.05 * tbar))
            for name, vals in (("msl", msl), ("sp", sp), ("2t", t2)):
                gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
                eccodes.codes_set(gid, "Ni", ni)
                eccodes.codes_set(gid, "Nj", nj)
                eccodes.codes_set(gid, "latitudeOfFirstGridPointInDegrees", north)
                eccodes.codes_set(gid, "latitudeOfLastGridPointInDegrees", south)
                eccodes.codes_set(gid, "longitudeOfFirstGridPointInDegrees", west)
                eccodes.codes_set(gid, "longitudeOfLastGridPointInDegrees", east)
                eccodes.codes_set(gid, "iDirectionIncrementInDegrees", 0.25)
                eccodes.codes_set(gid, "jDirectionIncrementInDegrees", 0.25)
                eccodes.codes_set(gid, "dataDate", int(str(run)[:10].replace("-", "")))
                eccodes.codes_set(gid, "dataTime", int(str(run)[11:13]) * 100)
                eccodes.codes_set(gid, "shortName", name)
                eccodes.codes_set(gid, "stepUnits", "h")
                eccodes.codes_set(gid, "endStep", step)
                eccodes.codes_set_values(gid, vals.ravel())
                eccodes.codes_write(gid, fh)
                eccodes.codes_release(gid)


def _ecmwf_msl(sp, z, t_star):
    """Scalar forward copy of the IFS reduction to mean sea level."""
    gamma = 0.0065
    t0 = t_star + gamma * z
    if t_star < 255.0:
        t_star = 0.5 * (t_star + 255.0)
    if t0 > 290.5:
        if t_star > 290.5:
            gamma = 0.0
            t_star = 0.5 * (290.5 + t_star)
        else:
            gamma = (290.5 - t_star) / z
    x = gamma * z / t_star
    return sp * np.exp(9.80665 * z / (287.05 * t_star) * (1 - x / 2 + x**2 / 3))


@pytest.mark.parametrize("z", [0.0, 100.0, 200.0, 300.0, 600.0])
def test_terrain_from_pressures_inverts_the_ecmwf_reduction(z):
    for t in range(270, 316):
        sp = 1013.25 * np.exp(-z / 8400.0)
        msl = _ecmwf_msl(sp, z, float(t))
        got = sources.terrain_from_pressures(sp, msl, float(t))
        assert abs(float(got) - z) < 0.5, (z, t, got)


def test_terrain_from_pressures_is_vectorised_and_zero_at_sea_level():
    z = np.array([[0.0, 300.0], [1200.0, 2500.0]])
    t2 = np.array([[300.0, 310.0], [288.0, 250.0]])
    sp = np.full((2, 2), 900.0)
    msl = np.vectorize(_ecmwf_msl)(sp, z, t2)
    np.testing.assert_allclose(sources.terrain_from_pressures(sp, msl, t2), z, atol=0.5)
    assert abs(float(sources.terrain_from_pressures(1011.0, 1011.0, 305.0))) < 1e-6


def test_hot_weather_no_longer_biases_qnh_high():
    # A plain standard-lapse inversion puts 300 m terrain at 310 K about
    # 11 m too high, which is about 1.3 hPa of QNH.
    sp, z, t = 975.0, 300.0, 310.0
    msl = _ecmwf_msl(sp, z, t)
    naive = 287.05 * (t + 0.5 * 0.0065 * z) / 9.80665 * np.log(msl / sp)
    assert naive - z > 9.0
    got = float(sources.terrain_from_pressures(sp, msl, t))
    qnh_err = sources.qnh_from_station_pressure(sp, got) - sources.qnh_from_station_pressure(sp, z)
    assert abs(qnh_err) < 0.05


def test_station_without_height_is_not_called_sea_level(tmp_path):
    xml = BOM_XML.replace(b'stn-height="113.40"', b"")
    obs = sources.parse_bom_observations(xml)
    assert len(obs) == 1 and np.isnan(obs[0].elev_ft)
    # The CSV keeps "unknown" through a round trip.
    from areaqnh.verify import load_observations

    path = tmp_path / "obs.csv"
    assert sources.append_observations(path, obs) == 1
    back = load_observations(path)
    assert len(back) == 1 and np.isnan(back[0].elev_ft)
    assert back[0].qnh == 1012.6


def test_run_selection_uses_runs_before_the_window():
    runs = sources.ecmwf_run_and_steps(
        np.datetime64("2026-12-22T10:00"), np.datetime64("2026-12-22T13:00"),
        now=np.datetime64("2026-12-22T09:40"),
    )
    run, steps = runs[0]
    assert str(run) == "2026-12-22T00"
    assert steps == [9, 12, 15]
    assert str(runs[1][0]) == "2026-12-21T18" and runs[1][1] == [15, 18, 21]


class _FakeClient:
    def __init__(self, run, fail_first=False):
        self.run = run
        self.fail_first = fail_first
        self.requests = []

    def retrieve(self, target, step, date, time, **kw):
        self.requests.append(dict(step=step, date=date, time=time, **kw))
        if self.fail_first and len(self.requests) == 1:
            raise RuntimeError("404 not yet published")
        run = np.datetime64(f"{date[:4]}-{date[4:6]}-{date[6:]}T{time:02d}:00")
        _write_grib(target, run, step)


def test_fetch_ecmwf_field_interpolates_hourly(tmp_path, monkeypatch):
    pytest.importorskip("eccodes")
    # This test checks the model terrain; the real-ground correction of the
    # low-level heights is tested on its own below.
    monkeypatch.setattr(sources, "_low_ground", lambda: None)
    client = _FakeClient(None, fail_first=True)
    start = np.datetime64("2026-12-22T10:00")
    fld = sources.fetch_ecmwf_field(
        (140.0, -40.0, 142.0, -38.0), start, start + np.timedelta64(3, "h"),
        cache_dir=tmp_path, client=client, now=np.datetime64("2026-12-22T09:40"),
    )
    # First (newest) run failed, so the solver fell back to the previous one.
    assert client.requests[0]["time"] == 0 and client.requests[1]["time"] == 18
    assert client.requests[1]["param"] == ["msl", "sp", "2t"]
    assert [str(t) for t in fld.times] == [
        "2026-12-22T10:00", "2026-12-22T11:00", "2026-12-22T12:00", "2026-12-22T13:00"
    ]
    assert fld.lat[0] < fld.lat[-1]  # ascending
    # Low ground: QNH equals the MSLP we wrote, interpolated in time.
    # Run 18Z, so 10Z is step 16: between steps 15 and 18.
    expect = (101000 + 30 * 16) / 100
    assert fld.qnh[0, 0, 0] == pytest.approx(expect, abs=0.05)
    # Terrain recovered from the pressures.
    assert fld.elev_ft[0, -1] == pytest.approx(500 * 3.28084, rel=0.01)
    assert fld.elev_ft[0, 0] == pytest.approx(0, abs=5)


def test_fetch_ecmwf_stops_when_the_server_is_unreachable(tmp_path):
    class Down:
        calls = 0

        def retrieve(self, **kw):
            Down.calls += 1
            raise ConnectionError("proxy refused")

    with pytest.raises(RuntimeError, match="could not reach ECMWF"):
        sources.fetch_ecmwf_field(
            (140.0, -40.0, 142.0, -38.0), np.datetime64("2026-12-22T10:00"),
            np.datetime64("2026-12-22T13:00"), cache_dir=tmp_path, client=Down(),
            now=np.datetime64("2026-12-22T09:40"), source="ecmwf",
        )
    assert Down.calls == 1


def test_fetch_ecmwf_falls_back_to_the_next_source(tmp_path):
    pytest.importorskip("eccodes")

    class Down:
        def retrieve(self, **kw):
            raise ConnectionError("proxy refused")

    class Throttled:
        calls = 0

        def retrieve(self, **kw):
            Throttled.calls += 1
            raise RuntimeError("503 Server Error: Service Unavailable (SlowDown)")

    good = _FakeClient(None)
    clients = {"ecmwf": Down(), "google": Throttled(), "aws": good}
    start = np.datetime64("2026-12-22T10:00")
    fld = sources.fetch_ecmwf_field(
        (140.0, -40.0, 142.0, -38.0), start, start + np.timedelta64(3, "h"),
        cache_dir=tmp_path, make_client=clients.__getitem__,
        now=np.datetime64("2026-12-22T09:40"),
    )
    assert fld.provenance["source"] == "aws"
    assert fld.provenance["run"] == "2026-12-22T00Z"
    assert len(fld.provenance["failed"]) == 2
    assert Throttled.calls == 1  # a throttled source isn't hammered for older runs
    # The next call is served from the cache, with no network at all.
    again = sources.fetch_ecmwf_field(
        (140.0, -40.0, 142.0, -38.0), start, start + np.timedelta64(3, "h"),
        cache_dir=tmp_path, make_client=lambda name: Down(),
        now=np.datetime64("2026-12-22T09:40"),
    )
    assert again.provenance["source"] == "cache"


def test_fetch_ecmwf_reports_every_source_failing(tmp_path):
    class Down:
        def retrieve(self, **kw):
            raise ConnectionError("proxy refused")

    with pytest.raises(RuntimeError, match="any source") as err:
        sources.fetch_ecmwf_field(
            (140.0, -40.0, 142.0, -38.0), np.datetime64("2026-12-22T10:00"),
            np.datetime64("2026-12-22T13:00"), cache_dir=tmp_path,
            make_client=lambda name: Down(), now=np.datetime64("2026-12-22T09:40"),
        )
    for name in ("Google", "Amazon", "Azure"):
        assert name in str(err.value)


def test_bom_observations_keep_the_states_that_answer():
    def fetch(url):
        if "IDW" in url:
            raise OSError("timed out")
        return b"<product><observations></observations></product>"

    obs = sources.fetch_bom_observations(["VIC", "WA"], fetch=fetch)
    assert obs == [] and len(obs.failed) == 1 and "IDW60920" in obs.failed[0]
    with pytest.raises(RuntimeError, match="could not fetch BoM"):
        sources.fetch_bom_observations(["WA"], fetch=fetch)


def test_low_level_heights_use_real_low_ground():
    from areaqnh.sources import low_level_heights

    # A 0.02 degree mask over 0-1E, 0-1N with low ground only in the
    # south-west corner (a valley the model cell average hides).
    mlon = np.round(np.arange(0.01, 1.0, 0.02), 4)
    mlat = np.round(np.arange(0.01, 1.0, 0.02), 4)
    low = np.zeros((mlat.size, mlon.size), bool)
    low[:5, :5] = True
    lon = np.array([0.25, 0.75])
    lat = np.array([0.25, 0.75])
    model = np.array([[1500.0, 1500.0], [800.0, 2000.0]])
    out = low_level_heights(lon, lat, model, mask=(mlon, mlat, low))
    assert out[0, 0] < 1000  # valley found inside a high cell
    assert out[0, 1] >= 1000
    assert out[1, 0] >= 1000  # model said low, real ground is not
    assert out[1, 1] == 2000
    # Outside the mask the model height stands.
    far = low_level_heights(np.array([5.25, 5.75]), np.array([5.25, 5.75]), model, mask=(mlon, mlat, low))
    assert np.array_equal(far, model)


def test_bundled_low_ground_mask_loads():
    from areaqnh.sources import _low_ground

    mlon, mlat, low = _low_ground()
    assert low.shape == (mlat.size, mlon.size)
    # Sea off Sydney is low; the Australian Alps near Kosciuszko are not.
    def at(lo, la):
        return low[np.abs(mlat - la).argmin(), np.abs(mlon - lo).argmin()]
    assert at(152.0, -34.0)
    assert not at(148.26, -36.45)


def _write_grib_0p1(path, run, steps, params, bbox=(140.0, -40.0, 141.0, -39.0), orog_m=None):
    """Small 0.1° GRIB2 file; ``z`` (surface geopotential) when asked for."""
    eccodes = pytest.importorskip("eccodes")
    west, south, east, north = bbox
    ni = int(round((east - west) / 0.1)) + 1
    nj = int(round((north - south) / 0.1)) + 1
    lon = west + 0.1 * np.arange(ni)
    lat = north - 0.1 * np.arange(nj)
    xx, _ = np.meshgrid(lon, lat)
    elev = np.where(xx > 140.5, 300.0, 0.0)
    steps = steps if isinstance(steps, list) else [steps]
    params = params if isinstance(params, list) else [params]
    with open(path, "wb") as fh:
        for step in steps:
            t2 = 290.0 + 0 * xx
            msl = 101000.0 + 30.0 * step + 0 * xx
            tbar = t2 + 0.5 * 0.0065 * elev
            sp = msl * np.exp(-9.80665 * elev / (287.05 * tbar))
            # Deliberately not the terrain the pressures imply: the test
            # can then tell the model orography was used.
            z = 9.80665 * (orog_m if orog_m is not None else elev + 50.0)
            vals = {"msl": msl, "sp": sp, "2t": t2, "z": z + 0 * xx}
            for name in params:
                gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
                for key, v in (
                    ("Ni", ni), ("Nj", nj),
                    ("latitudeOfFirstGridPointInDegrees", north),
                    ("latitudeOfLastGridPointInDegrees", south),
                    ("longitudeOfFirstGridPointInDegrees", west),
                    ("longitudeOfLastGridPointInDegrees", east),
                    ("iDirectionIncrementInDegrees", 0.1),
                    ("jDirectionIncrementInDegrees", 0.1),
                    ("dataDate", int(str(run)[:10].replace("-", ""))),
                    ("dataTime", int(str(run)[11:13]) * 100),
                    ("shortName", name), ("stepUnits", "h"), ("endStep", step),
                ):
                    eccodes.codes_set(gid, key, v)
                eccodes.codes_set_values(gid, vals[name].ravel())
                eccodes.codes_write(gid, fh)
                eccodes.codes_release(gid)


class _FakeClient0p1:
    def __init__(self):
        self.requests = []

    def retrieve(self, target, step, date, time, param, **kw):
        self.requests.append(dict(step=step, date=date, time=time, param=param, **kw))
        if kw.get("resol") != "0p1":
            raise RuntimeError("404 no such file")
        run = np.datetime64(f"{date[:4]}-{date[4:6]}-{date[6:]}T{time:02d}:00")
        _write_grib_0p1(target, run, step, param)


def test_fetch_ecmwf_0p1_uses_the_model_orography(tmp_path, monkeypatch):
    pytest.importorskip("eccodes")
    monkeypatch.setattr(sources, "_low_ground", lambda: None)
    client = _FakeClient0p1()
    start = np.datetime64("2026-12-22T10:00")
    fld = sources.fetch_ecmwf_field(
        (140.0, -40.0, 141.0, -39.0), start, start + np.timedelta64(3, "h"),
        cache_dir=tmp_path, client=client, now=np.datetime64("2026-12-22T11:40"), grid="0.1",
    )
    assert fld.provenance["grid"] == "0.1"
    assert np.allclose(np.diff(fld.lon), 0.1) and np.allclose(np.diff(fld.lat), 0.1)
    # Surface files only, and the orography from step 0 of the same run.
    first = client.requests[0]
    assert first["resol"] == "0p1" and first["levtype"] == "sfc"
    assert first["param"] == ["msl", "sp", "2t"]
    z = client.requests[1]
    assert z["param"] == "z" and z["step"] == 0 and z["time"] == first["time"]
    # Heights are the orography (terrain + 50 m), not the 300 m the
    # pressures alone would give.
    assert fld.elev_ft[0, -1] == pytest.approx(350 * 3.28084, rel=1e-3)
    assert fld.elev_ft[0, 0] == pytest.approx(50 * 3.28084, rel=1e-3)
    # Cached under its own name; the next call needs no network.
    assert any("0p1" in p.name for p in tmp_path.iterdir())
    again = sources.fetch_ecmwf_field(
        (140.0, -40.0, 141.0, -39.0), start, start + np.timedelta64(3, "h"),
        cache_dir=tmp_path, client=object(), now=np.datetime64("2026-12-22T11:40"), grid="0.1",
    )
    assert again.provenance["source"] == "cache" and again.provenance["grid"] == "0.1"
    np.testing.assert_allclose(again.elev_ft, fld.elev_ft)


def test_fetch_ecmwf_0p1_falls_back_to_0p25(tmp_path, monkeypatch):
    pytest.importorskip("eccodes")
    monkeypatch.setattr(sources, "_low_ground", lambda: None)

    class Only0p25(_FakeClient):
        def retrieve(self, target, step, date, time, **kw):
            if kw.get("resol") == "0p1":
                raise RuntimeError("503 Server Error: Service Unavailable")
            return super().retrieve(target, step, date, time, **kw)

    start = np.datetime64("2026-12-22T10:00")
    fld = sources.fetch_ecmwf_field(
        (140.0, -40.0, 142.0, -38.0), start, start + np.timedelta64(3, "h"),
        cache_dir=tmp_path, make_client=lambda name: Only0p25(None),
        now=np.datetime64("2026-12-22T11:40"), grid="0.1",
    )
    assert fld.provenance["grid"] == "0.25"
    assert fld.provenance["failed"][0].startswith("0.1° grid:")
    assert np.allclose(np.diff(fld.lon), 0.25)


def test_run_selection_waits_longer_for_0p1():
    # 0.1 degree files come about two hours after the 0.25 degree ones.
    start, end = np.datetime64("2026-12-22T10:00"), np.datetime64("2026-12-22T13:00")
    now = np.datetime64("2026-12-22T09:00")
    assert str(sources.ecmwf_run_and_steps(start, end, now=now)[0][0]) == "2026-12-22T00"
    lag = sources.ECMWF_PUBLISH_LAG_H["0p1"]
    assert str(sources.ecmwf_run_and_steps(start, end, now=now, lag_hours=lag)[0][0]) == "2026-12-21T18"


def test_unknown_grid_is_refused(tmp_path):
    with pytest.raises(ValueError, match="grid"):
        sources.fetch_ecmwf_field(
            (140.0, -40.0, 141.0, -39.0), np.datetime64("2026-12-22T10:00"),
            np.datetime64("2026-12-22T13:00"), cache_dir=tmp_path, grid="0.05",
        )


def test_steady_field_rounds_away_last_bit_noise():
    from areaqnh.solver import Field
    from areaqnh.sources import steady_field

    lon, lat = np.arange(3.0), np.arange(2.0)
    times = np.array(["2026-12-22T00:00"], dtype="datetime64[m]")
    qnh = np.full((1, 2, 3), 1013.2501)
    elev = np.full((2, 3), 999.994)
    a = steady_field(Field(lon, lat, times, qnh, elev))
    b = steady_field(Field(lon, lat, times, qnh + 1e-12, elev - 3e-11))
    assert np.array_equal(a.qnh, b.qnh) and np.array_equal(a.elev_ft, b.elev_ft)
    assert np.allclose(a.qnh, 1013.25) and np.allclose(a.elev_ft, 999.99)


def test_ecmwf_field_is_the_same_without_avx512():
    # numpy's powers and exponentials differ in the last bits between
    # processors with and without AVX-512; the field must not.
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    code = (
        "import sys, hashlib; sys.path[:0] = [%r, %r]\n"
        "from hardcases import run\n"
        "f = run.load_field('today-22dec', '0.25')\n"
        "print(hashlib.sha256(f.qnh.tobytes() + f.elev_ft.tobytes()).hexdigest())\n"
    ) % (str(root / "src"), str(root / "tests"))
    off = "AVX512_SPR AVX512_ICL AVX512_SKX AVX512F AVX512CD X86_V4"
    env = dict(os.environ)
    plain = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    env["NPY_DISABLE_CPU_FEATURES"] = off
    narrow = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    if narrow.returncode != 0:
        pytest.skip(f"numpy would not turn AVX-512 off here: {narrow.stderr.strip()[-200:]}")
    assert len(plain.stdout.strip()) == 64
    assert plain.stdout.strip() == narrow.stdout.strip()
