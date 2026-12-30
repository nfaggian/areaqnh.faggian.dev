"""ECMWF open data: run selection, QNH and terrain from the fields, and the download."""

import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import box

from areaqnh import progress, synthetic
from areaqnh.solver import Area, Field
from areaqnh.sources import (
    bbox_of,
    clear_old_downloads,
    ecmwf,
    ecmwf_download,
    fetch_ecmwf_field,
    newest_run_is_saved,
    saved_ecmwf_field,
)
from areaqnh.sources.ecmwf import ecmwf_run_and_steps, read_grib_fields
from areaqnh.sources.shared import qnh_from_station_pressure, steady_field
from areaqnh.sources.terrain import LowGroundMask, low_ground_mask, low_level_heights, terrain_from_pressures

from helpers import GRIB_BBOX, write_forecast, write_grib

START, END = np.datetime64("2026-12-22T10:00"), np.datetime64("2026-12-22T13:00")
NOW = np.datetime64("2026-12-22T09:40")
FT_PER_M = 3.28084


@pytest.fixture()
def model_terrain(monkeypatch):
    """Leave model heights as they are, without the correction for real low ground."""
    monkeypatch.setattr(ecmwf, "low_level_heights", lambda lon, lat, elev_ft: elev_ft)


# QNH and terrain


def test_qnh_formula_recovers_isa_sea_level():
    assert qnh_from_station_pressure(1013.25, 0) == pytest.approx(1013.25)
    # ISA pressure at 1,000 m is 898.75 hPa.
    assert qnh_from_station_pressure(898.75, 1000) == pytest.approx(1013.25, abs=0.05)


def _ecmwf_msl(sp, z, t_star):
    """The IFS reduction to mean sea level, written as the documentation gives it."""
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


@pytest.mark.parametrize("z", [0.0, 100.0, 200.0, 300.0, 600.0, 2500.0])
def test_terrain_inverts_the_ecmwf_reduction(z):
    sp = 1013.25 * np.exp(-z / 8400.0)
    t2 = np.arange(245.0, 316.0)
    msl = np.array([_ecmwf_msl(sp, z, t) for t in t2])
    np.testing.assert_allclose(terrain_from_pressures(sp, msl, t2), z, atol=0.5)


def test_hot_weather_does_not_push_qnh_high():
    # A plain standard-lapse inversion puts 300 m of ground at 310 K about
    # 11 m too high, which is about 1.3 hPa of QNH.
    sp, z, t = 975.0, 300.0, 310.0
    msl = _ecmwf_msl(sp, z, t)
    standard_lapse = 287.05 * (t + 0.5 * 0.0065 * z) / 9.80665 * np.log(msl / sp)
    assert standard_lapse - z > 9.0
    height = float(terrain_from_pressures(sp, msl, t))
    assert abs(qnh_from_station_pressure(sp, height) - qnh_from_station_pressure(sp, z)) < 0.05


def test_low_level_heights_use_real_ground():
    # Low ground only in the south-west corner of 0-1E, 0-1N: a valley the
    # model's cell average hides.
    axis = np.round(np.arange(0.01, 1.0, 0.02), 4)
    low = np.zeros((axis.size, axis.size), bool)
    low[:5, :5] = True
    mask = LowGroundMask(axis, axis, low)
    nodes = np.array([0.25, 0.75])
    model = np.array([[1500.0, 1500.0], [800.0, 2000.0]])
    heights = low_level_heights(nodes, nodes, model, mask)
    assert heights[0, 0] < 1000  # the valley
    assert heights[0, 1] >= 1000
    assert heights[1, 0] >= 1000  # the model said low; real ground is not
    assert heights[1, 1] == 2000
    outside_mask = low_level_heights(nodes + 5, nodes + 5, model, mask)
    assert np.array_equal(outside_mask, model)


def test_bundled_low_ground_mask():
    mask = low_ground_mask()
    assert mask.low.shape == (mask.lat.size, mask.lon.size)

    def is_low(lon, lat):
        return mask.low[np.abs(mask.lat - lat).argmin(), np.abs(mask.lon - lon).argmin()]

    assert is_low(152.0, -34.0)  # sea off Sydney
    assert not is_low(148.26, -36.45)  # near Mount Kosciuszko


def test_steady_field_rounds_away_last_bit_noise():
    lon, lat = np.arange(3.0), np.arange(2.0)
    times = np.array(["2026-12-22T00:00"], dtype="datetime64[m]")
    qnh, elev = np.full((1, 2, 3), 1013.2501), np.full((2, 3), 999.994)
    a = steady_field(Field(lon, lat, times, qnh, elev))
    b = steady_field(Field(lon, lat, times, qnh + 1e-12, elev - 3e-11))
    assert np.array_equal(a.qnh, b.qnh) and np.array_equal(a.elev_ft, b.elev_ft)
    assert np.allclose(a.qnh, 1013.25) and np.allclose(a.elev_ft, 999.99)


def test_field_is_the_same_without_avx512():
    # numpy's powers and exponentials differ in the last bits between
    # processors with and without AVX-512; the field must not.
    tests = Path(__file__).resolve().parent
    code = (
        "import hashlib\n"
        "from hardcases import run\n"
        "f = run.load_field('today-22dec', '0.25')\n"
        "print(hashlib.sha256(f.qnh.tobytes() + f.elev_ft.tobytes()).hexdigest())\n"
    )

    def digest(**extra):
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(tests.parent / "src"), str(tests)]), **extra}
        return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)

    plain = digest()
    plain.check_returncode()
    narrow = digest(NPY_DISABLE_CPU_FEATURES="AVX512_SPR AVX512_ICL AVX512_SKX AVX512F AVX512CD X86_V4")
    if narrow.returncode != 0:
        pytest.skip(f"numpy would not turn AVX-512 off here: {narrow.stderr.strip()[-200:]}")
    assert len(plain.stdout.strip()) == 64
    assert plain.stdout == narrow.stdout


# Which run and steps


def test_bbox_is_clipped_to_australia():
    west, south, east, north = bbox_of(synthetic.areas())
    assert 110 <= west < east <= 161 and -45 <= south < north <= -9
    with pytest.raises(ValueError):
        bbox_of([Area("X", box(0, 0, 1, 1))])


def test_runs_start_before_the_window_and_steps_cover_it():
    runs = ecmwf_run_and_steps(START, END, lag_hours=8, now=NOW)
    assert (str(runs[0][0]), runs[0][1]) == ("2026-12-22T00", [9, 12, 15])
    assert (str(runs[1][0]), runs[1][1]) == ("2026-12-21T18", [15, 18, 21])


def test_the_finer_grid_is_asked_for_later():
    now = np.datetime64("2026-12-22T09:00")
    newest = {
        grid: str(ecmwf_run_and_steps(START, END, lag, now)[0][0])
        for grid, lag in ecmwf_download.ECMWF_PUBLISH_LAG_H.items()
    }
    assert newest == {"0.25": "2026-12-22T00", "0.1": "2026-12-21T18"}


# The download


class FakeClient:
    """Answers like ``ecmwf-opendata``, with a small made-up forecast."""

    def __init__(self, grids=("0p25", "0p1"), missing=0):
        self.grids = grids
        self.missing = missing
        """How many runs, newest first, aren't published yet."""
        self.requests = []

    def retrieve(self, target, step, date, time, param, **extra):
        self.requests.append({"step": step, "time": time, "param": param, **extra})
        if self.missing:
            self.missing -= 1
            raise RuntimeError("404 not yet published")
        resol = extra.get("resol", "0p25")
        if resol not in self.grids:
            raise RuntimeError("503 Server Error: Service Unavailable")
        run = np.datetime64(f"{date[:4]}-{date[4:6]}-{date[6:]}T{time:02d}:00")
        steps = step if isinstance(step, list) else [step]
        params = param if isinstance(param, list) else [param]
        write_forecast(target, run, steps, params, step_deg=0.25 if resol == "0p25" else 0.1)


class FailingClient:
    def __init__(self, error):
        self.error = error
        self.calls = 0

    def retrieve(self, **_request):
        self.calls += 1
        raise self.error


def unreachable():
    return FailingClient(ConnectionError("proxy refused"))


def fetch(cache_dir, client=None, now=NOW, **options):
    """Fetch the test window; ``client`` answers for every source."""
    if client is not None:
        options["make_client"] = lambda _source: client
    return fetch_ecmwf_field(GRIB_BBOX, START, END, cache_dir=cache_dir, now=now, **options)


def test_field_is_hourly_with_terrain_from_the_pressures(tmp_path, model_terrain):
    client = FakeClient(missing=1)
    fld = fetch(tmp_path, client)
    # The newest run wasn't there, so the one before it was used.
    assert [r["time"] for r in client.requests] == [0, 18]
    assert client.requests[1]["param"] == ["msl", "sp", "2t"]
    assert [str(t)[11:] for t in fld.times] == ["10:00", "11:00", "12:00", "13:00"]
    assert fld.lat[0] < fld.lat[-1]
    # At sea level QNH is the MSLP written. 10Z is hour 16 of the 18Z run,
    # between the steps at 15 and 18 hours.
    assert fld.qnh[0, 0, 0] == pytest.approx((101000 + 30 * 16) / 100, abs=0.05)
    assert fld.elev_ft[0, 0] == pytest.approx(0, abs=5)
    assert fld.elev_ft[0, -1] == pytest.approx(500 * FT_PER_M, rel=0.01)


def test_each_field_keeps_its_own_grid_in_a_file_with_two(tmp_path):
    values = np.arange(9.0).reshape(3, 3)
    parts = [tmp_path / "a.grib2", tmp_path / "b.grib2"]
    write_grib(parts[0], "2026-12-22T00", {("msl", 0): values, ("msl", 3): values + 10}, 140.0, -38.0, 0.25)
    write_grib(parts[1], "2026-12-22T00", {("sp", 0): values + 20}, 141.0, -39.0, 0.25)
    both = tmp_path / "both.grib2"
    both.write_bytes(b"".join(p.read_bytes() for p in parts))

    fields = read_grib_fields(both, (140.25, -40.0, 142.0, -38.0))

    for step, more in ((0, 0), (3, 10)):
        lon, lat, got = fields[("msl", step)]
        np.testing.assert_allclose(lon, [140.25, 140.5])
        np.testing.assert_allclose(lat, [-38.5, -38.25, -38.0])
        np.testing.assert_allclose(got, values[::-1, 1:] + more, atol=0.01)
    lon, lat, got = fields[("sp", 0)]
    np.testing.assert_allclose(lon, [141.0, 141.25, 141.5])
    np.testing.assert_allclose(lat, [-39.5, -39.25, -39.0])
    np.testing.assert_allclose(got, values[::-1] + 20, atol=0.01)


def test_finer_grid_uses_the_model_orography(tmp_path, model_terrain):
    client = FakeClient()
    now = np.datetime64("2026-12-22T11:40")
    fld = fetch(tmp_path, client, now=now, grid="0.1")
    assert fld.provenance["grid"] == "0.1"
    assert np.allclose(np.diff(fld.lon), 0.1) and np.allclose(np.diff(fld.lat), 0.1)
    forecast, orography = client.requests
    assert forecast["resol"] == "0p1" and forecast["levtype"] == "sfc"
    assert forecast["param"] == ["msl", "sp", "2t"]
    assert orography["param"] == "z" and orography["step"] == 0 and orography["time"] == forecast["time"]
    # 50 m above what the pressures imply.
    assert fld.elev_ft[0, 0] == pytest.approx(50 * FT_PER_M, rel=1e-3)
    assert fld.elev_ft[0, -1] == pytest.approx(550 * FT_PER_M, rel=1e-3)
    again = fetch(tmp_path, unreachable(), now=now, grid="0.1")
    assert again.provenance["source"] == "cache" and again.provenance["grid"] == "0.1"
    np.testing.assert_allclose(again.elev_ft, fld.elev_ft)


def test_finer_grid_falls_back_to_the_coarser_one(tmp_path):
    fld = fetch(tmp_path, FakeClient(grids=("0p25",)), now=np.datetime64("2026-12-22T11:40"), grid="0.1")
    assert fld.provenance["grid"] == "0.25"
    assert fld.provenance["failed"][0].startswith("0.1° grid:")
    assert np.allclose(np.diff(fld.lon), 0.25)


def test_the_next_source_is_tried_when_one_fails(tmp_path):
    throttled = FailingClient(RuntimeError("503 Server Error: Service Unavailable (SlowDown)"))
    clients = {"ecmwf": unreachable(), "google": throttled, "aws": FakeClient()}
    fld = fetch(tmp_path, make_client=clients.__getitem__)
    assert fld.provenance["source"] == "aws"
    assert fld.provenance["run"] == "2026-12-22T00Z"
    assert len(fld.provenance["failed"]) == 2
    assert throttled.calls == 1  # not asked again for older runs
    assert fetch(tmp_path, unreachable()).provenance["source"] == "cache"


def test_an_unreachable_server_is_asked_once(tmp_path):
    client = unreachable()
    with pytest.raises(RuntimeError, match="could not reach ECMWF"):
        fetch(tmp_path, client, source="ecmwf")
    assert client.calls == 1


def test_every_failed_source_is_named(tmp_path):
    with pytest.raises(RuntimeError, match="any source") as err:
        fetch(tmp_path, unreachable())
    for name in ("ECMWF's own server", "Google", "Amazon", "Azure"):
        assert name in str(err.value)


def test_unknown_grid_and_source_are_refused(tmp_path):
    with pytest.raises(ValueError, match="grid"):
        fetch(tmp_path, grid="0.05")
    with pytest.raises(ValueError, match="source"):
        fetch(tmp_path, source="nowhere")


# Newer runs


def test_an_update_fetches_a_newer_run_than_the_one_saved(tmp_path):
    options = {"cache_dir": tmp_path, "now": NOW}
    assert saved_ecmwf_field(GRIB_BBOX, START, END, **options) is None
    fetch(tmp_path, FakeClient(missing=1))  # the 00Z run isn't out yet
    assert not newest_run_is_saved(START, END, **options)
    # Without an update, the saved run does.
    assert fetch(tmp_path, unreachable()).provenance["run"] == "2026-12-21T18Z"

    client = FakeClient()
    fld = fetch(tmp_path, client, update=True)
    assert (fld.provenance["source"], fld.provenance["run"]) == ("ecmwf", "2026-12-22T00Z")
    assert [r["time"] for r in client.requests] == [0]
    assert newest_run_is_saved(START, END, **options)
    assert saved_ecmwf_field(GRIB_BBOX, START, END, **options).provenance["run"] == "2026-12-22T00Z"
    # Nothing newer can be out, so nothing is asked for.
    offline = unreachable()
    assert fetch(tmp_path, offline, update=True).provenance["source"] == "cache" and offline.calls == 0


def test_an_update_keeps_to_the_saved_run_when_no_newer_one_comes(tmp_path):
    fetch(tmp_path, FakeClient(missing=1))
    offline = unreachable()
    fld = fetch(tmp_path, offline, update=True)
    assert (fld.provenance["source"], fld.provenance["run"]) == ("cache", "2026-12-21T18Z")
    assert offline.calls == len(ecmwf_download.ECMWF_SOURCES)


def test_only_old_downloads_no_window_needs_are_cleared(tmp_path):
    def save(name, hours_old=2.0):
        path = tmp_path / name
        path.write_bytes(b"")
        when = time.time() - hours_old * 3600
        os.utime(path, (when, when))

    save("ecmwf-2026-12-22T00-9-15.grib2")  # the newest for the window
    save("ecmwf-0p1-2026-12-21T18-15-21.grib2")  # and on the other grid
    save("ecmwf-2026-12-21T18-15-21.grib2")  # a newer run replaced it
    save("ecmwf-2026-12-21T18-12-18.grib2")  # its window is over
    save("ecmwf-2026-12-22T00-12-18.1-2.part")  # a download that was cut off
    save("ecmwf-2026-12-22T00-12-18.3-4.part", hours_old=0.1)  # one still under way
    save("bom-obs.csv")
    clear_old_downloads([(START, END)], tmp_path, now=np.datetime64("2026-12-22T09:40"))
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "bom-obs.csv",
        "ecmwf-0p1-2026-12-21T18-15-21.grib2",
        "ecmwf-2026-12-22T00-12-18.3-4.part",
        "ecmwf-2026-12-22T00-9-15.grib2",
    ]
    clear_old_downloads([(START, END)], tmp_path / "missing")


# What the download reports


class SlowClient(FakeClient):
    """Writes the file a quarter at a time, as a slow download would."""

    def __init__(self, stop=None, between_parts=lambda: time.sleep(0.25), **options):
        super().__init__(**options)
        self.stop = stop
        """Raised half way through the file."""
        self.between_parts = between_parts
        self.expected_bytes = 0
        self.targets = []

    def retrieve(self, target, **request):
        self.targets.append(target)
        super().retrieve(target, **request)
        data = Path(target).read_bytes()
        self.expected_bytes = len(data)
        with open(target, "wb", buffering=0) as fh:
            for k in range(4):
                fh.write(data[len(data) * k // 4 : len(data) * (k + 1) // 4])
                self.between_parts()
                if self.stop and k == 1:
                    raise self.stop


def test_download_reports_bytes_received_and_what_it_fell_back_to(tmp_path):
    clients = {"ecmwf": unreachable(), "google": SlowClient(missing=1)}
    events = []
    with progress.reporting(events.append):
        fetch(tmp_path, make_client=clients.__getitem__)
    received = [e["done"] for e in events if e["event"] == "bytes"]
    size = next(tmp_path.iterdir()).stat().st_size
    assert len(received) >= 3 and received == sorted(set(received))
    assert [e for e in events if e["event"] == "bytes"][-1] == {"event": "bytes", "done": size, "total": size}
    assert [e["text"] for e in events if e["event"] == "note"] == [
        "ECMWF's own server: could not connect.",
        "The 00Z 22 Dec run isn't there yet, so trying the one before it.",
    ]
    events.clear()
    with progress.reporting(events.append):
        fetch(tmp_path, make_client=clients.__getitem__)
    assert [e["text"] for e in events] == ["Using the 18Z 21 Dec run already saved on this machine"]


@pytest.mark.parametrize("stop", [progress.Cancelled(), RuntimeError("cut off")])
def test_a_download_that_stops_part_way_leaves_no_file(tmp_path, stop):
    client = SlowClient(stop=stop, between_parts=lambda: None)
    with pytest.raises((progress.Cancelled, RuntimeError)):
        fetch(tmp_path, client, source="google")
    assert client.targets and not list(tmp_path.iterdir())


def test_a_file_is_only_in_the_cache_once_it_is_whole(tmp_path):
    seen = []
    fetch(tmp_path, SlowClient(between_parts=lambda: seen.extend(tmp_path.glob("*.grib2"))))
    assert not seen and len(list(tmp_path.glob("*.grib2"))) == 1


def test_requests_are_described_from_the_file_they_name():
    pytest.importorskip("ecmwf.opendata")
    from areaqnh.sources.ecmwf_client import report_response

    def said(name, status=200):
        events = []
        with progress.reporting(events.append):
            report_response(
                SimpleNamespace(
                    url=f"https://example.org/20261222/00z/ifs/0p25/oper/20261222000000-{name}",
                    status_code=status,
                    ok=status < 400,
                    request=SimpleNamespace(method="GET"),
                )
            )
        return [(e["event"], e["text"]) for e in events]

    assert said("9h-oper-fc.index") == [("detail", "Reading the list of fields for 9 hours ahead")]
    assert said("0h-oper-fc.grib2", 206) == [("detail", "Downloading the forecast for the start of the run")]
    assert said("9h-oper-fc.index", 404) == []  # the fall back to an older run says so
    assert said("9h-oper-fc.grib2", 503) == [
        ("note", "The server answered 503 for 9 hours ahead; the download tries again.")
    ]


def test_the_client_reports_only_while_something_listens():
    opendata = pytest.importorskip("ecmwf.opendata")
    from areaqnh.sources.ecmwf_client import open_client, report_response

    assert type(open_client("google")) is opendata.Client
    with progress.reporting(lambda _event: None):
        client = open_client("google")
    assert isinstance(client, opendata.Client) and client.expected_bytes == 0
    assert report_response in client.session.hooks["response"]
