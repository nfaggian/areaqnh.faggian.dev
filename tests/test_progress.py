"""Progress reporting: what the page is told while a solve runs (areaqnh.progress)."""

import http.client
import json
import threading
import time
from collections import Counter
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np
import pytest

from areaqnh import progress, sources, synthetic, web
from areaqnh.solver import solve

from test_trace import _same

START = np.datetime64("2026-12-22T01:00")
SOLVER_STAGES = ["values", "lines", "checks"]


def check_events(events, region_ids):
    """The solver's events are complete and in order for these regions."""
    stages = [e["stage"] for e in events if e["event"] == "stage"]
    assert stages == SOLVER_STAGES
    regions = [e for e in events if e["event"] == "region"]
    assert {e["id"] for e in regions} == set(region_ids)
    # Every start has its end, and nothing ends before it starts.
    under_way = Counter()
    for e in regions:
        key = (e["id"], e["step"])
        under_way[key] += 1 if e["state"] == "start" else -1
        assert under_way[key] >= 0, f"{key} ended before it started"
    assert not +under_way
    # Each region is banded in the first stage and checked in the last.
    at = {s: next(i for i, e in enumerate(events) if e.get("stage") == s) for s in SOLVER_STAGES}
    first = [e for e in events[at["values"]:at["lines"]] if e["event"] == "region"]
    last = [e for e in events[at["checks"]:] if e["event"] == "region"]
    assert {e["id"] for e in last} == set(region_ids) and {e["step"] for e in last} == {"checks"}
    assert {e["step"] for e in first} <= {"values"}


@pytest.mark.parametrize("workers", [1, 4])
@pytest.mark.parametrize("scenario", ["front", "deepening-low"])
def test_a_solve_reports_every_region_and_changes_nothing(scenario, workers):
    fld, areas = synthetic.field(scenario), synthetic.areas()
    plain = solve(fld, areas, START, workers=workers)
    events = []
    with progress.reporting(events.append):
        reported = solve(fld, areas, START, workers=workers)
    _same(plain, reported)
    check_events(events, [a.id for a in areas])


def test_nothing_is_reported_outside_the_block():
    events = []
    with progress.reporting(events.append):
        progress.stage("values")
    progress.stage("lines")
    assert not progress.active() and events == [{"event": "stage", "stage": "values"}]


@pytest.mark.parametrize("workers", [1, 4])
def test_a_reporter_can_stop_a_solve(workers):
    fld, areas = synthetic.field("front"), synthetic.areas()
    plain = solve(fld, areas, START, workers=workers)

    def stop_at_lines(event):
        if event.get("step") == "lines":
            raise progress.Cancelled

    with pytest.raises(progress.Cancelled), progress.reporting(stop_at_lines):
        solve(fld, areas, START, workers=workers)
    _same(plain, solve(fld, areas, START, workers=workers))  # nothing left behind


# ------------------------------------------------------------ the server


@pytest.fixture()
def port():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), web.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd.server_address[1]
    httpd.shutdown()
    httpd.server_close()


def _ask(port, req, accept=web.NDJSON):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    conn.request("POST", "/api/solve", json.dumps(req), {"Accept": accept})
    return conn, conn.getresponse()


def _events(port, req):
    _, res = _ask(port, req)
    assert res.status == 200 and res.getheader("Content-Type") == web.NDJSON
    return [json.loads(line) for line in res.read().splitlines() if line.strip()]


def test_the_stream_ends_with_the_plain_reply(port):
    req = {"scenario": "front"}
    events = _events(port, req)
    _, plain = _ask(port, req, accept="*/*")
    assert plain.getheader("Content-Type") == "application/json"
    assert events[-1] == {"event": "result", "data": json.loads(plain.read())}
    stages = [e["stage"] for e in events if e["event"] == "stage"]
    assert stages == ["forecast", *SOLVER_STAGES, "page"]
    shapes = next(e for e in events if e["event"] == "regions")["areas"]["features"]
    assert {f["properties"]["id"] for f in shapes} == {e["id"] for e in events if e["event"] == "region"}


def test_two_tabs_get_their_own_progress_and_answer(port):
    reqs = [{"scenario": "front"}, {"scenario": "calm"}, {"scenario": "deepening-low"}]
    alone = [_events(port, r)[-1] for r in reqs]
    got = [None] * len(reqs)

    def ask(i):
        got[i] = _events(port, reqs[i])

    threads = [threading.Thread(target=ask, args=(i,)) for i in range(len(reqs))]
    [t.start() for t in threads]
    [t.join() for t in threads]
    for events, answer in zip(got, alone):
        assert events[-1] == answer
        assert [e["stage"] for e in events if e["event"] == "stage"] == ["forecast", *SOLVER_STAGES, "page"]


def test_a_failure_names_its_stage(port, monkeypatch):
    def broken(*a, **k):
        raise OSError("network down")

    monkeypatch.setattr(web.sources, "fetch_ecmwf_field", broken)
    last = _events(port, {"source": "live"})[-1]
    assert last["event"] == "error" and last["stage"] == "forecast" and "network down" in last["error"]
    assert _events(port, {"scenario": "nope"})[-1]["error"] == "unknown scenario 'nope'"

    def crash(*a, **k):
        progress.stage("lines")
        raise ZeroDivisionError("a bug")

    monkeypatch.setattr(web, "solve", crash)
    last = _events(port, {"scenario": "front"})[-1]
    assert last == {"event": "error", "error": "The solver stopped: a bug", "stage": "lines"}


def test_closing_the_page_stops_its_solve(port, monkeypatch):
    stopped = threading.Event()

    def endless(req):
        try:
            for i in range(3000):
                progress.emit("detail", text=str(i))
                time.sleep(0.01)
        except progress.Cancelled:
            stopped.set()
            raise

    monkeypatch.setattr(web, "run", endless)
    conn, res = _ask(port, {"scenario": "front"})
    assert json.loads(res.readline())["event"] == "detail"
    res.close()
    conn.close()
    assert stopped.wait(10)


# ----------------------------------------------------------- the download

BBOX = (140.0, -40.0, 142.0, -38.0)
NOW = np.datetime64("2026-12-22T09:40")
WINDOW = (np.datetime64("2026-12-22T10:00"), np.datetime64("2026-12-22T13:00"))


class _Client:
    """Writes a real GRIB file a bit at a time, as a slow download would."""

    def __init__(self, tmp_path, missing=0, stop=None):
        self.tmp, self.missing, self.stop, self.expected_bytes = tmp_path, missing, stop, 0
        self.targets = []

    def retrieve(self, target, step, date, time, **kw):
        from test_sources import _write_grib

        self.targets.append(target)
        if self.missing:
            self.missing -= 1
            raise RuntimeError("404 not yet published")
        whole = self.tmp / "whole.grib2"
        _write_grib(whole, np.datetime64(f"{date[:4]}-{date[4:6]}-{date[6:]}T{time:02d}:00"), step)
        data = whole.read_bytes()
        whole.unlink()
        self.expected_bytes = len(data)
        with open(target, "wb", buffering=0) as fh:
            for k in range(4):
                fh.write(data[len(data) * k // 4: len(data) * (k + 1) // 4])
                self._pause()
                if self.stop and k == 1:
                    raise self.stop

    @staticmethod
    def _pause():
        time.sleep(0.25)


def _fetch(cache, **kw):
    events = []
    with progress.reporting(events.append):
        fld = sources.fetch_ecmwf_field(BBOX, *WINDOW, cache_dir=cache, now=NOW, **kw)
    return fld, events


def test_the_download_reports_bytes_received_and_what_it_fell_back_to(tmp_path):
    pytest.importorskip("eccodes")

    class Down:
        def retrieve(self, **kw):
            raise ConnectionError("proxy refused")

    cache = tmp_path / "cache"
    good = _Client(tmp_path, missing=1)
    clients = {"ecmwf": Down(), "google": good}
    _, events = _fetch(cache, make_client=clients.__getitem__)
    got = [e for e in events if e["event"] == "bytes"]
    size = next(cache.iterdir()).stat().st_size
    assert [e["done"] for e in got] == sorted({e["done"] for e in got}) and len(got) >= 3
    assert got[-1] == {"event": "bytes", "done": size, "total": size}
    notes = [e["text"] for e in events if e["event"] == "note"]
    assert notes == [
        "ECMWF's own server: could not connect.",
        "The 00Z 22 Dec run isn't there yet, so trying the one before it.",
    ]
    # Asked again, it says the saved copy is used.
    _, events = _fetch(cache, make_client=clients.__getitem__)
    assert [e["text"] for e in events] == ["Using the 18Z 21 Dec run already saved on this machine"]


@pytest.mark.parametrize("stop", [progress.Cancelled(), RuntimeError("cut off")])
def test_a_download_that_stops_part_way_leaves_no_file(tmp_path, stop):
    pytest.importorskip("eccodes")
    cache = tmp_path / "cache"
    client = _Client(tmp_path, stop=stop)
    with pytest.raises((progress.Cancelled, RuntimeError)):
        _fetch(cache, client=client, source="google")
    assert client.targets and not list(cache.iterdir())


def test_the_file_is_only_in_the_cache_once_it_is_whole(tmp_path, monkeypatch):
    pytest.importorskip("eccodes")
    cache = tmp_path / "cache"
    seen = []
    monkeypatch.setattr(_Client, "_pause", staticmethod(lambda: seen.extend(cache.glob("*.grib2"))))
    _fetch(cache, client=_Client(tmp_path))
    assert not seen and len(list(cache.glob("*.grib2"))) == 1


def test_requests_are_described_from_the_file_they_name():
    base = "https://example.org/20261222/00z/ifs/0p25/oper/20261222000000-"

    def said(name, status=200):
        events = []
        with progress.reporting(events.append):
            sources._report_response(SimpleNamespace(
                url=base + name, status_code=status, ok=status < 400, request=SimpleNamespace(method="GET"),
            ))
        return [(e["event"], e["text"]) for e in events]

    assert said("9h-oper-fc.index") == [("detail", "Reading the list of fields for 9 hours ahead")]
    assert said("0h-oper-fc.grib2", 206) == [("detail", "Downloading the forecast for the start of the run")]
    assert said("9h-oper-fc.index", 404) == []  # the fall back to an older run says so
    assert said("9h-oper-fc.grib2", 503) == [
        ("note", "The server answered 503 for 9 hours ahead; the download tries again.")
    ]


def test_the_ecmwf_client_is_only_wrapped_while_progress_is_reported():
    opendata = pytest.importorskip("ecmwf.opendata")
    assert type(sources._default_client("google")) is opendata.Client
    with progress.reporting(lambda e: None):
        client = sources._default_client("google")
    assert isinstance(client, opendata.Client) and client.expected_bytes == 0
    assert sources._report_response in client.session.hooks["response"]


def test_observations_report_each_state_and_the_ones_missing():
    def fetch(url):
        if "IDT" in url:
            raise OSError("timed out")
        return b"<product/>"

    events = []
    with progress.reporting(events.append):
        sources.fetch_bom_observations(["VIC", "TAS"], fetch=fetch)
    assert [e["text"] for e in events] == [
        "Fetching the Bureau's latest observations for TAS (1 of 2)",
        "The Bureau's file for TAS didn't come through.",
        "Fetching the Bureau's latest observations for VIC (2 of 2)",
    ]
