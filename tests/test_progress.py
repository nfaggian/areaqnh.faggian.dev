"""Progress reporting: what the page is told while a solve runs."""

import http.client
import json
import threading
import time

import numpy as np
import pytest

from areaqnh import progress, sources, synthetic, web
from areaqnh.solver import solve

from helpers import SOLVER_STAGES, assert_same_forecast, check_events

START = np.datetime64("2026-12-22T01:00")


@pytest.mark.parametrize("workers", [1, 4])
@pytest.mark.parametrize("scenario", ["front", "deepening-low"])
def test_a_solve_reports_every_region_and_changes_nothing(scenario, workers):
    fld, areas = synthetic.field(scenario), synthetic.areas()
    plain = solve(fld, areas, START, workers=workers)
    events = []
    with progress.reporting(events.append):
        reported = solve(fld, areas, START, workers=workers)
    assert_same_forecast(plain, reported)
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
    # The stopped solve left nothing behind.
    assert_same_forecast(plain, solve(fld, areas, START, workers=workers))


def _ask(server, req, accept=web.NDJSON):
    conn = http.client.HTTPConnection(*server.server_address, timeout=60)
    conn.request("POST", "/api/solve", json.dumps(req), {"Accept": accept})
    return conn, conn.getresponse()


def _events(server, req):
    _, res = _ask(server, req)
    assert res.status == 200 and res.getheader("Content-Type") == web.NDJSON
    return [json.loads(line) for line in res.read().splitlines() if line.strip()]


def test_the_stream_ends_with_the_plain_reply(server):
    req = {"scenario": "front"}
    events = _events(server, req)
    _, plain = _ask(server, req, accept="*/*")
    assert plain.getheader("Content-Type") == "application/json"
    assert events[-1] == {"event": "result", "data": json.loads(plain.read())}
    stages = [e["stage"] for e in events if e["event"] == "stage"]
    assert stages == ["forecast", *SOLVER_STAGES, "page"]
    outlines = next(e for e in events if e["event"] == "regions")["areas"]["features"]
    assert {f["properties"]["id"] for f in outlines} == {e["id"] for e in events if e["event"] == "region"}


def test_two_tabs_get_their_own_progress_and_answer(server):
    requests = [{"scenario": "front"}, {"scenario": "calm"}, {"scenario": "deepening-low"}]
    alone = [_events(server, req)[-1] for req in requests]
    together = [None] * len(requests)

    def ask(i):
        together[i] = _events(server, requests[i])

    threads = [threading.Thread(target=ask, args=(i,)) for i in range(len(requests))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for events, answer in zip(together, alone):
        assert events[-1] == answer
        assert [e["stage"] for e in events if e["event"] == "stage"] == ["forecast", *SOLVER_STAGES, "page"]


def test_a_failure_names_its_stage(server, monkeypatch):
    def broken(*_args, **_kwargs):
        raise OSError("network down")

    monkeypatch.setattr(sources, "fetch_ecmwf_field", broken)
    last = _events(server, {"source": "live"})[-1]
    assert last["event"] == "error" and last["stage"] == "forecast" and "network down" in last["error"]
    assert _events(server, {"scenario": "nope"})[-1]["error"] == "unknown scenario 'nope'"

    def crash(*_args, **_kwargs):
        progress.stage("lines")
        raise ZeroDivisionError("a bug")

    monkeypatch.setattr(web, "solve", crash)
    last = _events(server, {"scenario": "front"})[-1]
    assert last == {"event": "error", "error": "The solver stopped: a bug", "stage": "lines"}


def test_closing_the_page_stops_its_solve(server, monkeypatch):
    stopped = threading.Event()

    def endless(_req, _forecasts):
        try:
            for i in range(3000):
                progress.emit("detail", text=str(i))
                time.sleep(0.01)
        except progress.Cancelled:
            stopped.set()
            raise

    monkeypatch.setattr(web, "run", endless)
    conn, res = _ask(server, {"scenario": "front"})
    assert json.loads(res.readline())["event"] == "detail"
    res.close()
    conn.close()
    assert stopped.wait(10)
