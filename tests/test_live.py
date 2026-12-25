"""The live forecast's background downloads."""

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from areaqnh import live, progress, sources, web
from areaqnh.live import WINDOW, LiveForecasts, LiveObservations, live_windows
from areaqnh.verify import Observation

WAIT_S = 10


class FakeFeed:
    """Stands in for ECMWF and for the files saved from it."""

    def __init__(self):
        self.saved = {}
        """Window start to the run saved for it."""
        self.newest = "00Z"
        self.asked = []
        self.failing = set()
        self.asking = threading.Event()
        """Set once a download has begun."""
        self.answer = threading.Event()
        """Downloads wait for this."""
        self.answer.set()

    def fetch(self, _bbox, start, end, *, update, **_options):
        assert update and end - start == WINDOW
        self.asked.append(start)
        progress.emit("detail", text="Asking")
        self.asking.set()
        assert self.answer.wait(WAIT_S)
        progress.emit("detail", text="Reading")
        if start in self.failing:
            raise RuntimeError("could not reach ECMWF open data from any source")
        self.saved[start] = self.newest
        return self._field(start, "google")

    def read_saved(self, _bbox, start, _end, **_options):
        return self._field(start, "cache") if start in self.saved else None

    def newest_is_saved(self, start, _end, **_options):
        return self.saved.get(start) == self.newest

    def _field(self, start, source):
        return SimpleNamespace(provenance={"source": source, "run": self.saved[start]})


@pytest.fixture()
def feed(monkeypatch):
    fake = FakeFeed()
    monkeypatch.setattr(sources, "fetch_ecmwf_field", fake.fetch)
    monkeypatch.setattr(sources, "saved_ecmwf_field", fake.read_saved)
    monkeypatch.setattr(sources, "newest_run_is_saved", fake.newest_is_saved)
    return fake


@pytest.fixture()
def windows(monkeypatch):
    """The windows on offer, held still in case one ends during a test."""
    held = live_windows(np.datetime64("2026-12-22T09:38"))
    monkeypatch.setattr(live, "live_windows", lambda: held)
    return held


def _in_thread(work):
    """Run ``work`` on a thread; returns the thread and the list its result goes in."""
    results = []
    thread = threading.Thread(target=lambda: results.append(work()), daemon=True)
    thread.start()
    return thread, results


def test_every_window_is_downloaded_once_the_current_one_first(feed, windows):
    forecasts = LiveForecasts()
    forecasts.update()
    assert feed.asked == windows
    forecasts.update()
    assert feed.asked == windows
    feed.newest = "06Z"
    forecasts.update()
    assert feed.asked == windows * 2 and set(feed.saved.values()) == {"06Z"}


def test_a_solve_does_not_wait_when_a_run_is_saved(feed, windows):
    forecasts = LiveForecasts()
    forecasts.update()
    fld = forecasts.field(windows[1])
    assert fld.provenance == {"source": "cache", "run": "00Z", "newer_due": False}
    assert feed.asked == windows

    # A newer run is due and its download hangs: the saved one is there at once.
    feed.newest = "06Z"
    feed.answer.clear()
    fld = forecasts.field(windows[1])
    assert fld.provenance == {"source": "cache", "run": "00Z", "newer_due": True}
    feed.answer.set()
    forecasts.update()
    assert forecasts.field(windows[1]).provenance["run"] == "06Z"


def test_a_solve_joins_the_download_under_way(feed, windows):
    forecasts = LiveForecasts()
    feed.answer.clear()
    updating, _ = _in_thread(forecasts.update)
    assert feed.asking.wait(WAIT_S)

    events = []
    heard = threading.Event()

    def report(event):
        events.append(event["text"])
        heard.set()

    def solve():
        with progress.reporting(report):
            return forecasts.field(windows[0])

    solving, results = _in_thread(solve)
    assert heard.wait(WAIT_S) and events == ["Asking"]  # said before the solve joined
    feed.answer.set()
    solving.join(WAIT_S)
    updating.join(WAIT_S)
    assert results[0].provenance["source"] == "google"
    assert events == ["Asking", "Reading"]
    assert feed.asked == windows


def test_a_cancelled_solve_leaves_its_download_running(feed, windows):
    forecasts = LiveForecasts()
    feed.answer.clear()

    def gone(_event):
        raise progress.Cancelled

    with pytest.raises(progress.Cancelled), progress.reporting(gone):
        forecasts.field(windows[2])
    waiting, results = _in_thread(lambda: forecasts.field(windows[2]))
    feed.answer.set()
    waiting.join(WAIT_S)
    assert results[0].provenance["run"] == "00Z"
    assert feed.asked == [windows[2]]


def test_a_failed_download_is_told_to_the_solve_and_tried_again(feed, windows):
    forecasts = LiveForecasts()
    feed.failing.add(windows[0])
    forecasts.update()
    assert set(feed.saved) == set(windows[1:])  # the others still came
    with pytest.raises(RuntimeError, match="could not reach ECMWF"):
        forecasts.field(windows[0])
    feed.failing.clear()
    forecasts.update()
    assert set(feed.saved) == set(windows)


def test_the_server_starts_downloading_as_it_starts(monkeypatch):
    started = threading.Event()
    monkeypatch.setattr(LiveForecasts, "_keep_ready", lambda _self: started.set())
    monkeypatch.setattr(web.Server, "serve_forever", lambda _self: None)
    web.serve(port=0)
    assert started.wait(WAIT_S)


def test_the_page_is_told_when_a_newer_run_is_due():
    provenance = {"source": "cache", "run": "2026-12-22T00Z", "grid": "0.25", "failed": [], "newer_due": True}
    text = web._provenance(SimpleNamespace(provenance=provenance))
    assert text == (
        "ECMWF run 2026-12-22T00Z (0.25° grid), from the copy saved on this machine. "
        "A newer run is due and is being fetched; if it is out, the next solve uses it."
    )


def test_observations_are_saved_once_and_shared_by_requests(monkeypatch):
    fetching, answer = threading.Event(), threading.Event()
    asked = []

    def fetch(states):
        asked.append(states)
        fetching.set()
        assert answer.wait(WAIT_S)
        return [Observation(np.datetime64("2026-12-22T09:30"), 145.0, -36.0, 100.0, 1012.0, "STN")], []

    monkeypatch.setattr(sources, "fetch_bom_observations", fetch)
    observations = LiveObservations()
    assert observations.saved() == []
    first, notes = _in_thread(observations.fetch)
    assert fetching.wait(WAIT_S)
    second, more_notes = _in_thread(observations.fetch)
    assert observations.saved() == []  # not held up by the download
    second.join(0.1)
    answer.set()
    first.join(WAIT_S)
    second.join(WAIT_S)
    assert notes == more_notes == ["Added 1 new BoM observations to the local cache."]
    assert len(asked) == 1
    assert [o.station for o in observations.saved()] == ["STN"]
    assert observations.fetch() == "Added 0 new BoM observations to the local cache."
