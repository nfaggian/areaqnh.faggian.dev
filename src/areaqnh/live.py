"""Live data, downloaded in the background so a solve seldom waits for it.

While the page's server runs, a thread keeps the newest ECMWF run saved for
every window on offer: the current one and the next two. It looks as the
server starts, then every ten minutes, and asks for nothing when the newest
run is saved already.

A solve starts at once on the newest run saved, and when a newer one is due
that is fetched for the next solve. Only a window with nothing saved makes a
solve wait for its download. Downloads run on threads of their own, so two
solves never fetch the same file at once, and a page that is closed doesn't
throw away a download that is half done.

The files are kept in :data:`FORECAST_DIR`, and go once no window needs them.

The Bureau's station observations only check a forecast, so no solve waits for
them: it uses those saved, and the page scores its result again when new ones
have come.
"""

from __future__ import annotations

import csv
import threading
import time
from collections.abc import Callable
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from . import progress, sources, zones
from .solver import WINDOW_HOURS, Field
from .verify import Observation, parse_observation

FORECAST_DIR = sources.CACHE_DIR / "live"
"""A folder of its own, because old files are deleted from it."""
OBSERVATIONS_CSV = sources.CACHE_DIR / "bom-obs.csv"
LOOK_EVERY_S = 600.0
WINDOW = np.timedelta64(WINDOW_HOURS * 60, "m")


def window_at(when: np.datetime64) -> np.datetime64:
    """Start of the window that holds ``when``: windows start at 01, 04, 07 ... UTC."""
    first = when.astype("datetime64[D]").astype("datetime64[m]") + np.timedelta64(60, "m")
    return first + (when - first) // WINDOW * WINDOW


def live_windows(now: np.datetime64 | None = None) -> list[np.datetime64]:
    """The current window and the next two."""
    now = np.datetime64("now", "m") if now is None else np.datetime64(now, "m")
    return [window_at(now) + k * WINDOW for k in range(3)]


class _Download:
    """One download on a thread of its own, which any number of requests can wait for."""

    def __init__(self, fetch: Callable[[], Any]):
        self._changed = threading.Condition()
        self._events: list[dict] = []
        self._result: Any = None
        self._error: Exception | None = None
        self.done = False
        threading.Thread(target=self._run, args=(fetch,), daemon=True).start()

    def _run(self, fetch: Callable[[], Any]) -> None:
        try:
            with progress.reporting(self._report):
                self._result = fetch()
        except Exception as exc:  # raised again for whoever waits
            self._error = exc
        finally:
            with self._changed:
                self.done = True
                self._changed.notify_all()

    def _report(self, event: dict) -> None:
        with self._changed:
            self._events.append(event)
            self._changed.notify_all()

    def wait(self) -> Any:
        """What was fetched, once it is here.

        Passes on the download's progress from its start. A waiting solve
        that is cancelled leaves, and the download goes on.
        """
        seen = 0
        while True:
            with self._changed:
                while not self.done and len(self._events) == seen:
                    self._changed.wait()
                events, done = self._events[seen:], self.done
            for event in events:
                progress.emit(**event)
            seen += len(events)
            if done:
                break
        if self._error is not None:
            raise RuntimeError(str(self._error) or type(self._error).__name__) from self._error
        return self._result


class LiveForecasts:
    """The forecast for each live window, on one ECMWF open-data grid."""

    def __init__(self, grid: str = "0.25", folder: Path | None = None):
        self.grid = grid
        self.folder = folder or FORECAST_DIR
        self._downloads: dict[np.datetime64, _Download] = {}
        self._lock = threading.Lock()

    @cached_property
    def _bbox(self) -> tuple[float, float, float, float]:
        return sources.bbox_of(zones.load_zones())

    def field(self, start: np.datetime64) -> Field:
        """The forecast for the window from ``start``: the newest run saved, or else a download.

        A saved one's ``provenance`` says under ``newer_due`` whether a newer
        run could be out. If so, it is being fetched.
        """
        saved = sources.saved_ecmwf_field(self._bbox, start, start + WINDOW, grid=self.grid, cache_dir=self.folder)
        if saved is None:
            return self._download(start).wait()
        saved.provenance["newer_due"] = not self._is_newest(start)
        if saved.provenance["newer_due"]:
            self._download(start)
        return saved

    def _is_newest(self, start: np.datetime64) -> bool:
        return sources.newest_run_is_saved(start, start + WINDOW, grid=self.grid, cache_dir=self.folder)

    def keep_ready(self) -> None:
        """Keep every live window's newest run saved, on a thread of its own, until the program ends."""
        threading.Thread(target=self._keep_ready, daemon=True).start()

    def _keep_ready(self) -> None:
        while True:
            self.update()
            time.sleep(LOOK_EVERY_S)

    def update(self) -> None:
        """Download each live window's newest run if it isn't saved, the current window first."""
        windows = live_windows()
        sources.clear_old_downloads([(start, start + WINDOW) for start in windows], self.folder)
        for start in windows:
            if self._is_newest(start):
                continue
            try:
                self._download(start).wait()
            except RuntimeError:
                # Offline, say. The next look tries again, and a solve that
                # needs this window meanwhile tells the page what is wrong.
                continue

    def _download(self, start: np.datetime64) -> _Download:
        """The download under way for a window, or a new one."""
        with self._lock:
            self._downloads = {when: d for when, d in self._downloads.items() if not d.done}
            if start not in self._downloads:
                self._downloads[start] = _Download(lambda: self._fetch(start))
            return self._downloads[start]

    def _fetch(self, start: np.datetime64) -> Field:
        return sources.fetch_ecmwf_field(
            self._bbox, start, start + WINDOW, grid=self.grid, cache_dir=self.folder, update=True
        )


class LiveObservations:
    """The Bureau's station observations saved on this machine, and the download that adds to them."""

    def __init__(self, path: Path | None = None):
        self.path = path or OBSERVATIONS_CSV
        self._using_file = threading.Lock()
        self._download: _Download | None = None
        self._lock = threading.Lock()

    def saved(self) -> list[Observation]:
        """Everything saved so far. Raises ``ValueError`` for a row that can't be read."""
        observations = []
        with self._using_file:
            if not self.path.exists():
                return []
            with open(self.path, newline="") as fh:
                for row in csv.DictReader(fh):
                    try:
                        observations.append(parse_observation(row))
                    except (KeyError, ValueError) as exc:
                        raise ValueError(f"observations CSV: bad row {row!r} ({exc})") from exc
        return observations

    def fetch(self) -> str:
        """Save the Bureau's latest observations, and return what to tell the user.

        Requests made while a download is under way share it.
        """
        with self._lock:
            if self._download is None or self._download.done:
                self._download = _Download(self._fetch)
            download = self._download
        return download.wait()

    def _fetch(self) -> str:
        try:
            observations, failed = sources.fetch_bom_observations(sources.ALL_STATES)
            with self._using_file:
                added = sources.append_observations(self.path, observations)
        except (RuntimeError, OSError, KeyError):
            return "Could not reach the BoM observations server."
        note = f"Added {added} new BoM observations to the local cache."
        if failed:
            note += " Missing: " + "; ".join(failed) + "."
        return note


class LiveData:
    """What the page's live view is made from."""

    def __init__(self, grid: str = "0.25"):
        self.forecasts = LiveForecasts(grid)
        self.observations = LiveObservations()
