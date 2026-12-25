"""Downloading ECMWF open data: the sources, the cache and what to do when one fails.

ECMWF serves the files itself and publishes copies on public clouds. Every
source holds the same files, so a download cached from one serves for all.
"""

from __future__ import annotations

import contextlib
import contextvars
import os
import re
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import progress
from ..model import Field
from .ecmwf import ECMWF_GRIDS, ECMWF_PARAMS, ecmwf_run_and_steps, field_from_ecmwf, read_grib_fields
from .shared import CACHE_DIR, short_error

ECMWF_SOURCES = ("ecmwf", "google", "aws", "azure")
"""In the order tried. Amazon's copy throttles bursts of the byte-range
requests the client makes, so Google's goes before it."""
ECMWF_SOURCE_NAMES = {
    "ecmwf": "ECMWF's own server",
    "google": "ECMWF's copy on Google Cloud",
    "aws": "ECMWF's copy on Amazon Web Services",
    "azure": "ECMWF's copy on Microsoft Azure",
}
ECMWF_PUBLISH_LAG_H = {"0.25": 8, "0.1": 10}
"""Hours after base time to wait before asking for a run."""
IDLE_FILE_S = 3600
"""How long a download has to lie untouched before it can be cleared away: a
newer file may belong to a download still under way."""


class SourceUnavailable(RuntimeError):
    """A whole source failed: unreachable, throttled or erroring."""


def _default_client(source: str):
    from .ecmwf_client import open_client

    return open_client(source)


@dataclass(frozen=True)
class _Request:
    """The window wanted, on one grid, and where downloads are kept."""

    start: np.datetime64
    end: np.datetime64
    grid: str
    cache_dir: Path | None
    bbox: tuple[float, float, float, float] | None = None
    """The part of the grid to read; the files hold all of it."""

    def runs(self, now) -> list[tuple[np.datetime64, list[int]]]:
        return ecmwf_run_and_steps(self.start, self.end, ECMWF_PUBLISH_LAG_H[self.grid], now)

    def cache_path(self, run: np.datetime64, steps: list[int]) -> Path | None:
        if self.cache_dir is None:
            return None
        tag = "" if self.grid == "0.25" else f"-{ECMWF_GRIDS[self.grid]}"
        return Path(self.cache_dir) / f"ecmwf{tag}-{_file_stamp(run)}-{steps[0]}-{steps[-1]}.grib2"

    def newest_saved(self, runs) -> int | None:
        """Which of ``runs`` is the newest already on this machine, counted from the newest of all."""
        for k, (run, steps) in enumerate(runs):
            path = self.cache_path(run, steps)
            if path is not None and path.exists():
                return k
        return None

    def read(self, path: Path, run: np.datetime64) -> Field:
        return field_from_ecmwf(read_grib_fields(path, self.bbox), run, self.start, self.end)


def fetch_ecmwf_field(
    bbox: tuple[float, float, float, float],
    start: np.datetime64,
    end: np.datetime64,
    *,
    source: str = "auto",
    grid: str = "0.25",
    cache_dir: Path | None = CACHE_DIR,
    update: bool = False,
    now: np.datetime64 | None = None,
    make_client: Callable = _default_client,
) -> Field:
    """Forecast QNH over ``bbox`` (west, south, east, north) from ECMWF IFS open data.

    ``source`` is one of :data:`ECMWF_SOURCES`, or ``auto`` to try them in
    turn. ``grid`` is ``"0.25"`` or ``"0.1"``; when no source can supply the
    finer grid, the coarser one is used instead. A run already saved in
    ``cache_dir`` is used as it is, unless ``update`` asks for a newer one to
    be looked for first. The field's ``provenance`` says which source, run and
    grid it came from and what failed on the way.
    """
    if grid not in ECMWF_GRIDS:
        raise ValueError(f"unknown ECMWF grid {grid!r}; use one of {tuple(ECMWF_GRIDS)}")
    if source != "auto" and source not in ECMWF_SOURCES:
        raise ValueError(f"unknown ECMWF source {source!r}; use auto or one of {ECMWF_SOURCES}")
    request = _Request(start, end, grid, cache_dir, bbox)
    runs = request.runs(now)
    wanted = runs[: request.newest_saved(runs)]  # all of them when none is saved
    if not (update and wanted):
        saved = _read_cached(request, runs)
        if saved is not None:
            return saved

    failed = []
    for name in ECMWF_SOURCES if source == "auto" else (source,):
        try:
            fld = _fetch_from(make_client(name), name, request, wanted)
        except SourceUnavailable as exc:
            failed.append(f"{ECMWF_SOURCE_NAMES[name]}: {exc}")
            progress.emit("note", text=_sentence(failed[-1]))
            continue
        fld.provenance["failed"] = failed
        return fld
    if update:
        saved = _read_cached(request, runs)
        if saved is not None:
            return saved
    if grid == "0.25":
        raise RuntimeError("could not reach ECMWF open data from any source (" + "; ".join(failed) + ")")
    progress.emit("note", text=f"No source has the {grid}° grid for this window, so using the 0.25° grid.")
    fld = fetch_ecmwf_field(
        bbox, start, end, source=source, grid="0.25", cache_dir=cache_dir, now=now, make_client=make_client
    )
    fld.provenance["failed"] = [f"{grid}° grid: " + "; ".join(failed)] + fld.provenance["failed"]
    return fld


def saved_ecmwf_field(
    bbox: tuple[float, float, float, float],
    start: np.datetime64,
    end: np.datetime64,
    *,
    grid: str = "0.25",
    cache_dir: Path = CACHE_DIR,
    now: np.datetime64 | None = None,
) -> Field | None:
    """The newest forecast for ``[start, end]`` already on this machine, if any. Downloads nothing."""
    request = _Request(start, end, grid, cache_dir, bbox)
    return _read_cached(request, request.runs(now))


def newest_run_is_saved(
    start: np.datetime64,
    end: np.datetime64,
    *,
    grid: str = "0.25",
    cache_dir: Path = CACHE_DIR,
    now: np.datetime64 | None = None,
) -> bool:
    """Whether the newest run that could be out for ``[start, end]`` is on this machine."""
    request = _Request(start, end, grid, cache_dir)
    return request.newest_saved(request.runs(now)) == 0


def clear_old_downloads(
    windows: Iterable[tuple[np.datetime64, np.datetime64]], cache_dir: Path, now: np.datetime64 | None = None
) -> None:
    """Delete every forecast in ``cache_dir`` but the newest saved for each of ``windows`` (start, end).

    Parts of downloads that never finished go too. Nothing written in the
    last hour is touched.
    """
    keep = set()
    for start, end in windows:
        for grid in ECMWF_GRIDS:
            request = _Request(start, end, grid, cache_dir)
            runs = request.runs(now)
            newest = request.newest_saved(runs)
            if newest is not None:
                keep.add(request.cache_path(*runs[newest]))
    oldest_in_use = time.time() - IDLE_FILE_S
    for pattern in ("ecmwf-*.grib2", "ecmwf-*.part"):
        for path in Path(cache_dir).glob(pattern):
            with contextlib.suppress(OSError):  # gone already, or not ours to delete
                if path not in keep and path.stat().st_mtime < oldest_in_use:
                    path.unlink()


def _read_cached(request: _Request, runs) -> Field | None:
    """The newest run already on this machine, if any."""
    newest = request.newest_saved(runs)
    if newest is None:
        return None
    run, steps = runs[newest]
    fld = request.read(request.cache_path(run, steps), run)
    fld.provenance = _provenance("cache", run, request.grid)
    progress.emit("detail", text=f"Using the {_run_name(run)} run already saved on this machine")
    return fld


def _fetch_from(client, name: str, request: _Request, runs) -> Field:
    """The newest run one source has published."""
    errors = []
    for run, steps in runs:
        cache = request.cache_path(run, steps)
        # Downloaded under a name of its own and moved into the cache once it
        # is complete and readable: another solve may look for the same file
        # meanwhile, and this one may be cancelled part-way.
        whole = cache or _temporary_grib(f"ecmwf-{ECMWF_GRIDS[request.grid]}-{_file_stamp(run)}")
        target = whole.with_name(f"{whole.stem}.{os.getpid()}-{threading.get_ident()}.part")
        target.parent.mkdir(parents=True, exist_ok=True)
        progress.emit("detail", text=f"Asking {ECMWF_SOURCE_NAMES[name]} for the {_run_name(run)} run")
        try:
            missing = _download(client, run, steps, request.grid, target)
            if missing is not None:
                errors.append(f"{run}Z: {missing}")
                progress.emit("note", text=f"The {_run_name(run)} run isn't there yet, so trying the one before it.")
                continue
            progress.emit("detail", text="Reading the pressure fields")
            try:
                fld = request.read(target, run)
            except Exception as exc:  # whatever is wrong with the file, another source may have a good one
                raise SourceUnavailable(f"unreadable file for {run}Z ({short_error(exc)})") from exc
            if cache is not None:
                os.replace(target, cache)
        finally:
            target.unlink(missing_ok=True)
        fld.provenance = _provenance(name, run, request.grid)
        return fld
    raise SourceUnavailable("no published run covers this window yet (" + "; ".join(errors) + ")")


def _download(client, run: np.datetime64, steps: list[int], grid: str, target: Path) -> str | None:
    """Save one run's fields to ``target``.

    Returns why the run isn't there, or ``None`` when it was saved, and
    raises :class:`SourceUnavailable` when the source itself failed.
    """
    # The 0.1 degree data is split into surface and pressure-level files;
    # asking for the surface reads only the surface index.
    extra = {} if grid == "0.25" else {"resol": ECMWF_GRIDS[grid], "levtype": "sfc"}
    try:
        with _ByteCounter(client, target) if progress.active() else contextlib.nullcontext():
            _retrieve(client, run, target, step=steps, param=ECMWF_PARAMS, **extra)
            if grid != "0.25":
                _append_orography(client, run, target, extra)
    except Exception as exc:  # the client passes on whatever its libraries raise
        if _is_network_failure(exc):
            raise SourceUnavailable("could not connect") from exc
        if _is_server_failure(exc):
            raise SourceUnavailable(f"server error ({short_error(exc)})") from exc
        return short_error(exc)
    return None


def _retrieve(client, run: np.datetime64, target: Path, **request) -> None:
    when = run.astype(object)
    client.retrieve(date=when.strftime("%Y%m%d"), time=when.hour, type="fc", target=str(target), **request)


def _append_orography(client, run: np.datetime64, target: Path, extra: dict) -> None:
    """Add the run's surface geopotential (step 0 only) to ``target``."""
    orography = _orography_path(target)
    try:
        _retrieve(client, run, orography, step=0, param="z", **extra)
        with open(target, "ab") as fh:
            fh.write(orography.read_bytes())
    except Exception as exc:  # the client passes on whatever its libraries raise
        # Without it the terrain is worked out from the pressures, so only a
        # failing source is worth giving up on.
        if _is_network_failure(exc) or _is_server_failure(exc):
            raise
    finally:
        orography.unlink(missing_ok=True)


def _orography_path(target: Path) -> Path:
    return target.with_name(target.stem + "-z.grib2")


class _ByteCounter:
    """Reports how much of a download has arrived, from the size of its files.

    Read off the disk because the client doesn't say: it fetches the parts
    of a file in several requests, some outside its own HTTP session.
    """

    def __init__(self, client, target: Path):
        self.client = client
        self.paths = (target, _orography_path(target))
        self.reported = 0
        self.finished = threading.Event()
        context = contextvars.copy_context()
        self.watcher = threading.Thread(target=context.run, args=(self._watch,), daemon=True)

    def __enter__(self) -> _ByteCounter:
        self.watcher.start()
        return self

    def __exit__(self, exc_type, *_exc) -> None:
        self.finished.set()
        self.watcher.join()
        if exc_type is None:
            self._report()

    def _watch(self) -> None:
        with contextlib.suppress(progress.Cancelled):  # the download itself stops at its own next event
            while not self.finished.wait(0.1):
                self._report()

    def _report(self) -> None:
        received = 0
        for path in self.paths:
            with contextlib.suppress(OSError):
                received += path.stat().st_size
        total = getattr(self.client, "expected_bytes", 0) or None
        if total is not None:
            received = min(received, total)  # the terrain is in both files while it is added
        if received > self.reported:
            self.reported = received
            progress.emit("bytes", done=received, total=total)


def _provenance(source: str, run: np.datetime64, grid: str) -> dict:
    return {"source": source, "run": f"{run}Z", "grid": grid, "failed": []}


def _file_stamp(run: np.datetime64) -> str:
    return str(run).replace(":", "")


def _run_name(run: np.datetime64) -> str:
    """``00Z 24 Dec`` for a run's base time."""
    when = np.datetime64(run, "m").astype(object)
    return f"{when:%H}Z {when.day} {when:%b}"


def _sentence(text: str) -> str:
    return text[:1].upper() + text[1:].rstrip(".") + "."


def _temporary_grib(stem: str) -> Path:
    return Path(tempfile.gettempdir()) / f"{stem}.grib2"


def _causes(exc: BaseException) -> Iterator[BaseException]:
    """An error and everything it was raised from."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        yield exc
        exc = exc.__cause__ or exc.__context__


def _is_server_failure(exc: BaseException) -> bool:
    """Throttled (HTTP 429) or a server error (5xx)."""
    for cause in _causes(exc):
        status = getattr(getattr(cause, "response", None), "status_code", None)
        if status is not None and (status == 429 or status >= 500):
            return True
        if re.search(r"\b(429|50[0-4])\b|SlowDown|Service Unavailable", str(cause)):
            return True
    return False


def _is_network_failure(exc: BaseException) -> bool:
    """The server couldn't be reached at all."""
    names = ("ConnectionError", "ProxyError", "Timeout", "NameResolution")
    return any(
        isinstance(cause, (ConnectionError, TimeoutError)) or any(name in type(cause).__name__ for name in names)
        for cause in _causes(exc)
    )


def check_ecmwf_sources(start: np.datetime64, end: np.datetime64) -> list[dict]:
    """Try a small download (one step of MSL pressure) from every source.

    Returns one row per source: name, ok, seconds and the run or error.
    """
    run, steps = ecmwf_run_and_steps(start, end, ECMWF_PUBLISH_LAG_H["0.25"])[-1]  # the oldest is surely published
    rows = []
    for source in ECMWF_SOURCES:
        began = time.monotonic()
        target = _temporary_grib(f"check-{source}")
        try:
            _retrieve(_default_client(source), run, target, step=steps[0], param="msl")
            ok, detail = True, f"run {run}Z"
        except Exception as exc:  # the check reports whatever goes wrong
            ok, detail = False, short_error(exc)
        finally:
            target.unlink(missing_ok=True)
        rows.append(
            {
                "source": source,
                "name": ECMWF_SOURCE_NAMES[source],
                "ok": ok,
                "seconds": round(time.monotonic() - began, 1),
                "detail": detail,
            }
        )
    return rows
