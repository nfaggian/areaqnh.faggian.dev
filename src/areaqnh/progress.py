"""What a running solve is doing right now, for the page's progress view.

Off unless the work runs inside :func:`reporting`. While it is on, the
download (:mod:`areaqnh.sources`), the solver (:mod:`areaqnh.solver`) and the
web server call :func:`emit` as each thing starts and ends, and every event
goes straight to the reporter. Nothing is timed or estimated: an event is
sent by the code that does the work. The solver never reads anything back,
so a solve gives the same forecast with reporting on or off (the hard-case
tests check this).

Events are plain dictionaries, sent to the page as one JSON line each:

``{"event": "stage", "stage": ...}``
    A stage begins; the one before it is finished. In order: ``forecast``,
    ``stations`` (when observations are fetched), ``values`` (each region
    banded on its own), ``lines`` (split lines drawn and neighbours held
    within the limit, as many rounds as that takes), ``checks`` (every
    region checked as issued) and ``page`` (what the page draws).
``{"event": "detail", "text": ...}``
    What the current stage is doing now; replaces the last detail.
``{"event": "note", "text": ...}``
    Something that happened on the way and is worth keeping on screen: a
    source that failed, a region solved again for its neighbours.
``{"event": "bytes", "done": n, "total": m}``
    Forecast bytes received so far; ``total`` is ``None`` when unknown.
``{"event": "region", "id": ..., "step": ..., "state": "start" | "done"}``
    Work on one region starts or ends. ``step`` is ``values``, ``lines``,
    ``strips`` or ``checks``. Regions run side by side on worker threads, so
    several can be under way at once, and one region can have several
    periods under way at once.

A reporter can stop the work by raising :class:`Cancelled`.
"""

from __future__ import annotations

import contextlib
import contextvars
from collections.abc import Callable


class Cancelled(BaseException):
    """Raised by a reporter when nobody is waiting for the answer any more.

    Not an ``Exception``, so the download's fallbacks don't take it for a
    failed source and go on to the next one.
    """


_current: contextvars.ContextVar[Callable[[dict], None] | None] = contextvars.ContextVar(
    "areaqnh_progress", default=None
)


@contextlib.contextmanager
def reporting(report: Callable[[dict], None]):
    """Send every event inside the block to ``report``.

    ``report`` is called from the solver's worker threads, often several at
    once, and the solver waits for it: it must be thread-safe and quick.
    """
    token = _current.set(report)
    try:
        yield
    finally:
        _current.reset(token)


def active() -> bool:
    return _current.get() is not None


def emit(event: str, **data) -> None:
    """Report one event, if anything is listening."""
    report = _current.get()
    if report is not None:
        report({"event": event, **data})


def stage(name: str) -> None:
    emit("stage", stage=name)


@contextlib.contextmanager
def region(area_id: str, step: str):
    """Report ``step`` of one region starting, and ending when the block does."""
    emit("region", id=area_id, step=step, state="start")
    yield
    emit("region", id=area_id, step=step, state="done")
