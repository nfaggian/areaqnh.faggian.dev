"""A record of how the solver reached its answer, for the page's Solver tab.

Off unless a solve runs inside :func:`recording`. While it is on, the solver
writes down the time splits and bandings it scored, every split drawing it
tried with why each was kept or dropped, and the changes the neighbour rule
forced on an area. The solver never reads the record back, so a solve gives
the same forecast with it on or off.

Records about one piece travel on the piece itself (``Piece.trace``), so they
survive the copies the solver makes. Records about the whole window go in the
:class:`Trace`.
"""

from __future__ import annotations

import contextlib
import contextvars
from dataclasses import dataclass, field

MAX_CANDIDATES = 400
"""Split drawings kept per piece; the counts still cover every one tried."""


@dataclass
class Trace:
    events: list[dict] = field(default_factory=list)
    """What the neighbour step changed, in order: ``{"area", "kind", "text"}``."""
    areas: dict[str, dict] = field(default_factory=dict)
    """Per area, set when the solve ends: ``tighten`` (hPa its banding was made
    stricter by), ``split_high`` (whether its high ground was split off) and
    ``time_splits`` (each way of splitting the window, scored)."""

    def event(self, area: str, kind: str, text: str) -> None:
        self.events.append({"area": str(area), "kind": kind, "text": text})

    def clear(self) -> None:
        self.events.clear()
        self.areas.clear()


_current: contextvars.ContextVar[Trace | None] = contextvars.ContextVar("areaqnh_trace", default=None)


def active() -> Trace | None:
    """The record being written, or ``None`` when tracing is off."""
    return _current.get()


@contextlib.contextmanager
def recording():
    """Record what every solve inside the block does; yields the :class:`Trace`."""
    record = Trace()
    token = _current.set(record)
    try:
        yield record
    finally:
        _current.reset(token)


def coords(geom, digits: int = 3, tolerance: float = 0.0) -> list:
    """A list of ``[[lon, lat], ...]``, one for each part of a line or polygon outline."""
    if geom is None or geom.is_empty:
        return []
    if tolerance:
        geom = geom.simplify(tolerance, preserve_topology=False)
    if hasattr(geom, "geoms"):
        return [part for g in geom.geoms for part in coords(g, digits)]
    if geom.geom_type == "Polygon":
        geom = geom.exterior
    if geom.geom_type not in ("LineString", "LinearRing"):
        return []
    return [[[round(float(x), digits), round(float(y), digits)] for x, y in geom.coords]]


class SnapLog:
    """The split drawings tried for one piece from one guide line."""

    def __init__(self, guide: str, guide_lines):
        self.guide = guide
        self.guide_lines = [part for line in guide_lines for part in coords(line, tolerance=0.01)]
        self.tried: list[dict] = []
        self.counts: dict[str, int] = {}
        self.chosen: int | None = None
        """Index in ``tried`` of the drawing issued."""

    def add(self, tier: str, parts, values, score, why: str | None, step: str, drawn=None) -> int:
        """Log one drawing; returns its index in ``tried``, or -1 past the limit.

        ``parts`` and ``values`` are the lines offered. ``drawn`` (a
        :class:`areaqnh.faces.Drawing`) is what they gave when they
        got that far: a line that cuts off no band of its own is dropped
        there. ``why`` names the rule that was broken, ``None`` if all held.
        """
        outcome = "held" if why is None else why
        self.counts[outcome] = self.counts.get(outcome, 0) + 1
        if len(self.tried) >= MAX_CANDIDATES:
            return -1
        offered = len(parts)
        if drawn is not None:
            parts, values = drawn.parts, drawn.values
        self.tried.append({
            "tier": tier,
            "step": step,
            "text": [p.text for p in parts],
            "values": [int(v) for v in values],
            "score": None if score is None else round(float(score), 4),
            "outcome": outcome,
            "offered": offered,
            "lines": [(coords(p.line, tolerance=0.005) or [[]])[0] for p in parts],
        })
        return len(self.tried) - 1

    def to_dict(self) -> dict:
        return {
            "guide": self.guide,
            "guide_lines": self.guide_lines,
            "tried": self.tried,
            "counts": self.counts,
            "chosen": self.chosen,
        }
