"""A record of how the solver reached its answer, for the page's solver view.

Off unless a solve runs inside :func:`recording`. While it is on, the solver
writes down what it tried at each step: the time splits and bandings it
scored (:func:`areaqnh.solver._band_area`), every split drawing it tried and
why each was kept or dropped (:func:`areaqnh.solver._snap_parts`), and the
changes the neighbour rule forced on an area (:func:`areaqnh.solver._solve`).
Only the record is written: nothing the solver computes reads it back, so a
solve gives the same forecast with the record on or off (the hard-case tests
check this).

Records about one piece travel on the piece itself (``Piece.trace``), so
they survive the copies the solver makes and come back from forked worker
processes. Records about the whole window go in the :class:`Trace`.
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
    """Per area, set when the solve ends: ``tighten`` (hPa), ``split_high``
    and ``time_splits`` (the table :func:`time_split_table` builds)."""

    def event(self, area: str, kind: str, text: str) -> None:
        self.events.append({"area": str(area), "kind": kind, "text": text})


_current: contextvars.ContextVar[Trace | None] = contextvars.ContextVar("areaqnh_trace", default=None)


def active() -> Trace | None:
    """The record being written, or ``None`` when tracing is off."""
    return _current.get()


@contextlib.contextmanager
def recording():
    """Record what every solve inside the block does; yields the :class:`Trace`."""
    t = Trace()
    token = _current.set(t)
    try:
        yield t
    finally:
        _current.reset(token)


def coords(geom, digits: int = 3, tolerance: float = 0.0) -> list:
    """A line's or ring's coordinates as ``[[lon, lat], ...]`` (each part for a multi-line)."""
    if geom is None or geom.is_empty:
        return []
    if tolerance:
        geom = geom.simplify(tolerance, preserve_topology=False)
    parts = getattr(geom, "geoms", [geom])
    out = []
    for g in parts:
        if g.geom_type == "Polygon":
            g = g.exterior
        if not hasattr(g, "coords"):
            continue
        out.append([[round(float(x), digits), round(float(y), digits)] for x, y in g.coords])
    return out


class SnapLog:
    """The split drawings one call of :func:`~areaqnh.solver._snap_parts` tried."""

    def __init__(self, guide: str, guide_lines):
        self.guide = guide
        self.guide_lines = [coords(g, tolerance=0.01)[0] for g in guide_lines if not g.is_empty]
        self.tried: list[dict] = []
        self.counts: dict[str, int] = {}
        self.chosen: int | None = None

    def add(self, tier: str, parts, values, score, why: str | None, step: str, drawn=None) -> int:
        """One drawing tried: the lines offered, or what they drew (``drawn``,
        a :class:`~areaqnh.snapping.StraightPiece`) when they got that far:
        a line that cuts off no band of its own is dropped there."""
        outcome = "held" if why is None else why
        offered = len(parts)
        if drawn is not None:
            parts, values = drawn.parts, drawn.values
        self.counts[outcome] = self.counts.get(outcome, 0) + 1
        if len(self.tried) >= MAX_CANDIDATES:
            return -1
        self.tried.append({
            "tier": tier,
            "step": step,
            "text": [p.text for p in parts],
            "values": [int(v) for v in values],
            "score": None if score is None else round(float(score), 4),
            "outcome": outcome,
            "offered": offered,
            "lines": [coords(p.line, tolerance=0.005)[0] if not p.line.is_empty else [] for p in parts],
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
