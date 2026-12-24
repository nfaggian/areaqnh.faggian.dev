"""The search for split lines that a message can describe.

A BoM message gives a split by a few points, "coordinates or PCA
locations". The lines between the values start as wandering isobars. Each is
redrawn as a straight line of at most three points or, where it closes
round a cyclone and no straight line does, as a circle, and the area is cut
again along the result. Corners move onto named points close by.

Every drawing that keeps the rules is scored (:mod:`areaqnh.scoring`) and
the lowest score is issued.
"""

from __future__ import annotations

import functools
import itertools
import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import LineString
from shapely.geometry.base import BaseGeometry

from . import native, trace
from .cells import join_segments
from .circles import CircleFit, circle_like, ring_centres
from .faces import Cutter, Drawing
from .geometry import is_closed
from .grid import ON_LINE_DEG, AreaGrid
from .isobars import middle_lines
from .lines import SplitPart, corners_of, line_cutting_off, line_through
from .message import plan
from .model import IssuedBand, Piece, Settings
from .pointtest import UNKNOWN, PointTest
from .scoring import Complexity, ErrorStats, Score, band_errors, extra_parts, line_complexity

SNAP_RADII_KM = (75.0, 50.0, 30.0, 15.0, 0.0)
"""How far a corner may move to a named point. At 0 it stays a coordinate."""

LINE_SHAPES = ((3, None), (3, 1.0), (2, None))
"""``(corners, simplify_deg)`` tried for each line: the closest of three
points, a coarser one, and straight from end to end."""

CUT_OFF_ANGLES = (None, *[k * math.pi / 4 for k in range(8)])
"""Directions tried for the straight line that cuts a closed isobar off."""

FIT_STEPS_NM = (5, 1)
"""Steps of the radii that circles are fitted on."""

BREAKS_RULE = "accuracy or neighbour rule"
UNWRITTEN = "message could not describe it"
NO_BETTER = "scored no better"
OUT_BETWEEN_POINTS = "accuracy rule between grid points"
"""Why a drawing was dropped, for the trace."""


@dataclass(frozen=True)
class _Style:
    """One way to redraw every guide line."""

    corners: int
    simplify_deg: float | None
    radius_km: float
    closed: str = "line"
    """What a closed guide line becomes: a ``line`` that cuts it off, a
    ``circle`` like it, or circles ``fitted`` to the points."""
    angle: float | None = None
    """Direction of the lines that cut closed guide lines off."""
    step_nm: int = 0
    """Step of the radii of fitted circles."""


@dataclass
class _Candidate:
    style: _Style
    parts: list[SplitPart]
    values: list[int]
    bound: float
    """The score can't be lower than this."""


@dataclass
class _Trial:
    """A drawing as judged: ``broke`` is why it was dropped, ``None`` if it held."""

    broke: str | None
    score: float | None = None
    drawing: Drawing | None = None
    piece: Piece | None = None


def straight_split(
    grid: AreaGrid, piece: Piece, bands: list[IssuedBand], lines: list[BaseGeometry | None], settings: Settings,
    logs: list[trace.SnapLog],
) -> Piece | None:
    """``bands`` redrawn with straight split lines or circles, or ``None`` when none hold.

    The isobars ``lines`` guide the first search. An isobar can wander about
    inside the room the tolerance leaves it, and a line along it then
    misses, so the middle of that room guides a second. While tracing, a log
    of each search is added to ``logs``.
    """
    isobars = [g for line in lines if line is not None for g in shapely.get_parts(line) if g.geom_type == "LineString"]
    if not isobars:
        return None
    found = _Search(grid, piece, bands, isobars, settings, _new_log("isobars", isobars, logs)).best()
    if found is not None:
        return found
    middle = middle_lines(grid, [b.value for b in bands], piece.start, piece.end, settings.tol)
    if not middle or middle == isobars:
        return None
    return _Search(grid, piece, bands, middle, settings, _new_log("middle", middle, logs)).best()


def _new_log(name: str, guides: list[LineString], logs: list[trace.SnapLog]) -> trace.SnapLog | None:
    if trace.active() is None:
        return None
    logs.append(trace.SnapLog(name, guides))
    return logs[-1]


class _Search:
    """Straight versions of one set of guide lines."""

    def __init__(self, grid: AreaGrid, piece: Piece, bands: list[IssuedBand], guides: list[LineString],
                 settings: Settings, log: trace.SnapLog | None):
        self.grid = grid
        self.piece = piece
        self.guides = guides
        self.settings = settings
        self.log = log
        self.values = [b.value for b in bands]
        self.area_edge = grid.area.polygon.buffer(1e-9, quad_segs=2)
        self.min_part = 0.25 * grid.step * grid.step
        self.samples = grid.samples(piece.start, piece.end)
        polygons = [b.polygon for b in bands]
        points = grid.low_points(piece.start, piece.end)
        s = settings
        self.cutter = Cutter(grid.area.polygon, grid.zone_cells, points, polygons, s.tol, s.max_diff)
        self.closed = [is_closed(g) for g in guides]
        self.centres = ring_centres(guides)
        # With a log every drawing that holds has to be scored, so the test
        # then only looks for those that can't hold.
        self.test = PointTest(grid, piece.start, piece.end, self.values, s.tol, s.weights, scores=log is None)
        self._seen: set[tuple] = set()
        self._kept: dict[tuple, object] = {}
        self._planned: dict = {}

    @functools.cached_property
    def circles(self) -> CircleFit:
        c = self.cutter
        return CircleFit(self.guides, c.guide, self.values, c.points, c.area, c.zone, self.settings)

    def _once(self, key: tuple, make):
        if key not in self._kept:
            self._kept[key] = make()
        return self._kept[key]

    def best(self) -> Piece | None:
        """The drawing with the lowest score.

        All lines first: a circle takes more reading, so one is drawn only
        when no line holds.
        """
        radii = SNAP_RADII_KM if self.settings.points is not None else (0.0,)
        plain = [_Style(*shape, radius) for shape in LINE_SHAPES for radius in radii]
        if not self.centres:
            return self._best_of(plain)
        lines = [_Style(p.corners, p.simplify_deg, p.radius_km, angle=a) for p in plain for a in CUT_OFF_ANGLES]
        round_ones = [
            _Style(p.corners, p.simplify_deg, p.radius_km, closed, step_nm=step)
            for p in plain
            for closed, step in [("circle", 0), *(("fitted", step) for step in FIT_STEPS_NM)]
        ]
        return self._best_of(lines) or self._best_of(round_ones)

    def _best_of(self, styles: list[_Style]) -> Piece | None:
        candidates = (c for style in styles if (c := self._candidate(style)) is not None)
        trials = self._try_all(candidates) if self.log is not None else self._try_promising(list(candidates))
        best = None
        for candidate, trial in trials:
            if best is None or trial.score < best[1].score - 1e-9:
                best = candidate, trial
        if best is None:
            return None
        candidate, trial = best
        if self.settings.points is not None and candidate.style.closed != "fitted":
            trial = self._move_corners(candidate, trial)
        return trial.piece

    def _candidate(self, style: _Style) -> _Candidate | None:
        """The guide lines in one style, unless they are drawn already or can't hold."""
        drawn = self._drawn(style)
        if drawn is None:
            return None
        parts, values = drawn
        key = tuple(p.text for p in parts), tuple(values)
        if key in self._seen:
            return None
        self._seen.add(key)
        bound = self.test.check(parts) if values == self.values else UNKNOWN
        if bound is None:
            self._write(style, "drawn", parts, values, _Trial(BREAKS_RULE))
            return None
        return _Candidate(style, parts, values, bound)

    def _try_all(self, candidates: Iterable[_Candidate]) -> list[tuple[_Candidate, _Trial]]:
        """Judge each drawing as it comes, for the log to hold them in order."""
        held, best = [], None
        for c in candidates:
            trial = self._judge(c.parts, c.values, best)
            at = self._write(c.style, "drawn", c.parts, c.values, trial)
            if trial.broke is None:
                held.append((c, trial))
                best = trial.score
                self.log.chosen = at
        return held

    def _try_promising(self, candidates: list[_Candidate]) -> list[tuple[_Candidate, _Trial]]:
        """Judge the most promising first, until no other could score as low as the lowest found."""
        held, lowest = {}, math.inf
        for n in sorted(range(len(candidates)), key=lambda n: candidates[n].bound):
            c = candidates[n]
            if c.bound > lowest + 1e-6:
                break
            trial = self._judge(c.parts, c.values, lowest + 1e-6)
            if trial.broke is None:
                held[n] = c, trial
                lowest = min(lowest, trial.score)
        return [held[n] for n in sorted(held)]

    def _move_corners(self, start: _Candidate, best: _Trial) -> _Trial:
        """Move each corner onto a named point of its own, where that holds and scores lower.

        One radius for every corner can fail for the sake of one of them.
        """
        style = start.style
        moved: dict[tuple[int, int], float] = {}
        for n, closed in enumerate(self.closed):
            if closed:
                n_corners = 2 if style.closed == "line" else 0
            else:
                n_corners = len(self._corners(n, style))
            for corner in itertools.product([n], range(n_corners)):
                for radius in SNAP_RADII_KM:
                    if radius <= moved.get(corner, style.radius_km):
                        break
                    parts = self._straight(style, {**moved, corner: radius})
                    trial = None if parts is None else self._judge_move(style, parts, best.score)
                    if trial is not None:
                        best = trial
                        moved[corner] = radius
                        break
        return best

    def _judge_move(self, style: _Style, parts: list[SplitPart], to_beat: float) -> _Trial | None:
        key = tuple(p.text for p in parts), tuple(self.values)
        if key in self._seen:
            return None
        self._seen.add(key)
        bound = self.test.check(parts)
        if bound is None:
            self._write(style, "corner moved", parts, self.values, _Trial(BREAKS_RULE))
            return None
        if bound >= to_beat:
            return None
        trial = self._judge(parts, self.values, to_beat)
        at = self._write(style, "corner moved", parts, self.values, trial)
        if trial.broke is not None:
            return None
        if self.log is not None:
            self.log.chosen = at
        return trial

    def _write(self, style: _Style, step: str, parts: list[SplitPart], values: list[int], trial: _Trial) -> int | None:
        if self.log is None:
            return None
        return self.log.add(style.closed, parts, values, trial.score, trial.broke, step, trial.drawing)

    # --- drawing the guide lines ----------------------------------------------

    def _drawn(self, style: _Style) -> tuple[list[SplitPart], list[int]] | None:
        """The guide lines in one style, and the value of each band."""
        if style.closed != "fitted":
            parts = self._straight(style)
            return None if parts is None else (parts, self.values)
        lines = {n: self._line(n, style, {}) for n, closed in enumerate(self.closed) if not closed}
        if None in lines.values():
            return None
        fit = self.circles.fit(style.radius_km, style.step_nm, self._joined(tuple(lines.values())))
        if fit is None:
            return None
        drawn = lines | fit.circles
        return [drawn[n] for n in sorted(drawn) if drawn[n] is not None] + fit.extra, fit.values

    def _joined(self, lines: tuple[SplitPart, ...]) -> BaseGeometry | None:
        if not lines:
            return None
        return self._once(("joined", lines), lambda: shapely.unary_union(
            [shapely.intersection(p.whole, self.grid.zone) for p in lines]
        ))

    def _straight(self, style: _Style, moved: dict[tuple[int, int], float] | None = None) -> list[SplitPart] | None:
        """Each guide line on its own, corner ``(guide, corner)`` of ``moved`` with a radius of its own."""
        parts = []
        for n, closed in enumerate(self.closed):
            circle = closed and style.closed == "circle"
            part = self._circle(n, style) if circle else self._line(n, style, moved or {})
            if part is None:
                return None
            parts.append(part)
        return parts

    def _circle(self, n: int, style: _Style) -> SplitPart | None:
        return self._once(("circle", n, style.radius_km), lambda: circle_like(
            self.guides[n], self.centres[n], self.settings.points, style.radius_km, self.grid.zone
        ))

    def _line(self, n: int, style: _Style, moved: dict[tuple[int, int], float]) -> SplitPart | None:
        corners = self._corners(n, style)
        if corners is None:
            return None
        radii = tuple(moved.get((n, i), style.radius_km) for i in range(len(corners)))
        return self._once(("line", tuple(corners), radii), lambda: line_through(
            corners, radii, self.settings.points, self.grid.zone
        ))

    def _corners(self, n: int, style: _Style) -> list[tuple[float, float]] | None:
        guide = self.guides[n]
        if self.closed[n]:
            return self._once(
                ("cut off", n, style.angle), lambda: line_cutting_off(guide, self.grid.area.polygon, style.angle)
            )
        return self._once(
            ("corners", n, style.corners, style.simplify_deg),
            lambda: corners_of(guide, style.corners, style.simplify_deg),
        )

    # --- judging a drawing ----------------------------------------------------

    def _judge(self, parts: list[SplitPart], values: list[int], to_beat: float | None) -> _Trial:
        """Cut the area along ``parts`` and hold the result to every rule.

        A drawing that does not score lower than ``to_beat`` is dropped
        before the last check, which takes longest.
        """
        drawing = self.cutter.draw(parts, values)
        if drawing is None:
            return _Trial(BREAKS_RULE)
        piece = self._as_piece(drawing)
        clauses, unwritten = plan(piece, self._planned)
        written = {line.wkb for c in clauses for line in c.lines}
        if unwritten or any(p.wkb not in written for p in drawing.parts):
            return _Trial(UNWRITTEN, drawing=drawing)
        score = self._score(drawing)
        if to_beat is not None and not score < to_beat - 1e-9:
            return _Trial(NO_BETTER, score, drawing)
        if self._out_along_lines(drawing):
            return _Trial(OUT_BETWEEN_POINTS, score, drawing)
        return _Trial(None, score, drawing, piece)

    def _as_piece(self, drawing: Drawing) -> Piece:
        return Piece(
            self.piece.area_id, self.piece.start, self.piece.end,
            [IssuedBand(band.value, band, polygon) for band, polygon in zip(drawing.bands, drawing.polygons)],
            drawing.lines,
            line_labels=[list(p.names) for p in drawing.parts],
            part_texts={p.wkb: p.text for p in drawing.parts},
            part_cutters={p.wkb: self._inside_area(p) for p in drawing.parts},
        )

    def _inside_area(self, part: SplitPart) -> BaseGeometry:
        return self._once(("inside area", part), lambda: shapely.intersection(part.cutter, self.area_edge))

    def _score(self, drawing: Drawing) -> float:
        corners, unnamed = line_complexity([p.names for p in drawing.parts])
        extra = sum(
            self._once(("extra parts", id(g)), lambda g=g: extra_parts([g], self.min_part)) for g in drawing.polygons
        )
        errors = ErrorStats()
        for j, value in enumerate(drawing.values):

            def measure(j=j, value=value) -> ErrorStats:
                return band_errors(value, drawing.cell_band, j, self.samples)

            key = drawing.band_keys and drawing.band_keys[j]
            errors = errors + (self._once(("errors", key, value), measure) if key else measure())
        return Score([Complexity(len(drawing.bands), corners, unnamed, extra)], errors).total(self.settings.weights)

    def _out_along_lines(self, drawing: Drawing) -> bool:
        """Whether a value is out by more than the tolerance between sample points, along a line.

        What doesn't depend on the lines is kept for each polygon and value.
        """
        if self.grid.no_low_ground or not drawing.parts:
            return False
        for polygon, value in zip(drawing.polygons, drawing.values):
            out, (x, y) = self._once(("beyond", id(polygon), value), lambda p=polygon, v=value: self.grid.beyond(
                p, v, self.piece.start, self.piece.end, self.settings.tol + 1e-9
            ))
            if out or (x.size and self._near_lines(x, y, drawing.parts)):
                return True
        return False

    def _near_lines(self, x: np.ndarray, y: np.ndarray, parts: list[SplitPart]) -> bool:
        if native.kernels is not None:
            return native.any_point_near(x, y, join_segments([p.cutter_segments for p in parts]), ON_LINE_DEG)
        points = shapely.points(x, y)
        return any(shapely.dwithin(points, p.cutter, ON_LINE_DEG).any() for p in parts)
