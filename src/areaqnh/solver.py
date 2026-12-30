"""Area QNH solver: areas and a 3-hour window in, issued whole-hPa values out.

Each area is banded on its own (:mod:`areaqnh.periods`), values are chosen
that keep touching bands within the neighbour limit
(:mod:`areaqnh.neighbours`), the bands are redrawn from those values with
lines a message can describe (:mod:`areaqnh.drawing`), and the result is
checked at every sample point (:mod:`areaqnh.checks`).
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterable, Iterator

import numpy as np

from . import progress, trace
from .bands import MAX_NEIGHBOUR_DIFF_HPA, TOLERANCE_HPA
from .checks import check_on_full_grid, check_pieces
from .constraints import InfeasibleError
from .drawing import Drawings, final_piece
from .geometry import Gazetteer
from .grid import REFINE, AreaGrid
from .model import (
    CURVED_SPLIT,
    LOW_LEVEL_FT,
    NO_STRAIGHT_SPLIT,
    STRIP_SPLIT,
    WINDOW_HOURS,
    Area,
    Field,
    IssuedBand,
    Piece,
    Settings,
    Solution,
    load_areas,
    time_partitions,
    window_for,
)
from .neighbours import BandId, Contacts, describe_breaks, reconcile
from .periods import AreaBands
from .redraw import StripRedraw
from .scoring import SplitWeights
from .threads import in_threads

__all__ = [
    "CURVED_SPLIT",
    "LOW_LEVEL_FT",
    "NO_STRAIGHT_SPLIT",
    "STRIP_SPLIT",
    "WINDOW_HOURS",
    "Area",
    "Field",
    "IssuedBand",
    "Piece",
    "Solution",
    "load_areas",
    "solve",
    "solve_area",
    "time_partitions",
    "window_for",
]

TIGHTEN_STEP = 1.0
"""hPa by which an area is banded more strictly each time its neighbours need room."""

LEAST_TOLERANCE = 1.0
"""An area is never banded more strictly than to this many hPa."""

MAX_WORKERS = 8

MOST_BANDS_REDRAWN = 9
"""Most bands in one period for which straight lines are tried again on a
stricter banding. With more, every line has little room and all of them have
to hold at once: none did in 90 windows tried, and finding that out took most
of a cyclone's solve. The area goes on to be drawn as strips."""


def solve(
    fld: Field,
    areas: list[Area],
    window_start: np.datetime64,
    hours: int = WINDOW_HOURS,
    tol: float = TOLERANCE_HPA,
    max_diff: int = MAX_NEIGHBOUR_DIFF_HPA,
    low_level_ft: float = LOW_LEVEL_FT,
    bin_width: float = 0.1,
    refine_factor: int = REFINE,
    points: Gazetteer | None = None,
    weights: SplitWeights | str | dict | None = None,
    workers: int | None = None,
    coarse: int | None = None,
) -> Solution:
    """Solve every area for one validity window and reconcile neighbours.

    ``points`` are named places that split lines may run through, and
    ``weights`` how splits are scored (:mod:`areaqnh.scoring`).

    ``workers`` threads give the same answer as one. The default is
    ``AREAQNH_WORKERS`` or, if that is not set, one for each CPU up to
    :data:`MAX_WORKERS`.

    ``coarse`` (default ``AREAQNH_COARSE``, or 0 for off) solves on fewer
    sample points first: that many per grid step instead of
    ``refine_factor``. It is quicker, and can give a different forecast. The
    answer is checked on the full grid; when it is out there, the window is
    solved again on that.
    """
    if workers is None:
        workers = int(os.environ.get("AREAQNH_WORKERS") or min(os.cpu_count() or 1, MAX_WORKERS))
    if coarse is None:
        coarse = int(os.environ.get("AREAQNH_COARSE") or 0)
    window = window_for(window_start, hours)
    settings = Settings(tol, max_diff, bin_width, points, SplitWeights.parse(weights))

    def solve_on(factor: int) -> Solution:
        return _WindowSolver(fld, areas, window, settings, low_level_ft, factor, max(int(workers), 1)).solve()

    if 0 < coarse < refine_factor:
        checked = check_on_full_grid(fld, areas, solve_on(coarse), tol, low_level_ft, refine_factor)
        if checked is not None:
            return checked
        progress.emit("note", text="The coarse grid's answer was out on the full grid, so solving again on that.")
        if (record := trace.active()) is not None:
            record.clear()
    return solve_on(refine_factor)


def solve_area(
    fld: Field,
    area: Area,
    start: np.datetime64,
    end: np.datetime64,
    tol: float = TOLERANCE_HPA,
    max_diff: int = MAX_NEIGHBOUR_DIFF_HPA,
    low_level_ft: float = LOW_LEVEL_FT,
    bin_width: float = 0.1,
    tighten: float = 0,
    points: Gazetteer | None = None,
    weights: SplitWeights | str | dict | None = None,
) -> list[Piece]:
    """Best pieces for one area on its own, with no neighbours considered.

    ``tighten`` bands it that many hPa more strictly than ``tol``.
    """
    grid = AreaGrid(fld, area, low_level_ft)
    settings = Settings(tol, max_diff, bin_width, points, SplitWeights.parse(weights))
    return [final_piece(grid, p, settings) for p in AreaBands(grid, start, end, settings).pieces(tighten)]


Link = tuple[tuple[str, np.datetime64, int], tuple[str, np.datetime64, int]]
"""Two bands, each by its area, the start of its period and its place in the piece."""


class _WindowSolver:
    """One solve of one window.

    When no values keep every pair of touching bands within the limit, an
    area at the clash is given more room: its high ground is split off, or
    it is banded more strictly, into narrower bands that each accept more
    values.
    """

    def __init__(self, fld: Field, areas: list[Area], window: tuple[np.datetime64, np.datetime64], settings: Settings,
                 low_level_ft: float, factor: int, workers: int):
        self.areas = areas
        self.window = window
        self.settings = settings
        self.workers = workers
        progress.stage("values")
        grids = in_threads(lambda a: AreaGrid(fld, a, low_level_ft, factor), areas, workers)
        self.grids = {a.id: grid for a, grid in zip(areas, grids)}
        self.bands = {a.id: AreaBands(grid, *window, settings) for a, grid in zip(areas, grids)}
        self.contacts = Contacts()
        self.drawings = Drawings(self.grids, settings, self.contacts, workers)
        self.tighten = {a.id: 0.0 for a in areas}
        self.split_high = {a.id: False for a in areas}
        self.at_limit: set[str] = set()
        """Areas that would have no forecast if banded any more strictly."""
        self.links: set[Link] = set()
        """Bands found to touch only once their final edges were drawn."""
        in_threads(lambda a: self.bands[a.id].pieces(), areas, workers)

    def solve(self) -> Solution:
        progress.stage("lines")
        final, conflicts = self._meet_neighbour_rule()
        if not conflicts:
            final = self._loosen(final)
            final = self._tighten_curved(final)
        redrawn = StripRedraw(self.grids, self.settings, self.contacts, self.window, self.workers).redraw(final)
        if redrawn is not final:
            for area_id in dict.fromkeys(p.area_id for p in redrawn if STRIP_SPLIT in p.warnings):
                text = "no straight split held, so it was drawn as strips between parallel lines or circles"
                _note(area_id, "strips", text)
            final = redrawn
            conflicts += self._clashes(final, STRIP_SPLIT)
        progress.stage("checks")
        conflicts = list(dict.fromkeys(conflicts)) + check_pieces(self.grids, final, self.settings.tol, self.workers)
        final = [_unissued(p) if p.curved else p for p in final]
        conflicts += [f"area {p.area_id} {p.period}: {'; '.join(p.warnings)}" for p in final if not p.bands]
        self._record()
        return Solution(*self.window, final, conflicts)

    # --- the neighbour rule ----------------------------------------------------

    def _meet_neighbour_rule(self) -> tuple[list[Piece], list[str]]:
        """Final pieces, and what still clashes when no change to the areas helps."""
        max_diff = self.settings.max_diff
        while True:
            pieces = self._pieces()
            try:
                self._reconcile(pieces)
            except InfeasibleError as clash:
                if self._make_room(pieces, clash):
                    continue
                at = pieces[clash.node[0]]
                final = self.drawings.draw(pieces)
                conflict = f"area {at.area_id} {at.period}: neighbour rule cannot be met ({clash})"
                return final, [conflict, *self._clashes(final)]
            final = self.drawings.draw(pieces)
            breaks = self.contacts.breaks(final, max_diff)
            if not breaks:
                return final, []
            if not self._link(pieces, final, breaks):
                return final, describe_breaks(final, breaks, max_diff)

    def _pieces(self) -> list[Piece]:
        """Every area as banded now, with values still to be set."""
        return [
            p.copy()
            for a in self.areas
            for p in self.bands[a.id].pieces(self.tighten[a.id], self.split_high[a.id])
        ]

    def _reconcile(self, pieces: list[Piece]) -> None:
        index = {(p.area_id, p.start): i for i, p in enumerate(pieces)}
        linked = [
            ((index[a[:2]], a[2]), (index[b[:2]], b[2])) for a, b in self.links if a[:2] in index and b[:2] in index
        ]
        reconcile(pieces, self.contacts.edges(pieces) + linked, self.settings.max_diff)

    def _redrawn(self) -> list[Piece] | None:
        """The final pieces as the areas are banded now, or ``None`` when they break the neighbour rule."""
        pieces = self._pieces()
        try:
            self._reconcile(pieces)
        except InfeasibleError:
            return None
        final = self.drawings.draw(pieces)
        return None if self.contacts.breaks(final, self.settings.max_diff) else final

    def _make_room(self, pieces: list[Piece], clash: InfeasibleError) -> bool:
        """Change the banding of an area at the clash; False when none can change any more.

        Splitting high ground off adds one band, where a stricter banding
        changes the whole area, so every such split goes first.
        """
        i = clash.node[0]
        culprit = pieces[i].area_id
        candidates = [culprit] + [p.area_id for p in self.contacts.next_to(pieces, i) if p.area_id != culprit]
        why = _clash_in_words(pieces, str(clash))
        for area_id in candidates:
            if self._can_split_high(area_id):
                self.split_high[area_id] = True
                self._unlink(area_id)
                _note(area_id, "high ground", f"split off its high ground to meet the neighbour rule: {why}")
                return True
        for area_id in candidates:
            if self._can_tighten(area_id):
                self.tighten[area_id] += TIGHTEN_STEP
                self._unlink(area_id)
                text = f"banded {self.tighten[area_id]:g} hPa stricter to meet the neighbour rule: {why}"
                _note(area_id, "tighten", text)
                return True
        _note(culprit, "conflict", f"neighbour rule could not be met: {why}")
        return False

    def _can_split_high(self, area_id: str) -> bool:
        return not self.split_high[area_id] and any(
            p.high_ground_split for p in self.bands[area_id].pieces(self.tighten[area_id], split_high=True)
        )

    def _can_tighten(self, area_id: str) -> bool:
        """Whether one step more still gives every period a forecast. An area that ran out once stays as it is."""
        tighten = self.tighten[area_id] + TIGHTEN_STEP
        if area_id in self.at_limit or self.settings.tol - tighten < LEAST_TOLERANCE - 1e-9:
            return False
        if all(p.bands for p in self.bands[area_id].pieces(tighten)):
            return True
        self.at_limit.add(area_id)
        return False

    def _link(self, pieces: list[Piece], final: list[Piece], breaks: list[tuple[BandId, BandId]]) -> bool:
        """Hold the bands behind each clash to the limit from now on; False when all of them were already."""
        added = False
        for (ia, ja), (ib, jb) in breaks:
            va, vb = final[ia].bands[ja].value, final[ib].bands[jb].value
            for m, a in enumerate(pieces[ia].bands):
                for n, b in enumerate(pieces[ib].bands):
                    link = (pieces[ia].area_id, pieces[ia].start, m), (pieces[ib].area_id, pieces[ib].start, n)
                    if (a.value, b.value) == (va, vb) and link not in self.links:
                        self.links.add(link)
                        added = True
                        _note(
                            pieces[ia].area_id, "redrawn edge",
                            f"its {va} band met area {pieces[ib].area_id}'s {vb} once the lines were drawn; "
                            "held to the neighbour rule and solved again",
                        )
        return added

    def _unlink(self, area_id: str) -> None:
        """Drop the links of an area whose banding changed, and its bands' places with it."""
        self.links = {link for link in self.links if area_id not in (link[0][0], link[1][0])}

    def _clashes(self, final: list[Piece], note: str | None = None) -> list[str]:
        """Clashes left in ``final``; with ``note``, only those of a piece that carries it."""
        breaks = self.contacts.breaks(final, self.settings.max_diff)
        if note is not None:
            breaks = [b for b in breaks if note in final[b[0][0]].warnings or note in final[b[1][0]].warnings]
        return describe_breaks(final, breaks, self.settings.max_diff)

    # --- after the neighbour rule is met ---------------------------------------

    def _loosen(self, final: list[Piece]) -> list[Piece]:
        """Undo changes that are no longer needed now that others were made."""
        for area_id in sorted((a for a, t in self.tighten.items() if t > 0), key=lambda a: -self.tighten[a]):
            was = self.tighten[area_id]
            levels = np.arange(0.0, was - 1e-9, TIGHTEN_STEP).tolist()
            looser = self._first_that_holds(area_id, [(level, self.split_high[area_id]) for level in levels])
            if looser is not None:
                final = looser
                text = f"stepped back to {self.tighten[area_id]:g} hPa stricter (from {was:g}): still meets every rule"
                _note(area_id, "relax", text)
        for area_id in [a for a, split in self.split_high.items() if split]:
            whole = self._first_that_holds(area_id, [(self.tighten[area_id], False)])
            if whole is not None:
                final = whole
                _note(area_id, "relax", "high ground split no longer needed: dropped")
        return final

    def _tighten_curved(self, final: list[Piece]) -> list[Piece]:
        """Band areas whose lines follow the isobars more strictly.

        Narrower bands leave the values more room, and a straight line may then hold.
        """
        for area_id in sorted({p.area_id for p in final if p.curved}):
            n_curved = sum(p.curved for p in final)
            straighter = self._first_that_holds(
                area_id, self._stricter(area_id), lambda pieces, n=n_curved: sum(p.curved for p in pieces) < n
            )
            if straighter is not None:
                final = straighter
                text = f"banded {self.tighten[area_id]:g} hPa stricter so a straight split could be drawn"
                _note(area_id, "tighten", text)
        return final

    def _stricter(self, area_id: str) -> Iterator[tuple[float, bool]]:
        """Stricter bandings of an area, a step at a time, until a period has too many bands to be worth drawing."""
        while self._can_tighten(area_id):
            tighten, split_high = self.tighten[area_id] + TIGHTEN_STEP, self.split_high[area_id]
            if any(len(p.bands) > MOST_BANDS_REDRAWN for p in self.bands[area_id].pieces(tighten, split_high)):
                return
            yield tighten, split_high

    def _first_that_holds(
        self, area_id: str, bandings: Iterable[tuple[float, bool]],
        good: Callable[[list[Piece]], bool] = lambda pieces: True,
    ) -> list[Piece] | None:
        """Band one area each way in turn, until the whole solution keeps the neighbour rule and is ``good``.

        ``bandings`` are ``(tighten, split high)``. When none works, the area stays as it was.
        """
        was = self.tighten[area_id], self.split_high[area_id], self.links
        self._unlink(area_id)
        for banding in bandings:
            self.tighten[area_id], self.split_high[area_id] = banding
            final = self._redrawn()
            if final is not None and good(final):
                return final
        self.tighten[area_id], self.split_high[area_id], self.links = was
        return None

    def _record(self) -> None:
        record = trace.active()
        if record is None:
            return
        for area in self.areas:
            pieces = self.bands[area.id].pieces(self.tighten[area.id])
            record.areas[area.id] = {
                "tighten": float(self.tighten[area.id]),
                "split_high": self.split_high[area.id],
                "time_splits": (pieces[0].trace or {}).get("time_splits"),
            }


def _unissued(piece: Piece) -> Piece:
    """A curved piece as reported: no forecast, for a forecaster to set by hand."""
    notes = [w for w in piece.warnings if w != CURVED_SPLIT]
    return Piece(piece.area_id, piece.start, piece.end, [], [], [*notes, NO_STRAIGHT_SPLIT], trace=piece.trace)


def _clash_in_words(pieces: list[Piece], message: str) -> str:
    """A neighbour clash with each ``(piece, band)`` in it named by its area and values."""

    def name(node: re.Match) -> str:
        piece = pieces[int(node[1])]
        band = piece.bands[int(node[2])].band
        accepts = f"{band.lower}" if band.lower == band.upper else f"{band.lower}-{band.upper}"
        return f"area {piece.area_id}'s band that accepts {accepts}"

    return re.sub(r"\((\d+), (\d+)\)", name, message).replace("cannot be within", "can't be within")


def _note(area_id: str, kind: str, text: str) -> None:
    """Report one change made for the neighbours, and write it in the trace."""
    # Which bands clashed, after the colon, is too long to read as it goes by.
    progress.emit("note", id=area_id, text=f"Area {area_id}: {text.split(': ')[0]}.")
    record = trace.active()
    if record is not None:
        record.event(area_id, kind, text)
