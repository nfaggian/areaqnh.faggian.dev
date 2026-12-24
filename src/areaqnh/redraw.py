"""Areas whose split could only be drawn along the isobars, drawn again as strips.

Lines that wander along the isobars are no valid forecast: no message can
describe them. :mod:`areaqnh.strips` can always describe its drawings.
"""

from __future__ import annotations

import itertools
import threading

import numpy as np

from . import progress
from .grid import AreaGrid
from .model import CURVED_SPLIT, STRIP_SPLIT, Piece, Settings, time_partitions
from .neighbours import Contacts, boxes_meet
from .strips import strip_piece
from .threads import in_threads

Period = tuple[np.datetime64, np.datetime64]

ALL_ORDERS = 3
"""With more curved areas than this, only two orders of them are tried."""


class StripRedraw:
    """Redraws the curved areas of one solution as strips.

    The other areas keep their bands and values, and each strip is held
    within the neighbour limit of every band it touches. The strips of one
    area then bind those of the next.
    """

    def __init__(
        self, grids: dict[str, AreaGrid], settings: Settings, contacts: Contacts, window: Period, workers: int
    ):
        self.grids = grids
        self.settings = settings
        self.contacts = contacts
        self.window = window
        self.workers = workers
        self._drawn: dict[tuple, tuple[list, Piece | None]] = {}
        self._lock = threading.Lock()

    def redraw(self, final: list[Piece]) -> list[Piece]:
        """``final`` with as few curved pieces left as can be."""
        curved = list(dict.fromkeys(p.area_id for p in final if p.curved))
        if not curved:
            return final
        orders = itertools.permutations(curved) if len(curved) <= ALL_ORDERS else [curved, curved[::-1]]
        best, fewest_left = final, len(curved) + 1
        for order in orders:
            pieces, left = final, 0
            for area_id in order:
                drawn = self._redraw_area(pieces, area_id)
                if drawn is None:
                    left += 1
                else:
                    pieces = drawn
            if left < fewest_left:
                best, fewest_left = pieces, left
            if not left:
                break
        for area_id in curved:
            if any(p.area_id == area_id and p.curved for p in best):
                best = self._search_area(best, area_id) or best
        return best

    def _redraw_area(self, pieces: list[Piece], area_id: str) -> list[Piece] | None:
        """``pieces`` with one area's curved ones as strips.

        Each over its own period first. If one can't be drawn, the window
        is split in time again, fewest periods first, and every period
        without a straight forecast already is drawn as strips.
        """
        mine = [p for p in pieces if p.area_id == area_id]
        curved = [p for p in mine if p.curved]
        strips = self._draw_all(pieces, area_id, [((p.start, p.end), p.warnings) for p in curved])
        if None not in strips:
            new = iter(strips)
            return _with_area(pieces, area_id, [next(new) if p.curved else p for p in mine])
        have: dict[Period, Piece | None] = {(p.start, p.end): p for p in mine if p.bands and not p.curved}
        have |= {(p.start, p.end): p for p in strips if p is not None}
        for _, group in itertools.groupby(time_partitions(*self.window), key=len):
            partitions = list(group)
            if self.workers > 1:
                missing = list(dict.fromkeys(s for partition in partitions for s in partition if s not in have))
                have |= zip(missing, self._draw_all(pieces, area_id, [(period, []) for period in missing]))
            for partition in partitions:
                found = self._each_period(partition, have, lambda period: self._draw(pieces, area_id, period, []))
                if found is not None:
                    return _with_area(pieces, area_id, found)
        return None

    def _search_area(self, pieces: list[Piece], area_id: str) -> list[Piece] | None:
        """As :meth:`_redraw_area`, looking closer for a centre of circles where that left nothing."""

        def draw(period: Period) -> Piece | None:
            return self._draw(pieces, area_id, period, []) or self._draw(pieces, area_id, period, [], search=True)

        have: dict[Period, Piece | None] = {
            (p.start, p.end): p for p in pieces if p.area_id == area_id and p.bands and not p.curved
        }
        for partition in time_partitions(*self.window):
            found = self._each_period(partition, have, draw)
            if found is not None:
                return _with_area(pieces, area_id, found)
        return None

    @staticmethod
    def _each_period(partition: list[Period], have: dict[Period, Piece | None], draw) -> list[Piece] | None:
        """A piece for every period, drawing those not in ``have``; ``None`` as soon as one has none."""
        found = []
        for period in partition:
            if period not in have:
                have[period] = draw(period)
            if have[period] is None:
                return None
            found.append(have[period])
        return found

    def _draw_all(self, pieces: list[Piece], area_id: str, jobs: list[tuple[Period, list[str]]]) -> list[Piece | None]:
        # A job on its own gets all the threads; several take one each.
        workers = self.workers if len(jobs) == 1 else 1
        return in_threads(
            lambda job: self._draw(pieces, area_id, *job, workers=workers), jobs, self.workers
        )

    def _draw(
        self, pieces: list[Piece], area_id: str, period: Period, notes: list[str], search: bool = False,
        workers: int = 1,
    ) -> Piece | None:
        """One area and period as strips."""
        around = self._bands_around(pieces, area_id, period)
        notes = [note for note in notes if note != CURVED_SPLIT] + [STRIP_SPLIT]
        key = (area_id, period, tuple(notes), tuple((id(polygon), value) for polygon, value in around), search)
        with self._lock:
            if key in self._drawn:
                return self._drawn[key][1]
        with progress.region(area_id, "strips"):
            piece = strip_piece(
                self.grids[area_id], *period, self.settings, around, contacts=self.contacts, workers=workers,
                search_centre=search,
            )
        if piece is not None:
            piece.warnings = notes
        with self._lock:
            self._drawn[key] = around, piece  # holds on to the polygons, so that their ids stay theirs
        return piece

    def _bands_around(self, pieces: list[Piece], area_id: str, period: Period) -> list[tuple]:
        """``(polygon, value)`` of the bands of other areas that could touch this one in ``period``."""
        box = self.grids[area_id].area.polygon.bounds
        start, end = period
        return [
            (b.polygon, int(b.value))
            for p in pieces
            if p.area_id != area_id and not p.curved and p.start < end and start < p.end
            for b in p.bands
            if not b.polygon.is_empty and boxes_meet(b.polygon.bounds, box, 1e-4)
        ]


def _with_area(pieces: list[Piece], area_id: str, new: list[Piece]) -> list[Piece]:
    """``pieces`` with those of one area replaced, where the first of them stood."""
    at = next(i for i, p in enumerate(pieces) if p.area_id == area_id)
    return pieces[:at] + new + [p for p in pieces[at:] if p.area_id != area_id]
