"""The issued shape of every piece, drawn from its final values."""

from __future__ import annotations

import dataclasses

import numpy as np

from . import progress, trace
from .grid import AreaGrid
from .isobars import draw_isobars, fold_strays
from .message import plan
from .model import CURVED_SPLIT, Piece, Settings
from .neighbours import Contacts
from .splits import straight_split
from .threads import in_threads

FOLDS = {"edges": (True, False), "interior": (False,), "none": ()}
"""Which stray pieces of a band are folded into the band around them: for
each of the ways tried in turn, whether pieces at the area's edge are too."""


def final_piece(grid: AreaGrid, piece: Piece, settings: Settings, fold: str = "edges") -> Piece:
    """``piece`` redrawn from its final values.

    Every point takes the value with the smallest error there, which is
    never worse than the band the banding had put it in. Bands that ended
    with one value merge, and a value with no region of its own is dropped.
    """
    if not piece.bands or piece.high_ground_split:
        return piece.copy()
    values = piece.values
    hi, lo = grid.hi_lo(piece.start, piece.end)
    mid = (hi + lo) / 2
    if settings.weights.part > 0:
        for at_edge in FOLDS[fold]:
            folded = fold_strays(grid, values, mid, hi, lo, settings, at_edge)
            if np.array_equal(folded, mid):
                break
            drawn = _draw(grid, piece, values, folded, hi, lo, settings)
            if not plan(drawn)[1]:
                return drawn
    return _draw(grid, piece, values, mid, hi, lo, settings)


def _draw(grid: AreaGrid, piece: Piece, values: list[int], mid, hi, lo, settings: Settings) -> Piece:
    """``values`` cut along the contours of ``mid``, and those made straight if they can be."""
    bands, lines = draw_isobars(grid, values, mid, hi, lo, settings.tol)
    logs: list[trace.SnapLog] = []
    drawn = straight_split(grid, piece, bands, lines, settings, logs) if len(bands) > 1 else None
    if drawn is None:
        notes = [CURVED_SPLIT] if len(bands) > 1 else []
        drawn = Piece(piece.area_id, piece.start, piece.end, bands, lines, notes)
    record = None
    if trace.active() is not None:
        record = {
            "tighten": (piece.trace or {}).get("tighten"),
            "drawn_from": values,
            "isobar_lines": [trace.coords(line, tolerance=0.01) for line in lines],
            "snaps": [log.to_dict() for log in logs],
        }
    return dataclasses.replace(drawn, warnings=[*piece.warnings, *drawn.warnings], trace=record)


class Drawings:
    """Final drawings of one solve. The neighbour step asks again and again, mostly for the same ones."""

    def __init__(self, grids: dict[str, AreaGrid], settings: Settings, contacts: Contacts, workers: int):
        self.grids = grids
        self.settings = settings
        self.contacts = contacts
        self.workers = workers
        self._drawn: dict[tuple, Piece] = {}

    def draw(self, pieces: list[Piece]) -> list[Piece]:
        """Every piece as issued, stray pieces of a band folded away where that is safe.

        Folding at an area's edge can make bands of two areas touch that
        are too far apart. Pieces in such a clash are redrawn folding only
        inside the area, then not at all, before the clash is left to the
        neighbour step.
        """
        self._draw_ahead(pieces, "edges")
        final = [self._one(p, "edges") for p in pieces]
        for fold in ("interior", "none"):
            clashing = {i for pair in self.contacts.breaks(final, self.settings.max_diff) for i, _ in pair}
            if not clashing:
                break
            self._draw_ahead([pieces[i] for i in clashing], fold)
            for i in clashing:
                final[i] = self._one(pieces[i], fold)
        return final

    def _one(self, piece: Piece, fold: str) -> Piece:
        if not piece.bands or piece.high_ground_split:
            return self._make(piece, fold)
        key = self._key(piece, fold)
        if key not in self._drawn:
            self._drawn[key] = self._make(piece, fold)
        return self._drawn[key].copy()

    def _make(self, piece: Piece, fold: str) -> Piece:
        with progress.region(piece.area_id, "lines"):
            return final_piece(self.grids[piece.area_id], piece, self.settings, fold)

    @staticmethod
    def _key(piece: Piece, fold: str) -> tuple:
        """All that the drawing depends on, besides the settings."""
        return piece.area_id, piece.start, piece.end, tuple(piece.values), tuple(piece.warnings), fold

    def _draw_ahead(self, pieces: list[Piece], fold: str) -> None:
        """Draw the pieces that have a split side by side, for :meth:`_one` to find."""
        new = [
            p for p in pieces
            if len(p.values) > 1 and not p.high_ground_split and self._key(p, fold) not in self._drawn
        ]
        in_threads(lambda p: self._one(p, fold), new, self.workers)
