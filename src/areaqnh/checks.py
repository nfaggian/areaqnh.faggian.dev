"""The last checks: the accuracy rule on what is issued, at every sample point and along every line."""

from __future__ import annotations

import shapely

from . import progress
from .grid import AreaGrid
from .message import plan
from .model import Area, Field, Piece, Solution
from .threads import in_threads

ROUNDING = 1e-6
"""hPa over the tolerance that is only rounding."""


def check_pieces(grids: dict[str, AreaGrid], pieces: list[Piece], tol: float, workers: int = 1) -> list[str]:
    """Set the checked error of every band, and return a conflict for each value that is out."""

    def check(piece: Piece) -> list[str]:
        with progress.region(piece.area_id, "checks"):
            return _check(grids[piece.area_id], piece, tol)

    return [conflict for found in in_threads(check, pieces, workers) for conflict in found]


def _check(grid: AreaGrid, piece: Piece, tol: float) -> list[str]:
    conflicts = []
    where = f"area {piece.area_id} {piece.period}"
    _measure(grid, piece)
    for band in piece.bands:
        if not grid.no_low_ground and band.checked_error > tol + ROUNDING:
            conflicts.append(
                f"{where}: {band.value} is up to {band.checked_error:.2f} hPa out between grid points (limit {tol:g})"
            )
    # A part of a band that no line separates from the rest of the area
    # can't be written: the text leaves it under the REST value.
    for part, value, rest in plan(piece)[1]:
        error = grid.worst(part, rest, piece.start, piece.end)
        what = f"part of the {value} band has no boundary line to describe it"
        if error > tol + ROUNDING:
            conflicts.append(
                f"{where}: {what}, and REST {rest} would be up to {error:.2f} hPa out there (limit {tol:g})"
            )
        else:
            piece.warnings.append(
                f"{what}; the text gives it REST {rest} (worst error there {error:.2f} hPa) while the map keeps {value}"
            )
    return conflicts


def _measure(grid: AreaGrid, piece: Piece) -> None:
    """Set the worst error of each band, inside it and along its split lines."""
    along = shapely.unary_union(list(piece.part_cutters.values())) if piece.part_cutters else None
    for band in piece.bands:
        band.checked_error = grid.worst(band.polygon, band.value, piece.start, piece.end, along)


def check_on_full_grid(
    fld: Field, areas: list[Area], sol: Solution, tol: float, low_level_ft: float, factor: int
) -> Solution | None:
    """``sol``, solved on a coarser grid, with its errors on the full one.

    ``None`` when a value is out by more than ``tol`` there that the coarse
    grid found within it.
    """
    by_id = {a.id: a for a in areas}
    grids: dict[str, AreaGrid] = {}
    pieces = []
    for coarse in sol.pieces:
        piece = coarse.copy()
        pieces.append(piece)
        if not piece.bands:
            continue
        if piece.area_id not in grids:
            grids[piece.area_id] = AreaGrid(fld, by_id[piece.area_id], low_level_ft, factor)
        grid = grids[piece.area_id]
        _measure(grid, piece)
        if grid.no_low_ground:
            continue
        for before, band in zip(coarse.bands, piece.bands):
            if band.checked_error > tol + ROUNDING and not (before.checked_error or 0.0) > tol + ROUNDING:
                return None
        for part, _, rest in plan(piece)[1]:
            if grid.worst(part, rest, piece.start, piece.end) > tol + ROUNDING:
                return None
    return Solution(sol.window_start, sol.window_end, pieces, list(sol.conflicts))
