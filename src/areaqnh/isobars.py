"""The best drawing of a set of values: each point takes the value nearest its QNH.

The error of a value ``v`` at a point is ``max(hi - v, v - lo) = |v - m| +
(hi - lo) / 2`` with ``m = (hi + lo) / 2``. Of two values the one nearer
``m`` is therefore never worse, and the boundary between consecutive values
``a < b`` is the contour of ``m`` at ``(a + b) / 2``.

These contours are too wandering to issue. :mod:`areaqnh.splits` uses them,
or the lines from :func:`middle_lines`, as guides for lines that a message
can describe.
"""

from __future__ import annotations

import numpy as np
import shapely
from contourpy import LineType, contour_generator
from shapely.geometry import LineString, MultiLineString
from shapely.geometry.base import BaseGeometry

from . import native
from .bands import Band, feasible_interval, preferred_value
from .geometry import band_polygons, boundary_lines
from .grid import AreaGrid
from .model import IssuedBand, Settings
from .neighbours import boxes_meet

FOLD_ROUNDS = 4
"""Rounds of folding: a fold can leave another stray piece to fold."""


def draw_isobars(grid: AreaGrid, values: list[int], mid, hi, lo, tol: float):
    """Bands of ``values`` cut along the contours of ``mid``, and the lines between them.

    A value whose region inside the area is empty is left out.
    """
    area = grid.area.polygon
    cuts = [(a + b) / 2 for a, b in zip(values[:-1], values[1:])]
    polygons = band_polygons(grid.x, grid.y, mid, cuts, area)
    cell_band = np.searchsorted(np.asarray(cuts), mid[grid.cells], side="left")
    cell_hi, cell_lo = hi[grid.cells], lo[grid.cells]
    bands = []
    for j, (value, polygon) in enumerate(zip(values, polygons)):
        if polygon.is_empty or polygon.area <= 1e-9:
            continue
        held = cell_band == j
        bands.append(IssuedBand(value, band_holding(value, cell_hi[held], cell_lo[held], tol), polygon))
    lines: list[BaseGeometry | None] = []
    if len(bands) > 1:
        contours = contour_generator(x=grid.x, y=grid.y, z=mid, line_type=LineType.Separate)
        area_edge = area.buffer(1e-9, quad_segs=2)
        for a, b in zip(bands[:-1], bands[1:]):
            level = (a.value + b.value) / 2
            lines.append(as_one_line(boundary_lines(contours, level, area_edge)))
    return bands, lines


def as_one_line(parts: list[LineString]) -> BaseGeometry | None:
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else MultiLineString(parts)


def band_holding(value: int, hi: np.ndarray, lo: np.ndarray, tol: float) -> Band:
    """The record of a band that takes ``value`` at cells with these extremes."""
    if hi.size == 0:
        return Band(value, value, value, value, float(value), float(value), np.nan, np.nan, 0)
    band_hi, band_lo = float(hi.max()), float(lo.min())
    lower, upper = feasible_interval(band_hi, band_lo, tol)
    mid = (hi + lo) / 2
    return Band(
        value=value,
        lower=lower,
        upper=upper,
        preferred=preferred_value(band_hi, band_lo, lower, upper),
        hi=band_hi,
        lo=band_lo,
        m_min=float(mid.min()),
        m_max=float(mid.max()),
        n_cells=int(hi.size),
    )


# --- folding stray pieces ----------------------------------------------------


def fold_strays(grid: AreaGrid, values: list[int], mid, hi, lo, settings: Settings, at_edge: bool) -> np.ndarray:
    """``mid`` changed so that stray pieces of a band join the band around them.

    Giving each point its best value can leave islands and second pieces.
    Each piece of a value other than its largest takes the value it borders
    most, when that is still within the tolerance at every low-level point
    of the piece and within the neighbour limit of every other value the
    piece touches. Contours of the field returned give the new boundaries.
    Without ``at_edge``, only pieces wholly inside the area are folded.
    """
    if len(values) < 2:
        return mid
    vals = np.asarray(values, dtype=float)
    labels = np.where(grid.inside, np.searchsorted((vals[:-1] + vals[1:]) / 2, mid, side="left"), -1)
    out = mid.copy()
    fold_once = native.fold_strays if native.kernels is not None else _fold_once
    for _ in range(FOLD_ROUNDS):
        if not fold_once(labels, out, grid.low, hi, lo, vals, settings.tol, settings.max_diff, at_edge):
            break
    return out


def _fold_once(labels, field, low, hi, lo, values, tol, max_diff, at_edge) -> bool:
    """One round of folding on ``labels`` and ``field``, in place. True when any piece moved."""
    parts = components(labels)
    ids, sizes = np.unique(parts[parts >= 0], return_counts=True)
    kinds = labels.ravel()[ids]
    largest: dict[int, int] = {}  # per value: position in ids of its largest piece, the first of equals
    for n, kind in enumerate(kinds.tolist()):
        if kind not in largest or sizes[n] > sizes[largest[kind]]:
            largest[kind] = n
    moved = False
    for n in np.argsort(sizes, kind="stable").tolist():
        if largest[int(kinds[n])] != n:
            moved |= _fold_piece(parts == ids[n], labels, field, low, hi, lo, values, tol, max_diff, at_edge)
    return moved


def _fold_piece(piece, labels, field, low, hi, lo, values, tol, max_diff, at_edge) -> bool:
    padded = np.pad(piece, 1)
    around = (padded[:-2, 1:-1] | padded[2:, 1:-1] | padded[1:-1, :-2] | padded[1:-1, 2:]) & ~piece
    if not at_edge:
        on_grid_edge = piece[0].any() or piece[-1].any() or piece[:, 0].any() or piece[:, -1].any()
        if on_grid_edge or (labels[around] < 0).any():
            return False
    beside, counts = np.unique(labels[around & (labels >= 0)], return_counts=True)
    points = piece & low
    for nb in beside[np.argsort(-counts)]:
        v = values[nb]
        if points.any() and max((hi[points] - v).max(), (v - lo[points]).max()) > tol + 1e-9:
            continue
        if any(abs(values[other] - v) > max_diff for other in beside if other != nb):
            continue
        labels[piece] = nb
        field[piece] = v
        return True
    return False


def components(labels: np.ndarray) -> np.ndarray:
    """4-neighbour components of equal labels, each named by its smallest flat index; -1 where a label is negative."""
    if native.kernels is not None:
        return native.components(labels)
    index = np.arange(labels.size).reshape(labels.shape)
    down = (labels[1:, :] == labels[:-1, :]) & (labels[1:, :] >= 0)
    right = (labels[:, 1:] == labels[:, :-1]) & (labels[:, 1:] >= 0)
    a = np.concatenate([index[:-1, :][down], index[:, :-1][right]])
    b = np.concatenate([index[1:, :][down], index[:, 1:][right]])
    # Union-find on whole arrays: link the root of each pair's larger end to
    # that of its smaller end, then flatten, until no pair has two roots.
    parent = np.arange(labels.size)
    while True:
        root_a, root_b = parent[a], parent[b]
        apart = root_a != root_b
        if not apart.any():
            return np.where(labels >= 0, parent.reshape(labels.shape), -1)
        a, b, root_a, root_b = a[apart], b[apart], root_a[apart], root_b[apart]
        np.minimum.at(parent, np.maximum(root_a, root_b), np.minimum(root_a, root_b))
        while not np.array_equal(flatter := parent[parent], parent):
            parent = flatter


# --- lines half way between the points that need each value ------------------


def middle_lines(grid: AreaGrid, values: list[int], start, end, tol: float) -> list[LineString]:
    """For each pair of consecutive values, the line in the middle of the room the tolerance leaves.

    That is half way between the low-level points that only the lower value
    fits and those that only the higher one does.
    """
    hi, lo = grid.hi_lo(start, end)
    mid = (hi + lo) / 2
    step_x = float(abs(grid.x[1] - grid.x[0])) * float(np.cos(np.radians(np.mean(grid.y))))
    step_y = float(abs(grid.y[1] - grid.y[0]))
    low = np.zeros_like(grid.cells) if grid.no_low_ground else grid.cells
    area = grid.area.polygon.buffer(1e-9, quad_segs=2)
    shapely.prepare(area)
    out = []
    for a, b in zip(values[:-1], values[1:]):
        lower_half = mid < (a + b) / 2
        need_a = low & lower_half & (b - lo > tol + 1e-9)
        need_b = low & ~lower_half & (hi - a > tol + 1e-9)
        if not need_a.any() or not need_b.any():
            continue
        nearer = distance_to(need_a, step_x, step_y) - distance_to(need_b, step_x, step_y)
        contours = contour_generator(x=grid.x, y=grid.y, z=nearer, line_type=LineType.Separate)
        for xy in contours.lines(0.0):
            if len(xy) < 2 or not boxes_meet((*xy.min(axis=0), *xy.max(axis=0)), area.bounds):
                continue
            for part in shapely.get_parts(LineString(xy).intersection(area)):
                if part.geom_type == "LineString" and part.length > 0:
                    out.append(part)
    return out


def distance_to(mask: np.ndarray, step_x: float, step_y: float) -> np.ndarray:
    """8-neighbour chamfer distance from each cell to the nearest True one."""
    if native.kernels is not None:
        return native.distance_to(mask, step_x, step_y)
    height, width = mask.shape
    # A border of -inf, which no step can lower, saves testing for the edge.
    padded = np.full((height + 2, width + 2), -np.inf)
    padded[1:-1, 1:-1] = np.where(mask, 0.0, np.inf)
    flat = padded.ravel()
    diagonal = float(np.hypot(step_x, step_y))
    row = width + 2
    offsets = np.array([1, -1, row, -row, row + 1, row - 1, -row + 1, -row - 1])[:, None]
    lengths = np.array([step_x, step_x, step_y, step_y] + [diagonal] * 4)[:, None]
    # Only a cell that fell in the last round can lower a neighbour.
    front = np.flatnonzero(flat == 0.0)
    while front.size:
        to = (front + offsets).ravel()
        reached = (flat[front] + lengths).ravel()
        better = reached < flat[to]
        to = to[better]
        np.minimum.at(flat, to, reached[better])
        front = np.unique(to)
    return padded[1:-1, 1:-1].copy()
