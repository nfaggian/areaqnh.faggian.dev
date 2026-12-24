"""The solver's inner loops in C (``_kernels.c``), for speed only.

Every caller has a numpy version of the same step, or does without one that
only saves time, for when :data:`kernels` is ``None``: no C compiler at
install time, Windows, ``AREAQNH_NATIVE=0``, or a build older than
``_kernels.c``. Both give the same forecast.

Lines and polygon edges are passed as four arrays ``(x0, y0, x1, y1)``.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np


def _load():
    if os.environ.get("AREAQNH_NATIVE", "1") == "0":
        return None
    try:
        from . import _kernels
    except ImportError:
        return None
    source = Path(__file__).with_name("_kernels.c")
    if source.exists() and hashlib.sha256(source.read_bytes()).hexdigest() != _kernels.SOURCE_SHA256:
        return None  # compiled from another version of the source
    return _kernels


kernels = _load()


def _f8(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64)


def _i8(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.int64)


def _u1(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.uint8)


# --- fields on a grid ------------------------------------------------------


def refine(grid, factor: int) -> np.ndarray:
    """Bilinear supersample, ``factor`` steps for each step of ``grid``."""
    ny, nx = grid.shape
    out = np.empty(((ny - 1) * factor + 1, (nx - 1) * factor + 1))
    kernels.refine(_f8(grid), factor, out)
    return out


def bilinear(grid, origin, x, y) -> np.ndarray:
    """``grid`` at points; ``origin`` is ``(x0, 1 / dx, y0, 1 / dy)`` of an even grid."""
    out = np.empty(x.size)
    kernels.bilinear(_f8(grid), *origin, _f8(x), _f8(y), out)
    return out


def components(labels) -> np.ndarray:
    """4-neighbour components of equal labels, named by their smallest flat index; -1 where a label is negative."""
    out = np.empty(labels.shape, dtype=np.int64)
    kernels.components(_i8(labels), out)
    return out


def fold_strays(labels, field, low, hi, lo, values, tol, max_diff, edges) -> bool:
    """One round of :func:`areaqnh.isobars.fold_strays` on ``labels`` and ``field``, in place; whether a piece moved."""
    return bool(kernels.fold_strays(labels, components(labels), _u1(low), _f8(hi), _f8(lo), _f8(values), field,
                                    float(tol), int(max_diff), int(edges)))


def distance_to(mask, sx: float, sy: float) -> np.ndarray:
    """8-neighbour chamfer distance to the nearest True cell."""
    out = np.empty(mask.shape)
    kernels.distance_to(_u1(mask), sx, sy, out)
    return out


def low_centres(field, reach: int) -> np.ndarray:
    """Where ``field`` is lowest within ``reach`` nodes each way, not counting its border."""
    out = np.empty(field.shape, dtype=np.uint8)
    kernels.low_centres(_f8(field), reach, out)
    return out.astype(bool)


# --- polygons, lines and points --------------------------------------------


def polygon_mask(corners, edges, x, y, near: float) -> np.ndarray:
    """Grid of 1 inside the polygon, 0 outside, 2 within ``near`` of an edge or corner (rising axes)."""
    out = np.empty((y.size, x.size), dtype=np.uint8)
    kernels.polygon_mask(*edges, _f8(corners[:, 0]), _f8(corners[:, 1]), _f8(x), _f8(y), near, out)
    return out


def points_in_polygon(edges, x, y, near: float) -> np.ndarray:
    """1 inside, 0 outside, -1 within ``near`` of an edge."""
    out = np.empty(x.size, dtype=np.int8)
    kernels.points_in_polygon(*edges, _f8(x), _f8(y), near, out)
    return out


def cells_in_polygon(corners, edges, rows, claimed, south, north, near: float) -> tuple[np.ndarray, np.ndarray]:
    """Cells of ``rows`` (:class:`areaqnh.cells.CellRows`) inside the polygon, and those too near an edge to say.

    Both are in order and leave out the cells marked in ``claimed``.
    """
    inside, doubt = kernels.cells_in_polygon(
        *edges, _f8(corners[:, 0]), _f8(corners[:, 1]), rows.uy, rows.ux, rows.cum, rows.start,
        None if claimed is None else _u1(claimed), float(south), float(north), near,
    )
    return np.frombuffer(inside, dtype=np.int64).copy(), np.frombuffer(doubt, dtype=np.int64).copy()


def cells_near(segments, rows, dist: float) -> np.ndarray:
    """Cells of ``rows`` within ``dist`` of any of ``segments``, in order."""
    found = kernels.cells_near(*segments, rows.uy, rows.ux, rows.cum, rows.start, _f8(rows.x), _f8(rows.y), dist)
    return np.frombuffer(found, dtype=np.int64).copy()


def any_point_near(x, y, segments, dist: float) -> bool:
    return bool(kernels.any_point_near(_f8(x), _f8(y), *segments, dist))


# --- bands and their errors ------------------------------------------------


def bin_value_costs(samples, bin_of, n_bins: int, first_value: int, n_values: int) -> np.ndarray:
    """See :func:`areaqnh.bands.bin_value_costs`."""
    out = np.empty((n_bins, n_values))
    kernels.bin_value_costs(_f8(samples), _i8(bin_of), int(first_value), out)
    return out


def cheapest_bandings(bin_hi, bin_lo, prefix, tol, first_value, max_diff, extra) -> dict | None:
    """``{band count: (cost, [(first bin, end bin, value index), ...])}`` for :func:`areaqnh.bands.banding_options`."""
    return kernels.cheapest_bandings(_f8(bin_hi), _f8(bin_lo), _f8(prefix), float(tol), int(first_value), int(max_diff),
                                     int(extra))


def band_error_sums(value, cell_band, band: int, samples) -> tuple[float, float, float, int]:
    """Sum of ``|v - q|``, sum of ``v - q``, worst ``|v - q|`` and count, over the cells in one band."""
    return kernels.band_error_sums(float(value), _i8(cell_band), band, _f8(samples))


def edge_worst(rings, spacing, bounds, segments, near, elev, hi, lo, origin, low_level_ft, any_height, value) -> float:
    """Worst error of ``value`` at the low-level points every ``spacing`` along ``rings`` that lie near ``segments``."""
    return kernels.edge_worst(*rings, spacing, *bounds, *segments, near, elev, hi, lo, *origin, float(low_level_ft),
                              int(any_height), float(value))


def edge_beyond(rings, spacing, bounds, elev, hi, lo, origin, low_level_ft, any_height, value, limit):
    """The points along ``rings`` out by more than ``limit``, as ``(x, y)``; ``None`` when a value is not a number."""
    found = kernels.edge_beyond(*rings, spacing, *bounds, elev, hi, lo, *origin, float(low_level_ft), int(any_height),
                                float(value), float(limit))
    if found is None:
        return None
    return tuple(np.frombuffer(a, dtype=np.float64).copy() for a in found)


# --- drawings of split lines -----------------------------------------------


def drawing_can_hold(x, y, cell_map, hi, lo, values, segments, limit, near, step_x, step_y) -> bool:
    """False when cells joined without crossing a line have no value of ``values`` within ``limit`` of them all."""
    return bool(kernels.drawing_can_hold(x, y, cell_map, hi, lo, _f8(values), *segments, limit, near, step_x, step_y))


def circle_chain(ring_hi, ring_lo, radii_nm, targets, within, crosses, values, inner, tail_hi, tail_lo, extra, pad,
                 outer, max_diff, tol, extra_cost):
    """The chain for :class:`areaqnh.circles.CircleFit`: ``[(circle, radius index, lowest, highest)]`` or ``None``."""
    return kernels.circle_chain(
        _f8(ring_hi), _f8(ring_lo), _i8(radii_nm), _f8(targets), _u1(within), _u1(crosses), _i8(values), _i8(inner),
        _f8(tail_hi), _f8(tail_lo), int(extra), int(pad), int(outer), int(max_diff), float(tol), float(extra_cost),
    )


def point_tables(ny, nx, n_times, x0, dx, y0, dy, arrays: dict):
    """What :func:`point_test` needs about one area and period; ``arrays`` is described in ``_kernels.c``."""
    return kernels.point_tables(ny, nx, n_times, x0, dx, y0, dy, arrays)


def point_test(tables, corners, line_at, ring, sides, side_at, tol: float):
    """``(status, sums, needed)`` for one drawing: see :mod:`areaqnh.pointtest`."""
    sums, needed = np.zeros(5), np.zeros(ring.size, dtype=np.int32)
    status = kernels.point_test(tables, corners, line_at, ring, sides, side_at, tol, sums, needed)
    return status, sums, needed


# --- strips ----------------------------------------------------------------


def centre_scores(centres, x, y, hi, lo, room: float, ring_km: float):
    """Per centre: rings that span more than ``room``, strips a simple cover needs, widest span."""
    n = len(centres)
    wide, strips, span = np.empty(n, dtype=np.int64), np.empty(n, dtype=np.int64), np.empty(n)
    at = _f8(centres)
    kernels.centre_scores(
        _f8(at[:, 0]), _f8(at[:, 1]), _f8(x), _f8(y), _f8(hi), _f8(lo), room, ring_km, wide, strips, span
    )
    return wide, strips, span


def slab_stats(f, hi, lo, mid, depth, first, width, margin, n_slabs: int, rows: int) -> np.ndarray:
    """``(4, rows, n_slabs)``: highest, lowest, count and sum of ``mid`` per slab, by depth."""
    out = np.empty((4, rows, n_slabs))
    kernels.slab_stats(_f8(f), _f8(hi), _f8(lo), _f8(mid), None if depth is None else _i8(depth),
                       float(first), float(width), float(margin), out)
    return out


def strip_table(high, low, count, total, nb_lo, nb_hi, tol, moves, first_value, n_values, n_all, value_cost, block):
    """See :func:`areaqnh.strips.planning.StripTable`."""
    shape = high.size + 1, n_values
    cost, start = np.empty(shape), np.empty(shape, dtype=np.int64)
    a, b, bonus = (0, 0, None) if block is None else block
    kernels.strip_table(
        *[_f8(v) for v in (high, low, count, total, nb_lo, nb_hi)], float(tol), np.array(moves, dtype=np.int32),
        float(first_value), float(n_all), value_cost, a, b, None if bonus is None else _f8(bonus), cost, start,
    )
    return cost, start
