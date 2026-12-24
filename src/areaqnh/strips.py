"""A split that can always be written: parallel straight lines, or circles round one centre.

The solver first bands an area along its isobars and then looks for
straight lines or circles that follow them (see :mod:`areaqnh.snapping`).
Where the isobars curve too much for a line of three points and are not
closed either (a cyclone just off the area, a low deepening against the
coast), nothing fits, and the area used to be left without a forecast.

This module works the other way round. It fixes the shape of the split
first and bands the area along it:

* **parallel straight lines**, each written by two points (``A/B``), in
  one of a set of directions;
* **circles round one centre** (``60NM OF X``), the centre being the low
  the isobars curve round, which need not be inside the area;
* **circles inside lines**: circles round the low out to some radius, and
  parallel lines beyond it that leave the circles whole inside one of
  their strips (far from a cyclone the QNH no longer follows circles
  round it).

Circles are tried only when no direction of lines alone holds.

The area becomes a row of strips, one after the other (with a second row,
the rings, inside one of them for circles inside lines). Strips are made as
narrow as the tolerance needs, so with enough of them every strip holds
within ±5 hPa wherever the QNH along a strip, over the period, changes by
less than the tolerance allows. The values are chosen strip by strip so
that strips next to each other are within the neighbour limit of each
other and of every band of the neighbouring areas they touch, and so that
the message can write each strip by the lines either side of it.

Nothing here loosens a rule: a drawing is used only when every low-level
sample point and every point along its split lines is within the
tolerance, touching bands are within the neighbour limit and every strip
is written in the message by its own lines.
"""

from __future__ import annotations

import concurrent.futures
import math
import os

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.geometry.base import BaseGeometry

from . import _native
from .bands import Band, feasible_interval
from .geometry import Gazetteer, format_point, poly_mask_grid
from .snapping import NM_KM, SplitPart, _km_to_deg, _open_cutter, circle_text

try:
    from . import _fast as _fast_mod

    _fast = None if os.environ.get("AREAQNH_NATIVE", "1") == "0" else _fast_mod
except ImportError:  # pragma: no cover - pure-Python fallback
    _fast = None

LINE_DIRECTIONS = 12
"""Directions of parallel lines tried, evenly spread over the half turn."""

SLABS_PER_STEP = 2
"""Places a line may go, per grid step across the area."""

RING_STEP_NM = 5
"""Circle radii are multiples of this many nautical miles."""

CENTRE_REACH_DEG = 8.0
"""How far beyond the area a low is looked for as the centre of circles."""

NAME_RADII_KM = (15.0, 30.0)
"""How far a line may move to pass through named points."""

VALUE_COST = 0.02
"""Cost of 1 hPa of mean error against one more band, when picking strips."""


def _ring(cx: float, cy: float, radius_km: float) -> LineString:
    """A circle on the ground as a closed ring, finer for larger circles."""
    n = 48 if radius_km < 250 else 96 if radius_km < 1000 else 192
    dx, dy = _km_to_deg(cy)
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    coords = np.empty((n + 1, 2))
    coords[:n, 0] = cx + radius_km * dx * np.cos(t)
    coords[:n, 1] = cy + radius_km * dy * np.sin(t)
    coords[n] = coords[0]
    return shapely.linestrings(coords)


class _Family:
    """One shape of split: a function that grows across the strips.

    ``f`` gives its value at points; a split line is a level of it.
    ``levels`` are the places a line may go, in increasing order.
    """

    kind = ""
    slack = 0.0
    """How far a line as drawn may be from its level, in degrees."""

    def f(self, x, y):  # pragma: no cover - interface
        raise NotImplementedError

    def part(self, level: float, zone, area, points, radius_km: float) -> SplitPart | None:  # pragma: no cover
        raise NotImplementedError


class _Lines(_Family):
    kind = "lines"
    slack = 1.0 / 60  # corners are written to the minute

    def __init__(self, angle: float, width: float, area: BaseGeometry):
        self.nx, self.ny = math.cos(angle), math.sin(angle)
        self.width = width
        xy = shapely.get_coordinates(area)
        proj = self.f(xy[:, 0], xy[:, 1])
        k0, k1 = math.floor(proj.min() / width) + 1, math.ceil(proj.max() / width) - 1
        self.levels = [k * width for k in range(k0, k1 + 1)]
        self.margin_scale = 1.0
        minx, miny, maxx, maxy = area.bounds
        self.box = shapely.box(minx - 0.5, miny - 0.5, maxx + 0.5, maxy + 0.5)

    def f(self, x, y):
        return self.nx * np.asarray(x) + self.ny * np.asarray(y)

    def part(self, level, zone, area, points, radius_km):
        # Two points far apart on the line: where it enters and leaves a
        # box round the area. Written to the minute, and drawn as written.
        px, py = self.nx * level, self.ny * level
        tx, ty = -self.ny, self.nx
        reach = 400.0
        long = LineString([(px - tx * reach, py - ty * reach), (px + tx * reach, py + ty * reach)])
        seg = long.intersection(self.box)
        if seg.is_empty or seg.geom_type != "LineString":
            return None
        ends = [seg.coords[0], seg.coords[-1]]
        if radius_km > 0 and points is not None:
            named = _named_ends(points, long, zone, radius_km)
            if named is None:
                return None
            corners, names = named
        else:
            corners = [(round(x * 60) / 60, round(y * 60) / 60) for x, y in ends]
            names = [format_point(x, y) for x, y in corners]
        if names[0] == names[1]:
            return None
        cutter, noding = _open_cutter(corners, zone)
        if cutter is None or cutter.is_empty:
            return None
        return SplitPart(LineString(corners), names, "/".join(names), cutter, noding=noding)

    def side(self, part: SplitPart, x, y):
        (x0, y0), (x1, y1) = part.line.coords[0], part.line.coords[-1]
        s = (x1 - x0) * (np.asarray(y) - y0) - (y1 - y0) * (np.asarray(x) - x0)
        # Positive on the side the family grows towards.
        return s if (x1 - x0) * self.ny - (y1 - y0) * self.nx > 0 else -s


def _named_ends(points: Gazetteer, long: LineString, zone: BaseGeometry, radius_km: float):
    """Two named points close to the line ``long``, far apart, near the zone; or ``None``."""
    table = getattr(points, "_strip_lonlat", None)
    if table is None:
        table = points._strip_lonlat = (
            np.array([loc.lon for loc in points.locations]),
            np.array([loc.lat for loc in points.locations]),
        )
    lon, lat = table
    minx, miny, maxx, maxy = zone.bounds
    pad = 1.0
    box = (lon >= minx - pad) & (lon <= maxx + pad) & (lat >= miny - pad) & (lat <= maxy + pad)
    if not box.any():
        return None
    idx = np.flatnonzero(box)
    (x0, y0), (x1, y1) = long.coords[0], long.coords[-1]
    L = math.hypot(x1 - x0, y1 - y0)
    tx, ty = (x1 - x0) / L, (y1 - y0) / L
    off = (lon[idx] - x0) * -ty + (lat[idx] - y0) * tx  # degrees off the line
    off_km = np.abs(off) * 111.195 * np.hypot(ty * np.cos(np.radians(lat[idx])), tx)
    close = off_km <= radius_km
    if close.sum() < 2:
        return None
    idx = idx[close]
    along = (lon[idx] - x0) * tx + (lat[idx] - y0) * ty
    a, b = idx[int(np.argmin(along))], idx[int(np.argmax(along))]
    if along.max() - along.min() < 1.0:
        return None  # too close together to fix the line's direction
    la, lb = points.locations[a], points.locations[b]
    return [(la.lon, la.lat), (lb.lon, lb.lat)], [la.name, lb.name]


class _Circles(_Family):
    kind = "circles"
    slack = 0.005  # the ring is a polygon just inside the circle

    def __init__(self, cx: float, cy: float, label: str, area: BaseGeometry, step_nm: int = RING_STEP_NM):
        self.cx, self.cy, self.label = cx, cy, label
        self.dx, self.dy = _km_to_deg(cy)
        xy = shapely.get_coordinates(area.segmentize(0.05))
        d = self.f(xy[:, 0], xy[:, 1])
        step = step_nm * NM_KM
        near = 0.0 if area.covers(shapely.Point(cx, cy)) else float(d.min())
        k0, k1 = max(math.floor(near / step) + 1, 1), math.ceil(float(d.max()) / step) - 1
        self.nm = [k * step_nm for k in range(k0, k1 + 1)]
        self.levels = [nm * NM_KM for nm in self.nm]
        self.width = step
        # Degrees to km, for the margin round each line (see _slab_stats).
        self.margin_scale = 1.0 / min(self.dx, self.dy)

    def f(self, x, y):
        return np.hypot((np.asarray(x) - self.cx) / self.dx, (np.asarray(y) - self.cy) / self.dy)

    def part(self, level, zone, area, points, radius_km):
        nm = int(round(level / NM_KM))
        ring = _ring(self.cx, self.cy, level)
        cutter = shapely.make_valid(ring.intersection(zone))
        if cutter.is_empty or cutter.length <= 0:
            return None
        return SplitPart(ring, [self.label], circle_text(nm, self.label), cutter, noding=ring)

    def side(self, part: SplitPart, x, y):
        nm = int(part.text.split("NM", 1)[0])
        # The ring is a polygon just inside the circle: take its inradius.
        n = len(part.line.coords) - 1
        return self.f(x, y) - nm * NM_KM * math.cos(math.pi / n)


def _fine_points(grid, step: float, detail: int = 1):
    """Low-level points of the area on a finer lattice than the sample points, and their margin.

    The strips are planned on these: ``1 / 12`` of a grid step apart on a
    grid of a fifth of a degree or coarser (where the split lines are
    checked just as finely), an eighth of a step on a finer grid; with
    ``detail`` 2, half that again. The margin is one such step corner to
    corner: a point on a split line is no further than that from the
    lattice points its value lies between.
    """
    kept = grid.__dict__.setdefault("_strip_points", {})
    got = kept.get(detail)
    if got is None:
        f = (2 if step >= 0.2 else 1) * detail
        if f == 1:
            dx = float(abs(grid.x[1] - grid.x[0])) if grid.x.size > 1 else 0.01
            dy = float(abs(grid.y[1] - grid.y[0])) if grid.y.size > 1 else 0.01
            margin = math.hypot(dx, dy)
            keep = grid.cells if grid.no_low_ground else (
                grid.low & poly_mask_grid(grid.area.polygon.buffer(margin + 1.0 / 60, quad_segs=2), grid.x, grid.y)
            )
            xx = np.ascontiguousarray(grid.xx[keep], dtype=np.float64)
            yy = np.ascontiguousarray(grid.yy[keep], dtype=np.float64)
        else:
            x = np.linspace(grid.x[0], grid.x[-1], (grid.x.size - 1) * f + 1)
            y = np.linspace(grid.y[0], grid.y[-1], (grid.y.size - 1) * f + 1)
            margin = math.hypot(float(abs(x[1] - x[0])), float(abs(y[1] - y[0])))
            keep = poly_mask_grid(grid.area.polygon.buffer(margin + 1.0 / 60, quad_segs=2), x, y)
            jj, ii = np.nonzero(keep)
            xx, yy = x[ii], y[jj]
            if not grid.no_low_ground and xx.size:
                low = grid._at(grid.elev, xx, yy) < grid.low_level_ft
                xx, yy = xx[low], yy[low]
            xx = np.ascontiguousarray(xx, dtype=np.float64)
            yy = np.ascontiguousarray(yy, dtype=np.float64)
        got = kept[detail] = (xx, yy, margin)
    return got


def _slab_stats(fam: _Family, f_cells, hi, lo, mid, margin_deg: float, depth=None, k: int = 0):
    """Per place between consecutive levels: highest, lowest, count and sum of ``mid``.

    A cell counts towards every slab within ``margin_deg`` of it, for the
    highest and lowest: the field between sample points is no higher or
    lower than the sample points round it, and a split line is checked
    where it runs between them.

    With ``depth`` (each cell's, 0 to ``k``) the four come back as ``k``
    rows instead: row ``q`` is for the cells deeper than ``q``. One pass
    over the cells does for every depth.
    """
    levels = np.asarray(fam.levels, dtype=float)
    n = levels.size + 1
    m = (margin_deg + fam.slack) * fam.margin_scale
    rows = 1 if depth is None else k + 1
    if _native.lib is not None and levels.size:
        given = [np.ascontiguousarray(a, dtype=float) for a in (f_cells, hi, lo, mid)]
        deep = None if depth is None else np.ascontiguousarray(depth, dtype=np.int64)
        out = np.empty((4, rows, n))
        _native.lib.slab_stats(
            *[_native.address(a) for a in given], _native.address(deep), given[0].size,
            levels[0], fam.width, m, n, rows - 1, *[_native.address(a) for a in out],
        )
    else:

        def slab(f):
            # The levels are evenly spaced: the number of levels at or below f.
            return np.clip(np.floor((f - levels[0]) / fam.width).astype(int) + 1, 0, n - 1)

        if levels.size:
            s, s_lo, s_hi = slab(f_cells), slab(f_cells - m), slab(f_cells + m)
        else:
            s = s_lo = s_hi = np.zeros(f_cells.size, dtype=int)
        row = 0 if depth is None else np.asarray(depth) * n
        H = np.full(rows * n, -np.inf)
        L = np.full(rows * n, np.inf)
        for d in range(int((s_hi - s_lo).max()) + 1 if f_cells.size else 0):
            at = row + np.minimum(s_lo + d, s_hi)
            np.maximum.at(H, at, hi)
            np.minimum.at(L, at, lo)
        count = np.bincount(row + s, minlength=rows * n).astype(float)
        total = np.bincount(row + s, weights=mid, minlength=rows * n)
        out = np.stack([H, L, count, total]).reshape(4, rows, n)
    if depth is None:
        return tuple(out[:, 0])
    # The cells deeper than q: rows q + 1 and on, taken together.
    return tuple(
        op.accumulate(a[::-1], axis=0)[::-1][1:]
        for op, a in zip((np.maximum, np.minimum, np.add, np.add), out)
    )


def _value_axis(H, L, tol, max_diff):
    """The whole values a strip could take, from the slabs' extremes."""
    finite = np.isfinite(H)
    if not finite.any():
        return None
    v0 = int(math.floor(L[finite].min() - tol)) - max_diff
    v1 = int(math.ceil(H[finite].max() + tol)) + max_diff
    return np.arange(v0, v1 + 1)


def _steps(mode, max_diff):
    """Index steps from a strip's value to the values the strip before it may have."""
    if mode[0] == "up":
        return [-d for d in range(1, max_diff + 1)]
    if mode[0] == "down":
        return [d for d in range(1, max_diff + 1)]
    return [-mode[1], mode[1]]


def _strip_table(H, L, count, total, nb_lo, nb_hi, tol, max_diff, mode, V, n_all, block=None):
    """Cost of the best strips over the first ``j`` slabs, by the last strip's value.

    Dynamic programme over (slabs covered so far, value of the last strip).
    A strip of slabs ``i..j-1`` may take a whole value within ``tol`` of
    its highest and lowest point and within the bounds its neighbours in
    other areas set (``nb_lo``, ``nb_hi`` per slab). ``mode`` says how the
    value may change from one strip to the next, so that strips next to
    each other always carry consecutive values of the piece:

    * ``("up",)`` / ``("down",)``: always rising or always falling, by up
      to ``max_diff``;
    * ``("ladder", step)``: up or down by exactly ``step`` (a trough or
      ridge across the strips, or circles inside a strip between lines).

    ``block`` is ``(a, b, bonus)``: no strip may end inside slabs
    ``a..b``, and the strip that holds them costs ``bonus`` (by value) more:
    the circles drawn inside it. Returns ``(dp, arg)``: ``dp[j, v]`` is the
    cost, ``arg[j, v]`` the slab the last strip starts at.
    """
    S = H.size
    nV = V.size
    if _native.lib is not None:
        given = [np.ascontiguousarray(a, dtype=float) for a in (H, L, count, total, nb_lo, nb_hi)]
        moves = np.array(_steps(mode, max_diff), dtype=np.int32)
        a, b, bonus = (0, 0, None) if block is None else block
        bonus = None if bonus is None else np.ascontiguousarray(bonus, dtype=float)
        dp, arg = np.empty((S + 1, nV)), np.empty((S + 1, nV), dtype=np.int64)
        done = _native.lib.strip_table(
            S, nV, *[_native.address(g) for g in given], tol, _native.address(moves), moves.size,
            float(V[0]), float(n_all), VALUE_COST, a, b, *[_native.address(g) for g in (bonus, dp, arg)],
        )
        if done:
            return dp, arg
    INF = float("inf")
    cn = np.concatenate([[0.0], np.cumsum(count)])
    cm = np.concatenate([[0.0], np.cumsum(total)])
    steps = _steps(mode, max_diff)

    def reach(row: np.ndarray) -> np.ndarray:
        """Best cost of a previous strip whose value may come before each value."""
        out = np.full(nV, INF)
        for d in steps:
            if d < 0:
                out[-d:] = np.minimum(out[-d:], row[:d])
            else:
                out[:-d] = np.minimum(out[:-d], row[d:])
        return out

    dp = np.full((S + 1, nV), INF)
    arg = np.full((S + 1, nV), -1)
    W = np.full((S + 1, nV), INF)
    W[0] = 0.0
    cols = np.arange(nV)
    for j in range(1, S + 1):
        if block is not None and block[0] < j <= block[1]:
            continue
        # Strips i..j-1 for every i at once, from the running extremes.
        hmax = np.maximum.accumulate(H[:j][::-1])[::-1]
        lmin = np.minimum.accumulate(L[:j][::-1])[::-1]
        lo_v = np.maximum(np.ceil(hmax - tol - 1e-9), np.maximum.accumulate(nb_lo[:j][::-1])[::-1])
        hi_v = np.minimum(np.floor(lmin + tol + 1e-9), np.minimum.accumulate(nb_hi[:j][::-1])[::-1])
        ok_i = lo_v <= hi_v
        if not ok_i.any():
            continue
        first = int(np.flatnonzero(ok_i)[0])
        i = np.arange(first, j)
        n = cn[j] - cn[i]
        mean = np.where(n > 0, (cm[j] - cm[i]) / np.maximum(n, 1.0), 0.0)
        allowed = (V[None, :] >= lo_v[i, None]) & (V[None, :] <= hi_v[i, None])
        cost = W[i] + 1.0 + VALUE_COST * (n / n_all)[:, None] * np.abs(V[None, :] - mean[:, None])
        if block is not None and j > block[1]:
            holds = i <= block[0]
            cost[holds] += block[2][None, :]
        cost = np.where(allowed, cost, INF)
        best = np.argmin(cost, axis=0)
        dp[j] = cost[best, cols]
        arg[j] = i[best]
        if j < S:
            W[j] = reach(dp[j])
    return dp, arg


def _trace(dp, arg, V, mode, max_diff, j: int, vi: int):
    """The strips behind ``dp[j, vi]``: ``(cuts, values)``, first strip first."""
    steps = _steps(mode, max_diff)
    nV = V.size
    cuts, values = [], []
    while j > 0:
        i = int(arg[j, vi])
        cuts.append(j)
        values.append(int(V[vi]))
        if i == 0:
            break
        # The previous strip's value: the best one that may come before this.
        row = dp[i]
        cand = [vi + d for d in steps if 0 <= vi + d < nV]
        vi = min(cand, key=lambda c: (row[c], c))
        j = i
    cuts.reverse()
    values.reverse()
    return cuts, values


def _modes(max_diff: int):
    yield ("up",)
    yield ("down",)
    for step in range(max_diff, 0, -1):
        yield ("ladder", step)


def _plans(fam: _Family, f_cells, hi, lo, mid, margin_deg, nb_lo, nb_hi, tol, max_diff):
    """The strip plans of one family, fewest strips first: ``(cost, cuts, values)``."""
    H, L, count, total = _slab_stats(fam, f_cells, hi, lo, mid, margin_deg)
    V = _value_axis(H, L, tol, max_diff)
    if V is None:
        return []
    if (np.ceil(H - tol - 1e-9) > np.floor(L + tol + 1e-9)).any():
        return []  # a place between two lines that no whole value fits: no strips this way
    n_all = max(float(count.sum()), 1.0)
    out, seen = [], set()
    ladders = False
    for mode in _modes(max_diff):
        if mode[0] == "ladder" and out and not ladders:
            break  # rising or falling values do it: no trough or ridge to write
        ladders = ladders or mode[0] == "ladder"
        dp, arg = _strip_table(H, L, count, total, nb_lo, nb_hi, tol, max_diff, mode, V, n_all)
        if not np.isfinite(dp[-1]).any():
            continue
        vi = int(np.argmin(dp[-1]))
        cuts, values = _trace(dp, arg, V, mode, max_diff, H.size, vi)
        key = (tuple(cuts), tuple(values))
        if key in seen:
            continue
        seen.add(key)
        out.append((float(dp[-1, vi]), cuts, values))
    out.sort(key=lambda t: t[0])
    return out


def low_centres(fld, area: BaseGeometry, start, end, reach: float = CENTRE_REACH_DEG) -> list[tuple[float, float]]:
    """Centres of the lows on or near ``area``, deepest first.

    Local minima of the mean QNH over the period, within ``reach`` degrees
    of the area's bounds, that are lower than everything within a degree
    and a half of them.
    """
    minx, miny, maxx, maxy = area.bounds
    xs = np.flatnonzero((fld.lon >= minx - reach) & (fld.lon <= maxx + reach))
    ys = np.flatnonzero((fld.lat >= miny - reach) & (fld.lat <= maxy + reach))
    if xs.size < 3 or ys.size < 3:
        return []
    q = fld.qnh[fld.period_slice(start, end)][:, ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1].mean(axis=0)
    step = float(abs(fld.lon[1] - fld.lon[0]))
    r = max(int(round(1.5 / step)), 1)
    ny, nx = q.shape
    if _fast is not None:
        low_u8 = np.empty((ny, nx), dtype=np.uint8)
        _fast.low_centres_min(np.ascontiguousarray(q, dtype=np.float64), int(ny), int(nx), int(r), low_u8)
        low = low_u8.astype(bool)
    else:
        pad = np.pad(q, r, constant_values=np.inf)
        low = np.ones_like(q, dtype=bool)
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx or dy:
                    low &= q <= pad[r + dy:r + dy + ny, r + dx:r + dx + nx]
        low[0, :] = low[-1, :] = low[:, 0] = low[:, -1] = False  # a minimum at the edge is not a centre
    jj, ii = np.nonzero(low)
    order = np.argsort(q[jj, ii], kind="stable")
    out = []
    for k in order[:3]:
        out.append((float(fld.lon[xs[0] + ii[k]]), float(fld.lat[ys[0] + jj[k]])))
    return out


NESTED_RADII_NM = (30, 60, 100, 150, 200, 250, 300, 400)
"""Outermost circles tried when circles are drawn inside a strip between lines."""

MANY_BANDS = 5
"""Circles in more bands than this are tried again on finer radius steps."""

SEARCH_MINUTES = 15
"""How far from the low, in minutes each way, :func:`_searched_centres` looks for a centre."""

SEARCH_NEAR_NM = 100
"""Circles have to fit out to here; farther out, lines can take over from them."""

SEARCH_RADII_NM = tuple(range(50, 310, 10))
"""Outermost circles tried inside a strip between lines, round a centre looked for this way."""

SEARCH_DIRECTIONS = 36
"""Directions of the lines tried round those circles."""

MAX_DRAWINGS = 8
"""Plans drawn and checked in full, cheapest first, before the next shape is tried."""


class _Layout:
    """Strips as drawn: the lines, each strip's value and what lies next to what.

    ``rings`` circles round one centre come first (strip ``k`` is inside
    circle ``k`` and outside circle ``k - 1``), then the strips between
    ``lines``; with both, the circles sit inside strip ``host`` of the lines.
    """

    def __init__(self, ring_fam, rings, ring_values, line_fam, lines, line_values, host=0, cuts=None):
        self.ring_fam, self.rings = ring_fam, list(rings)
        self.line_fam, self.lines = line_fam, list(lines)
        self.parts = self.rings + self.lines
        self.values = list(ring_values) + list(line_values)
        k, n = len(self.rings), len(line_values)
        self.k, self.host = k, host
        self.cuts = cuts  # slab where each strip ends, for one family alone
        # (part, strip, strip) across each line; the parts round each strip.
        self.joins = [(i, i, i + 1) for i in range(k - 1)]
        if k:
            # The outermost circle: the strip of the lines the circles sit
            # in or, for circles alone, the last value (outside them all).
            self.joins.append((k - 1, k - 1, k + host if n else k))
        self.joins += [(k + t, k + t, k + t + 1) for t in range(len(self.lines))]
        self.bounds: list[list[int]] = []
        for i in range(k if n else k + 1 if k else 0):
            self.bounds.append([j for j in (i - 1, i) if 0 <= j < k])
        for t in range(n):
            mine = [k + j for j in (t - 1, t) if 0 <= j < len(self.lines)]
            if k and t == host:
                mine.append(k - 1)
            self.bounds.append(mine)

    def strip_of(self, x, y):
        """The strip each point is in, or ``None`` when the lines are not nested."""

        def count(fam, parts):
            n = np.zeros(np.shape(x), dtype=int)
            prev = None
            for p in parts:
                s = fam.side(p, x, y) > 0
                if prev is not None and (s & ~prev).any():
                    return None
                n += s
                prev = s
            return n

        if not self.rings:
            return count(self.line_fam, self.lines)
        rc = count(self.ring_fam, self.rings)
        if rc is None or not self.lines:
            return rc
        lc = count(self.line_fam, self.lines)
        if lc is None:
            return None
        inside = rc < self.k
        if (lc[inside] != self.host).any():
            return None  # the circles reach beyond their strip
        return np.where(inside, rc, self.k + lc)


def strip_piece(
    grid,
    start,
    end,
    tol: float,
    max_diff: int,
    points: Gazetteer | None,
    fixed: list[tuple[BaseGeometry, int]],
    make_piece,
    circles: bool = True,
    workers: int | None = None,
    search_centre: bool = False,
):
    """A forecast for one area and period as strips, or ``None``.

    ``grid`` is the area's :class:`~areaqnh.solver._AreaGrid`. ``fixed``
    are the bands of other areas over the same time, ``(polygon, value)``:
    their values are not changed, and every strip that touches one stays
    within ``max_diff`` of it. ``make_piece(bands, lines, labels, texts,
    cutters, clauses)`` builds the solver's piece (it lives in the solver module).

    Lines are tried in every direction and the drawing with the fewest
    bands is used. Circles are used only when no direction of lines holds:
    first circles alone, then circles round the low inside one strip of a
    set of lines (far from a cyclone the QNH no longer follows circles
    round it).

    With ``search_centre`` only circles are tried, a nautical mile apart
    round centres looked for minute by minute (:func:`_searched_centres`).
    That is slower: it is for an area nothing else gives a forecast.
    Circles inside lines are then tried out to every tenth mile and with
    lines in every direction 5 degrees apart.
    """
    if workers is None:
        workers = min(os.cpu_count() or 1, 4)
    area = grid.area.polygon
    step = float(max(np.abs(np.diff(grid.fld.lon)).min(), np.abs(np.diff(grid.fld.lat)).min()))
    zone = area.buffer(step, quad_segs=4)
    hi_all, lo_all = grid.hi_lo(start, end)
    sampled: dict = {}

    def sample(detail: int):
        """The planning points at one level of detail: ``(x, y, hi, lo, mid, margin)``."""
        if detail not in sampled:
            x, y, margin = _fine_points(grid, step, detail)
            hi = np.ascontiguousarray(grid._at(hi_all, x, y), dtype=np.float64)
            lo = np.ascontiguousarray(grid._at(lo_all, x, y), dtype=np.float64)
            mid = np.ascontiguousarray((hi + lo) / 2, dtype=np.float64)
            sampled[detail] = (x, y, hi, lo, mid, margin)
        return sampled[detail]

    if not sample(1)[0].size:
        return None

    # Where the area's outline meets each band of the other areas.
    outline = shapely.get_coordinates(area.boundary.segmentize(step / 8))
    contact = []
    if fixed:
        opts = shapely.points(outline)
        for poly, value in fixed:
            b = poly.bounds
            near = (
                (outline[:, 0] >= b[0] - 1e-5) & (outline[:, 0] <= b[2] + 1e-5)
                & (outline[:, 1] >= b[1] - 1e-5) & (outline[:, 1] <= b[3] + 1e-5)
            )
            if near.any():
                near[near] = shapely.dwithin(opts[near], poly, 2e-6)
            if near.any():
                contact.append((outline[near, 0], outline[near, 1], int(value)))

    def neighbour_bounds(fam: _Family, extra=(), keep=None, contacts=None):
        """Per slab, the values the bands of other areas that touch it allow.

        ``keep(x, y)`` picks the points of contact that count (those outside
        the circles, for lines drawn round them).
        """
        levels = np.asarray(fam.levels, dtype=float)
        n = levels.size + 1
        nb_lo, nb_hi = np.full(n, -np.inf), np.full(n, np.inf)
        pad = step / 4 * fam.margin_scale
        for x, y, value in (contact if contacts is None else contacts):
            if keep is not None:
                sel = keep(x, y)
                x, y = x[sel], y[sel]
                if not x.size:
                    continue
            f = fam.f(x, y)
            a = np.searchsorted(levels, f - pad, side="right")
            b = np.searchsorted(levels, f + pad, side="right")
            for at in (a, b):
                np.maximum.at(nb_lo, at, value - max_diff)
                np.minimum.at(nb_hi, at, value + max_diff)
        for s, value in extra:
            nb_lo[s] = max(nb_lo[s], value - max_diff)
            nb_hi[s] = min(nb_hi[s], value + max_diff)
        return nb_lo, nb_hi

    def parts_of(fam: _Family, cuts, radius_km: float):
        out = []
        for c in cuts:
            part = fam.part(fam.levels[c - 1], zone, area, points, radius_km)
            if part is None:
                return None
            out.append(part)
        return out

    def draw(plan, radius_km: float):
        """The piece for one plan, or ``None``; ``("touch", slab, value)`` on a neighbour clash."""
        ring_fam, rcuts, rvalues, line_fam, cuts, values, host = plan
        rings = parts_of(ring_fam, rcuts if line_fam is not None else rcuts[:-1], 0.0) if ring_fam else []
        lines = parts_of(line_fam, cuts[:-1], radius_km) if line_fam else []
        if rings is None or lines is None:
            return None
        one = (rcuts if line_fam is None else cuts) if (ring_fam is None or line_fam is None) else None
        layout = _Layout(ring_fam, rings, rvalues, line_fam, lines, values, host, one)
        return _build(grid, layout, start, end, tol, max_diff, zone, fixed, make_piece)

    def first_drawn(plans):
        """The first of ``plans`` (cheapest first) that can be drawn within every rule."""
        plans = sorted(plans, key=lambda t: t[:2])
        for _, _, plan, again in plans[:MAX_DRAWINGS]:
            extra: list = []
            for _ in range(4):
                got = draw(plan, 0.0)
                if not (isinstance(got, tuple) and got and got[0] == "touch") or again is None:
                    break
                # A strip met a neighbouring band the outline samples missed.
                extra.append(got[1:])
                plan = again(extra)
                if plan is None:
                    got = None
                    break
            if got is None or isinstance(got, tuple):
                continue
            if plan[3] is not None and points is not None:
                # The same lines through named points, where that still holds.
                for radius in NAME_RADII_KM:
                    named = draw(plan, radius)
                    if named is not None and not isinstance(named, tuple):
                        return named
            return got
        return None

    def one_family(families, detail: int):
        """Strips of one family alone: parallel lines, or circles."""
        cx, cy, hi, lo, mid, margin = sample(detail)
        live_fams = [fam for fam in families if fam.levels]
        if not live_fams:
            return None

        def eval_fam(fam):
            f_cells = np.ascontiguousarray(fam.f(cx, cy), dtype=np.float64)

            def as_plan(cuts, values, fam=fam):
                if fam.kind == "lines":
                    return (None, [], [], fam, cuts, values, 0)
                return (fam, cuts, values, None, [], [], 0)

            def again(extra, fam=fam, f_cells=f_cells):
                more = _plans(fam, f_cells, hi, lo, mid, margin, *neighbour_bounds(fam, extra), tol, max_diff)
                return as_plan(*more[0][1:]) if more else None

            got = _plans(fam, f_cells, hi, lo, mid, margin, *neighbour_bounds(fam), tol, max_diff)
            return [(cost, as_plan(cuts, values), again) for cost, cuts, values in got]

        if workers > 1 and len(live_fams) > 1:
            n_t = min(workers, len(live_fams))
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_t) as pool:
                per_fam = list(pool.map(eval_fam, live_fams))
        else:
            per_fam = [eval_fam(fam) for fam in live_fams]
        plans = []
        for entries in per_fam:
            for cost, pl, ag in entries:
                plans.append((cost, len(plans), pl, ag))
        return first_drawn(plans)

    def nested(line_fams, ring_fams, detail: int):
        """Circles round the low inside one strip of a set of parallel lines."""
        cx, cy, hi, lo, mid, margin = sample(detail)
        V = np.arange(
            int(math.floor(lo.min() - tol)) - max_diff, int(math.ceil(hi.max() + tol)) + max_diff + 1
        )
        n_all = float(cx.size)
        live_lines = [
            (lf, np.ascontiguousarray(lf.f(cx, cy), dtype=np.float64)) for lf in line_fams if lf.levels
        ]
        plans = []
        for ring_fam in ring_fams:
            if not ring_fam.levels:
                continue
            f_r = np.ascontiguousarray(ring_fam.f(cx, cy), dtype=np.float64)
            ring_stats = _slab_stats(ring_fam, f_r, hi, lo, mid, margin)
            nb_r = neighbour_bounds(ring_fam)
            m_r = (margin + ring_fam.slack) * ring_fam.margin_scale
            tables = {}

            def get_ring_table(ring_mode):
                if ring_mode not in tables:
                    tables[ring_mode] = _strip_table(
                        *ring_stats, *nb_r, tol, max_diff, ring_mode, V, n_all
                    )
                return tables[ring_mode]

            radii_nm = SEARCH_RADII_NM if search_centre else NESTED_RADII_NM
            open_nm = [nm for nm in radii_nm if nm in ring_fam.nm]
            if not open_nm or not live_lines:
                continue
            reaches = np.array([ring_fam.levels[ring_fam.nm.index(nm)] - m_r for nm in open_nm])
            depth = np.ascontiguousarray(np.searchsorted(reaches, f_r, side="left"), dtype=np.int64)
            # One depth-bucketed pass per line family covers every radius at once.
            if workers > 1 and len(live_lines) > 1:
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(live_lines))) as pool:
                    beyond_all = list(
                        pool.map(
                            lambda item: _slab_stats(item[0], item[1], hi, lo, mid, margin, depth, len(open_nm)),
                            live_lines,
                        )
                    )
            else:
                beyond_all = [
                    _slab_stats(lf, lp, hi, lo, mid, margin, depth, len(open_nm)) for lf, lp in live_lines
                ]
            contact_r = [(x, y, val, ring_fam.f(x, y)) for x, y, val in contact]

            for q, nm in enumerate(open_nm):
                k = ring_fam.nm.index(nm) + 1  # circles drawn; the last is the outermost
                radius = ring_fam.levels[k - 1]
                if not (depth > q).any():
                    continue
                active = []
                for free in (True, False):
                    for step_hpa in range(max_diff, 0, -1):
                        mode = ("ladder", step_hpa)
                        ring_mode = ("up",) if free else mode
                        dp_r, arg_r = get_ring_table(ring_mode)
                        row = dp_r[k]
                        if not np.isfinite(row).any():
                            continue
                        bonus = np.full(V.size, np.inf)
                        for d in range(1, max_diff + 1) if free else (step_hpa,):
                            bonus[d:] = np.minimum(bonus[d:], row[:-d])
                            if not free:
                                bonus[:-d] = np.minimum(bonus[:-d], row[d:])
                        active.append((free, step_hpa, mode, ring_mode, dp_r, arg_r, row, bonus))
                if not active:
                    continue
                cutoff = radius - m_r
                contacts_out = []
                for x, y, val, fr_c in contact_r:
                    sel = fr_c > cutoff
                    if sel.any():
                        contacts_out.append((x[sel], y[sel], val))

                def eval_line(li, q=q, k=k, radius=radius, active=active, contacts_out=contacts_out,
                              ring_fam=ring_fam, beyond_all=beyond_all):
                    line_fam = live_lines[li][0]
                    H, L, count, total = (a[q] for a in beyond_all[li])
                    if (np.ceil(H - tol - 1e-9) > np.floor(L + tol + 1e-9)).any():
                        return []  # a place between two lines that no whole value fits
                    levels = np.asarray(line_fam.levels)
                    at = float(line_fam.f(ring_fam.cx, ring_fam.cy))
                    reach = radius * math.hypot(ring_fam.dx * line_fam.nx, ring_fam.dy * line_fam.ny)
                    reach += margin + line_fam.slack
                    a = int(np.searchsorted(levels, at - reach, side="right"))
                    b = int(np.searchsorted(levels, at + reach, side="right"))
                    held = np.isfinite(H[a:b + 1])
                    if held.any() and H[a:b + 1][held].max() - L[a:b + 1][held].min() > 2 * tol:
                        return []  # no one value for the strip the circles sit in
                    nb_l = neighbour_bounds(line_fam, contacts=contacts_out)
                    if (
                        np.maximum(np.ceil(H - tol - 1e-9), nb_l[0])
                        > np.minimum(np.floor(L + tol + 1e-9), nb_l[1])
                    ).any():
                        return []
                    local = []
                    for free, step_hpa, mode, ring_mode, dp_r, arg_r, row, bonus in active:
                        dp, arg = _strip_table(
                            H, L, count, total, *nb_l, tol, max_diff, mode, V, n_all, block=(a, b, bonus)
                        )
                        if not np.isfinite(dp[-1]).any():
                            continue
                        vi = int(np.argmin(dp[-1]))
                        cuts, values = _trace(dp, arg, V, mode, max_diff, H.size, vi)
                        host = next(t for t, c in enumerate(cuts) if c > a)
                        if free and min(values) < values[host]:
                            continue  # a line strip lower than the circles' strip
                        at_host = int(values[host] - V[0])
                        steps = [-d for d in range(1, max_diff + 1)] if free else [-step_hpa, step_hpa]
                        ends = [at_host + d for d in steps if 0 <= at_host + d < V.size]
                        last = min(ends, key=lambda e: (row[e], e))
                        rcuts, rvalues = _trace(dp_r, arg_r, V, ring_mode, max_diff, k, last)
                        bands = len(set(values) | set(rvalues))
                        cost = bands + float(dp[-1, vi]) - int(dp[-1, vi])
                        local.append((cost, (ring_fam, rcuts, rvalues, line_fam, cuts, values, host)))
                    return local

                if workers > 1 and len(live_lines) > 1:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(live_lines))) as pool:
                        per_line = list(pool.map(eval_line, range(len(live_lines))))
                else:
                    per_line = [eval_line(li) for li in range(len(live_lines))]
                for entries in per_line:
                    for cost, pl in entries:
                        plans.append((cost, len(plans), pl, None))
        return first_drawn(plans)

    def line_families(detail: int, directions: int = LINE_DIRECTIONS):
        width = step / (SLABS_PER_STEP * detail)
        return [_Lines(math.pi * k / directions, width, area) for k in range(directions)]

    # Lines first, then circles; each first on the usual lattice of places
    # for a line, then (a field that changes fast in time leaves little
    # room, and a line must then sit just so) on a finer one.
    if search_centre:
        x, y, hi, lo, _, margin = sample(2)

        def misfit(cx: float, cy: float) -> tuple[int, bool, float]:
            """Places between circles that no value fits near the centre, then anywhere; the widest range near."""
            fam = _Circles(cx, cy, "", area, 1)
            if not fam.levels:
                return SEARCH_NEAR_NM, True, math.inf
            H, L, _, _ = _slab_stats(fam, fam.f(x, y), hi, lo, (hi + lo) / 2, margin)
            nb_lo, nb_hi = neighbour_bounds(fam)
            low, high = np.maximum(np.ceil(H - tol - 1e-9), nb_lo), np.minimum(np.floor(L + tol + 1e-9), nb_hi)
            near = np.append(True, np.asarray(fam.nm) < SEARCH_NEAR_NM) & np.isfinite(H)
            none = low > high
            return int(none[near].sum()), bool(none.any()), float((H - L)[near].max()) if near.any() else 0.0

        for lon, lat in low_centres(grid.fld, area, start, end):
            found = [(misfit(*c), _Circles(*c, format_point(*c), area, 1)) for c in _searched_centres(lon, lat, misfit)]
            got = one_family([fam for (_, off, _), fam in found if not off], 2)
            if got is None:
                got = nested(line_families(2, SEARCH_DIRECTIONS), [fam for (bad, _, _), fam in found if not bad][:2], 2)
            if got is not None:
                return got
        return None
    for detail in (1, 2):
        got = one_family(line_families(detail), detail)
        if got is not None:
            return got
    if not circles:
        return None
    lows = low_centres(grid.fld, area, start, end)
    if not lows:
        return None
    cx, cy, hi, lo, _, _ = sample(1)
    centres = [_tuned_centres(lon, lat, cx, cy, hi, lo, tol, step) for lon, lat in lows]

    def ring_families(detail: int, best_only: bool = False):
        out = []
        for found in centres[:1] if best_only else centres:
            for x, y in (found[1:2] or found) if best_only else found:
                loc = points.nearest(x, y, 15.0) if points is not None and detail == 1 else None
                if loc is not None:
                    out.append(_Circles(loc.lon, loc.lat, loc.name, area))
                x, y = round(x * 60) / 60, round(y * 60) / 60
                out.append(_Circles(x, y, format_point(x, y), area, RING_STEP_NM if detail == 1 else 1))
        return out

    got = one_family(ring_families(1), 1)
    if got is not None and len(got.bands) > MANY_BANDS:
        # Rings a whole radius step wide can be more than are needed where
        # the QNH falls fast: see whether finer steps do it in fewer.
        finer = one_family(ring_families(2, best_only=True), 2)
        if finer is not None and len(finer.bands) < len(got.bands):
            got = finer
    if got is None:
        got = nested(line_families(1), ring_families(1, best_only=True), 1)
    if got is None:
        got = one_family(ring_families(2, best_only=True), 2)
    if got is None:
        got = nested(line_families(1), ring_families(2, best_only=True), 2)
    return got


def _searched_centres(lon: float, lat: float, misfit, keep: int = 4) -> list[tuple[float, float]]:
    """The ``keep`` centres near a low with the least ``misfit(cx, cy)``, best first.

    Round a cyclone the QNH can change by the whole tolerance within a few
    miles, so whether circles fit can turn on a minute or two of the
    centre, less than :func:`_tuned_centres` can tell apart. Every third
    minute within :data:`SEARCH_MINUTES` of the low is judged, then every
    minute round the ``keep`` best of those.
    """
    x0, y0 = round(lon * 60), round(lat * 60)
    judged: dict[tuple[int, int], tuple] = {}

    def judge(ox: int, oy: int) -> None:
        if (ox, oy) not in judged:
            judged[(ox, oy)] = misfit((x0 + ox) / 60, (y0 + oy) / 60)

    def best():
        return sorted(judged, key=lambda o: (judged[o], abs(o[0]) + abs(o[1]), o))[:keep]

    reach = range(-SEARCH_MINUTES, SEARCH_MINUTES + 1, 3)
    for oy in reach:
        for ox in reach:
            judge(ox, oy)
    for ox, oy in best():
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                judge(ox + dx, oy + dy)
    return [((x0 + ox) / 60, (y0 + oy) / 60) for ox, oy in best()]


def _tuned_centres(lon, lat, x, y, hi, lo, tol, step, keep: int = 2) -> list[tuple[float, float]]:
    """Centres near a low round which the QNH is most nearly the same along each circle.

    The low sits at a grid node of the period's mean field; the best centre
    for circles is somewhere near it (and a low that moves has no one
    centre). Each candidate within half a degree is judged by the rings of
    one radius step round it: how many span more than the tolerance allows,
    then how many strips a simple cover needs, then the widest ring. The
    best is then moved minute by minute. The grid node itself comes first,
    then the ``keep`` best.
    """
    thin = max(x.size // 12000, 1)
    x = np.ascontiguousarray(x[::thin], dtype=np.float64)
    y = np.ascontiguousarray(y[::thin], dtype=np.float64)
    hi = np.ascontiguousarray(hi[::thin], dtype=np.float64)
    lo = np.ascontiguousarray(lo[::thin], dtype=np.float64)
    ring = RING_STEP_NM * NM_KM

    def score_batch(cands: list[tuple[int, float, float]]):
        if _fast is not None and cands and x.size > 0:
            n_c = len(cands)
            cxs = np.array([c[1] for c in cands], dtype=np.float64)
            cys = np.array([c[2] for c in cands], dtype=np.float64)
            over = np.empty(n_c, dtype=np.int64)
            n_str = np.empty(n_c, dtype=np.int64)
            span = np.empty(n_c, dtype=np.float64)
            _fast.tuned_centres_score(
                cxs, cys, x, y, hi, lo, int(n_c), int(x.size), float(tol), float(ring), over, n_str, span
            )
            return [
                (int(over[i]), int(n_str[i]), round(float(span[i]), 3), cands[i][0], cands[i][1], cands[i][2])
                for i in range(n_c)
            ]
        out_s = []
        for manhattan, cx, cy in cands:
            dx, dy = _km_to_deg(cy)
            k = (np.hypot((x - cx) / dx, (y - cy) / dy) / ring).astype(int)
            n = int(k.max()) + 1
            H, L = np.full(n, -np.inf), np.full(n, np.inf)
            np.maximum.at(H, k, hi)
            np.minimum.at(L, k, lo)
            sp = (H - L)[np.isfinite(H)]
            ov = int((sp > 2 * tol - 1.0).sum())
            strips, top, bottom = 1, -np.inf, np.inf
            for h, low in zip(H.tolist(), L.tolist()):
                if max(top, h) - min(bottom, low) > 2 * tol - 1.0:
                    strips, top, bottom = strips + 1, h, low
                else:
                    top, bottom = max(top, h), min(bottom, low)
            out_s.append((ov, strips, round(float(sp.max()), 3), manhattan, cx, cy))
        return out_s

    coarse = 0.125 if step >= 0.2 else 0.1
    coarse_cands = [
        (abs(ox) + abs(oy), lon + ox * coarse, lat + oy * coarse)
        for oy in range(-4, 5)
        for ox in range(-4, 5)
    ]
    scored = score_batch(coarse_cands)
    scored.sort()
    bx, by = scored[0][-2:]
    fine_cands = [
        (abs(ox) + abs(oy), round(bx * 60 + 1.5 * ox) / 60, round(by * 60 + 1.5 * oy) / 60)
        for oy in range(-3, 4)
        for ox in range(-3, 4)
    ]
    fine = score_batch(fine_cands)
    fine.sort()
    out = [(lon, lat)]
    for cand in [fine[0], *scored[:keep]]:
        if cand[-2:] not in out:
            out.append(cand[-2:])
    return out


def _half_plane(
    line_fam: _Lines, part: SplitPart, positive: bool, bounds: tuple[float, float, float, float]
) -> Polygon:
    """Large 4-vertex polygon covering the positive (or negative) side of ``part.line`` over ``bounds``."""
    (x0, y0), (x1, y1) = part.line.coords[0], part.line.coords[-1]
    dx, dy = x1 - x0, y1 - y0
    L = math.hypot(dx, dy) or 1.0
    tx, ty = dx / L, dy / L
    # Normal matching ``line_fam.side(part, x, y) > 0``.
    nx, ny = -ty, tx
    if dx * line_fam.ny - dy * line_fam.nx < 0.0:
        nx, ny = -nx, -ny
    if not positive:
        nx, ny = -nx, -ny
    minx, miny, maxx, maxy = bounds
    cx, cy = 0.5 * (minx + maxx), 0.5 * (miny + maxy)
    proj = (cx - x0) * tx + (cy - y0) * ty
    bx, by = x0 + proj * tx, y0 + proj * ty
    reach = 2.0 * math.hypot(maxx - minx, maxy - miny) + 2.0
    p0 = (bx - reach * tx, by - reach * ty)
    p1 = (bx + reach * tx, by + reach * ty)
    p2 = (p1[0] + reach * nx, p1[1] + reach * ny)
    p3 = (p0[0] + reach * nx, p0[1] + reach * ny)
    return Polygon([p0, p1, p2, p3])


def _clean_poly(geom: BaseGeometry) -> BaseGeometry:
    from .geometry import polygonal

    if geom.is_empty:
        return Polygon()
    if not geom.is_valid:
        geom = shapely.make_valid(geom)
    return polygonal(geom)


def _build(grid, layout: _Layout, start, end, tol, max_diff, zone, fixed, make_piece):
    """Bands, lines and text for the strips of ``layout``; ``None`` when a rule breaks."""
    from .message import Clause
    from .solver import IssuedBand, _touches

    area = grid.area.polygon
    parts, values = layout.parts, layout.values
    if any(abs(values[a] - values[b]) > max_diff or values[a] == values[b] for _, a, b in layout.joins):
        return None
    uniq = sorted(set(values))
    rank = {v: i for i, v in enumerate(uniq)}
    lines: list[list] = [[] for _ in range(len(uniq) - 1)]
    for pi, a, b in layout.joins:
        lo_j, hi_j = sorted((rank[values[a]], rank[values[b]]))
        if hi_j != lo_j + 1:
            return None  # the message could not write this line
        lines[lo_j].append(parts[pi].line)
    # Fast cell-level feasibility check before any GEOS polygonization.
    cells = getattr(grid, "_strip_cells", None)
    if cells is None:
        # The sample points in the area itself (grid.cells reaches half a
        # grid step beyond it, where the strips of this area do not go).
        cells = grid._strip_cells = grid.cells & poly_mask_grid(area.buffer(1e-9, quad_segs=2), grid.x, grid.y)
    hi_all, lo_all = grid.hi_lo(start, end)
    cx, cy, hi, lo = grid.xx[cells], grid.yy[cells], hi_all[cells], lo_all[cells]
    cell_strip = layout.strip_of(cx, cy)
    if cell_strip is None:
        return None
    mid = (hi + lo) / 2
    cell_value = np.asarray(values)[cell_strip]
    bands = []
    for v in uniq:
        sel = cell_value == v
        if sel.any():
            b_hi, b_lo = float(hi[sel].max()), float(lo[sel].min())
            if b_hi - v > tol + 1e-9 or v - b_lo > tol + 1e-9:
                return None
            lower, upper = feasible_interval(b_hi, b_lo, tol)
            band = Band(v, lower, upper, v, b_hi, b_lo, float(mid[sel].min()), float(mid[sel].max()), int(sel.sum()))
        else:
            band = Band(v, v, v, v, float(v), float(v), np.nan, np.nan, 0)
        bands.append(band)
    # The lines must not meet inside the zone: each strip lies between two.
    for i, a in enumerate(parts):
        ab = a.cutter.bounds
        for b in parts[i + 1:]:
            bb = b.cutter.bounds
            if ab and bb and not (bb[0] > ab[2] or bb[2] < ab[0] or bb[1] > ab[3] or bb[3] < ab[1]):
                if a.cutter.intersects(b.cutter):
                    return None
    # Construct each strip analytically (concentric annuli and/or half-plane
    # slabs clipped to ``area``), avoiding GEOS unary_union + polygonize.
    k = layout.k
    n_lines = len(layout.lines)
    area_bounds = area.bounds
    strip_polys: list[BaseGeometry] = []
    outer_ring_poly = None
    if k:
        ring_lines = [p.line for p in layout.rings]
        for s in range(k):
            ring_poly = Polygon(ring_lines[s]) if s == 0 else Polygon(ring_lines[s], [ring_lines[s - 1]])
            poly = _clean_poly(area.intersection(ring_poly))
            if poly.is_empty or poly.area <= 1e-9:
                return None
            strip_polys.append(poly)
        outer_ring_poly = Polygon(ring_lines[-1])
        if not n_lines:
            poly = _clean_poly(area.difference(outer_ring_poly))
            if poly.is_empty or poly.area <= 1e-9:
                return None
            strip_polys.append(poly)
    if n_lines:
        n_line_strips = n_lines + 1
        pos_hp = [_half_plane(layout.line_fam, p, True, area_bounds) for p in layout.lines]
        neg_hp = [_half_plane(layout.line_fam, p, False, area_bounds) for p in layout.lines]
        for t in range(n_line_strips):
            poly = area
            if t > 0:
                poly = poly.intersection(pos_hp[t - 1])
            if t < n_lines:
                poly = poly.intersection(neg_hp[t])
            if k and t == layout.host:
                poly = poly.difference(outer_ring_poly)
            poly = _clean_poly(poly)
            if poly.is_empty or poly.area <= 1e-9:
                return None
            strip_polys.append(poly)
    if len(strip_polys) != len(values):
        return None
    # Verify strip placement matches layout.strip_of (catches nested circles
    # lying wholly outside their host strip without crossing a line).
    reps = shapely.get_coordinates([sp.representative_point() for sp in strip_polys])
    got_strips = layout.strip_of(reps[:, 0], reps[:, 1])
    if got_strips is None or not np.array_equal(got_strips, np.arange(len(values))):
        return None
    polys = []
    for v in uniq:
        mine = [poly for poly, sv in zip(strip_polys, values) if sv == v]
        poly = mine[0] if len(mine) == 1 else _clean_poly(shapely.unary_union(mine))
        polys.append(poly)
    # Between the sample points, along the lines bounding each band.
    if not grid.no_low_ground:
        for poly, v in zip(polys, uniq):
            bound_ids = sorted({i for s, sv in enumerate(values) if sv == v for i in layout.bounds[s]})
            if not bound_ids:
                along = None
            elif len(bound_ids) == 1:
                along = parts[bound_ids[0]].cutter
            else:
                along = shapely.unary_union([parts[i].cutter for i in bound_ids])
            if grid.worst(poly, v, start, end, along) > tol + 1e-9:
                return None
    # Strips that touch only at a point, or across a gap in the area.
    for i, a in enumerate(uniq):
        for j in range(i + 2, len(uniq)):
            if abs(uniq[j] - a) > max_diff and _touches(polys[i], polys[j]):
                return None
    # The neighbouring areas' bands.
    for poly, v in zip(polys, uniq):
        for other, value in fixed:
            if abs(value - v) > max_diff and _touches(poly, other):
                if layout.cuts is None:
                    return None
                # Say which strip: the planner keeps it within the limit.
                hit = other.buffer(1e-5, quad_segs=2)
                for s, sp in enumerate(strip_polys):
                    if values[s] == v and sp.intersects(hit):
                        return ("touch", layout.cuts[s] - 1, int(value))
                return None
    area_edge = area.buffer(1e-9, quad_segs=2)
    texts = {p.line.wkb: p.text for p in parts}
    cutters = {p.line.wkb: shapely.intersection(p.cutter, area_edge) for p in parts}
    out_lines = [ls[0] if len(ls) == 1 else shapely.MultiLineString(ls) for ls in lines]
    # What the message says: each strip by the line or lines round it,
    # whatever shape the area's outline gives it, and REST for the end band
    # that covers more of the area (as for any other piece).
    rest = uniq[0] if polys[0].area > polys[-1].area else uniq[-1]
    order = uniq[::-1] if rest == uniq[0] else uniq
    clauses = []
    for v in order[:-1]:
        for s, sv in enumerate(values):
            if sv != v:
                continue
            mine = [parts[i] for i in layout.bounds[s]]
            if len(mine) > 1:
                kind = "BETWEEN"
            elif len(mine[0].names) == 1:  # a circle
                kind = "WITHIN" if s < layout.k else "OUTSIDE"
            else:
                kind = "SIDE"
            clauses.append(Clause(kind, v, [p.line for p in mine], strip_polys[s]))
    clauses.append(Clause("REST", rest, []))
    return make_piece(
        [IssuedBand(v, b, poly) for v, b, poly in zip(uniq, bands, polys)],
        out_lines, [list(p.names) for p in parts], texts, cutters, clauses,
    )
