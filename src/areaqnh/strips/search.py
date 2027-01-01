"""The search for strips that hold: which shape, where its lines go, and the value of each strip."""

from __future__ import annotations

import functools
import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry.base import BaseGeometry

from ..circles import km_to_deg
from ..geometry import poly_mask_grid
from ..grid import AreaGrid
from ..lines import SplitPart
from ..model import Piece, Settings
from ..neighbours import Contacts
from ..threads import in_threads
from .centres import Centre, low_centres, searched_centres, tuned_centres
from .drawing import Clash, Layout, draw_strips
from .planning import (
    Block,
    Limits,
    Moves,
    PlanPoints,
    Slabs,
    StripPlan,
    StripTable,
    ladder,
    plan_strips,
    rising,
    slab_stats,
    value_range,
)
from .shapes import Circles, Lines, Shape

DIRECTIONS = 12
"""Directions of parallel lines tried, evenly spread over the half turn."""
SLABS_PER_STEP = 2
"""Places a line may go, per grid step across the area."""
NAME_RADII_KM = (15.0, 30.0)
"""How far a line may move to pass through named points."""
CENTRE_NAME_KM = 15.0
"""How far a centre may move to a named point."""
MOST_DRAWINGS = 8
"""Plans drawn and checked in full, cheapest first, before the next shape is tried."""
MOST_REPLANS = 4
"""Drawings of one plan, changed each time a strip meets a neighbour it wasn't planned to."""

OUTERMOST_NM = (30, 60, 100, 150, 200, 250, 300, 400)
"""Outermost circles tried inside a strip between lines."""
MANY_BANDS = 5
"""Circles in more bands than this are tried again on radii a mile apart."""

SEARCH_NEAR_NM = 100
"""When centres are searched for, circles have to fit out to here. Lines can take over from them farther out."""
SEARCH_OUTERMOST_NM = tuple(range(50, 310, 10))
SEARCH_DIRECTIONS = 36
"""The same two, round a centre that was searched for."""
SAMPLE_EVERY = 16
"""One point in this many is tried first, to show that some ring far from a centre fits no value."""


def strip_piece(
    grid: AreaGrid, start, end, settings: Settings, around: list[tuple[BaseGeometry, int]],
    contacts: Contacts | None = None, circles: bool = True, workers: int = 1, search_centre: bool = False,
) -> Piece | None:
    """The forecast for one area and period as strips, or ``None`` when none hold.

    ``around`` are the bands of other areas over the same time, ``(polygon,
    value)``: their values stay, and every strip that touches one is kept
    within the neighbour limit of it.

    Lines are tried in every direction first. Circles, and circles inside
    lines, take over when no direction holds. With ``search_centre`` only
    circles are tried, round centres looked for minute by minute. That is
    slow: it is for an area that nothing else gives a forecast.
    """
    search = _Search(grid, start, end, settings, around, contacts or Contacts(), workers)
    if not search.points(1).x.size:
        return None
    if search_centre:
        return search.round_searched_centres()
    return search.straight() or (search.round_lows() if circles else None)


@dataclass(eq=False)
class _Design:
    """A plan to draw: lines, circles, or circles inside strip ``host`` of the lines."""

    cost: float
    shape: Shape
    plan: StripPlan
    detail: int
    inside: Circles | None = None
    ring_plan: StripPlan | None = None
    host: int = 0


@dataclass(eq=False)
class _Rings:
    """Circles out to one radius, to go inside a strip between lines."""

    rise_outwards: bool
    line_moves: Moves
    table: StripTable
    cost: np.ndarray
    """What they cost at least, for each value of the strip round them."""


class _RoundLow:
    """The points strips are planned on, nearest a low first, to judge centres close to it."""

    def __init__(self, lon: float, lat: float, points: PlanPoints):
        self.low = lon, lat
        dx, dy = km_to_deg(lat)
        distance = np.hypot((points.x - lon) / dx, (points.y - lat) / dy)
        order = np.argsort(distance, kind="stable")
        self.distance = distance[order]
        self.points = _some_of(points, order)
        self.sample = _some_of(self.points, slice(None, None, SAMPLE_EVERY))

    def reaching(self, circles: Circles, n_slabs: int) -> PlanPoints:
        """At least the points that count for the first ``n_slabs`` slabs of ``circles``."""
        if n_slabs > circles.levels.size:
            return self.points  # the last slab has no outer edge
        margin = (self.points.margin + circles.slack) * circles.margin_scale
        reach = circles.levels[n_slabs - 1] + margin + float(circles.across(*self.low))
        # A degree of longitude is a little longer or shorter at the centre than at the low.
        n = int(np.searchsorted(self.distance, reach * 1.02 + 1.0, side="right"))
        return _some_of(self.points, slice(n))


def _some_of(points: PlanPoints, which) -> PlanPoints:
    return PlanPoints(*(a[which] for a in (points.x, points.y, points.hi, points.lo, points.mid)), points.margin)


class _Search:
    def __init__(self, grid: AreaGrid, start, end, settings: Settings, around, contacts: Contacts, workers: int):
        self.grid = grid
        self.start, self.end = start, end
        self.settings = settings
        self.around = around
        self.contacts = contacts
        self.workers = workers
        self._points: dict[int, PlanPoints] = {}
        self.contact = self._find_contact()

    # --- shapes in the order they are tried ------------------------------------

    def straight(self) -> Piece | None:
        return self._one_shape(self._directions(1), 1) or self._one_shape(self._directions(2), 2)

    def round_lows(self) -> Piece | None:
        """Circles round the lows, alone or inside lines."""
        points = self.points(1)
        centres = [
            tuned_centres(*low, points, self.settings.tol, self.grid.step)
            for low in low_centres(self.grid.fld, self.grid.area.polygon, self.start, self.end)
        ]
        if not centres:
            return None
        best = centres[0][1:2] or centres[0]
        piece = self._one_shape(self._named_circles([c for found in centres for c in found]), 1)
        if piece is not None and len(piece.bands) <= MANY_BANDS:
            return piece
        # Rings a whole radius step wide can be more than are needed where
        # the QNH falls fast.
        fine = [Circles.at_minute(*c, self.grid.area.polygon, step_nm=1) for c in best]
        if piece is not None:
            finer = self._one_shape(fine, 2)
            return finer if finer is not None and len(finer.bands) < len(piece.bands) else piece
        return (
            self._circles_inside_lines(self._directions(1), self._named_circles(best), OUTERMOST_NM, 1)
            or self._one_shape(fine, 2)
            or self._circles_inside_lines(self._directions(1), fine, OUTERMOST_NM, 2)
        )

    def round_searched_centres(self) -> Piece | None:
        area = self.grid.area.polygon
        for low in low_centres(self.grid.fld, area, self.start, self.end):
            misfit = functools.partial(self._misfit, _RoundLow(*low, self.points(2)))
            found = [(misfit(*c), Circles(*c, area, step_nm=1)) for c in searched_centres(*low, misfit)]
            fit_near = [circles for (bad_near, _, _), circles in found if not bad_near]
            piece = self._one_shape([circles for (_, bad_anywhere, _), circles in found if not bad_anywhere], 2) or (
                self._circles_inside_lines(self._directions(2, SEARCH_DIRECTIONS), fit_near[:2], SEARCH_OUTERMOST_NM, 2)
            )
            if piece is not None:
                return piece
        return None

    def _directions(self, detail: int, n: int = DIRECTIONS) -> list[Lines]:
        width = self.grid.step / (SLABS_PER_STEP * detail)
        return [Lines(math.pi * k / n, width, self.grid.area.polygon) for k in range(n)]

    def _named_circles(self, centres: list[Centre]) -> list[Circles]:
        """Circles round the named point nearest each centre, if one is close, and round the centre itself."""
        area, points = self.grid.area.polygon, self.settings.points
        out = []
        for lon, lat in centres:
            named = points.nearest(lon, lat, CENTRE_NAME_KM) if points is not None else None
            if named is not None:
                out.append(Circles(named.lon, named.lat, area, label=named.name))
            out.append(Circles.at_minute(lon, lat, area))
        return out

    def _misfit(self, near_low: _RoundLow, lon: float, lat: float) -> tuple[int, bool, float]:
        """How badly circles round a centre fit.

        How many rings near it no value fits, whether there are any
        further out, and the widest range of QNH in one near it.
        """
        circles = Circles(lon, lat, self.grid.area.polygon, step_nm=1)
        if not circles.levels.size:
            return SEARCH_NEAR_NM, True, math.inf
        limits = self._limits(circles)

        def judge(points: PlanPoints) -> tuple[Slabs, np.ndarray]:
            slabs = slab_stats(circles, circles.across(points.x, points.y), points)
            low, high = self._bounds(slabs, limits)
            return slabs, low > high

        near = np.append(True, np.array(circles.radii_nm) < SEARCH_NEAR_NM)
        n_near = int(near.sum())
        slabs, none_fits = judge(near_low.reaching(circles, n_near))
        near &= np.isfinite(slabs.hi)
        widest = float((slabs.hi - slabs.lo)[near].max()) if near.any() else 0.0
        # More points only widen the range in a ring, so one that no value
        # fits on some of the points settles it. All of them are the last resort.
        anywhere = none_fits.any() or judge(near_low.sample)[1].any() or judge(near_low.points)[1].any()
        return int(none_fits[near].sum()), bool(anywhere), widest

    # --- what a plan has to meet -----------------------------------------------

    def points(self, detail: int) -> PlanPoints:
        """The points that strips are planned on, finer for a higher ``detail``."""
        if detail not in self._points:
            grid = self.grid
            x, y, margin = grid.once(("strip points", detail), lambda: _fine_points(grid, detail))
            hi, lo = (grid.at(a, x, y) for a in grid.hi_lo(self.start, self.end))
            self._points[detail] = PlanPoints(x, y, hi, lo, (hi + lo) / 2, margin)
        return self._points[detail]

    def _find_contact(self) -> list[tuple[np.ndarray, np.ndarray, int]]:
        """Points of the area's outline on each band of ``around``, with its value."""
        outline = shapely.get_coordinates(self.grid.area.polygon.boundary.segmentize(self.grid.step / 8))
        x, y = outline.T
        out = []
        for polygon, value in self.around:
            west, south, east, north = polygon.bounds
            near = np.flatnonzero((x >= west - 1e-5) & (x <= east + 1e-5) & (y >= south - 1e-5) & (y <= north + 1e-5))
            on = near[shapely.dwithin(shapely.points(outline[near]), polygon, 2e-6)]
            if on.size:
                out.append((x[on], y[on], int(value)))
        return out

    def _limits(self, shape: Shape, clashes: Iterable[Clash] = (), contact=None) -> Limits:
        """What the bands of other areas allow in each slab."""
        n, max_diff = shape.levels.size + 1, self.settings.max_diff
        limits = Limits(np.full(n, -np.inf), np.full(n, np.inf))
        pad = self.grid.step / 4 * shape.margin_scale
        for x, y, value in self.contact if contact is None else contact:
            across = shape.across(x, y)
            for at in (across - pad, across + pad):
                slab = np.searchsorted(shape.levels, at, side="right")
                np.maximum.at(limits.low, slab, value - max_diff)
                np.minimum.at(limits.high, slab, value + max_diff)
        for clash in clashes:
            limits.low[clash.slab] = max(limits.low[clash.slab], clash.value - max_diff)
            limits.high[clash.slab] = min(limits.high[clash.slab], clash.value + max_diff)
        return limits

    def _bounds(self, slabs: Slabs, limits: Limits) -> tuple[np.ndarray, np.ndarray]:
        low, high = slabs.bounds(self.settings.tol)
        return np.maximum(low, limits.low), np.minimum(high, limits.high)

    # --- lines or circles alone --------------------------------------------------

    def _one_shape(self, shapes: list[Lines] | list[Circles], detail: int) -> Piece | None:
        """The cheapest strips of any one of ``shapes`` that hold."""
        shapes = [s for s in shapes if s.levels.size]
        designs = in_threads(lambda shape: self._designs(shape, detail), shapes, self.workers)
        return self._first_that_holds([d for found in designs for d in found])

    def _designs(self, shape: Shape, detail: int, clashes: Iterable[Clash] = ()) -> list[_Design]:
        points, s = self.points(detail), self.settings
        plans = plan_strips(
            shape, shape.across(points.x, points.y), points, self._limits(shape, clashes), s.tol, s.max_diff
        )
        return [_Design(plan.cost, shape, plan, detail) for plan in plans]

    # --- circles inside a strip between lines ------------------------------------

    def _circles_inside_lines(
        self, directions: list[Lines], all_circles: list[Circles], outermost_nm: tuple[int, ...], detail: int
    ) -> Piece | None:
        lines = [shape for shape in directions if shape.levels.size]
        designs = []
        for circles in all_circles:
            outermost = [circles.radii_nm.index(nm) for nm in outermost_nm if nm in circles.radii_nm]
            if outermost and lines:
                designs += self._nested_designs(lines, circles, outermost, detail)
        return self._first_that_holds(designs)

    def _nested_designs(
        self, lines: list[Lines], circles: Circles, outermost: list[int], detail: int
    ) -> list[_Design]:
        """Plans for ``circles`` out to each of the levels ``outermost``, inside each set of lines."""
        points, s = self.points(detail), self.settings
        values = value_range(points.hi.max(), points.lo.min(), s.tol, s.max_diff)
        from_centre = circles.across(points.x, points.y)
        slabs, limits = slab_stats(circles, from_centre, points), self._limits(circles)
        margin = (points.margin + circles.slack) * circles.margin_scale

        @functools.cache
        def ring_table(moves: Moves) -> StripTable:
            return StripTable(slabs, limits, s.tol, values, moves, float(points.x.size))

        # One pass over the points for each set of lines covers every radius.
        depth = np.searchsorted(circles.levels[outermost] - margin, from_centre, side="left")
        outside = in_threads(
            lambda shape: slab_stats(shape, shape.across(points.x, points.y), points, depth, len(outermost)),
            lines, self.workers,
        )
        contact = [(x, y, value, circles.across(x, y)) for x, y, value in self.contact]
        designs = []
        for q, level in enumerate(outermost):
            rings = _ring_choices(ring_table, level + 1, s.max_diff)
            if not rings or not (depth > q).any():
                continue
            reach = circles.levels[level] - margin
            contact_outside = [(x[r > reach], y[r > reach], value) for x, y, value, r in contact]

            def plan(n: int, q=q, level=level, rings=rings, contact_outside=contact_outside) -> list[_Design]:
                deeper = Slabs(*(a[q] for a in (outside[n].hi, outside[n].lo, outside[n].count, outside[n].total)))
                return self._lines_round(lines[n], deeper, circles, level, rings, contact_outside, detail)

            designs += [d for found in in_threads(plan, range(len(lines)), self.workers) for d in found]
        return designs

    def _lines_round(
        self, lines: Lines, slabs: Slabs, circles: Circles, level: int, rings: list[_Rings], contact, detail: int
    ) -> list[_Design]:
        """Plans for one set of lines beyond the circle at ``level``, each with one choice of rings inside."""
        points, s = self.points(detail), self.settings
        limits = self._limits(lines, contact=contact)
        low, high = self._bounds(slabs, limits)
        if (low > high).any():
            return []
        at = float(lines.across(circles.lon, circles.lat))
        reach = circles.levels[level] * math.hypot(circles.dx * lines.nx, circles.dy * lines.ny)
        reach += points.margin + lines.slack
        first, last = (int(np.searchsorted(lines.levels, edge, side="right")) for edge in (at - reach, at + reach))
        host_slabs = slice(first, last + 1)
        if slabs.hi[host_slabs].max() - slabs.lo[host_slabs].min() > 2 * s.tol:
            return []  # no one value for the strip that the circles sit in
        designs = []
        for choice in rings:
            block = Block(first, last, choice.cost)
            table = StripTable(
                slabs, limits, s.tol, choice.table.values, choice.line_moves, float(points.x.size), block
            )
            best = table.best()
            if best is None:
                continue
            cost, v = best
            plan = StripPlan(cost, *table.strips(slabs.hi.size, v))
            host = next(t for t, cut in enumerate(plan.cuts) if cut > first)
            if choice.rise_outwards and min(plan.values) < plan.values[host]:
                continue  # no other strip may be lower than the one round the circles
            outermost = choice.table.value_before(level + 1, plan.values[host] - int(table.values[0]))
            inner = StripPlan(0.0, *choice.table.strips(level + 1, outermost))
            # The strips' own cost counts a value once for each strip that
            # takes it; here a band is counted once.
            total = len({*plan.values, *inner.values}) + cost - int(cost)
            designs.append(_Design(total, lines, plan, detail, circles, inner, host))
        return designs

    # --- drawing the plans -------------------------------------------------------

    def _first_that_holds(self, designs: list[_Design]) -> Piece | None:
        for design in sorted(designs, key=lambda d: d.cost)[:MOST_DRAWINGS]:
            design, piece = self._draw_replanned(design)
            if piece is None:
                continue
            if self.settings.points is not None and isinstance(design.shape, Lines):
                for radius_km in NAME_RADII_KM:
                    named = self._draw(design, radius_km)
                    if isinstance(named, Piece):
                        return named
            return piece
        return None

    def _draw_replanned(self, design: _Design) -> tuple[_Design, Piece | None]:
        """Draw a plan, and plan its shape again when a strip meets a band the plan didn't know of."""
        clashes: list[Clash] = []
        for _ in range(MOST_REPLANS):
            drawn = self._draw(design)
            if not isinstance(drawn, Clash):
                return design, drawn
            clashes.append(drawn)
            again = self._designs(design.shape, design.detail, clashes)
            if not again:
                break
            design = again[0]
        return design, None

    def _draw(self, design: _Design, name_radius_km: float = 0.0) -> Piece | Clash | None:
        plan, points = design.plan, self.settings.points if name_radius_km > 0 else None
        if len(plan.cuts) == 1 and design.inside is None:
            return None  # one strip: nothing to split
        if isinstance(design.shape, Circles):
            rings = self._parts(design.shape, plan.cuts[:-1])
            layout = rings and Layout(design.shape, rings, plan.values, ends=plan.cuts)
        else:
            lines = self._parts(design.shape, plan.cuts[:-1], points, name_radius_km)
            rings = self._parts(design.inside, design.ring_plan.cuts) if design.inside is not None else []
            layout = None
            if lines is not None and rings is not None:
                nested = design.inside is not None
                layout = Layout(
                    design.inside, rings, design.ring_plan.values if nested else [], design.shape, lines, plan.values,
                    design.host, ends=None if nested else plan.cuts,
                )
        if layout is None:
            return None
        return draw_strips(self.grid, layout, self.start, self.end, self.settings, self.around, self.contacts)

    def _parts(self, shape: Shape, cuts: list[int], *named) -> list[SplitPart] | None:
        """The lines at the end of slabs ``cuts``; ``None`` when one can't be drawn."""
        parts = [shape.part(shape.levels[cut - 1], self.grid.zone, *named) for cut in cuts]
        return None if None in parts else parts


def _ring_choices(ring_table, n_rings: int, max_diff: int) -> list[_Rings]:
    """The ways the values can run in the rings and on through the lines round them.

    Either they rise from the centre outwards and the lines go up or down
    in steps of their own, or both go up or down in the same steps.
    """
    out = []
    for rise_outwards in (True, False):
        for step in range(max_diff, 0, -1):
            table = ring_table(rising(max_diff) if rise_outwards else ladder(step))
            if np.isfinite(table.cost[n_rings]).any():
                out.append(_Rings(rise_outwards, ladder(step), table, table.cheapest_before(n_rings)))
    return out


def _fine_points(grid: AreaGrid, detail: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Low-level points on a finer lattice than the sample points, and the lattice's diagonal.

    An eighth of a grid step apart on a grid of a fifth of a degree or
    coarser, and a quarter on a finer one; half that for ``detail`` 2.
    """
    finer = (2 if grid.step >= 0.2 else 1) * detail
    if finer == 1:
        x, y = grid.x, grid.y
    else:
        x, y = (np.linspace(a[0], a[-1], (a.size - 1) * finer + 1) for a in (grid.x, grid.y))
    margin = math.hypot(float(abs(x[1] - x[0])), float(abs(y[1] - y[0])))
    if finer == 1 and grid.no_low_ground:
        return grid.xx[grid.cells], grid.yy[grid.cells], margin
    row, col = np.nonzero(poly_mask_grid(grid.area.polygon.buffer(margin + 1.0 / 60, quad_segs=2), x, y))
    x, y = x[col], y[row]
    if not grid.no_low_ground:
        low = grid.at(grid.elev, x, y) < grid.low_level_ft if finer > 1 else grid.low[row, col]
        x, y = x[low], y[low]
    return x, y, margin
