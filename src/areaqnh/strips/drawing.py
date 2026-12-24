"""A row of strips as drawn: its polygons, held to every rule, and its message."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

from ..bands import Band, feasible_interval
from ..geometry import poly_mask_grid, polygonal
from ..grid import AreaGrid
from ..lines import SplitPart
from ..message import Clause
from ..model import IssuedBand, Piece, Settings
from ..neighbours import Contacts, boxes_meet
from .shapes import Circles, Lines

LEAST_AREA = 1e-9


@dataclass(frozen=True)
class Clash:
    """A strip meets a band of another area that the plan didn't know it would."""

    slab: int
    """The last slab of the strip."""
    value: int
    """The value of the other band."""


@dataclass(eq=False)
class Layout:
    """The lines drawn and the value of each strip.

    Rings come first: strip ``k`` is inside circle ``k`` and outside circle
    ``k - 1``. Then come the strips between the lines. With both, the
    circles sit inside strip ``host`` of the lines.
    """

    circles: Circles | None = None
    rings: list[SplitPart] = field(default_factory=list)
    ring_values: list[int] = field(default_factory=list)
    lines: Lines | None = None
    cuts: list[SplitPart] = field(default_factory=list)
    line_values: list[int] = field(default_factory=list)
    host: int = 0
    ends: list[int] | None = None
    """For one shape alone: the slab each strip ends before."""

    def __post_init__(self) -> None:
        self.parts = self.rings + self.cuts
        self.values = self.ring_values + self.line_values
        n_rings, n_lines = len(self.rings), len(self.line_values)
        self.sides = [(k, k + 1) for k in range(n_rings)]
        """The two strips either side of each part."""
        if n_rings and n_lines:
            self.sides[-1] = (n_rings - 1, n_rings + self.host)
        self.sides += [(n_rings + t, n_rings + t + 1) for t in range(len(self.cuts))]
        self.edges = [
            sorted((p for p, pair in enumerate(self.sides) if s in pair), key=lambda p, s=s: p < n_rings <= s)
            for s in range(len(self.values))
        ]
        """The parts round each strip. For the host, its lines come before the circle inside it."""

    def strip_of(self, x: np.ndarray, y: np.ndarray) -> np.ndarray | None:
        """The strip each point is in, or ``None`` when the lines don't nest."""
        ring = _parts_passed(self.circles, self.rings, x, y)
        line = _parts_passed(self.lines, self.cuts, x, y)
        if ring is None or line is None:
            return None
        if not self.line_values:
            return ring
        inside = ring < len(self.rings)
        if (line[inside] != self.host).any():
            return None  # the circles reach beyond their strip
        return np.where(inside, ring, len(self.rings) + line)

    def polygons(self, area: BaseGeometry) -> list[BaseGeometry]:
        """``area`` cut into the strips."""
        out = []
        for k, ring in enumerate(self.rings):
            hole = [self.rings[k - 1].line] if k else []
            out.append(area.intersection(Polygon(ring.line, hole)))
        circles = Polygon(self.rings[-1].line) if self.rings else None
        if self.lines is None:
            out.append(area.difference(circles))
        for t in range(len(self.line_values)):
            strip = area
            if t > 0:
                strip = strip.intersection(self.lines.half_plane(self.cuts[t - 1], True, area))
            if t < len(self.cuts):
                strip = strip.intersection(self.lines.half_plane(self.cuts[t], False, area))
            if circles is not None and t == self.host:
                strip = strip.difference(circles)
            out.append(strip)
        return [_clean(g) for g in out]


def _parts_passed(shape: Circles | Lines | None, parts: list[SplitPart], x, y) -> np.ndarray | None:
    """How many of ``parts`` each point is beyond, or ``None`` when it is beyond one but not the one before."""
    count = np.zeros(x.shape, dtype=int)
    before = None
    for part in parts:
        beyond = shape.beyond(part, x, y)
        if before is not None and (beyond & ~before).any():
            return None
        count += beyond
        before = beyond
    return count


def _clean(geom: BaseGeometry) -> BaseGeometry:
    return polygonal(geom if geom.is_valid else shapely.make_valid(geom))


def draw_strips(
    grid: AreaGrid, layout: Layout, start, end, settings: Settings, around: list[tuple[BaseGeometry, int]],
    contacts: Contacts,
) -> Piece | Clash | None:
    """The piece for ``layout``, or ``None`` when it breaks a rule."""
    values = sorted(set(layout.values))
    lines = _lines_between(layout, values, settings.max_diff)
    if lines is None:
        return None
    bands = _bands(grid, layout, values, start, end, settings.tol)
    if bands is None or _any_cross(layout.parts):
        return None
    strips = layout.polygons(grid.area.polygon)
    if any(g.area <= LEAST_AREA for g in strips):
        return None
    # Circles wholly outside the strip meant to hold them cross no line:
    # it shows where the strips lie.
    inner = shapely.get_coordinates([g.representative_point() for g in strips])
    if not np.array_equal(layout.strip_of(inner[:, 0], inner[:, 1]), np.arange(len(strips))):
        return None
    polygons = []
    for value in values:
        mine = [g for g, v in zip(strips, layout.values) if v == value]
        polygons.append(mine[0] if len(mine) == 1 else _clean(shapely.unary_union(mine)))
    if not grid.no_low_ground:
        for value, polygon in zip(values, polygons):
            along = _lines_round(layout, value)
            if grid.worst(polygon, value, start, end, along) > settings.tol + 1e-9:
                return None
    for i, a in enumerate(polygons):
        for j in range(i + 2, len(polygons)):
            if values[j] - values[i] > settings.max_diff and contacts.touch(a, polygons[j]):
                return None
    for value, polygon in zip(values, polygons):
        for other, other_value in around:
            if abs(other_value - value) > settings.max_diff and contacts.touch(polygon, other):
                return _clash(layout, strips, value, other, other_value)
    area_edge = grid.area.polygon.buffer(1e-9, quad_segs=2)
    return Piece(
        grid.area.id, start, end,
        [IssuedBand(value, band, polygon) for value, band, polygon in zip(values, bands, polygons)],
        lines,
        line_labels=[list(p.names) for p in layout.parts],
        part_texts={p.wkb: p.text for p in layout.parts},
        part_cutters={p.wkb: shapely.intersection(p.cutter, area_edge) for p in layout.parts},
        clauses=_clauses(layout, values, polygons, strips),
    )


def _lines_between(layout: Layout, values: list[int], max_diff: int) -> list[BaseGeometry] | None:
    """The lines between consecutive values; ``None`` when one separates others, or values too far apart."""
    lines = [[] for _ in values[1:]]
    for part, (a, b) in zip(layout.parts, layout.sides):
        low, high = sorted((layout.values[a], layout.values[b]))
        at = values.index(low)
        if not 0 < high - low <= max_diff or values.index(high) != at + 1:
            return None
        lines[at].append(part.line)
    return [ls[0] if len(ls) == 1 else shapely.MultiLineString(ls) for ls in lines]


def _bands(grid: AreaGrid, layout: Layout, values: list[int], start, end, tol: float) -> list[Band] | None:
    """The band of each value from the sample points in it; ``None`` when one is out by more than ``tol``."""

    def in_area() -> np.ndarray:
        # grid.cells reaches half a grid step beyond the area, where the strips don't go.
        return grid.cells & poly_mask_grid(grid.area.polygon.buffer(1e-9, quad_segs=2), grid.x, grid.y)

    cells = grid.once(("cells in area",), in_area)
    strip = layout.strip_of(grid.xx[cells], grid.yy[cells])
    if strip is None:
        return None
    hi, lo = (a[cells] for a in grid.hi_lo(start, end))
    mid = (hi + lo) / 2
    cell_value = np.asarray(layout.values)[strip]
    bands = []
    for value in values:
        held = cell_value == value
        if not held.any():
            bands.append(Band(value, value, value, value, float(value), float(value), np.nan, np.nan, 0))
            continue
        highest, lowest = float(hi[held].max()), float(lo[held].min())
        if max(highest - value, value - lowest) > tol + 1e-9:
            return None
        lower, upper = feasible_interval(highest, lowest, tol)
        bands.append(Band(value, lower, upper, value, highest, lowest, float(mid[held].min()), float(mid[held].max()),
                          int(held.sum())))
    return bands


def _any_cross(parts: list[SplitPart]) -> bool:
    """Whether two lines meet inside the zone. Each strip has to lie between two that don't."""
    return any(
        boxes_meet(a.cutter.bounds, b.cutter.bounds) and a.cutter.intersects(b.cutter)
        for i, a in enumerate(parts) for b in parts[i + 1:]
    )


def _lines_round(layout: Layout, value: int) -> BaseGeometry | None:
    parts = sorted({p for s, v in enumerate(layout.values) if v == value for p in layout.edges[s]})
    if not parts:
        return None
    cutters = [layout.parts[p].cutter for p in parts]
    return cutters[0] if len(cutters) == 1 else shapely.unary_union(cutters)


def _clash(
    layout: Layout, strips: list[BaseGeometry], value: int, other: BaseGeometry, other_value: int
) -> Clash | None:
    """Which strip meets the band ``other``, for the plan to keep it within the limit."""
    if layout.ends is None:
        return None
    near = other.buffer(1e-5, quad_segs=2)
    for s, strip in enumerate(strips):
        if layout.values[s] == value and strip.intersects(near):
            return Clash(layout.ends[s] - 1, other_value)
    return None


def _clauses(
    layout: Layout, values: list[int], polygons: list[BaseGeometry], strips: list[BaseGeometry]
) -> list[Clause]:
    """The message: each strip by the lines round it, and REST for the end band that covers more of the area."""
    order = values[::-1] if polygons[0].area > polygons[-1].area else values
    clauses = []
    for value in order[:-1]:
        for s, strip in enumerate(strips):
            if layout.values[s] != value:
                continue
            parts = [layout.parts[p] for p in layout.edges[s]]
            if len(parts) > 1:
                kind = "BETWEEN"
            elif s < len(layout.rings):
                kind = "WITHIN"
            else:
                kind = "OUTSIDE" if parts[0] in layout.rings else "SIDE"
            clauses.append(Clause(kind, value, [p.line for p in parts], strip))
    return [*clauses, Clause("REST", order[-1], [])]
