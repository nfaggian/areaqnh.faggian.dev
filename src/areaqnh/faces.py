"""Bands cut out by straight split lines and circles, if every rule holds.

The lines cut the area's zone into faces, and each face takes one value.
Drawings of one piece differ in a line or two, so most of their faces, and
most bands made of them, come back from one drawing to the next: what
depends on a face or on a band's faces alone is worked out once.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Hashable
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.geometry.base import BaseGeometry

from . import native
from .bands import Band, feasible_interval
from .cells import LowPoints, ZoneCells, cells_near, join_segments
from .geometry import EDGE_DEG, polygon_edges
from .lines import SplitPart
from .neighbours import boxes_meet

GROW_DEG = 1e-9
"""How far past its edge a band still holds a cell."""
TOUCH_DEG = 1e-7
"""Bands of one drawing this close count as touching."""


@dataclass
class Drawing:
    """An area cut into bands by split lines."""

    values: list[int]
    bands: list[Band]
    polygons: list[BaseGeometry]
    lines: list[BaseGeometry | None]
    """The lines between consecutive bands."""
    parts: list[SplitPart]
    """The split lines that are needed: both sides of any other took one value."""
    cell_band: np.ndarray
    """The band each cell is in; -1 for one in the zone only."""
    band_keys: list[Hashable] | None
    """Two drawings of one piece hold the same cells in bands with the same
    key. ``None`` when that is not known."""


class _Face:
    """One face of the zone, cut out by split lines."""

    def __init__(self, geom: BaseGeometry, guide: list[BaseGeometry], guide_boxes: list[tuple]):
        self.geom = geom
        self.box = geom.bounds
        self.cells: np.ndarray | None = None
        """The cells strictly inside, once looked for."""
        self.samples: dict[SplitPart, np.ndarray] = {}
        """Which of a split line's side samples are in this face, for the lines with any."""
        self.sampled: set[SplitPart] = set()
        self._guide = guide
        self._guide_boxes = guide_boxes
        self._hi, self._lo = -math.inf, math.inf
        self._allowed: dict[tuple[int, ...], tuple[int, ...]] = {}
        self._picked: dict[tuple[tuple[int, ...], frozenset[int]], int] = {}
        self._measured: dict[tuple[str, int], float | bool] = {}

    def set_cells(self, cells: np.ndarray, points: LowPoints) -> None:
        self.cells = cells
        self._hi = points.hi[cells].max(initial=-math.inf)
        self._lo = points.lo[cells].min(initial=math.inf)

    @functools.cached_property
    def inner_point(self) -> BaseGeometry:
        return self.geom.representative_point()

    @functools.cached_property
    def _edges(self):
        return polygon_edges(self.geom)[1:]

    def holds(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Indices of the points in the face or on its edge."""
        if native.kernels is None or self.geom.geom_type not in ("Polygon", "MultiPolygon"):
            return np.flatnonzero(shapely.intersects_xy(_prepared(self.geom), x, y))
        place = native.points_in_polygon(self._edges, x, y, EDGE_DEG)
        doubt = np.flatnonzero(place < 0)
        if doubt.size:
            place[doubt] = shapely.intersects_xy(_prepared(self.geom), x[doubt], y[doubt])
        return np.flatnonzero(place > 0)

    def allowed(self, values: tuple[int, ...], limit: float) -> tuple[int, ...]:
        """Indices of the values within ``limit`` of every cell in the face."""
        if values not in self._allowed:
            self._allowed[values] = tuple(
                j for j, v in enumerate(values) if self._hi - v <= limit and v - self._lo <= limit
            )
        return self._allowed[values]

    def picked(self, values: tuple[int, ...]) -> int | None:
        """The value :meth:`pick` found, if it has been asked."""
        j = self._picked.get((values, frozenset()))
        return None if j is None else values[j]

    def pick(self, values: tuple[int, ...], limit: float, without: frozenset[int] = frozenset()) -> int:
        """Index of the value the face takes, or -1.

        Of those allowed, the one whose band covers most of the face on the
        guide drawing or, when none covers any, the one whose band is
        nearest. ``without`` leaves values out.
        """
        key = (values, without)
        if key not in self._picked:
            allowed = [j for j in self.allowed(values, limit) if j not in without]
            if len(allowed) > 1:
                self._picked[key] = self._most_covered(allowed)
            else:
                self._picked[key] = allowed[0] if allowed else -1
        return self._picked[key]

    def _most_covered(self, allowed: list[int]) -> int:
        guide = self._guide
        meeting = [j for j in allowed if self._meets(j)]
        if len(meeting) == 1:
            only = guide[meeting[0]]
            if shapely.contains_properly(only, self.geom) or shapely.relate_pattern(only, self.geom, "2********"):
                return meeting[0]
            meeting = []  # it only touches the face
        best, best_overlap, total = -1, 0.0, 0.0
        # The band that holds the middle of the face goes first: it often
        # covers more than half of it, and then the rest need no measuring.
        for j in sorted(meeting, key=lambda j: not guide[j].contains(self.inner_point)):
            overlap = self._covered_by(j)
            total += overlap
            if overlap > best_overlap or (overlap == best_overlap > 0.0 and j < best):
                best, best_overlap = j, overlap
            if best >= 0 and self.geom.area - total < best_overlap - 1e-12:
                break
        return best if best >= 0 else min(allowed, key=self._distance)

    def _once(self, what: str, j: int, measure):
        if (what, j) not in self._measured:
            self._measured[what, j] = measure()
        return self._measured[what, j]

    def _meets(self, j: int) -> bool:
        guide = self._guide
        return j < len(guide) and self._once(
            "meets", j, lambda: boxes_meet(self.box, self._guide_boxes[j]) and guide[j].intersects(self.geom)
        )

    def _covered_by(self, j: int) -> float:
        return self._once("covered", j, lambda: self.geom.intersection(self._guide[j]).area)

    def _distance(self, j: int) -> float:
        if j >= len(self._guide) or self._guide[j].is_empty:
            return math.inf
        return self._once("distance", j, lambda: self.geom.distance(self._guide[j]))


class _Region:
    """The faces that took one value, joined."""

    def __init__(self, faces: list[_Face], area: BaseGeometry):
        self.geom = faces[0].geom if len(faces) == 1 else shapely.unary_union([f.geom for f in faces])
        self._area = area
        self.bands: dict[int, Band] = {}
        """Its band at each value, when its cells are just those of its faces."""

    @functools.cached_property
    def issued(self) -> BaseGeometry:
        """The part inside the area."""
        inside = self.geom.intersection(self._area)
        return inside if inside.is_valid else shapely.make_valid(inside)

    @functools.cached_property
    def shown(self) -> bool:
        return self.issued.area > 1e-9

    @functools.cached_property
    def _grown(self) -> BaseGeometry:
        return _prepared(self.geom.buffer(GROW_DEG, quad_segs=2))

    @functools.cached_property
    def _touching(self) -> BaseGeometry:
        return _prepared(self.geom.buffer(TOUCH_DEG, quad_segs=2))

    def holds(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return shapely.contains_xy(self._grown, x, y)

    def touches(self, other: _Region) -> bool:
        return boxes_meet(self.geom.bounds, other.geom.bounds, 2 * TOUCH_DEG) and self._touching.intersects(other.geom)


def _prepared(geom: BaseGeometry) -> BaseGeometry:
    shapely.prepare(geom)
    return geom


class Cutter:
    """Cuts one piece's area into bands along split lines.

    ``guide`` is the drawing the lines come from: a polygon for each value.
    """

    def __init__(
        self, area: BaseGeometry, zone_cells: ZoneCells, points: LowPoints, guide: list[BaseGeometry], tol: float,
        max_diff: int,
    ):
        self.area = _prepared(area)
        self.zone = _prepared(zone_cells.zone)
        self.zone_cells = zone_cells
        self.points = points
        self.guide = [_prepared(g) for g in guide]
        self._boxes = [g.bounds for g in guide]
        self.tol = tol
        self.limit = tol + 1e-9
        self.max_diff = max_diff
        self._mid = (points.hi + points.lo) / 2
        self._faces: dict[bytes, _Face | None] = {}
        self._regions: dict[tuple[_Face, ...], _Region] = {}
        self._touching: dict[tuple[_Region, _Region], bool] = {}
        self._near: dict[SplitPart, np.ndarray] = {}

    def draw(self, parts: list[SplitPart], values: list[int]) -> Drawing | None:
        """The bands that ``parts`` cut out, or ``None`` when they break a rule.

        Every low-level point needs a value within the tolerance, touching
        bands have to be within the neighbour limit, and every line has to
        separate one pair of consecutive values, or no message could
        describe it. ``values`` may go on past those of the guide drawing,
        for circles fitted where it has no band.
        """
        values = tuple(values)
        if not self._can_hold(parts, values):
            return None
        faces = self._cut(parts)
        if not faces or any(f.cells is not None and not f.allowed(values, self.limit) for f in faces):
            return None
        sides = _side_faces(parts, faces)
        fitted = any(p.inside is not None for p in parts)
        # A line with more than two values beside it often shows on faces met
        # before, without looking for the cells of the new ones.
        if not fitted and any(_pair_beside(pairs, lambda n: faces[n].picked(values)) is None for pairs in sides):
            return None
        if not self._find_cells(faces, values):
            return None
        value_of = self._fitted_values(parts, faces, values) if fitted else _Values(
            lambda n: values[faces[n].pick(values, self.limit)]
        )
        pairs = []
        for beside in sides:
            pairs.append(_pair_beside(beside, value_of.__getitem__))
            if pairs[-1] is None:
                return None
        face_values = [value_of[n] for n in range(len(faces))]
        if None in face_values:
            return None
        used = sorted(set(face_values))
        lines, needed = [[] for _ in used[1:]], []
        for part, pair in zip(parts, pairs):
            if not pair:
                continue
            at = used.index(pair[0])
            if used[at + 1] != pair[1]:
                return None
            lines[at].append(part.line)
            needed.append(part)
        return self._bands(parts, faces, [used.index(v) for v in face_values], used, lines, needed)

    def _can_hold(self, parts: list[SplitPart], values: tuple[int, ...]) -> bool:
        """False when cells that no line separates have no value in common."""
        cells = self.zone_cells
        if cells.table is None or not parts:
            return True
        return native.drawing_can_hold(
            cells.rows.ux, cells.rows.uy, cells.table, self.points.hi, self.points.lo, values,
            join_segments([p.segments for p in parts]), self.limit, ZoneCells.NEAR_LINE_DEG, cells.step_x, cells.step_y,
        )

    def _cut(self, parts: list[SplitPart]) -> list[_Face]:
        """The faces that ``parts`` cut the zone into."""
        noded = shapely.unary_union([self.zone_cells.boundary, *(p.whole for p in parts)])
        polygons = shapely.get_parts(shapely.polygonize(shapely.get_parts(noded)))
        out = []
        for polygon, key in zip(polygons.tolist(), shapely.to_wkb(polygons).tolist()):
            if key not in self._faces:
                face = None
                if polygon.area > 1e-12 and self.zone.covers(polygon.representative_point()):
                    inside = polygon if self.zone.covers(polygon) else polygon.intersection(self.zone)
                    face = _Face(inside, self.guide, self._boxes)
                self._faces[key] = face
            if self._faces[key] is not None:
                out.append(self._faces[key])
        return out

    def _find_cells(self, faces: list[_Face], values: tuple[int, ...]) -> bool:
        """Find the cells strictly inside each new face; False when no value fits one."""
        new = [f for f in faces if f.cells is None]
        if not new:
            return True
        claimed = np.zeros(self.points.x.size, dtype=bool)
        for face in faces:
            if face.cells is not None:
                claimed[face.cells] = True
        for face in new:
            face.set_cells(self._cells_in(face.geom, claimed), self.points)
            claimed[face.cells] = True
            if not face.allowed(values, self.limit):
                return False
        return True

    def _cells_in(self, geom: BaseGeometry, claimed: np.ndarray) -> np.ndarray:
        cells = self.zone_cells.rows.inside(geom, claimed)
        if cells is not None:
            return cells
        free = np.flatnonzero(~claimed)
        return free[shapely.contains_xy(geom, self.points.x[free], self.points.y[free])]

    def _fitted_values(self, parts: list[SplitPart], faces: list[_Face], values: tuple[int, ...]) -> list[int | None]:
        """The value of each face when some lines are fitted circles, which say which value is inside them."""
        fitted = sorted(
            ((Polygon(p.line), p.inside, p.scope or self.zone) for p in parts if p.inside is not None),
            key=lambda c: c[0].area,
        )
        inside_circles = frozenset(j for _, j, _ in fitted)
        others = inside_circles if len(inside_circles) < len(values) else frozenset()
        out = []
        for face in faces:
            at = face.inner_point
            j = next((j for circle, j, scope in fitted if circle.contains(at) and scope.contains(at)), None)
            if j is None:
                j = face.pick(values, self.limit, without=others)
            elif j not in face.allowed(values, self.limit):
                j = face.pick(values, self.limit)
            out.append(values[j] if j >= 0 else None)
        return out

    def _bands(self, parts, faces, band_of_face, values, lines, needed) -> Drawing | None:
        members: list[list[_Face]] = [[] for _ in values]
        for face, j in zip(faces, band_of_face):
            members[j].append(face)
        regions = [self._region(tuple(mine)) for mine in members]
        cell_band, plain = self._place_cells(parts, faces, band_of_face, regions)
        if cell_band is None:
            return None
        for a, first in enumerate(regions):
            for b, second in enumerate(regions[a + 1:], a + 1):
                if values[b] - values[a] > self.max_diff and self._touch(first, second):
                    return None
        shown = [j for j, region in enumerate(regions) if region.shown]
        if not shown or shown[-1] - shown[0] != len(shown) - 1:
            return None
        number = np.full(len(values), -1)
        number[shown] = np.arange(len(shown))
        return Drawing(
            values=[values[j] for j in shown],
            bands=[self._band(regions[j], values[j], cell_band == j, plain) for j in shown],
            polygons=[regions[j].issued for j in shown],
            lines=[_joined(lines[j]) for j in shown[:-1]],
            parts=needed,
            cell_band=number[cell_band],
            band_keys=[regions[j] for j in shown] if plain else None,
        )

    def _region(self, faces: tuple[_Face, ...]) -> _Region:
        if faces not in self._regions:
            self._regions[faces] = _Region(list(faces), self.area)
        return self._regions[faces]

    def _touch(self, a: _Region, b: _Region) -> bool:
        if (a, b) not in self._touching:
            self._touching[a, b] = a.touches(b)
        return self._touching[a, b]

    def _place_cells(self, parts, faces, band_of_face, regions) -> tuple[np.ndarray | None, bool]:
        """The first band, grown by :data:`GROW_DEG`, that holds each cell.

        Also whether that is simply the band of the face each cell is in. It
        is for a cell strictly inside a face, unless the cell is so near a
        line or the zone's edge that an earlier band reaches it too: those
        cells, and any in no face, are tested. ``None`` when a cell is in no
        band.
        """
        cell_band = np.full(self.points.x.size, -1)
        for face, j in zip(faces, band_of_face):
            cell_band[face.cells] = j
        near = [self.zone_cells.at_edge, *(self._near_line(p) for p in parts)]
        unsure = np.unique(np.concatenate([np.flatnonzero(cell_band < 0), *near]))
        for j, region in enumerate(regions):
            at = cell_band[unsure]
            test = unsure[(at < 0) | (at > j)]
            if test.size:
                cell_band[test[region.holds(self.points.x[test], self.points.y[test])]] = j
        if (cell_band[unsure] < 0).any():
            return None, False
        return cell_band, not unsure.size

    def _near_line(self, part: SplitPart) -> np.ndarray:
        if part not in self._near:
            self._near[part] = cells_near(part.whole, self.zone_cells.rows, ZoneCells.NEAR_LINE_DEG)
        return self._near[part]

    def _band(self, region: _Region, value: int, held: np.ndarray, plain: bool) -> Band:
        if plain and value in region.bands:
            return region.bands[value]
        if held.any():
            hi, lo, mid = float(self.points.hi[held].max()), float(self.points.lo[held].min()), self._mid[held]
            lower, upper = feasible_interval(hi, lo, self.tol)
            band = Band(value, lower, upper, value, hi, lo, float(mid.min()), float(mid.max()), int(held.sum()))
        else:
            band = Band(value, value, value, value, float(value), float(value), np.nan, np.nan, 0)
        if plain:
            region.bands[value] = band
        return band


def _joined(lines: list[LineString]) -> BaseGeometry | None:
    if not lines:
        return None
    return lines[0] if len(lines) == 1 else shapely.MultiLineString(lines)


class _Values(dict):
    """The value of each face by its number, picked when it is first asked for."""

    def __init__(self, pick: Callable[[int], int]):
        super().__init__()
        self._pick = pick

    def __missing__(self, n: int) -> int:
        self[n] = self._pick(n)
        return self[n]


def _pair_beside(pairs: list[tuple[int, int]], value_of: Callable[[int], int | None]) -> tuple[int, ...] | None:
    """The two values a line separates: ``()`` when both sides take one value, ``None`` when there are more.

    Faces whose value isn't known don't count.
    """
    found = ()
    for a, b in pairs:
        va, vb = value_of(a), value_of(b)
        if va is None or vb is None or va == vb:
            continue
        pair = (va, vb) if va < vb else (vb, va)
        if found and pair != found:
            return None
        found = pair
    return found


def _side_faces(parts: list[SplitPart], faces: list[_Face]) -> list[list[tuple[int, int]]]:
    """For each line, the pairs of faces that lie across it from each other."""
    starts = np.cumsum([0, *(p.sides[0].size for p in parts)]).tolist()
    face_of = np.full(starts[-1], -1)
    n_held = 0
    every = set(parts)
    for n, face in enumerate(faces):
        if not every <= face.sampled:
            _sample(face, [p for p in parts if p not in face.sampled])
        held = face.samples
        if held:
            for part, start in zip(parts, starts):
                if part in held:
                    face_of[held[part] + start] = n
                    n_held += held[part].size
    if n_held > np.count_nonzero(face_of >= 0):  # some lie in two faces
        face_of = _first_face(parts, faces)
    out = []
    for start, end in zip(starts[:-1], starts[1:]):
        a, b = face_of[start:end:2], face_of[start + 1:end:2]
        across = (a >= 0) & (b >= 0) & (a != b)
        out.append(sorted(set(zip(a[across].tolist(), b[across].tolist()))))
    return out


def _sample(face: _Face, parts: list[SplitPart]) -> None:
    """Find which side samples of ``parts`` lie in ``face``."""
    face.sampled.update(parts)
    west, south, east, north = face.box
    near = []
    for part in parts:
        box = part.sides_box
        if box[0] <= east and box[2] >= west and box[1] <= north and box[3] >= south:
            near.append(part)
    if not near:
        return
    x, y = near[0].sides if len(near) == 1 else (np.concatenate(v) for v in zip(*(p.sides for p in near)))
    held = face.holds(x, y)
    if not held.size:
        return
    start = 0
    for part in near:
        end = start + part.sides[0].size
        i, j = held.searchsorted((start, end))
        if j > i:
            face.samples[part] = held[i:j] - start
        start = end


def _first_face(parts: list[SplitPart], faces: list[_Face]) -> np.ndarray:
    """The face of each side sample when some lie in two: the first that a search tree finds."""
    x, y = (np.concatenate(v) for v in zip(*(p.sides for p in parts)))
    geoms = np.array([f.geom for f in faces], dtype=object)
    sample, face = shapely.STRtree(geoms).query(shapely.points(x, y), predicate="intersects")
    sample, first = np.unique(sample, return_index=True)
    out = np.full(x.size, -1)
    out[sample] = face[first]
    return out
