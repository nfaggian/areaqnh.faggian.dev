"""BoM-style Area QNH message text."""

from __future__ import annotations

import functools
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.geometry.base import BaseGeometry

from .geometry import Gazetteer, describe_line, faces, is_closed, side_of

if TYPE_CHECKING:
    from .model import Piece, Solution

EDGE_DEG = 1e-6
"""How far a line may lie from the edge of a region it bounds."""


def _area_sort_key(area_id: str) -> tuple:
    return (0, int(area_id), "") if area_id.isdigit() else (1, 0, area_id)


def _hour(t: np.datetime64) -> int:
    return int((t - t.astype("datetime64[D]")).astype("timedelta64[h]").astype(int))


def period_label(start: np.datetime64, end: np.datetime64) -> str:
    """``04/07`` for a period; midnight at its end is 24."""
    return f"{_hour(start):02d}/{_hour(end) or 24:02d}"


@dataclass
class Clause:
    """One part of a message: a region, written by the lines that bound it."""

    kind: str
    """``SIDE``, ``WITHIN``, ``OUTSIDE``, ``BETWEEN`` or ``REST``."""
    value: int
    lines: list[LineString]
    face: BaseGeometry | None = None


class _Region:
    """One separate part of a band."""

    def __init__(self, face: Polygon):
        self.face = face
        self.bounds = face.bounds

    @functools.cached_property
    def grown(self) -> BaseGeometry:
        return self.face.buffer(EDGE_DEG, quad_segs=2)

    def is_bounded_by(self, cut: BaseGeometry) -> bool:
        """Whether more than half of ``cut`` runs along or inside this region."""
        west, south, east, north = self.bounds
        cut_west, cut_south, cut_east, cut_north = cut.bounds
        if (
            cut_west > east + EDGE_DEG
            or cut_east < west - EDGE_DEG
            or cut_south > north + EDGE_DEG
            or cut_north < south - EDGE_DEG
            or cut.length <= 0
        ):
            return False
        return self.grown.intersection(cut).length > 0.5 * cut.length


def _regions(polygon: BaseGeometry, cache: dict) -> list[_Region]:
    entry = cache.get(id(polygon))
    if entry is None:
        entry = cache[id(polygon)] = (polygon, [_Region(face) for face in faces(polygon)])
    return entry[1]


def _is_bounded_by(region: _Region, cut: BaseGeometry, cache: dict) -> bool:
    key = (id(region), id(cut))
    if key not in cache:
        cache[key] = (region, cut, region.is_bounded_by(cut))
    return cache[key][2]


def _line_parts(geom: BaseGeometry | None) -> list[LineString]:
    if geom is None or geom.is_empty:
        return []
    return list(geom.geoms) if hasattr(geom, "geoms") else [geom]


def plan(piece: Piece, cache: dict | None = None) -> tuple[list[Clause], list[tuple[BaseGeometry, int, int]]]:
    """Clauses for a piece, and the parts of bands that cannot be written.

    A band can be several separate regions (either side of a trough, or
    inside closed isobars). Each region of every band except the ``REST``
    band gets a clause of its own, written with every line that bounds it,
    so the text never leaves part of a band under another band's value. A
    region that no line bounds (a detached part of the area that lies wholly
    in one band) cannot be written: it is returned as ``(region, band value,
    REST value)`` for the solver to check.

    ``cache`` is a dict a caller may keep while it plans many pieces that
    share the same polygon and cutter objects. Entries are keyed by ``id``
    and hold the objects, so the ids stay theirs.
    """
    bands = list(piece.bands)
    if len(bands) < 2:
        return [Clause("REST", b.value, []) for b in bands], []
    if piece.clauses is not None:
        # Strips are written when they are drawn: each lies between its two
        # lines wherever the area's outline cuts it.
        return list(piece.clauses), []
    if cache is None:
        cache = {}
    lines = list(piece.lines) + [None] * (len(bands) - 1 - len(piece.lines))
    # "REST" goes to whichever end band covers more of the area.
    if bands[0].polygon.area > bands[-1].polygon.area:
        bands.reverse()
        lines.reverse()

    clauses: list[Clause] = []
    unwritten = []
    rest = bands[-1].value
    for j, band in enumerate(bands[:-1]):
        candidates = (_line_parts(lines[j - 1]) if j else []) + _line_parts(lines[j])
        # A straight split line may run on past its end corners, so it is
        # matched by where it cuts the area; an isobar by the line itself.
        cuts = [piece.part_cutters.get(line.wkb, line) for line in candidates]
        for region in _regions(band.polygon, cache):
            bounding = [line for line, cut in zip(candidates, cuts) if _is_bounded_by(region, cut, cache)]
            if bounding:
                clauses.append(Clause(_clause_kind(bounding, region.face), band.value, bounding, region.face))
            else:
                unwritten.append((region.face, band.value, rest))
    clauses.append(Clause("REST", rest, []))
    return clauses, unwritten


def _clause_kind(lines: list[LineString], face: Polygon) -> str:
    if len(lines) > 1:
        return "BETWEEN"
    if not is_closed(lines[0]):
        return "SIDE"
    inside = Polygon(lines[0]).buffer(EDGE_DEG).covers(face.representative_point())
    return "WITHIN" if inside else "OUTSIDE"


def format_piece(piece: Piece, gazetteer: Gazetteer | None = None, with_period: bool = False) -> str:
    """``AREA 70: N OF A/B/C 1007, BETWEEN ... AND ... 1004, REST 997``.

    ``with_period`` puts the piece's own period after the area number
    (``AREA 70: 01/02 1007``), for an area whose window is split in time.
    """
    head = f"AREA {piece.area_id}: " + (f"{piece.period} " if with_period else "")
    if not piece.bands:
        return head + "NIL"
    clauses, _ = plan(piece)
    if len(clauses) == 1:
        return head + str(clauses[0].value)
    parts = []
    for clause in clauses:
        # Straight split lines carry their own text (corners, or a circle).
        lines = [piece.part_texts.get(line.wkb) or describe_line(line, gazetteer) for line in clause.lines]
        if clause.kind == "REST":
            lead = "REST"
        elif clause.kind == "SIDE":
            lead = f"{side_of(clause.lines[0], clause.face)} OF {lines[0]}"
        elif clause.kind == "BETWEEN":
            lead = "BETWEEN " + " AND ".join(lines)
        else:
            lead = f"{clause.kind} {lines[0]}"
        parts.append(f"{lead} {clause.value}")
    return head + ", ".join(parts)


def format_messages(solution: Solution, gazetteer: Gazetteer | None = None, amendment: bool = False) -> str:
    """One message for the validity window, areas in numeric order.

    The header always carries the full 3-hour window, the only validity
    periods the BoM guide uses. An area whose window is split in time gets
    one line per part, each with its period after the area number
    (``AREA 68: 04/05 ...``), so no area drops out of the window's message.
    """
    header = "AMD AREA QNH" if amendment else "AREA QNH"
    by_area: dict[str, list[Piece]] = defaultdict(list)
    for piece in solution.pieces:
        by_area[piece.area_id].append(piece)
    lines = [f"{header} {period_label(solution.window_start, solution.window_end)}"]
    for area_id in sorted(by_area, key=_area_sort_key):
        pieces = sorted(by_area[area_id], key=lambda p: p.start)
        lines += [format_piece(p, gazetteer, with_period=len(pieces) > 1) for p in pieces]
    return "\n".join(lines)
