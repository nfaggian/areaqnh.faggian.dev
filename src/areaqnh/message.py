"""BoM-style Area QNH message text."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

from shapely.geometry import LineString, Polygon
from shapely.geometry.base import BaseGeometry

from .geometry import Gazetteer, describe_line, faces, is_closed, side_of

if TYPE_CHECKING:
    from .solver import Piece, Solution


def _area_sort_key(area_id: str):
    return (0, int(area_id), "") if area_id.isdigit() else (1, 0, area_id)


@dataclass
class Clause:
    """One part of a message: a region, written by the lines that bound it."""

    kind: str
    """``SIDE``, ``WITHIN``, ``OUTSIDE``, ``BETWEEN`` or ``REST``."""
    value: int
    lines: list[LineString]
    face: BaseGeometry | None = None


def _line_parts(geom) -> list[LineString]:
    if geom is None or geom.is_empty:
        return []
    return list(geom.geoms) if hasattr(geom, "geoms") else [geom]


def plan(piece: "Piece") -> tuple[list[Clause], list[tuple[BaseGeometry, int, int]]]:
    """Clauses for a piece, and the parts of bands that cannot be written.

    A band can be several separate regions (either side of a trough, or
    inside closed isobars). Each region of every band except the ``REST``
    band gets its own clause, written with every boundary line that bounds
    it, so the text never leaves part of a band under another band's
    value. A region with no boundary line at all (a detached part of the
    area that lies wholly in one band) cannot be written: it is returned
    as ``(region, band value, REST value)`` for the solver to check.
    """
    bands = list(piece.bands)
    if len(bands) < 2:
        return [Clause("REST", b.value, []) for b in bands], []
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
        for face in faces(band.polygon):
            near = face.buffer(1e-6)
            mine = [ln for ln in candidates if near.intersection(ln).length > 0.5 * ln.length]
            if not mine:
                unwritten.append((face, band.value, rest))
            elif len(mine) > 1:
                clauses.append(Clause("BETWEEN", band.value, mine, face))
            elif not is_closed(mine[0]):
                clauses.append(Clause("SIDE", band.value, mine, face))
            else:
                # A closed isobar (around a high or low).
                inside = Polygon(mine[0]).buffer(1e-6).covers(face.representative_point())
                clauses.append(Clause("WITHIN" if inside else "OUTSIDE", band.value, mine, face))
    clauses.append(Clause("REST", rest, []))
    return clauses, unwritten


def format_piece(piece: "Piece", gazetteer: Gazetteer | None = None) -> str:
    """``AREA 70: N OF A/B/C 1007, BETWEEN ... AND ... 1004, REST 997``."""
    if not piece.bands:
        return f"AREA {piece.area_id}: NIL"
    clauses, _ = plan(piece)
    if len(clauses) == 1:
        return f"AREA {piece.area_id}: {clauses[0].value}"
    # Snapped lines carry the names of their corners.
    named = {}
    for line, names in zip(piece.lines, piece.line_labels or []):
        if line is not None and names:
            named[id(line)] = "/".join(names)

    def desc(line) -> str:
        return named.get(id(line)) or describe_line(line, gazetteer)

    parts = []
    for c in clauses:
        if c.kind == "REST":
            lead = "REST"
        elif c.kind == "SIDE":
            lead = f"{side_of(c.lines[0], c.face)} OF {desc(c.lines[0])}"
        elif c.kind == "BETWEEN":
            lead = "BETWEEN " + " AND ".join(desc(ln) for ln in c.lines)
        else:
            lead = f"{c.kind} {desc(c.lines[0])}"
        parts.append(f"{lead} {c.value}")
    return f"AREA {piece.area_id}: " + ", ".join(parts)


def format_messages(
    solution: "Solution", gazetteer: Gazetteer | None = None, amendment: bool = False
) -> str:
    """One message per (sub-)period, areas in numeric order."""
    by_period: dict[tuple, list] = defaultdict(list)
    for p in solution.pieces:
        by_period[(p.start, p.end)].append(p)
    header = "AMD AREA QNH" if amendment else "AREA QNH"
    blocks = []
    for key in sorted(by_period):
        pieces = sorted(by_period[key], key=lambda p: _area_sort_key(p.area_id))
        lines = [f"{header} {pieces[0].period}"]
        lines += [format_piece(p, gazetteer) for p in pieces]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)
