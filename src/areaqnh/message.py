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


def period_label(start, end) -> str:
    """``04/07`` for a period; midnight at its end is 24."""

    def hour(t) -> int:
        return int((t - t.astype("datetime64[D]")).astype("timedelta64[h]").astype(int))

    return f"{hour(start):02d}/{hour(end) or 24:02d}"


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


def plan(
    piece: "Piece", cache: dict | None = None
) -> tuple[list[Clause], list[tuple[BaseGeometry, int, int]]]:
    """Clauses for a piece, and the parts of bands that cannot be written.

    A band can be several separate regions (either side of a trough, or
    inside closed isobars). Each region of every band except the ``REST``
    band gets its own clause, written with every boundary line that bounds
    it, so the text never leaves part of a band under another band's
    value. A region with no boundary line at all (a detached part of the
    area that lies wholly in one band) cannot be written: it is returned
    as ``(region, band value, REST value)`` for the solver to check.

    ``cache`` is a dict a caller may keep while it plans many pieces that
    share band polygons and cutters (the same objects): the separate
    regions of a polygon, and whether a cutter bounds a region, are then
    worked out once. The answer is the same with or without it.
    """
    bands = list(piece.bands)
    if len(bands) < 2:
        return [Clause("REST", b.value, []) for b in bands], []
    if getattr(piece, "clauses", None) is not None:
        # Strips between parallel lines or circles round one centre: each
        # strip lies between its two lines wherever the area's outline cuts
        # it, so the clauses were set when the strips were drawn.
        return list(piece.clauses), []
    lines = list(piece.lines) + [None] * (len(bands) - 1 - len(piece.lines))
    # "REST" goes to whichever end band covers more of the area.
    if bands[0].polygon.area > bands[-1].polygon.area:
        bands.reverse()
        lines.reverse()

    clauses: list[Clause] = []
    unwritten = []
    rest = bands[-1].value
    cutters = getattr(piece, "part_cutters", None) or {}

    def bounds(face, box, near_box, ln) -> bool:
        # A straight split line is matched by where it cuts the area (it may
        # run on past its end corners); an isobar by the line itself.
        cut = cutters.get(ln.wkb, ln)
        if cache is not None and cut is not ln:
            key = (id(face), id(cut))
            hit = cache.get(key)
            if hit is not None:
                return hit[2]
        cb = cut.bounds
        if not cb or cb[0] > box[2] + 1e-6 or cb[2] < box[0] - 1e-6 or cb[1] > box[3] + 1e-6 or cb[3] < box[1] - 1e-6:
            ok = False
        elif cut.length <= 0:
            ok = False
        else:
            near = near_box[0]
            if near is None:
                near = near_box[0] = face.buffer(1e-6, quad_segs=2)
            ok = near.intersection(cut).length > 0.5 * cut.length
        if cache is not None and cut is not ln:
            # The entry holds both objects, so their ids stay theirs.
            cache[(id(face), id(cut))] = (face, cut, ok)
        return ok

    def regions(polygon):
        """Each separate region of a band, with its bounds and lazy buffer."""
        if cache is None:
            return [(face, face.bounds, [None]) for face in faces(polygon)]
        hit = cache.get(id(polygon))
        if hit is None:
            hit = cache[id(polygon)] = (polygon, [(face, face.bounds, [None]) for face in faces(polygon)])
        return hit[1]

    for j, band in enumerate(bands[:-1]):
        candidates = (_line_parts(lines[j - 1]) if j else []) + _line_parts(lines[j])
        for face, box, near_box in regions(band.polygon):
            mine = [ln for ln in candidates if bounds(face, box, near_box, ln)]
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


def format_piece(
    piece: "Piece", gazetteer: Gazetteer | None = None, with_period: bool = False
) -> str:
    """``AREA 70: N OF A/B/C 1007, BETWEEN ... AND ... 1004, REST 997``.

    With ``with_period`` the piece's own period follows the area number
    (``AREA 70: 01/02 1007``), for an area whose window is split in time.
    """
    head = f"AREA {piece.area_id}: " + (f"{piece.period} " if with_period else "")
    if not piece.bands:
        return head + "NIL"
    clauses, _ = plan(piece)
    if len(clauses) == 1:
        return head + str(clauses[0].value)
    # Straight split lines carry their own text (corners, or a circle).
    texts = piece.part_texts or {}

    def desc(line) -> str:
        return texts.get(line.wkb) or describe_line(line, gazetteer)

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
    return head + ", ".join(parts)


def format_messages(
    solution: "Solution", gazetteer: Gazetteer | None = None, amendment: bool = False
) -> str:
    """One message for the validity window, areas in numeric order.

    The header always carries the full 3-hour window (``01/04``, ``04/07``
    ...), the only validity periods the BoM guide uses. An area whose window
    had to be split in time gets one line per part, each with its own
    period after the area number (``AREA 68: 04/05 ...``), so no area drops
    out of the window's message.
    """
    header = "AMD AREA QNH" if amendment else "AREA QNH"
    by_area: dict[str, list] = defaultdict(list)
    for p in solution.pieces:
        by_area[p.area_id].append(p)
    window = period_label(solution.window_start, solution.window_end)
    lines = [f"{header} {window}"]
    for area_id in sorted(by_area, key=_area_sort_key):
        pieces = sorted(by_area[area_id], key=lambda p: p.start)
        split = len(pieces) > 1
        lines += [format_piece(p, gazetteer, with_period=split) for p in pieces]
    return "\n".join(lines)
