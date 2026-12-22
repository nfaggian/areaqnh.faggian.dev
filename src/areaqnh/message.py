"""BoM-style Area QNH message text."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

from .geometry import Gazetteer, describe_line, is_closed, side_of

if TYPE_CHECKING:
    from .solver import Piece, Solution


def _area_sort_key(area_id: str):
    return (0, int(area_id), "") if area_id.isdigit() else (1, 0, area_id)


def format_piece(piece: "Piece", gazetteer: Gazetteer | None = None) -> str:
    """``AREA 70: N OF A/B/C 1007, BETWEEN ... AND ... 1004, REST 997``."""
    if not piece.bands:
        return f"AREA {piece.area_id}: NIL"
    bands = list(piece.bands)
    lines = list(piece.lines)
    labels = list(piece.line_labels) if piece.line_labels else [None] * len(lines)
    if len(bands) == 1:
        return f"AREA {piece.area_id}: {bands[0].value}"

    # "REST" goes to whichever end band covers more of the area.
    if bands[0].polygon.area > bands[-1].polygon.area:
        bands.reverse()
        lines.reverse()
        labels.reverse()

    def desc(j) -> str:
        if labels[j]:
            return "/".join(labels[j])
        line = lines[j]
        return describe_line(line, gazetteer) if line is not None else "UNDEFINED LINE"

    parts = []
    first_line = lines[0]
    if first_line is None:
        lead = "UNDEFINED LINE"
    elif is_closed(first_line) and first_line.convex_hull.buffer(1e-6).covers(
        bands[0].polygon.representative_point()
    ):
        # A closed isobar (around a high or low): the band is the inside.
        lead = f"WITHIN {desc(0)}"
    else:
        lead = f"{side_of(first_line, bands[0].polygon)} OF {desc(0)}"
    parts.append(f"{lead} {bands[0].value}")
    for j in range(1, len(bands) - 1):
        parts.append(f"BETWEEN {desc(j - 1)} AND {desc(j)} {bands[j].value}")
    parts.append(f"REST {bands[-1].value}")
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
