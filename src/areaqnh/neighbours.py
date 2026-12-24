"""The neighbour rule: which bands touch, and values that keep them within the limit."""

from __future__ import annotations

import itertools
from collections.abc import Iterable

import shapely
from shapely.geometry.base import BaseGeometry

from . import constraints
from .model import Piece

TOUCH_DEG = 1e-6
"""Polygons this close count as touching."""

BandId = tuple[int, int]
"""``(piece index, band index)``."""


class Contacts:
    """Which polygons touch, remembered for one solve.

    The same polygons are compared on every round of the neighbour step.
    Answers are kept by the ids of the polygons; each entry holds on to
    them, so that no id is reused while its entry lives.
    """

    def __init__(self) -> None:
        self._grown: dict[int, tuple[BaseGeometry, BaseGeometry]] = {}
        self._touching: dict[tuple[int, int], tuple[BaseGeometry, BaseGeometry, bool]] = {}
        self._joined: dict[tuple[int, ...], tuple[list[BaseGeometry], BaseGeometry]] = {}

    def touch(self, a: BaseGeometry, b: BaseGeometry) -> bool:
        """Whether ``b`` meets ``a`` grown by :data:`TOUCH_DEG`."""
        key = (id(a), id(b))
        known = self._touching.get(key)
        if known is None:
            close = not (a.is_empty or b.is_empty) and boxes_meet(a.bounds, b.bounds, 2 * TOUCH_DEG)
            known = self._touching[key] = (a, b, close and bool(shapely.intersects(self._grow(a), b)))
        return known[2]

    def _grow(self, geom: BaseGeometry) -> BaseGeometry:
        if id(geom) not in self._grown:
            grown = geom.buffer(TOUCH_DEG, quad_segs=2)
            shapely.prepare(grown)
            self._grown[id(geom)] = (geom, grown)
        return self._grown[id(geom)][1]

    def _outline(self, piece: Piece) -> BaseGeometry:
        """All the bands of ``piece`` as one shape."""
        polygons = [b.polygon for b in piece.bands]
        key = tuple(id(g) for g in polygons)
        if key not in self._joined:
            self._joined[key] = polygons, polygons[0] if len(polygons) == 1 else shapely.unary_union(polygons)
        return self._joined[key][1]

    def next_to(self, pieces: list[Piece], i: int) -> list[Piece]:
        """The pieces that touch ``pieces[i]`` at some time."""
        mine = pieces[i]
        return [
            p for n, p in enumerate(pieces)
            if n != i and p.bands and p.overlaps(mine) and self.touch(self._outline(mine), self._outline(p))
        ]

    def edges(self, pieces: list[Piece]) -> list[tuple[BandId, BandId]]:
        """Pairs of bands the neighbour rule binds: consecutive in one piece, or touching across areas."""
        out = [((i, j), (i, j + 1)) for i, p in enumerate(pieces) for j in range(len(p.bands) - 1)]
        for ia, a in enumerate(pieces):
            later = [
                (ib, b) for ib, b in enumerate(pieces[ia + 1:], ia + 1) if a.area_id != b.area_id and a.overlaps(b)
            ]
            for ja, band_a in enumerate(a.bands):
                for ib, b in later:
                    for jb, band_b in enumerate(b.bands):
                        if self.touch(band_a.polygon, band_b.polygon):
                            out.append(((ia, ja), (ib, jb)))
        return out

    def breaks(self, pieces: list[Piece], max_diff: int) -> list[tuple[BandId, BandId]]:
        """Pairs of touching bands whose values are more than ``max_diff`` apart."""
        bands = [((i, j), p, b) for i, p in enumerate(pieces) for j, b in enumerate(p.bands)]
        return [
            (m, n)
            for (m, p, a), (n, q, b) in itertools.combinations(bands, 2)
            if abs(a.value - b.value) > max_diff
            and (p is q or (p.area_id != q.area_id and p.overlaps(q)))
            and self.touch(a.polygon, b.polygon)
        ]


def boxes_meet(a: tuple, b: tuple, pad: float = 0.0) -> bool:
    """Whether two ``(west, south, east, north)`` boxes come within ``pad`` of each other."""
    return not (b[0] > a[2] + pad or b[2] < a[0] - pad or b[1] > a[3] + pad or b[3] < a[1] - pad)


def reconcile(pieces: list[Piece], edges: Iterable[tuple[BandId, BandId]], max_diff: int) -> None:
    """Set every band's value so that the bands of each edge are within ``max_diff``.

    Raises :class:`areaqnh.constraints.InfeasibleError` when no values do.
    """
    bands = {(i, j): b for i, p in enumerate(pieces) for j, b in enumerate(p.bands)}
    if not bands:
        return
    values = constraints.assign(
        {k: (b.band.lower, b.band.upper) for k, b in bands.items()},
        {k: b.band.preferred for k, b in bands.items()},
        [e for e in edges if e[0] in bands and e[1] in bands],
        max_diff,
    )
    for k, value in values.items():
        bands[k].value = int(value)


def describe_breaks(pieces: list[Piece], breaks: list[tuple[BandId, BandId]], max_diff: int) -> list[str]:
    """One conflict line for each of :meth:`Contacts.breaks`."""

    def side(band: BandId) -> str:
        piece = pieces[band[0]]
        return f"area {piece.area_id} {piece.period} ({piece.bands[band[1]].value})"

    return [f"{side(a)} touches {side(b)}: more than {max_diff} hPa apart" for a, b in breaks]
