"""An independent check of a solution against the BoM Area QNH rules.

This deliberately does not reuse the solver's own checks or its sample
points. It samples the forecast field (bilinear between grid nodes) on its
own lattice, offset from the solver's, plus points hugging every band
boundary on both sides, where values between grid points are most likely to
be out.

Rules (BoM Area QNH guide, as written up in ``docs/spec.md``):

* **accuracy**: an issued value is within ±5 hPa of the QNH at every point
  of its band whose ground is below 1,000 ft, at every time in its period;
* **neighbours**: bands that touch, in one area or across neighbouring
  areas over the same time, differ by at most 5 hPa;
* **coverage**: every zone gets a value for the whole window, its bands
  cover the zone without overlapping, and nothing is left as a conflict;
* **message**: the text has a line for every zone (and every time-split
  part), every band value, and a clause for every separate piece of every
  band; a piece the text leaves under ``REST`` must hold ±5 hPa at REST's
  value.

The shapes of the split lines are noted too: straight lines between a few
points, and circles only where a case expects them, such as round a cyclone.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.geometry import LineString
from shapely.geometry.base import BaseGeometry

from areaqnh.message import plan

TOL_HPA = 5.0
MAX_DIFF_HPA = 5
LOW_FT = 1000.0
EPS = 1e-6

STRAIGHT_MAX_CORNERS = 8
"""An open split line with more corners than this follows the isobar rather
than running straight. A loose bound: issued lines have at most three points
(``A/B/C``)."""


def _no_violations() -> dict[str, list[str]]:
    return {"accuracy": [], "neighbours": [], "coverage": [], "message": []}


@dataclass
class Report:
    """What the check found for one solved window."""

    violations: dict[str, list[str]] = field(default_factory=_no_violations)
    split_notes: list[str] = field(default_factory=list)
    """Split lines that are neither straight nor a circle the case expects."""
    worst_error: float = 0.0
    """Worst error at low-level points, over every band (hPa)."""
    curved_parts: int = 0
    rings: int = 0

    @property
    def ok(self) -> bool:
        return not any(self.violations.values())

    def summary(self) -> str:
        bad = {k: v for k, v in self.violations.items() if v}
        if not bad:
            return "all rules met"
        return "; ".join(f"{k}: {len(v)} ({v[0]})" for k, v in bad.items())


def _bilinear(fld, x: np.ndarray, y: np.ndarray, values: np.ndarray) -> np.ndarray:
    """``values[..., lat, lon]`` at points ``(x, y)``; regular grid assumed."""
    fx = (x - fld.lon[0]) / (fld.lon[1] - fld.lon[0])
    fy = (y - fld.lat[0]) / (fld.lat[1] - fld.lat[0])
    i0 = np.clip(np.floor(fx).astype(int), 0, fld.lon.size - 2)
    j0 = np.clip(np.floor(fy).astype(int), 0, fld.lat.size - 2)
    wx = np.clip(fx - i0, 0.0, 1.0)
    wy = np.clip(fy - j0, 0.0, 1.0)
    return (
        values[..., j0, i0] * (1 - wx) * (1 - wy)
        + values[..., j0, i0 + 1] * wx * (1 - wy)
        + values[..., j0 + 1, i0] * (1 - wx) * wy
        + values[..., j0 + 1, i0 + 1] * wx * wy
    )


def lattice(fld, geom: BaseGeometry, per_cell: int) -> tuple[np.ndarray, np.ndarray]:
    """Points inside ``geom`` at ``per_cell`` per grid step, offset by a third
    of a step so they fall between the solver's own sample points."""
    dx = float(fld.lon[1] - fld.lon[0])
    dy = float(fld.lat[1] - fld.lat[0])
    minx, miny, maxx, maxy = geom.bounds
    step_x, step_y = dx / per_cell, dy / per_cell
    x0 = fld.lon[0] + (np.floor((minx - fld.lon[0]) / step_x) + 1 / 3) * step_x
    y0 = fld.lat[0] + (np.floor((miny - fld.lat[0]) / step_y) + 1 / 3) * step_y
    xs = np.arange(x0, maxx, step_x)
    ys = np.arange(y0, maxy, step_y)
    xx, yy = np.meshgrid(xs, ys)
    xx, yy = xx.ravel(), yy.ravel()
    keep = shapely.contains_xy(geom, xx, yy)
    return xx[keep], yy[keep]


def edge_points(fld, geom: BaseGeometry, per_cell: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Points just inside ``geom``'s boundary, ``per_cell`` per grid step along it."""
    spacing = float(fld.lon[1] - fld.lon[0]) / per_cell
    points = [np.empty((0, 2))]
    for polygon in _polygons(geom.buffer(-1e-4)):
        for ring in (polygon.exterior, *polygon.interiors):
            n = max(int(ring.length / spacing), 4)
            along = np.linspace(0.0, ring.length, n, endpoint=False)
            points.append(shapely.get_coordinates(shapely.line_interpolate_point(ring, along)))
    xy = np.concatenate(points)
    return xy[:, 0], xy[:, 1]


def _polygons(geom: BaseGeometry, min_area: float = 0.0) -> list:
    parts = getattr(geom, "geoms", [geom])
    return [p for p in parts if p.geom_type == "Polygon" and p.area > min_area]


def _lines(geom: BaseGeometry | None) -> list[LineString]:
    return [g for g in getattr(geom, "geoms", [geom]) if isinstance(g, LineString) and not g.is_empty]


def worst_error(fld, geom: BaseGeometry, value: float, start, end, per_cell: int) -> float:
    """Worst ``|value - QNH|`` (hPa) at low points in ``geom`` over ``[start, end]``."""
    if geom.is_empty:
        return 0.0
    x1, y1 = lattice(fld, geom, per_cell)
    x2, y2 = edge_points(fld, geom)
    x, y = np.concatenate([x1, x2]), np.concatenate([y1, y2])
    low = _bilinear(fld, x, y, fld.elev_ft) < LOW_FT
    x, y = x[low], y[low]
    if x.size == 0:
        return 0.0
    qnh = _bilinear(fld, x, y, fld.qnh[fld.period_slice(start, end)])
    return float(np.max(np.abs(qnh - value)))


def has_low_ground(fld, geom: BaseGeometry, per_cell: int) -> bool:
    x, y = lattice(fld, geom, per_cell)
    return bool(x.size) and bool((_bilinear(fld, x, y, fld.elev_ft) < LOW_FT).any())


def check(sol, fld, areas, gazetteer=None, rings_allowed: bool = False) -> Report:
    """Check ``sol`` (solved from ``fld`` over ``areas``) against every rule."""
    per_cell = 6 if float(fld.lon[1] - fld.lon[0]) > 0.15 else 3
    zones = {a.id: a.polygon for a in areas}
    report = Report()
    _check_coverage(report.violations["coverage"], sol, zones)
    _check_accuracy(report, sol, fld, zones, per_cell)
    _check_neighbours(report.violations["neighbours"], sol)
    _check_message(report.violations["message"], sol, fld, zones, gazetteer, per_cell)
    _note_split_shapes(report, sol, rings_allowed)
    return report


def _pieces_of(sol, area_id: str) -> list:
    return sorted((p for p in sol.pieces if p.area_id == area_id), key=lambda p: p.start)


def _check_coverage(broken: list[str], sol, zones: dict) -> None:
    for area_id, zone in zones.items():
        pieces = _pieces_of(sol, area_id)
        if not pieces:
            broken.append(f"area {area_id}: no forecast")
            continue
        if pieces[0].start != sol.window_start or pieces[-1].end != sol.window_end:
            broken.append(f"area {area_id}: pieces cover {pieces[0].start}..{pieces[-1].end}, not the window")
        for a, b in zip(pieces, pieces[1:]):
            if a.end != b.start:
                broken.append(f"area {area_id}: gap or overlap in time at {a.end}/{b.start}")
        for piece in pieces:
            where = f"area {area_id} {piece.period}"
            if not piece.bands:
                broken.append(f"{where}: no value")
                continue
            union = shapely.unary_union([b.polygon for b in piece.bands])
            uncovered = zone.difference(union).area / zone.area
            if uncovered > 1e-3:
                broken.append(f"{where}: bands leave {uncovered:.1%} of the zone uncovered")
            if sum(b.polygon.area for b in piece.bands) - union.area > 1e-3 * zone.area:
                broken.append(f"{where}: bands overlap")
    broken += [f"solver conflict: {conflict}" for conflict in sol.conflicts]


def _check_accuracy(report: Report, sol, fld, zones: dict, per_cell: int) -> None:
    broken = report.violations["accuracy"]
    for piece in sol.pieces:
        where = f"area {piece.area_id} {piece.period}"
        no_low_ground = any(w.startswith("no ground below 1,000 ft") for w in piece.warnings)
        if no_low_ground and has_low_ground(fld, zones[piece.area_id], per_cell):
            broken.append(f"{where}: treated as having no low ground, but it has")
        for band in piece.bands:
            if no_low_ground:
                continue
            error = worst_error(fld, band.polygon, band.value, piece.start, piece.end, per_cell)
            report.worst_error = max(report.worst_error, error)
            if error > TOL_HPA + EPS:
                broken.append(f"{where}: {band.value} is {error:.2f} hPa out")


def _check_neighbours(broken: list[str], sol) -> None:
    """Every pair of touching bands, in one piece or in two areas over the same time."""
    issued = [(piece, band, band.polygon.buffer(EPS)) for piece in sol.pieces for band in piece.bands]
    for (p, a, grown), (q, b, _) in itertools.combinations(issued, 2):
        same_time = p.start < q.end and q.start < p.end
        related = p is q or (p.area_id != q.area_id and same_time)
        if related and abs(a.value - b.value) > MAX_DIFF_HPA and grown.intersects(b.polygon):
            broken.append(f"area {p.area_id} {p.period} {a.value} touches area {q.area_id} {q.period} {b.value}")


def _check_message(broken: list[str], sol, fld, zones: dict, gazetteer, per_cell: int) -> None:
    lines = sol.messages(gazetteer).splitlines()
    for area_id in zones:
        pieces = _pieces_of(sol, area_id)
        written = [line for line in lines if line.startswith(f"AREA {area_id}:")]
        if len(written) != max(len(pieces), 1):
            broken.append(f"area {area_id}: {len(written)} message lines for {len(pieces)} pieces")
            continue
        for piece, line in zip(pieces, written):
            if len(pieces) > 1 and f": {piece.period} " not in line:
                broken.append(f"area {area_id} {piece.period}: line does not give its period")
            if piece.bands:
                broken += _message_line_faults(piece, line, fld, per_cell)


def _message_line_faults(piece, line: str, fld, per_cell: int) -> list[str]:
    """What one message line leaves out or gets wrong."""
    where = f"area {piece.area_id} {piece.period}"
    faults = []
    clauses, unwritten = plan(piece)
    values = [int(v) for v in re.findall(r"(?:^|[ ,])(\d{3,4})(?=,|$)", line.split(":", 1)[1])]
    if values != [c.value for c in clauses]:
        faults.append(f"{where}: text values {values} != clauses {[c.value for c in clauses]}")
    missing = {b.value for b in piece.bands} - set(values)
    for face, value, rest in unwritten:
        error = worst_error(fld, face, rest, piece.start, piece.end, per_cell)
        if error > TOL_HPA + EPS:
            faults.append(f"{where}: a piece of {value} is left under REST {rest}, {error:.2f} hPa out")
        missing.discard(value)
    if missing:
        faults.append(f"{where}: values {sorted(missing)} not in the text")
    described = sum(len(_polygons(c.face, 1e-9)) for c in clauses if c.face is not None) + len(unwritten)
    separate = sum(len(_polygons(b.polygon, 1e-9)) for b in piece.bands if b.value != clauses[-1].value)
    if described < separate:
        faults.append(f"{where}: {separate} band pieces but {described} described")
    return faults


def _note_split_shapes(report: Report, sol, rings_allowed: bool) -> None:
    for piece in sol.pieces:
        for line in (part for split in piece.lines for part in _lines(split)):
            where, corners = f"area {piece.area_id} {piece.period}", len(line.coords)
            if shapely.Point(line.coords[0]).distance(shapely.Point(line.coords[-1])) < 1e-6:
                report.rings += 1
                if not rings_allowed:
                    report.split_notes.append(f"{where}: closed split ({corners} corners)")
            elif corners > STRAIGHT_MAX_CORNERS:
                report.curved_parts += 1
                report.split_notes.append(f"{where}: split follows the isobar ({corners} corners)")
