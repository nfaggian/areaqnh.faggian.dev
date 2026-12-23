"""An independent check of a solution against the BoM Area QNH rules.

This deliberately does not reuse the solver's own checks or its sample
points. It samples the forecast field (bilinear between grid nodes, linear
between hours) on its own lattice, offset from the solver's, plus points
hugging every band boundary on both sides, which is where values between
grid points have gone wrong before.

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
  value;
* **split shapes**: split lines are straight lines between a few named
  points or coordinates; closed splits (circles) only where needed, such
  as round a cyclone. This is reported, not enforced (see
  ``SPLIT_SHAPES_ENFORCED``). The solver itself never issues a split that
  follows the isobars; ``tests/test_hard_cases.py`` checks that every
  zone gets a forecast.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.geometry import LineString, MultiLineString, Point
from shapely.geometry.base import BaseGeometry

TOL_HPA = 5.0
MAX_DIFF_HPA = 5
LOW_FT = 1000.0
EPS = 1e-6

STRAIGHT_MAX_CORNERS = 8
"""An open split line with more corners than this follows the isobar rather
than running straight between named points. A loose bound: issued lines
have at most three points (``A/B/C``)."""

SPLIT_SHAPES_ENFORCED = False
"""While False the split-shape check only reports (as an expected failure
in ``tests/test_hard_cases.py``)."""


@dataclass
class Report:
    """What the check found for one solved window."""

    violations: dict[str, list[str]] = field(
        default_factory=lambda: {"accuracy": [], "neighbours": [], "coverage": [], "message": []}
    )
    split_notes: list[str] = field(default_factory=list)
    worst_error: float = 0.0
    """Worst error at low-level points, over every band (hPa)."""
    points_checked: int = 0
    curved_parts: int = 0
    rings: int = 0
    straight_parts: int = 0

    @property
    def ok(self) -> bool:
        return not any(self.violations.values())

    def summary(self) -> str:
        bad = {k: v for k, v in self.violations.items() if v}
        if not bad:
            return "all rules met"
        return "; ".join(f"{k}: {len(v)} ({v[0]})" for k, v in bad.items())


# --- field sampling ------------------------------------------------------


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
    dx = float(fld.lon[1] - fld.lon[0])
    inner = geom.buffer(-1e-4)
    if inner.is_empty:
        return np.empty(0), np.empty(0)
    pts = []
    for ring in _rings(inner):
        n = max(int(ring.length / (dx / per_cell)), 4)
        d = np.linspace(0.0, ring.length, n, endpoint=False)
        pts.append(shapely.get_coordinates(shapely.line_interpolate_point(ring, d)))
    if not pts:
        return np.empty(0), np.empty(0)
    xy = np.concatenate(pts)
    return xy[:, 0], xy[:, 1]


def _rings(geom) -> list[LineString]:
    polys = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
    out = []
    for p in polys:
        if p.geom_type != "Polygon":
            continue
        out.append(p.exterior)
        out.extend(p.interiors)
    return out


def worst_error(fld, geom: BaseGeometry, value: float, start, end, per_cell: int):
    """Worst ``|value - QNH|`` at low points in ``geom`` over ``[start, end]``.

    Returns ``(error, number of points)``.
    """
    if geom.is_empty:
        return 0.0, 0
    x1, y1 = lattice(fld, geom, per_cell)
    x2, y2 = edge_points(fld, geom)
    x, y = np.concatenate([x1, x2]), np.concatenate([y1, y2])
    if x.size == 0:
        return 0.0, 0
    low = _bilinear(fld, x, y, fld.elev_ft) < LOW_FT
    x, y = x[low], y[low]
    if x.size == 0:
        return 0.0, 0
    idx = fld.period_slice(start, end)
    q = _bilinear(fld, x, y, fld.qnh[idx])  # (time, point)
    return float(np.max(np.maximum(q.max(axis=0) - value, value - q.min(axis=0)))), int(x.size)


def has_low_ground(fld, geom: BaseGeometry, per_cell: int) -> bool:
    x, y = lattice(fld, geom, per_cell)
    return bool(x.size) and bool((_bilinear(fld, x, y, fld.elev_ft) < LOW_FT).any())


# --- the rules -----------------------------------------------------------


def _overlap(a, b) -> bool:
    return a.start < b.end and b.start < a.end


def _parts(geom) -> list[LineString]:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, MultiLineString) or hasattr(geom, "geoms"):
        return [g for g in geom.geoms if g.geom_type == "LineString"]
    return [geom] if geom.geom_type == "LineString" else []


def _faces(poly) -> list:
    polys = list(poly.geoms) if hasattr(poly, "geoms") else [poly]
    return [p for p in polys if p.geom_type == "Polygon" and p.area > 1e-9]


def check(sol, fld, areas, gazetteer=None, per_cell: int | None = None,
          rings_allowed: bool = False) -> Report:
    """Check ``sol`` (solved from ``fld`` over ``areas``) against every rule."""
    from areaqnh.message import plan

    if per_cell is None:
        per_cell = 6 if float(fld.lon[1] - fld.lon[0]) > 0.15 else 3
    rep = Report()
    acc, nb, cov, msg = (rep.violations[k] for k in ("accuracy", "neighbours", "coverage", "message"))
    polys = {a.id: a.polygon for a in areas}
    pieces = list(sol.pieces)

    # Coverage: every zone, the whole window, bands tiling the zone.
    for aid, poly in polys.items():
        mine = sorted((p for p in pieces if p.area_id == aid), key=lambda p: p.start)
        if not mine:
            cov.append(f"area {aid}: no forecast")
            continue
        if mine[0].start != sol.window_start or mine[-1].end != sol.window_end:
            cov.append(f"area {aid}: pieces cover {mine[0].start}..{mine[-1].end}, not the window")
        for a, b in zip(mine, mine[1:]):
            if a.end != b.start:
                cov.append(f"area {aid}: gap or overlap in time at {a.end}/{b.start}")
        for p in mine:
            if not p.bands:
                cov.append(f"area {aid} {p.period}: no value")
                continue
            union = shapely.unary_union([b.polygon for b in p.bands])
            missing = poly.difference(union).area / poly.area
            if missing > 1e-3:
                cov.append(f"area {aid} {p.period}: bands leave {missing:.1%} of the zone uncovered")
            total = sum(b.polygon.area for b in p.bands)
            if total - union.area > 1e-3 * poly.area:
                cov.append(f"area {aid} {p.period}: bands overlap")
    for c in sol.conflicts:
        cov.append(f"solver conflict: {c}")

    # Accuracy, at this check's own points.
    for p in pieces:
        no_low = any(w.startswith("no ground below 1,000 ft") for w in p.warnings)
        for b in p.bands:
            err, n = worst_error(fld, b.polygon, b.value, p.start, p.end, per_cell)
            rep.points_checked += n
            if no_low and has_low_ground(fld, polys.get(p.area_id, b.polygon), per_cell):
                acc.append(f"area {p.area_id} {p.period}: treated as having no low ground, but it has")
            if not no_low:
                rep.worst_error = max(rep.worst_error, err)
                if err > TOL_HPA + EPS:
                    acc.append(f"area {p.area_id} {p.period}: {b.value} is {err:.2f} hPa out")

    # Neighbours: every pair of touching bands over the same time.
    nodes = [(pi, j, b) for pi, p in enumerate(pieces) for j, b in enumerate(p.bands)]
    grown = {(pi, j): b.polygon.buffer(EPS) for pi, j, b in nodes}
    for x in range(len(nodes)):
        pa, ja, a = nodes[x]
        for y in range(x + 1, len(nodes)):
            pb, jb, b = nodes[y]
            if abs(a.value - b.value) <= MAX_DIFF_HPA:
                continue
            same_area = pieces[pa].area_id == pieces[pb].area_id
            if pa != pb and (same_area or not _overlap(pieces[pa], pieces[pb])):
                continue
            if grown[(pa, ja)].intersects(b.polygon):
                nb.append(
                    f"area {pieces[pa].area_id} {pieces[pa].period} {a.value} touches "
                    f"area {pieces[pb].area_id} {pieces[pb].period} {b.value}"
                )

    # Message: a line per zone and part, a clause per band piece.
    text = sol.messages(gazetteer)
    lines = text.splitlines()
    for aid in polys:
        mine = [p for p in pieces if p.area_id == aid]
        got = [ln for ln in lines if ln.startswith(f"AREA {aid}:")]
        if len(got) != max(len(mine), 1):
            msg.append(f"area {aid}: {len(got)} message lines for {len(mine)} pieces")
            continue
        for p, ln in zip(sorted(mine, key=lambda p: p.start), got):
            if not p.bands:
                continue
            if len(mine) > 1 and f": {p.period} " not in ln:
                msg.append(f"area {aid} {p.period}: line does not give its period")
            clauses, unwritten = plan(p)
            body = ln.split(":", 1)[1]
            written = [int(v) for v in re.findall(r"(?:^|[ ,])(\d{3,4})(?=,|$)", body)]
            if written != [c.value for c in clauses]:
                msg.append(f"area {aid} {p.period}: text values {written} != clauses "
                           f"{[c.value for c in clauses]}")
            missing = {b.value for b in p.bands} - set(written)
            for face, value, rest in unwritten:
                err, _ = worst_error(fld, face, rest, p.start, p.end, per_cell)
                if err > TOL_HPA + EPS:
                    msg.append(f"area {aid} {p.period}: a piece of {value} is left under "
                               f"REST {rest}, {err:.2f} hPa out")
                missing.discard(value)
            if missing:
                msg.append(f"area {aid} {p.period}: values {sorted(missing)} not in the text")
            n_faces = sum(len(_faces(c.face)) for c in clauses if c.face is not None)
            n_pieces = sum(len(_faces(b.polygon)) for b in p.bands if b.value != clauses[-1].value)
            if n_faces + len(unwritten) < n_pieces:
                msg.append(f"area {aid} {p.period}: {n_pieces} band pieces but "
                           f"{n_faces + len(unwritten)} described")

    # Split shapes (reported until enforced).
    for p in pieces:
        for line in p.lines:
            for part in _parts(line):
                closed = part.is_closed or Point(part.coords[0]).distance(Point(part.coords[-1])) < 1e-6
                corners = len(part.coords)
                if closed:
                    rep.rings += 1
                    if not rings_allowed:
                        rep.split_notes.append(f"area {p.area_id} {p.period}: closed split ({corners} corners)")
                elif corners > STRAIGHT_MAX_CORNERS:
                    rep.curved_parts += 1
                    rep.split_notes.append(f"area {p.area_id} {p.period}: split follows the isobar ({corners} corners)")
                else:
                    rep.straight_parts += 1
    return rep
