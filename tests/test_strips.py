"""Strips: the split that is drawn when none along the isobars holds."""

import math
import re

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon

from areaqnh import strips, synthetic, zones
from areaqnh.message import format_piece, plan
from areaqnh.solver import STRIP_SPLIT, Area, Field, Piece, _AreaGrid, solve

T0 = np.datetime64("2026-12-22T01:00", "m")
T1 = T0 + np.timedelta64(3, "h")


def _field(qnh_of, hours=4, step=0.25):
    lon = np.round(np.arange(140.0, 150.0 + step / 2, step), 6)
    lat = np.round(np.arange(-40.0, -30.0 + step / 2, step), 6)
    xx, yy = np.meshgrid(lon, lat)
    times = T0 + np.arange(hours).astype("timedelta64[h]")
    q = np.stack([qnh_of(xx, yy, float(h)) for h in range(hours)])
    return Field(lon, lat, times, np.round(q, 3), np.zeros_like(xx))


def _strips(fld, area, fixed=(), points=None, circles=True):
    grid = _AreaGrid(fld, area, 1000.0)

    def make(bands, lines, labels, texts, cutters, clauses):
        return Piece(area.id, T0, T1, bands, lines, [], labels, part_texts=texts, part_cutters=cutters, clauses=clauses)

    return grid, strips.strip_piece(grid, T0, T1, 5, 5, points, list(fixed), make, circles)


def _worst(fld, piece):
    """Worst error of the piece's values at every grid node its bands hold."""
    xx, yy = np.meshgrid(fld.lon, fld.lat)
    idx = fld.period_slice(piece.start, piece.end)
    worst = 0.0
    for b in piece.bands:
        inside = shapely.contains_xy(b.polygon, xx, yy)
        if inside.any():
            q = fld.qnh[idx][:, inside]
            worst = max(worst, float(np.abs(q - b.value).max()))
    return worst


def _assert_written_as_drawn(piece, area):
    """Each strip lies wholly on one side of each line its clause names, the
    clauses of a value make up its band, and no two clauses read the same."""
    clauses, unwritten = plan(piece)
    assert not unwritten
    assert clauses[-1].kind == "REST" and not clauses[-1].lines
    seen = set()
    for c in clauses[:-1]:
        assert c.lines and c.kind in ("SIDE", "BETWEEN", "WITHIN", "OUTSIDE")
        key = (c.kind, tuple(piece.part_texts[ln.wkb] for ln in c.lines))
        assert key not in seen, key
        seen.add(key)
        for ln in c.lines:
            if ln.is_ring:
                inside = c.face.intersection(Polygon(ln)).area / c.face.area
                assert inside < 1e-6 or inside > 1 - 1e-6
                if c.kind == "WITHIN":
                    assert inside > 1 - 1e-6
                if c.kind == "OUTSIDE":
                    assert inside < 1e-6
            else:
                (x0, y0), (x1, y1) = ln.coords[0], ln.coords[-1]
                xy = shapely.get_coordinates(c.face)
                side = (x1 - x0) * (xy[:, 1] - y0) - (y1 - y0) * (xy[:, 0] - x0)
                assert (side > -1e-6).all() or (side < 1e-6).all()
    for b in piece.bands:
        if b.value == clauses[-1].value:
            continue
        faces = shapely.unary_union([c.face for c in clauses[:-1] if c.value == b.value])
        assert faces.symmetric_difference(b.polygon).area < 1e-6
    union = shapely.unary_union([b.polygon for b in piece.bands])
    assert union.symmetric_difference(area.polygon).area < 1e-6 * area.polygon.area
    assert sum(b.polygon.area for b in piece.bands) == pytest.approx(area.polygon.area, rel=1e-6)


def test_the_planner_covers_every_slab_within_the_tolerance_and_the_neighbour_limit():
    # QNH rising 2 hPa a slab: 30 hPa across, so strips at most 5 hPa apart.
    H = 1000.0 + 2.0 * np.arange(16) + 0.5
    L = H - 1.0
    count = np.ones(16)
    free = (np.full(16, -np.inf), np.full(16, np.inf))
    V = strips._value_axis(H, L, 5, 5)
    dp, arg = strips._strip_table(H, L, count, (H + L) / 2, *free, 5, 5, ("up",), V, 16.0)
    cuts, values = strips._trace(dp, arg, V, ("up",), 5, 16, int(np.argmin(dp[-1])))
    assert cuts[-1] == 16 and len(cuts) == len(values)
    start = 0
    for end, v in zip(cuts, values):
        assert H[start:end].max() - v <= 5 and v - L[start:end].min() <= 5
        start = end
    assert all(0 < b - a <= 5 for a, b in zip(values, values[1:]))
    # 31 hPa from end to end: no fewer than six values within 5 of the next.
    assert len(values) == 6
    # Falling values cannot do it, and a bound from a neighbouring area is kept.
    down, _ = strips._strip_table(H, L, count, (H + L) / 2, *free, 5, 5, ("down",), V, 16.0)
    assert not np.isfinite(down[-1]).any()
    nb_lo, nb_hi = free[0].copy(), free[1].copy()
    nb_hi[0] = 996.0  # a neighbour at 991 touches the first slab, which needs 996 or more
    held, _ = strips._strip_table(H, L, count, (H + L) / 2, nb_lo, nb_hi, 5, 5, ("up",), V, 16.0)
    assert np.isfinite(held[-1]).any()
    nb_hi[0] = 995.0
    held, _ = strips._strip_table(H, L, count, (H + L) / 2, nb_lo, nb_hi, 5, 5, ("up",), V, 16.0)
    assert not np.isfinite(held[-1]).any()


def test_a_ladder_of_values_writes_a_trough_across_the_strips():
    # Down 12 hPa and up again: the same values either side of the trough.
    H = 1000.0 + 2.0 * np.abs(np.arange(13) - 6) + 0.5
    L = H - 1.0
    free = (np.full(13, -np.inf), np.full(13, np.inf))
    V = strips._value_axis(H, L, 5, 5)
    for mode in (("up",), ("down",)):
        dp, _ = strips._strip_table(H, L, np.ones(13), (H + L) / 2, *free, 5, 5, mode, V, 13.0)
        assert not np.isfinite(dp[-1]).any()
    mode = ("ladder", 5)
    dp, arg = strips._strip_table(H, L, np.ones(13), (H + L) / 2, *free, 5, 5, mode, V, 13.0)
    cuts, values = strips._trace(dp, arg, V, mode, 5, 13, int(np.argmin(dp[-1])))
    assert values == [1008, 1003, 1008]
    assert all(abs(b - a) == 5 for a, b in zip(values, values[1:]))


def test_parallel_lines_split_an_area_whose_isobars_are_straight():
    fld = _field(lambda x, y, h: 1000.0 + 6.0 * (x - 140.0) + 0.3 * h)
    area = Area("A", shapely.box(141.0, -39.0, 149.0, -31.0))
    grid, piece = _strips(fld, area)
    assert piece is not None
    # 48 hPa across, plus the change in time: ten values 5 hPa apart or more.
    assert len(piece.bands) >= 10
    values = [b.value for b in piece.bands]
    assert all(0 < b - a <= 5 for a, b in zip(values, values[1:]))
    assert _worst(fld, piece) <= 5 + 1e-9
    lines = shapely.unary_union(list(piece.part_cutters.values()))
    for b in piece.bands:
        assert grid.worst(b.polygon, b.value, T0, T1, lines) <= 5 + 1e-9
    # Lines of two points, written to the minute and drawn as written.
    for line in piece.lines:
        assert len(line.coords) == 2
        text = piece.part_texts[line.wkb]
        assert re.fullmatch(r"\d{2,4}S\d{3,5}E/\d{2,4}S\d{3,5}E", text), text
        (x0, y0), (x1, y1) = line.coords
        assert abs(x0 - x1) < 1e-9  # isobars run north-south
        assert abs(x0 * 60 - round(x0 * 60)) < 1e-6 and abs(y0 * 60 - round(y0 * 60)) < 1e-6
    _assert_written_as_drawn(piece, area)
    text = format_piece(piece)
    assert text.count("BETWEEN") == len(piece.bands) - 2 and " OF " in text and "REST" in text


@pytest.mark.parametrize("step", [0.25, 0.1])
def test_circles_split_an_area_round_a_low_off_its_edge(step):
    # A deep low just east of the area: isobars are arcs no line follows.
    def low(x, y, h):
        return 1012.0 - 30.0 * np.exp(-(((x - 147.5) / 1.6) ** 2 + ((y + 35.0) / 1.6) ** 2) / 2)

    fld = _field(low, step=step)
    area = Area("A", shapely.box(141.0, -39.0, 146.5, -31.0))
    grid, piece = _strips(fld, area)
    assert piece is not None and len(piece.bands) >= 3
    assert _worst(fld, piece) <= 5 + 1e-9
    assert all(re.fullmatch(r"\d+NM OF \S+", t) for t in piece.part_texts.values())
    centres = {t.split(" OF ")[1] for t in piece.part_texts.values()}
    assert len(centres) == 1  # every circle round the one centre
    values = [b.value for b in piece.bands]
    assert all(0 < b - a <= 5 for a, b in zip(values, values[1:]))
    _assert_written_as_drawn(piece, area)
    text = format_piece(piece)
    assert "WITHIN" in text and "REST" in text
    # Without circles, lines alone do not do it here.
    assert _strips(fld, area, circles=False)[1] is None


def test_strips_stay_within_the_limit_of_the_neighbouring_areas_bands():
    fld = _field(lambda x, y, h: 1000.0 + 6.0 * (x - 140.0) + 0.3 * h)
    area = Area("A", shapely.box(141.0, -39.0, 149.0, -31.0))
    _, alone = _strips(fld, area)
    # Two bands of a neighbour along the north edge, where the QNH is
    # 1018-1025 and 1042-1049.
    fixed = [
        (shapely.box(143.0, -31.0, 144.0, -30.0), 1024),
        (shapely.box(147.0, -31.0, 148.0, -30.0), 1043),
    ]
    _, piece = _strips(fld, area, fixed)
    assert piece is not None
    for b in piece.bands:
        for poly, value in fixed:
            if b.polygon.buffer(1e-6).intersects(poly):
                assert abs(b.value - value) <= 5, (b.value, value)
    assert _worst(fld, piece) <= 5 + 1e-9
    # A neighbour no strip could be within 5 hPa of leaves no drawing.
    assert _strips(fld, area, [(shapely.box(143.0, -31.0, 144.0, -30.0), 1035)])[1] is None
    # The neighbours moved the strips: on its own the area is drawn otherwise.
    assert alone is not None
    def touching(p, poly):
        return sorted(b.value for b in p.bands if b.polygon.buffer(1e-6).intersects(poly))
    assert all(touching(piece, poly) for poly, _ in fixed)


@pytest.mark.parametrize("hour", [2, 3])
def test_the_deepening_low_gets_a_forecast_in_every_area_at_every_hour(hour):
    gaz = zones.load_points()
    fld = synthetic.field("deepening-low")
    areas = [a for a in synthetic.areas() if a.id in ("20", "21", "22", "24", "40", "41")]
    sol = solve(fld, areas, synthetic.DAY + np.timedelta64(hour, "h"), points=gaz)
    assert sol.ok, sol.conflicts
    assert all(p.bands for p in sol.pieces)
    assert "NIL" not in sol.messages(gaz)
    by_id = {a.id: a for a in areas}
    for p in sol.pieces:
        if STRIP_SPLIT not in p.warnings:
            continue
        _assert_written_as_drawn(p, by_id[p.area_id])
        for text in p.part_texts.values():
            assert re.fullmatch(r"\d+NM OF \S+", text) or len(text.split("/")) == 2, text


def test_low_centres_finds_the_low_and_not_the_edge_of_the_field():
    def low(x, y, h):
        return 1012.0 - 20.0 * np.exp(-(((x - 147.5) / 1.5) ** 2 + ((y + 35.0) / 1.5) ** 2) / 2) + 0.2 * (y + 35.0)

    fld = _field(low)
    found = strips.low_centres(fld, shapely.box(141.0, -39.0, 146.0, -31.0), T0, T1)
    assert found and math.hypot(found[0][0] - 147.5, found[0][1] + 35.0) < 0.6
    flat = _field(lambda x, y, h: 1012.0 + 0.5 * (x - 140.0))
    assert strips.low_centres(flat, shapely.box(141.0, -39.0, 146.0, -31.0), T0, T1) == []


def test_centre_search_finds_the_one_minute_that_fits():
    """Circles can hold round a single minute of a cyclone's position, well off the grid node."""
    asked = []

    def misfit(x, y):
        asked.append((x, y))
        off = np.hypot(x * 60 - (118 * 60 + 50), y * 60 + (20 * 60 + 40))
        return (int(np.ceil(off)), off > 0.5, off)

    found = strips._searched_centres(118.75, -20.75, misfit)
    assert found[0] == pytest.approx((118 + 50 / 60, -(20 + 40 / 60)))
    assert len(found) == 4 and len(asked) == len(set(asked)) < 200
