"""Strips: the split that is drawn when none along the isobars holds."""

import math
import re

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon

from areaqnh import synthetic, zones
from areaqnh.grid import AreaGrid
from areaqnh.message import format_piece, plan
from areaqnh.model import STRIP_SPLIT, Area, Field, Settings
from areaqnh.neighbours import Contacts
from areaqnh.solver import solve
from areaqnh.strips import strip_piece
from areaqnh.strips.centres import low_centres, searched_centres
from areaqnh.strips.planning import Limits, Slabs, StripTable, falling, ladder, rising, slab_stats, value_range
from areaqnh.strips.search import SEARCH_NEAR_NM, _RoundLow, _Search
from areaqnh.strips.shapes import Circles

T0 = np.datetime64("2026-12-22T01:00", "m")
T1 = T0 + np.timedelta64(3, "h")


def _field(qnh_of, hours=4, step=0.25):
    lon = np.round(np.arange(140.0, 150.0 + step / 2, step), 6)
    lat = np.round(np.arange(-40.0, -30.0 + step / 2, step), 6)
    xx, yy = np.meshgrid(lon, lat)
    times = T0 + np.arange(hours).astype("timedelta64[h]")
    q = np.stack([qnh_of(xx, yy, float(h)) for h in range(hours)])
    return Field(lon, lat, times, np.round(q, 3), np.zeros_like(xx))


def _strips(fld, area, around=(), circles=True):
    grid = AreaGrid(fld, area)
    return grid, strip_piece(grid, T0, T1, Settings(), list(around), circles=circles)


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


def _plan(hi, lo, moves, limits=None):
    """The slab each strip ends before and its value, or ``None`` when no strips hold."""
    n = hi.size
    slabs = Slabs(hi, lo, np.ones(n), (hi + lo) / 2)
    limits = limits or Limits(np.full(n, -np.inf), np.full(n, np.inf))
    table = StripTable(slabs, limits, 5, value_range(hi.max(), lo.min(), 5, 5), moves, float(n))
    best = table.best()
    return best and table.strips(n, best[1])


def test_the_planner_covers_every_slab_within_the_tolerance_and_the_neighbour_limit():
    # QNH rising 2 hPa a slab: 30 hPa across, so strips at most 5 hPa apart.
    hi = 1000.0 + 2.0 * np.arange(16) + 0.5
    lo = hi - 1.0
    cuts, values = _plan(hi, lo, rising(5))
    assert cuts[-1] == 16 and len(cuts) == len(values)
    start = 0
    for end, v in zip(cuts, values):
        assert hi[start:end].max() - v <= 5 and v - lo[start:end].min() <= 5
        start = end
    assert all(0 < b - a <= 5 for a, b in zip(values, values[1:]))
    # 31 hPa from end to end: no fewer than six values within 5 of the next.
    assert len(values) == 6
    assert _plan(hi, lo, falling(5)) is None

    # The first slab needs 996 or more, and touches a band of another area.
    limits = Limits(np.full(16, -np.inf), np.full(16, np.inf))
    limits.high[0] = 996.0
    assert _plan(hi, lo, rising(5), limits) is not None
    limits.high[0] = 995.0
    assert _plan(hi, lo, rising(5), limits) is None


def test_a_ladder_of_values_writes_a_trough_across_the_strips():
    # Down 12 hPa and up again: the same values either side of the trough.
    hi = 1000.0 + 2.0 * np.abs(np.arange(13) - 6) + 0.5
    lo = hi - 1.0
    assert _plan(hi, lo, rising(5)) is None
    assert _plan(hi, lo, falling(5)) is None
    assert _plan(hi, lo, ladder(5))[1] == [1008, 1003, 1008]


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
    # 1018-1025 and 1042-1049. On its own the area takes 1020 beside the first.
    around = [
        (shapely.box(143.0, -31.0, 144.0, -30.0), 1026),
        (shapely.box(147.0, -31.0, 148.0, -30.0), 1043),
    ]
    _, piece = _strips(fld, area, around)
    assert piece is not None
    for b in piece.bands:
        for poly, value in around:
            if b.polygon.buffer(1e-6).intersects(poly):
                assert abs(b.value - value) <= 5, (b.value, value)
    assert _worst(fld, piece) <= 5 + 1e-9
    # A neighbour no strip could be within 5 hPa of leaves no drawing.
    assert _strips(fld, area, [(shapely.box(143.0, -31.0, 144.0, -30.0), 1035)])[1] is None
    # The neighbours moved the strips.
    assert [b.polygon.wkb for b in piece.bands] != [b.polygon.wkb for b in alone.bands]
    assert all(any(b.polygon.buffer(1e-6).intersects(poly) for b in piece.bands) for poly, _ in around)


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
    found = low_centres(fld, shapely.box(141.0, -39.0, 146.0, -31.0), T0, T1)
    assert found and math.hypot(found[0][0] - 147.5, found[0][1] + 35.0) < 0.6
    flat = _field(lambda x, y, h: 1012.0 + 0.5 * (x - 140.0))
    assert low_centres(flat, shapely.box(141.0, -39.0, 146.0, -31.0), T0, T1) == []


def test_centre_search_finds_the_one_minute_that_fits():
    """Circles can hold round a single minute of a cyclone's position, well off the grid node."""
    asked = []

    def misfit(x, y):
        asked.append((x, y))
        off = np.hypot(x * 60 - (118 * 60 + 50), y * 60 + (20 * 60 + 40))
        return (int(np.ceil(off)), off > 0.5, off)

    found = searched_centres(118.75, -20.75, misfit)
    assert found[0] == pytest.approx((118 + 50 / 60, -(20 + 40 / 60)))
    assert len(found) == 4 and len(asked) == len(set(asked)) < 200


@pytest.mark.parametrize("size_deg", [1.0, 4.5])
@pytest.mark.parametrize("depth", [2.0, 40.0])
def test_judging_a_centre_on_some_of_the_points_changes_nothing(size_deg, depth):
    """A small area lies all within the near rings, and a large one mostly beyond them."""
    low = 145.0, -35.0
    # A shallow or a deep low that moves east, with the QNH changing faster the further east.
    fld = _field(lambda x, y, h: 1005 + (x - 145) * h / 4 - depth * np.exp(-np.hypot(x - 145.1 - h / 20, y + 35)))
    area = Area("1", shapely.box(145.2, -35.0, 145.2 + size_deg, -35.0 + size_deg))
    search = _Search(AreaGrid(fld, area), T0, T1, Settings(), [], Contacts(), 1)
    every = search.points(2)
    near_low = _RoundLow(*low, every)

    for i, j in [(0, 0), (15, 15), (-15, 7), (16, -16), (3, -12)]:
        lon, lat = low[0] + i / 60, low[1] + j / 60
        circles = Circles(lon, lat, area.polygon, step_nm=1)
        slabs = slab_stats(circles, circles.across(every.x, every.y), every)
        lowest, highest = slabs.bounds(5)
        none_fits, span = lowest > highest, slabs.hi - slabs.lo
        near = np.append(True, np.array(circles.radii_nm) < SEARCH_NEAR_NM) & np.isfinite(slabs.hi)
        wanted = int(none_fits[near].sum()), bool(none_fits.any()), float(span[near].max())
        assert search._misfit(near_low, lon, lat) == wanted
