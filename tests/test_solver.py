"""Whole forecasts: every rule holds, and the options do what they say."""

import re

import numpy as np
import pytest
import shapely

from areaqnh import constraints, solver, synthetic, zones
from areaqnh.bands import Band
from areaqnh.checks import check_pieces
from areaqnh.geometry import cell_mask
from areaqnh.grid import AreaGrid
from areaqnh.message import format_piece
from areaqnh.model import (
    CURVED_SPLIT,
    NO_STRAIGHT_SPLIT,
    STRIP_SPLIT,
    Area,
    Field,
    IssuedBand,
    Piece,
    Settings,
    time_partitions,
    window_for,
)
from areaqnh.neighbours import Contacts
from areaqnh.periods import AreaBands
from areaqnh.solver import solve
from areaqnh.verify import verify

from forecasts import forecast, outline

WINDOW = synthetic.DAY + np.timedelta64(1, "h")


def _ok_or_flagged(sol):
    """No conflicts but pieces that no straight split fits, flagged for a forecaster."""
    return all(NO_STRAIGHT_SPLIT in c for c in sol.conflicts)


def _assert_compliant(fld, areas, sol, tol=5):
    """Every low-level grid point meets ±tol for the band that covers it."""
    by_area = {a.id: a for a in areas}
    xx, yy = np.meshgrid(fld.lon, fld.lat)
    for p in sol.pieces:
        if not p.bands:
            continue  # flagged for a forecaster: no forecast issued
        area = by_area[p.area_id]
        mask = cell_mask(area.polygon, fld.lon, fld.lat) & (fld.elev_ft < 1000)
        idx = fld.period_slice(p.start, p.end)
        hi = fld.qnh[idx].max(axis=0)
        lo = fld.qnh[idx].min(axis=0)
        polys = [b.polygon for b in p.bands]
        for iy, ix in np.argwhere(mask):
            pt = shapely.Point(xx[iy, ix], yy[iy, ix])
            # Points just outside the area (on its boundary) use the nearest band.
            dists = [g.distance(pt) for g in polys]
            nearest = min(dists)
            for b, d in zip(p.bands, dists):
                if d <= nearest + 1e-6:
                    v = b.value
                    assert max(hi[iy, ix] - v, v - lo[iy, ix]) <= tol + 1e-9, (
                        p.area_id,
                        p.period,
                        v,
                        hi[iy, ix],
                        lo[iy, ix],
                    )


@pytest.mark.parametrize("scenario", synthetic.SCENARIOS)
def test_synthetic_scenarios_are_compliant(scenario):
    fld = synthetic.field(scenario)
    areas = synthetic.areas()
    sol = solve(fld, areas, WINDOW)
    assert _ok_or_flagged(sol), sol.conflicts
    _assert_compliant(fld, areas, sol)
    report = verify(sol.to_geojson(), [])
    assert report.neighbour_violations == []


def test_calm_is_one_value_per_area():
    sol = solve(synthetic.field("calm"), synthetic.areas(), WINDOW)
    assert all(len(p.bands) == 1 and p.period == "01/04" for p in sol.pieces)


def test_front_subdivides_but_keeps_full_window():
    sol = solve(synthetic.field("front"), synthetic.areas(), WINDOW)
    assert {p.period for p in sol.pieces} == {"01/04"}
    assert any(len(p.bands) > 1 for p in sol.pieces)
    text = sol.messages()
    assert text.startswith("AREA QNH 01/04\n")
    assert "REST" in text


def test_deepening_low_splits_the_window():
    sol = solve(synthetic.field("deepening-low"), synthetic.areas(), WINDOW)
    s4 = [p for p in sol.pieces if p.area_id == "24"]
    assert len(s4) > 1
    assert s4[0].start == WINDOW and s4[-1].end == WINDOW + np.timedelta64(3, "h")


def test_margin_holds_back_budget():
    fld = synthetic.field("front")
    areas = synthetic.areas()
    sol = solve(fld, areas, WINDOW, tol=4)
    assert sol.ok
    _assert_compliant(fld, areas, sol, tol=4)


def test_amendment_header():
    sol = solve(synthetic.field("calm"), synthetic.areas(), WINDOW)
    assert sol.messages(amendment=True).startswith("AMD AREA QNH 01/04")


def test_time_partitions_order():
    s = np.datetime64("2026-12-22T01:00")
    e = s + np.timedelta64(3, "h")
    parts = list(time_partitions(s, e))
    assert len(parts) == 4
    assert parts[0] == [(s, e)]
    assert len(parts[-1]) == 3


def test_period_label_runs_to_24():
    s = np.datetime64("2026-12-22T22:00")
    p = Piece("1", s, s + np.timedelta64(3, "h"), [], [])
    assert p.period == "22/01"
    s = np.datetime64("2026-12-22T21:00")
    p = Piece("1", s, s + np.timedelta64(3, "h"), [], [])
    assert p.period == "21/24"


def test_single_band_message_matches_bom_example():
    band = Band(1017, 1013, 1021, 1017, 1017.5, 1016.5, 1017.0, 1017.0, 10)
    piece = Piece("69", np.datetime64("2026-12-22T01:00"), np.datetime64("2026-12-22T04:00"),
                  [IssuedBand(1017, band, shapely.box(0, 0, 1, 1))], [])
    assert format_piece(piece) == "AREA 69: 1017"


def test_field_shape_checked():
    with pytest.raises(ValueError):
        Field([0, 1], [0, 1, 2], np.array(["2026-12-22T00:00"], "datetime64[m]"),
              np.zeros((1, 2, 2)), np.zeros((3, 2)))


# --- between grid points -----------------------------------------------------


def _bilinear(arr, f):
    """Bilinear supersample of the last two axes (independent of the solver)."""
    ny, nx = arr.shape[-2:]
    yi = np.arange((ny - 1) * f + 1) / f
    xi = np.arange((nx - 1) * f + 1) / f
    y0 = np.minimum(yi.astype(int), ny - 2)
    x0 = np.minimum(xi.astype(int), nx - 2)
    wy = (yi - y0)[:, None]
    wx = xi - x0
    top = arr[..., y0, :][..., x0] * (1 - wx) + arr[..., y0, :][..., x0 + 1] * wx
    bot = arr[..., y0 + 1, :][..., x0] * (1 - wx) + arr[..., y0 + 1, :][..., x0 + 1] * wx
    return top * (1 - wy) + bot * wy


def _crop(fld, polygon, pad=1.0):
    minx, miny, maxx, maxy = polygon.bounds
    xs = (fld.lon >= minx - pad) & (fld.lon <= maxx + pad)
    ys = (fld.lat >= miny - pad) & (fld.lat <= maxy + pad)
    return Field(fld.lon[xs], fld.lat[ys], fld.times, fld.qnh[:, ys][:, :, xs], fld.elev_ft[ys][:, xs])


def _worst_between_grid_points(fld, sol, factor):
    """Worst error of the issued polygons on a grid ``factor`` times finer.

    Each time step is interpolated to the fine grid before the highest and
    lowest values are taken, so this is the true error of a field that is
    bilinear between nodes.
    """
    xx, yy = np.meshgrid(_bilinear(fld.lon[None, None, :].repeat(2, 1), factor)[0, 0],
                         _bilinear(fld.lat[None, :, None].repeat(2, 2), factor)[0, :, 0])
    low = _bilinear(fld.elev_ft, factor) < 1000
    worst = 0.0
    for p in sol.pieces:
        q = _bilinear(fld.qnh[fld.period_slice(p.start, p.end)], factor)
        hi, lo = q.max(axis=0), q.min(axis=0)
        for b in p.bands:
            m = low & shapely.contains_xy(b.polygon, xx, yy)
            if m.any():
                worst = max(worst, float(np.maximum(hi[m] - b.value, b.value - lo[m]).max()))
    return worst


@pytest.mark.parametrize("hour", [1, 4])
def test_bands_hold_between_grid_points(hour):
    # A boundary drawn before the values are final can leave points between
    # grid nodes, next to it, more than 5 hPa out.
    area = next(a for a in synthetic.areas() if a.id == "24")
    fld = _crop(synthetic.field("deepening-low"), area.polygon)
    sol = solve(fld, [area], synthetic.DAY + np.timedelta64(hour, "h"))
    assert _ok_or_flagged(sol), sol.conflicts
    for factor in (3, 5, 8):  # not the solver's own sampling (4)
        assert _worst_between_grid_points(fld, sol, factor) <= 5.0 + 1e-9
    for p in sol.pieces:
        for b in p.bands:
            assert b.checked_error is not None
            assert b.band.error(b.value) <= b.max_error <= 5.0 + 1e-9
    assert all(f["properties"]["max_error_hpa"] <= 5.0 for f in sol.to_geojson()["features"])


def test_boundaries_sit_halfway_between_final_values():
    # Static west-east gradient, 2 hPa per degree: several bands.
    lon = np.arange(0.0, 13.0)
    lat = np.arange(0.0, 4.0)
    times = WINDOW + np.arange(0, 181, 60).astype("timedelta64[m]")
    q = np.broadcast_to(1000.0 + 2.0 * lon, (4, 4, 13)).copy()
    fld = Field(lon, lat, times, q, np.zeros((4, 13)))
    area = Area("1", shapely.box(0, 0, 12, 3))
    sol = solve(fld, [area], WINDOW)
    assert sol.ok, sol.conflicts
    (piece,) = sol.pieces
    values = [b.value for b in piece.bands]
    assert len(values) >= 2 and values == sorted(set(values))
    for a, b, line in zip(piece.bands[:-1], piece.bands[1:], piece.lines):
        # The line is the isobar halfway between the two values.
        x = (0.5 * (a.value + b.value) - 1000.0) / 2.0
        assert line.distance(shapely.Point(x, 1.5)) < 1e-6
        assert a.polygon.bounds[2] == pytest.approx(x) and b.polygon.bounds[0] == pytest.approx(x)


def test_final_check_reports_a_value_that_is_out_between_grid_points():
    fld = synthetic.field("front")
    area = next(a for a in synthetic.areas() if a.id == "22")
    sol = solve(fld, [area], WINDOW)
    assert sol.ok
    grids = {area.id: AreaGrid(fld, area)}
    sol.pieces[0].bands[0].value += 4
    conflicts = check_pieces(grids, sol.pieces, 5)
    assert len(conflicts) == 1 and "hPa out" in conflicts[0]
    assert sol.pieces[0].bands[0].max_error > 5


# --- the neighbour rule -------------------------------------------------------


def test_tightening_never_drops_an_area(monkeypatch):
    area = next(a for a in synthetic.areas() if a.id == "24")
    fld = _crop(synthetic.field("deepening-low"), area.polygon)
    # The strictest retry level leaves this fast-changing area with no forecast.
    strict = AreaBands(AreaGrid(fld, area), *window_for(WINDOW), Settings()).pieces(tighten=4)
    assert not all(p.bands for p in strict)

    def always_clash(bounds, preferred, edges, max_diff):
        raise constraints.InfeasibleError(next(iter(bounds)), "forced clash")

    monkeypatch.setattr(constraints, "assign", always_clash)
    sol = solve(fld, [area], WINDOW)
    # The neighbour clash is what gets reported, and the area keeps a forecast
    # (but for a period no straight split fits, which is flagged as such).
    assert all(p.bands or NO_STRAIGHT_SPLIT in p.warnings for p in sol.pieces)
    other = [c for c in sol.conflicts if NO_STRAIGHT_SPLIT not in c]
    assert len(other) == 1 and "neighbour rule cannot be met" in other[0]
    assert not any("no feasible forecast" in c for c in sol.conflicts)


def test_neighbour_rule_is_rechecked_on_the_final_geometry(monkeypatch):
    # Hide every cross-area touch from the first reconciliation, as if the
    # provisional polygons had not touched. The check on the redrawn bands
    # must find the clashes and feed them back.
    edges, breaks = Contacts.edges, Contacts.breaks

    def within_one_piece(self, pieces):
        return [(a, b) for a, b in edges(self, pieces) if a[0] == b[0]]

    found = []

    def spy(self, pieces, max_diff):
        out = breaks(self, pieces, max_diff)
        found.append(len(out))
        return out

    monkeypatch.setattr(Contacts, "edges", within_one_piece)
    monkeypatch.setattr(Contacts, "breaks", spy)
    fld = synthetic.field("front")
    sol = solve(fld, synthetic.areas(), WINDOW)
    # The first redraw finds clashes; a later one (after feeding them back) has none.
    assert found[0] > 0 and 0 in found[1:]
    assert sol.ok, sol.conflicts
    assert verify(sol.to_geojson(), []).neighbour_violations == []


# --- time splits, named points and strips --------------------------------------


def test_time_split_prefers_fewest_pieces_over_fewest_periods():
    # Three strips 3 hPa apart, all rising 4 hPa an hour. Any single hour
    # fits one value. Any two hours need three bands, so splitting in two
    # (1 + 3 = 4 pieces) is worse than splitting in three (3 pieces).
    lon = np.arange(0.0, 6.0)
    lat = np.arange(0.0, 3.0)
    times = WINDOW + np.arange(0, 181, 60).astype("timedelta64[m]")
    offset = np.repeat([0.0, 3.0, 6.0], 2)
    q = 1000.0 + offset[None, None, :] + 4.0 * np.arange(4)[:, None, None] + np.zeros((4, 3, 6))
    fld = Field(lon, lat, times, q, np.zeros((3, 6)))
    sol = solve(fld, [Area("1", shapely.box(0, 0, 5, 2))], WINDOW)
    assert sol.ok, sol.conflicts
    assert [p.period for p in sol.pieces] == ["01/02", "02/03", "03/04"]
    assert [len(p.bands) for p in sol.pieces] == [1, 1, 1]


def test_split_lines_are_named_by_points_and_match_the_map():
    gaz = zones.load_points()
    fld = synthetic.field("front")
    window = np.datetime64("2026-12-22T01:00")
    # Weigh only line complexity, so named points win wherever they fit.
    sol = solve(fld, synthetic.areas(), window, points=gaz, weights="mae=0,bias=0,worst=0")
    assert sol.ok
    text = sol.messages(gazetteer=gaz)
    snapped = [p for p in sol.pieces if p.line_labels]
    assert snapped, "expected at least one snapped split line"
    names = {loc.name for loc in gaz.locations}
    for p in snapped:
        for labels in p.line_labels:
            # A corner is a named point, or a coordinate where none fitted.
            # (whole degrees drop the minutes, e.g. 27S131E).
            assert all(lbl in names or re.fullmatch(r"\d{2}(\d{2})?S\d{3}(\d{2})?E", lbl) for lbl in labels)
            assert all(lbl in text for lbl in labels)
    used = [lbl for p in snapped for labels in p.line_labels for lbl in labels]
    assert sum(lbl in names for lbl in used) > len(used) / 2
    # Every low cell still accepts its band's value: checked by the solver's
    # own bounds on each band.
    for p in sol.pieces:
        for b in p.bands:
            assert b.band.lower <= b.value <= b.band.upper


def test_neighbour_retry_relaxes_steps_it_no_longer_needs(monkeypatch):
    # Force two clashes at the start, so the retry tightens some areas, then
    # let reconciliation succeed. With nothing really clashing, relaxing must
    # take every area back to its loosest banding.
    real = constraints.assign
    calls = {"n": 0}

    def flaky(bounds, *args):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise constraints.InfeasibleError(max(bounds), "forced clash")
        return real(bounds, *args)

    seen = []
    pieces = AreaBands.pieces

    def spy(self, tighten=0, split_high=False):
        seen.append(tighten)
        return pieces(self, tighten, split_high)

    fld = synthetic.field("front")
    base = solve(fld, synthetic.areas(), WINDOW)
    monkeypatch.setattr(constraints, "assign", flaky)
    monkeypatch.setattr(AreaBands, "pieces", spy)
    sol = solve(fld, synthetic.areas(), WINDOW)
    assert any(t > 0 for t in seen)  # the retry did tighten
    assert sol.ok, sol.conflicts
    assert sum(len(p.bands) for p in sol.pieces) == sum(len(p.bands) for p in base.pieces)


def test_area_with_no_low_ground_still_gets_a_value():
    lon = np.round(np.arange(0.0, 2.01, 0.25), 4)
    lat = np.round(np.arange(0.0, 2.01, 0.25), 4)
    times = np.datetime64("2026-12-22T01:00") + np.arange(4).astype("timedelta64[h]")
    xx, _ = np.meshgrid(lon, lat)
    qnh = np.stack([1012.0 + 0.5 * xx for _ in times])
    elev = np.full((lat.size, lon.size), 1600.0)  # a plateau, all above 1,000 ft
    fld = Field(lon, lat, times, qnh, elev)
    area = Area("66", shapely.box(0.3, 0.3, 1.7, 1.7))
    sol = solve(fld, [area], times[0])
    assert sol.ok, sol.conflicts
    (piece,) = sol.pieces
    assert piece.bands and 1011 <= piece.bands[0].value <= 1014
    assert any("no ground below 1,000 ft" in w for w in piece.warnings)


def test_plateau_with_no_low_ground_follows_its_neighbours():
    # A hot plateau (all above 1,000 ft) whose reduced QNH runs well below
    # the lowland next to it (16 hPa). The accuracy rule has no points on the
    # plateau, so its value must bend to meet the neighbour rule rather
    # than cause a conflict.
    lon = np.round(np.arange(0.0, 4.01, 0.25), 4)
    lat = np.round(np.arange(0.0, 2.01, 0.25), 4)
    times = np.datetime64("2026-12-22T07:00") + np.arange(4).astype("timedelta64[h]")
    xx, _ = np.meshgrid(lon, lat)
    plateau = xx < 2.0
    qnh = np.stack([np.where(plateau, 1000.0, 1016.0) for _ in times])
    elev = np.where(plateau, 1800.0, 200.0)
    fld = Field(lon, lat, times, qnh, elev)
    areas = [Area("66", shapely.box(0.0, 0.0, 1.7, 2.0)), Area("64", shapely.box(1.7, 0.0, 4.0, 2.0))]
    sol = solve(fld, areas, times[0])
    assert sol.ok, sol.conflicts
    v = {p.area_id: [b.value for b in p.bands] for p in sol.pieces}
    assert len(v["66"]) == 1
    assert all(abs(v["66"][0] - x) <= 5 for x in v["64"])
    assert any("no ground below 1,000 ft" in w for p in sol.pieces if p.area_id == "66" for w in p.warnings)


def test_high_ground_is_split_off_when_a_low_corner_clashes_with_a_neighbour():
    # Area 66 is a plateau with low ground only in its west corner, where
    # QNH is 1000. Its eastern neighbour is lowland at 1016. One value for
    # all of 66 must stay within 5 of the corner (at most 1005) and within
    # 5 of the neighbour (at least 1011): impossible. Splitting off the
    # high ground, which the accuracy rule does not cover, resolves it.
    lon = np.round(np.arange(0.0, 6.01, 0.25), 4)
    lat = np.round(np.arange(0.0, 2.01, 0.25), 4)
    times = np.datetime64("2026-12-22T07:00") + np.arange(4).astype("timedelta64[h]")
    xx, _ = np.meshgrid(lon, lat)
    corner = xx < 0.6
    east = xx > 4.1
    qnh = np.stack([np.where(corner, 1000.0, np.where(east, 1016.0, 1008.0)) for _ in times])
    elev = np.where(corner | east, 200.0, 1800.0)
    fld = Field(lon, lat, times, qnh, elev)
    areas = [Area("66", shapely.box(0.0, 0.0, 4.0, 2.0)), Area("61", shapely.box(4.0, 0.0, 6.0, 2.0))]
    sol = solve(fld, areas, times[0])
    assert sol.ok, sol.conflicts
    (p66,) = [p for p in sol.pieces if p.area_id == "66"]
    assert p66.high_ground_split and len(p66.bands) == 2
    assert verify(sol.to_geojson(), []).neighbour_violations == []
    text = sol.messages()
    line = next(ln for ln in text.splitlines() if ln.startswith("AREA 66"))
    assert " OF " in line and "REST" in line


def test_every_split_is_a_straight_line_and_the_map_matches_the_text():
    gaz = zones.load_points()
    sol = solve(synthetic.field("front"), synthetic.areas(), np.datetime64("2026-12-22T01:00"), points=gaz)
    assert sol.ok, sol.conflicts
    text = sol.messages(gazetteer=gaz)
    for p in sol.pieces:
        assert CURVED_SPLIT not in p.warnings, p.area_id
        if len(p.bands) < 2 or p.high_ground_split:
            continue
        for line in p.lines:
            for part in getattr(line, "geoms", [line]):
                # The line on the map is the line in the message, corner for corner.
                written = p.part_texts[part.wkb]
                assert written in text
                if "NM OF" not in written:
                    assert len(written.split("/")) == len(part.coords) - (part.is_ring)
                    assert len(written.split("/")) <= 3


def test_a_deepening_low_is_split_by_lines_of_three_points_or_circles():
    gaz = zones.load_points()
    sol = solve(synthetic.field("deepening-low"), synthetic.areas(), np.datetime64("2026-12-22T01:00"), points=gaz)
    assert _ok_or_flagged(sol), sol.conflicts
    for p in sol.pieces:
        assert CURVED_SPLIT not in p.warnings  # flagged pieces carry no curved split
        if not p.bands or p.high_ground_split:
            continue
        for text in p.part_texts.values():
            # A circle round one point, or a line of at most three points.
            assert re.fullmatch(r"\d+NM OF \S+", text) or len(text.split("/")) <= 3, text


@pytest.mark.parametrize("name", ["front", "deepening-low"])
def test_workers_give_the_same_solution(name):
    assert outline(forecast(name, workers=3)) == outline(forecast(name))


def test_a_split_that_only_follows_the_isobars_is_drawn_as_strips_instead():
    fld = synthetic.field("deepening-low")
    sol = solve(fld, synthetic.areas(), np.datetime64("2026-12-22T01:00"))
    # No area is left without a forecast, and none is flagged.
    assert sol.ok, sol.conflicts
    assert all(p.bands for p in sol.pieces)
    assert not any(NO_STRAIGHT_SPLIT in p.warnings or CURVED_SPLIT in p.warnings for p in sol.pieces)
    assert "NIL" not in sol.messages()
    strips = [p for p in sol.pieces if STRIP_SPLIT in p.warnings]
    assert strips, "expected the fast-deepening low to need strips somewhere"
    for p in strips:
        for text in p.part_texts.values():
            # A circle round one point, or a straight line through two.
            assert re.fullmatch(r"\d+NM OF \S+", text) or len(text.split("/")) == 2, text
    _assert_compliant(fld, synthetic.areas(), sol)


def test_a_banding_with_too_many_bands_is_not_tried_again_with_straight_lines(monkeypatch):
    limit = solver.MOST_BANDS_REDRAWN
    tried = []
    first_that_holds = solver._WindowSolver._first_that_holds

    def spy(self, area_id, bandings, *good):
        def noted():
            for tighten, split_high in bandings:
                pieces = self.bands[area_id].pieces(tighten, split_high)
                tried.append(max(len(p.bands) for p in pieces))
                yield tighten, split_high

        return first_that_holds(self, area_id, noted(), *good)

    monkeypatch.setattr(solver._WindowSolver, "_first_that_holds", spy)
    fld, window = synthetic.field("deepening-low"), np.datetime64("2026-12-22T04:00")
    stopped = solve(fld, synthetic.areas(), window)
    assert tried and max(tried) <= limit

    # Going on would have found nothing.
    tried.clear()
    monkeypatch.setattr(solver, "MOST_BANDS_REDRAWN", 1000)
    assert outline(solve(fld, synthetic.areas(), window)) == outline(stopped)
    assert max(tried) > limit


def test_coarse_answer_is_kept_only_when_it_holds_on_the_full_grid(monkeypatch):
    fld, areas = synthetic.field("front"), synthetic.areas()
    checked = []
    check = solver.check_on_full_grid
    monkeypatch.setattr(solver, "check_on_full_grid", lambda *args: checked.append(check(*args)) or checked[-1])
    sol = solve(fld, areas, fld.times[0], coarse=2)
    assert checked == [sol]
    grids = {a.id: AreaGrid(fld, a) for a in areas}
    for p in sol.pieces:
        if grids[p.area_id].no_low_ground:
            continue
        for b in p.bands:
            assert grids[p.area_id].worst(b.polygon, b.value, p.start, p.end) <= 5 + 1e-6

    # One that is out there is solved again on the full grid.
    monkeypatch.setattr(solver, "check_on_full_grid", lambda *args: None)
    again = solve(fld, areas, fld.times[0], coarse=2)
    assert again.messages() == solve(fld, areas, fld.times[0]).messages()
