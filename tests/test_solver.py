import re

import numpy as np
import pytest
import shapely

from areaqnh import synthetic
from areaqnh.geometry import cell_mask
from areaqnh.message import format_piece
from areaqnh.solver import Area, Field, IssuedBand, Piece, solve, time_partitions
from areaqnh.verify import verify

WINDOW = synthetic.DAY + np.timedelta64(1, "h")


def _ok_or_flagged(sol):
    """No conflicts but pieces flagged for a forecaster (no straight split fits)."""
    from areaqnh.solver import NO_STRAIGHT_SPLIT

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
    from areaqnh.bands import Band

    band = Band(1017, 1013, 1021, 1017, 1017.5, 1016.5, 1017.0, 1017.0, 10)
    piece = Piece("69", np.datetime64("2026-12-22T01:00"), np.datetime64("2026-12-22T04:00"),
                  [IssuedBand(1017, band, shapely.box(0, 0, 1, 1))], [])
    assert format_piece(piece) == "AREA 69: 1017"


def test_field_shape_checked():
    with pytest.raises(ValueError):
        Field([0, 1], [0, 1, 2], np.array(["2026-12-22T00:00"], "datetime64[m]"),
              np.zeros((1, 2, 2)), np.zeros((3, 2)))


# ------------------------------------------------- between grid points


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
    # Regression: boundaries used to be drawn where the banding cut the
    # sorted cells, before the values were final. Points between grid nodes
    # next to a boundary then carried a value up to 5.15 hPa out.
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


def test_final_geometry_merges_equal_values_and_sorts_the_rest():
    from areaqnh import solver

    lon = np.arange(0.0, 13.0)
    lat = np.arange(0.0, 4.0)
    times = WINDOW + np.arange(0, 181, 60).astype("timedelta64[m]")
    q = np.broadcast_to(1000.0 + 1.0 * lon, (4, 4, 13)).copy()
    fld = Field(lon, lat, times, q, np.zeros((4, 13)))
    area = Area("1", shapely.box(0, 0, 12, 3))
    grid = solver._AreaGrid(fld, area, 1000.0)
    (piece,) = solver._band_area(grid, WINDOW, WINDOW + np.timedelta64(3, "h"), 5, 5, 0.1)
    assert len(piece.bands) == 2

    # Both bands given the same value: one band, the whole area.
    for b in piece.bands:
        b.value = 1006
    (band,) = solver._finalise(grid, piece, 5).bands
    assert band.value == 1006 and band.polygon.equals(area.polygon)
    assert band.band.n_cells == int(grid.cells.sum())

    # Values out of order: issued in increasing order, each point taking
    # the nearer value, so no point is worse off than under the banding.
    piece.bands[0].value, piece.bands[1].value = 1008, 1004
    final = solver._finalise(grid, piece, 5)
    assert [b.value for b in final.bands] == [1004, 1008]
    assert final.bands[0].polygon.bounds[2] == pytest.approx(6.0)
    assert all(b.band.lower <= b.value <= b.band.upper for b in final.bands)


def test_final_check_reports_a_value_that_is_out_between_grid_points():
    from areaqnh import solver

    fld = synthetic.field("front")
    area = next(a for a in synthetic.areas() if a.id == "22")
    sol = solve(fld, [area], WINDOW)
    assert sol.ok
    grids = {area.id: solver._AreaGrid(fld, area, 1000.0)}
    sol.pieces[0].bands[0].value += 4
    conflicts = solver._final_checks(grids, sol.pieces, 5)
    assert len(conflicts) == 1 and "hPa out" in conflicts[0]
    assert sol.pieces[0].bands[0].max_error > 5


# ------------------------------------------------- neighbour retries


def test_tightening_never_drops_an_area(monkeypatch):
    from areaqnh import constraints, solver

    area = next(a for a in synthetic.areas() if a.id == "24")
    fld = _crop(synthetic.field("deepening-low"), area.polygon)
    # The strictest retry level leaves this fast-changing area with no forecast.
    grid = solver._AreaGrid(fld, area, 1000.0)
    strict = solver._band_area(grid, WINDOW, WINDOW + np.timedelta64(3, "h"), 5, 5, 0.1, tighten=4)
    assert not all(p.bands for p in strict)

    def always_clash(bounds, preferred, edges, max_diff):
        raise constraints.InfeasibleError(next(iter(bounds)), "forced clash")

    monkeypatch.setattr(constraints, "assign", always_clash)
    sol = solve(fld, [area], WINDOW)
    # The neighbour clash is what gets reported, and the area keeps a forecast
    # (but for a period no straight split fits, which is flagged as such).
    from areaqnh.solver import NO_STRAIGHT_SPLIT

    assert all(p.bands or NO_STRAIGHT_SPLIT in p.warnings for p in sol.pieces)
    other = [c for c in sol.conflicts if NO_STRAIGHT_SPLIT not in c]
    assert len(other) == 1 and "neighbour rule cannot be met" in other[0]
    assert not any("no feasible forecast" in c for c in sol.conflicts)


def test_neighbour_rule_is_rechecked_on_the_final_geometry(monkeypatch):
    from areaqnh import solver

    # Hide every cross-area touch from the first reconciliation, as if the
    # provisional polygons had not touched. The check on the redrawn bands
    # must find the clashes and feed them back.
    real_edges = solver._neighbour_edges

    def chain_only(pieces):
        nodes, edges = real_edges(pieces)
        return nodes, [(a, b) for a, b in edges if a[0] == b[0]]

    found = []
    real_breaks = solver._neighbour_breaks

    def spy(pieces, max_diff):
        out = real_breaks(pieces, max_diff)
        found.append(len(out))
        return out

    monkeypatch.setattr(solver, "_neighbour_edges", chain_only)
    monkeypatch.setattr(solver, "_neighbour_breaks", spy)
    fld = synthetic.field("front")
    sol = solve(fld, synthetic.areas(), WINDOW)
    # The first redraw finds clashes; a later one (after feeding them back) has none.
    assert found[0] > 0 and 0 in found[1:]
    assert sol.ok, sol.conflicts
    assert verify(sol.to_geojson(), []).neighbour_violations == []


# ------------------------------------------------- time splits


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


def test_split_score_orders_pieces_then_periods_then_error():
    from areaqnh.scoring import Complexity, ErrorStats, Score, SplitWeights

    w = SplitWeights()

    def plan(bands_per_period, err):
        return Score([Complexity(n) for n in bands_per_period], ErrorStats(err, 0.0, err, 1)).total(w)

    # With equal error, fewer message pieces win, then fewer periods.
    three_periods = plan([1, 1, 1], 1.0)
    two_periods_four_pieces = plan([1, 3], 1.0)
    two_periods_three_pieces = plan([1, 2], 1.0)
    assert three_periods < two_periods_four_pieces
    assert two_periods_three_pieces < three_periods
    assert plan([2], 1.0) < plan([2], 2.0)


def test_split_lines_are_named_by_points_and_match_the_map():
    from areaqnh import synthetic, zones
    from areaqnh.solver import solve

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
    from areaqnh import constraints, solver

    # Force two clashes at the start, so the retry tightens some areas, then
    # let reconciliation succeed. With nothing really clashing, relaxing must
    # take every area back to its loosest banding.
    real = constraints.assign
    calls = {"n": 0}

    def flaky(bounds, preferred, edges, max_diff, order=None):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise constraints.InfeasibleError(max(bounds), "forced clash")
        return real(bounds, preferred, edges, max_diff, order)

    seen = []
    real_band = solver._band_area

    def spy(grid, start, end, tol, max_diff, bin_width, tighten=0, *rest):
        seen.append(tighten)
        return real_band(grid, start, end, tol, max_diff, bin_width, tighten, *rest)

    fld = synthetic.field("front")
    base = solve(fld, synthetic.areas(), WINDOW)
    monkeypatch.setattr(constraints, "assign", flaky)
    monkeypatch.setattr(solver, "_band_area", spy)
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
    from areaqnh import synthetic, zones
    from areaqnh.solver import CURVED_SPLIT, solve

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
    from areaqnh import synthetic, zones
    from areaqnh.solver import CURVED_SPLIT, solve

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


def test_straight_piece_cuts_along_the_drawn_line():
    from areaqnh.snapping import SplitPart, _open_cutter, straight_piece

    area = shapely.box(0, 0, 4, 2)
    zone = area.buffer(0.25)
    xs, ys = np.meshgrid(np.linspace(0, 4, 41), np.linspace(0, 2, 21))
    x, y = xs.ravel(), ys.ravel()
    q = 1000.0 + 3.0 * x  # 1000 to 1012 west to east
    left, right = shapely.box(0, 0, 2.1, 2), shapely.box(2.1, 0, 4, 2)
    coords = [(2.0, 0.5), (2.0, 1.5)]  # straight, inside the area
    cutter, noding = _open_cutter(coords, zone)
    part = SplitPart(shapely.LineString(coords), ["A", "B"], "A/B", cutter, noding=noding)
    out = straight_piece(area, zone, 0.25, x, y, q, q, [1003, 1009], [left, right], [part], 5, 6, 0.0)
    assert out is not None
    west, east = out.polygons
    # The line runs on to the area's edge: the split is exactly at x = 2.
    assert west.bounds[2] == pytest.approx(2.0) and east.bounds[0] == pytest.approx(2.0)
    # Too far east, the west value no longer holds there.
    coords = [(3.0, 0.5), (3.0, 1.5)]
    cutter, noding = _open_cutter(coords, zone)
    part = SplitPart(shapely.LineString(coords), ["A", "B"], "A/B", cutter, noding=noding)
    assert straight_piece(area, zone, 0.25, x, y, q, q, [1003, 1009], [left, right], [part], 5, 6, 0.0) is None


# ------------------------------------------------- connected components


def _components_reference(lab: np.ndarray) -> np.ndarray:
    """The original label propagation that :func:`_components` replaced."""
    ny, nx = lab.shape
    idx = np.arange(lab.size).reshape(ny, nx)
    comp = np.where(lab >= 0, idx, -1)
    big = lab.size + 1
    down = (lab[1:, :] == lab[:-1, :]) & (lab[1:, :] >= 0)
    right = (lab[:, 1:] == lab[:, :-1]) & (lab[:, 1:] >= 0)
    while True:
        cur = np.where(comp >= 0, comp, big)
        new = cur.copy()
        new[1:, :] = np.where(down, np.minimum(new[1:, :], cur[:-1, :]), new[1:, :])
        new[:-1, :] = np.where(down, np.minimum(new[:-1, :], cur[1:, :]), new[:-1, :])
        new[:, 1:] = np.where(right, np.minimum(new[:, 1:], cur[:, :-1]), new[:, 1:])
        new[:, :-1] = np.where(right, np.minimum(new[:, :-1], cur[:, 1:]), new[:, :-1])
        new = np.where(comp >= 0, new, -1)
        # Pointer jumping: follow each id to its own id until it settles.
        flat = new.ravel()
        while True:
            jumped = np.where(flat >= 0, flat[np.maximum(flat, 0)], -1)
            if np.array_equal(jumped, flat):
                break
            flat = jumped
        new = flat.reshape(ny, nx)
        if np.array_equal(new, comp):
            return comp
        comp = new


def test_components_match_label_propagation():
    from areaqnh.solver import _components

    rng = np.random.default_rng(0)
    for trial in range(200):
        ny, nx = (int(n) for n in rng.integers(1, 40, 2))
        k = int(rng.integers(1, 5))
        if trial % 2:
            lab = rng.integers(-1, k, (ny, nx))
        else:  # blobs, like bands, with a few holes
            wave = np.add.outer(np.sin(np.arange(ny) * rng.random()), np.cos(np.arange(nx) * rng.random()))
            lab = (wave * k).astype(int) % k
            lab[rng.random((ny, nx)) < 0.05] = -1
        assert np.array_equal(_components(lab), _components_reference(lab)), trial


def test_a_split_that_only_follows_the_isobars_is_drawn_as_strips_instead():
    from areaqnh.solver import CURVED_SPLIT, NO_STRAIGHT_SPLIT, STRIP_SPLIT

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



def test_coarse_option_is_checked_on_the_full_grid(monkeypatch):
    """``coarse`` keeps the coarse answer only when every full-grid point holds."""
    import areaqnh.solver as S
    from areaqnh import synthetic

    fld, areas = synthetic.field("front"), synthetic.areas()
    start = fld.times[0]
    sol = S.solve(fld, areas, start, coarse=2)
    assert S.COARSE_LAST["fell_back"] is False
    for a in areas:
        grid = S._AreaGrid(fld, a, S.LOW_LEVEL_FT, S.REFINE)
        for p in sol.pieces:
            if p.area_id != a.id or not p.bands or grid.no_low_ground:
                continue
            for b in p.bands:
                assert grid.worst(b.polygon, b.value, p.start, p.end) <= S.TOLERANCE_HPA + 1e-6

    # A coarse answer that is out at a full-grid point is solved again on the full grid.
    monkeypatch.setattr(S, "_full_grid_check", lambda *a, **k: None)
    again = S.solve(fld, areas, start, coarse=2)
    assert S.COARSE_LAST["fell_back"] is True
    assert again.messages() == S.solve(fld, areas, start).messages()
