import re

import numpy as np
import pytest
import shapely

from areaqnh import synthetic
from areaqnh.geometry import cell_mask
from areaqnh.message import format_piece
from areaqnh.solver import Area, Field, Piece, IssuedBand, solve, time_partitions
from areaqnh.verify import verify

WINDOW = synthetic.DAY + np.timedelta64(1, "h")


def _assert_compliant(fld, areas, sol, tol=5):
    """Every low-level grid point meets ±tol for the band that covers it."""
    by_area = {a.id: a for a in areas}
    xx, yy = np.meshgrid(fld.lon, fld.lat)
    for p in sol.pieces:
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
    assert sol.ok, sol.conflicts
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
