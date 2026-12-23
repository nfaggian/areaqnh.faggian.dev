import numpy as np
import shapely
from shapely.geometry import LineString, MultiLineString, box

from areaqnh import synthetic
from areaqnh.bands import Band
from areaqnh.geometry import faces
from areaqnh.message import format_piece, plan
from areaqnh.solver import IssuedBand, Piece, solve

START = np.datetime64("2026-12-22T01:00")
END = np.datetime64("2026-12-22T04:00")


def _band(value):
    return Band(value, value - 2, value + 2, value, value + 1.0, value - 1.0, value, value, 10)


def test_every_separate_part_of_a_band_is_written():
    # 1014 lies at both ends of the area, 1009 in the middle (a trough).
    west, east = box(0, 0, 2, 1), box(8, 0, 10, 1)
    piece = Piece(
        "7", START, END,
        [IssuedBand(1009, _band(1009), box(2, 0, 8, 1)),
         IssuedBand(1014, _band(1014), shapely.unary_union([west, east]))],
        [MultiLineString([[(2, 0), (2, 1)], [(8, 0), (8, 1)]])],
    )
    clauses, unwritten = plan(piece)
    assert unwritten == []
    # The old text was "E OF <one line> 1014, REST 1009", which left the
    # other part of the 1014 band under 1009.
    assert format_piece(piece) == "AREA 7: W OF 00N002E/01N002E 1014, E OF 00N008E/01N008E 1014, REST 1009"


def test_a_band_between_two_lines_names_both():
    piece = Piece(
        "7", START, END,
        [IssuedBand(1009, _band(1009), box(2, 0, 3, 1)),
         IssuedBand(1014, _band(1014), shapely.unary_union([box(0, 0, 2, 1), box(3, 0, 10, 1)]))],
        [MultiLineString([[(2, 0), (2, 1)], [(3, 0), (3, 1)]])],
    )
    assert format_piece(piece) == "AREA 7: BETWEEN 00N002E/01N002E AND 00N003E/01N003E 1009, REST 1014"


def test_closed_isobar_is_written_as_within():
    ring = LineString([(4, 4), (6, 4), (6, 6), (4, 6), (4, 4)])
    inner = box(4, 4, 6, 6)
    piece = Piece(
        "7", START, END,
        [IssuedBand(1001, _band(1001), inner),
         IssuedBand(1006, _band(1006), box(0, 0, 10, 10).difference(inner))],
        [ring],
    )
    assert format_piece(piece).startswith("AREA 7: WITHIN ")
    assert format_piece(piece).endswith(" 1001, REST 1006")


def test_part_with_no_boundary_line_is_reported_not_written():
    # A detached part of the area lying wholly in the 1014 band.
    island = box(20, 0, 21, 1)
    piece = Piece(
        "7", START, END,
        [IssuedBand(1014, _band(1014), shapely.unary_union([box(0, 0, 2, 1), island])),
         IssuedBand(1009, _band(1009), box(2, 0, 10, 1))],
        [LineString([(2, 0), (2, 1)])],
    )
    clauses, unwritten = plan(piece)
    assert [(v, r) for _, v, r in unwritten] == [(1014, 1009)]
    assert unwritten[0][0].equals(island)
    assert format_piece(piece) == "AREA 7: W OF 00N002E/01N002E 1014, REST 1009"


def test_unwritten_part_is_checked_against_the_rest_value():
    from areaqnh import solver
    from areaqnh.solver import Area, Field

    lon = np.arange(0.0, 22.0)
    lat = np.arange(0.0, 2.0)
    times = START + np.arange(0, 181, 60).astype("timedelta64[m]")

    def run(island_qnh):
        row = np.where(lon < 2.5, 1014.0, 1009.0)
        row[lon >= 19] = island_qnh
        fld = Field(lon, lat, times, np.broadcast_to(row, (4, 2, 22)).copy(), np.zeros((2, 22)))
        area = Area("7", shapely.unary_union([box(0, 0, 10, 1), box(20, 0, 21, 1)]))
        piece = Piece(
            "7", START, END,
            [IssuedBand(1014, _band(1014), shapely.unary_union([box(0, 0, 2, 1), box(20, 0, 21, 1)])),
             IssuedBand(1009, _band(1009), box(2, 0, 10, 1))],
            [LineString([(2, 0), (2, 1)])],
        )
        grids = {"7": solver._AreaGrid(fld, area, 1000.0)}
        return solver._final_checks(grids, [piece], 5), piece.warnings

    # REST 1009 is within tolerance on the island: a warning, not a conflict.
    conflicts, warnings = run(1013.0)
    assert not any("REST" in c for c in conflicts)
    assert len(warnings) == 1 and "REST 1009" in warnings[0]
    # REST 1009 would be 7 hPa out there: the forecast is not issued as ok.
    conflicts, warnings = run(1016.0)
    assert any("REST 1009" in c and "7.00" in c for c in conflicts)


def test_front_message_covers_both_parts_of_a_split_band():
    # With the traced zones, the front leaves area 22's 1007 band in two
    # parts either side of the trough (with stray pieces left unfolded).
    areas = synthetic.areas()
    sol = solve(synthetic.field("front"), areas, START, weights="part=0")
    piece = next(p for p in sol.pieces if p.area_id == "22")
    split = [b for b in piece.bands if len(faces(b.polygon)) > 1]
    assert split, "expected a band in more than one part"
    text = format_piece(piece)
    assert text.count(f" {split[0].value}") == len(faces(split[0].polygon))


def test_every_part_of_every_band_has_a_clause():
    for scenario in synthetic.SCENARIOS:
        sol = solve(synthetic.field(scenario), synthetic.areas(), START)
        for p in sol.pieces:
            clauses, unwritten = plan(p)
            assert unwritten == []
            if len(p.bands) > 1:
                rest = clauses[-1].value
                parts = sum(len(faces(b.polygon)) for b in p.bands if b.value != rest)
                assert len(clauses) == parts + 1


def test_time_split_area_stays_in_the_window_message():
    import numpy as np
    import shapely

    from areaqnh.solver import Area, Field, solve

    # Three strips 3 hPa apart, all rising 4 hPa an hour: the window splits
    # into three single-value hours.
    window = np.datetime64("2026-12-22T01:00")
    lon = np.arange(0.0, 6.0)
    lat = np.arange(0.0, 3.0)
    times = window + np.arange(0, 181, 60).astype("timedelta64[m]")
    offset = np.repeat([0.0, 3.0, 6.0], 2)
    q = 1000.0 + offset[None, None, :] + 4.0 * np.arange(4)[:, None, None] + np.zeros((4, 3, 6))
    fld = Field(lon, lat, times, q, np.zeros((3, 6)))
    sol = solve(fld, [Area("1", shapely.box(0, 0, 5, 2)), Area("2", shapely.box(5, 0, 6, 2))], window)
    lines = sol.messages().splitlines()
    assert lines[0] == "AREA QNH 01/04"
    assert [ln.split(":")[0] for ln in lines[1:4]] == ["AREA 1"] * 3
    assert [ln.split(": ")[1][:5] for ln in lines[1:4]] == ["01/02", "02/03", "03/04"]
    assert all(not ln.startswith("AREA QNH") for ln in lines[1:])


def test_ring_round_one_named_point_is_written_as_coordinates():
    from shapely.geometry import LineString

    from areaqnh.geometry import Gazetteer, Location, describe_line

    gaz = Gazetteer([Location("YPPD", -20.38, 118.63)], snap_km=25.0)
    ring = LineString([(118.6, -20.3), (118.7, -20.3), (118.7, -20.45), (118.6, -20.45), (118.6, -20.3)])
    text = describe_line(ring, gaz, simplify_deg=0.01)
    assert "YPPD" not in text and text.count("/") >= 2


def test_small_ring_keeps_at_least_three_corners():
    import math

    from shapely.geometry import LineString

    from areaqnh.geometry import describe_line

    # A ring about 0.2 degrees across: simplifying at 0.25 degrees would
    # leave two points.
    ring = LineString(
        [(118.7 + 0.1 * math.cos(a), -20.3 + 0.1 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 41)]
    )
    assert len(set(describe_line(ring).split("/"))) >= 3
