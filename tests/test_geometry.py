from shapely.geometry import LineString, box

from areaqnh.geometry import (
    Gazetteer,
    Location,
    describe_line,
    format_lat,
    format_lon,
    format_point,
    side_of,
)


def test_coordinate_format_matches_bom_examples():
    assert format_point(131.0, -27.0) == "27S131E"
    assert format_lat(-27.5) == "2730S"
    assert format_lon(131.25) == "13115E"
    assert format_lat(-9.0) == "09S"


def test_side_of_line():
    line = LineString([(140, -35), (150, -35)])
    assert side_of(line, box(140, -34, 150, -30)) == "N"
    assert side_of(line, box(140, -40, 150, -36)) == "S"
    vertical = LineString([(145, -40), (145, -30)])
    assert side_of(vertical, box(146, -40, 150, -30)) == "E"


def test_describe_line_uses_gazetteer_names():
    line = LineString([(140.0, -35.0), (145.0, -34.0), (150.0, -35.0)])
    gaz = Gazetteer([Location("YAAA", -35.05, 140.02), Location("YBBB", -35.0, 150.0)])
    assert describe_line(line, gaz, simplify_deg=0.01) == "YAAA/34S145E/YBBB"
