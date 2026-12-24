import math

import numpy as np
import pytest
from contourpy import LineType, contour_generator
from shapely.geometry import GeometryCollection, LineString, MultiPolygon, Point, Polygon, box

from areaqnh import native
from areaqnh.geometry import (
    Gazetteer,
    Location,
    band_polygons,
    boundary_lines,
    cell_mask,
    describe_line,
    faces,
    format_lat,
    format_lon,
    format_point,
    haversine_km,
    is_closed,
    poly_mask_grid,
    polygonal,
    refine,
    refine_axis,
    side_of,
)


def test_coordinate_format_matches_bom_examples():
    assert format_point(131.0, -27.0) == "27S131E"
    assert format_lat(-27.5) == "2730S"
    assert format_lon(131.25) == "13115E"
    assert format_lat(-9.0) == "09S"
    assert format_lat(12.25) == "1215N"
    assert format_lon(-120.5) == "12030W"
    # Minute rollover at 59.999' rounds cleanly to next whole degree.
    assert format_lat(-27.9999) == "28S"
    assert format_lon(131.9999) == "132E"


def test_side_of_line():
    line = LineString([(140, -35), (150, -35)])
    assert side_of(line, box(140, -34, 150, -30)) == "N"
    assert side_of(line, box(140, -40, 150, -36)) == "S"
    vertical = LineString([(145, -40), (145, -30)])
    assert side_of(vertical, box(146, -40, 150, -30)) == "E"
    assert side_of(vertical, box(140, -40, 144, -30)) == "W"
    diag = LineString([(140, -35), (150, -25)])
    assert side_of(diag, box(141, -28, 143, -26)) == "NW"
    assert side_of(diag, box(147, -34, 149, -32)) == "SE"
    assert side_of(line, Polygon()) == "N"


def test_describe_line_uses_gazetteer_names(tmp_path):
    line = LineString([(140.0, -35.0), (145.0, -34.0), (150.0, -35.0)])
    gaz = Gazetteer([Location("YAAA", -35.05, 140.02), Location("YBBB", -35.0, 150.0)])
    assert describe_line(line, gaz, simplify_deg=0.01) == "YAAA/34S145E/YBBB"

    # Empty gazetteer and CSV loader round-trip.
    assert Gazetteer([]).nearest(140.0, -35.0) is None
    csv_path = tmp_path / "gaz.csv"
    csv_path.write_text("name,lat,lon\nYAAA,-35.0,140.0\nYBBB,-35.0,150.0\n")
    loaded = Gazetteer.from_csv(csv_path, snap_km=5.0)
    assert loaded.nearest(140.0, -35.0).name == "YAAA"
    assert loaded.nearest(142.0, -35.0) is None
    assert loaded.nearest(140.0, -35.0, radius_km=0.1).name == "YAAA"
    assert haversine_km(-35.0, 140.0, -35.0, 140.0) == 0.0
    assert math.isclose(haversine_km(0.0, 0.0, 0.0, 1.0), 111.195, rel_tol=1e-3)


def test_poly_mask_grid_cell_mask_and_fallback(monkeypatch):
    poly = box(140.0, -36.0, 144.0, -32.0)
    x = np.linspace(139.0, 145.0, 25)
    y = np.linspace(-37.0, -31.0, 25)
    assert not poly_mask_grid(Polygon(), x, y).any()
    assert poly_mask_grid(poly, np.empty(0), y).shape == (25, 0)

    got = poly_mask_grid(poly, x, y)
    with monkeypatch.context() as m:
        m.setattr(native, "kernels", None)
        ref = poly_mask_grid(poly, x, y)
    assert np.array_equal(got, ref)
    assert cell_mask(poly, x, y).sum() >= got.sum()


def test_band_polygons_boundary_lines_polygonal_faces_and_is_closed():
    lon = np.linspace(140.0, 144.0, 17)
    lat = np.linspace(-36.0, -32.0, 17)
    xx, yy = np.meshgrid(lon, lat)
    mid = 1005.0 + 3.0 * (xx - 140.0)
    area = box(140.5, -35.5, 143.5, -32.5)

    assert band_polygons(lon, lat, mid, [], area) == [area]
    polys = band_polygons(lon, lat, mid, [1010.0, 1014.0], area)
    assert len(polys) == 3
    assert sum(p.area for p in polys) == pytest.approx(area.area, rel=1e-3)

    contours = contour_generator(x=lon, y=lat, z=mid, line_type=LineType.Separate)
    lines = boundary_lines(contours, 1011.0, area)
    assert len(lines) == 1 and lines[0].length > 2.5
    assert not is_closed(lines[0])
    ring = LineString([(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)])
    assert is_closed(ring)

    mixed = GeometryCollection([Point(0, 0), LineString([(0, 0), (1, 1)]), box(0, 0, 2, 2), box(3, 3, 4, 4)])
    poly_only = polygonal(mixed)
    assert isinstance(poly_only, MultiPolygon)
    ordered = faces(poly_only)
    assert len(ordered) == 2 and ordered[0].area > ordered[1].area
    assert polygonal(Polygon()).is_empty
    assert polygonal(Point(0, 0)).is_empty


def test_refine_and_refine_axis_edges():
    a = np.array([10.0, 12.0, 14.0])
    assert np.array_equal(refine_axis(a, 1), a)
    assert np.allclose(refine_axis(a, 2), [10.0, 11.0, 12.0, 13.0, 14.0])
    grid = np.array([[1000.0, 1004.0], [1008.0, 1012.0]])
    assert np.array_equal(refine(grid, 1), grid)
    r2 = refine(grid, 2)
    assert r2.shape == (3, 3) and r2[1, 1] == pytest.approx(1006.0)
    with pytest.raises(ValueError):
        refine(np.ones((1, 3)), 2)
