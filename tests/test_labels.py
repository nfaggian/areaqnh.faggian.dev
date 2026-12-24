import json

from shapely.geometry import MultiPolygon, Point, box, mapping, shape

from areaqnh import web
from areaqnh.labels import add_label_points, piece_points, region_points


def test_label_sits_inside_a_concave_shape():
    c_shape = box(0, 0, 3, 3).difference(box(1, 1, 3, 2))
    assert not c_shape.contains(c_shape.centroid)
    points = piece_points(c_shape)
    assert c_shape.contains(Point(points["at"]))
    for lon, lat, radius in points["alt"]:
        assert c_shape.contains(Point(lon, lat)) and radius > 0


def test_pole_is_far_from_the_edge_in_a_strip():
    strip = box(140, -30, 150, -29)
    p = piece_points(strip)
    assert abs(p["at"][1] - -29.5) < 0.05
    assert 0.45 < p["r"] <= 0.5
    # The other points spread along the strip instead of piling on the pole.
    xs = sorted([p["at"][0]] + [a[0] for a in p["alt"]])
    assert len(xs) >= 3 and xs[-1] - xs[0] > 3


def test_one_label_per_piece_largest_first():
    mp = MultiPolygon([box(0, 0, 1, 1), box(5, 5, 8, 8)])
    pts = region_points(mp)
    assert [e["part"] for e in pts] == [1, 0]
    for e in pts:
        part = mp.geoms[e["part"]]
        assert part.contains(Point(e["at"]))


def test_add_label_points_to_features():
    feature = {"type": "Feature", "geometry": mapping(box(0, 0, 2, 1)), "properties": {"value": 1013}}
    geo = add_label_points({"type": "FeatureCollection", "features": [feature]})
    props = geo["features"][0]["properties"]
    assert props["label_at"] == props["labels"][0]["at"]
    json.dumps(geo)


def test_every_zone_and_band_label_is_inside_its_piece():
    out = web.run({"scenario": "front"})
    for f in out["areas"]["features"]:
        g = shape(f["geometry"])
        assert g.contains(Point(f["properties"]["label_at"])), f["properties"]["id"]
    for f in out["solution"]["features"]:
        g = shape(f["geometry"])
        parts = list(g.geoms) if hasattr(g, "geoms") else [g]
        for e in f["properties"]["labels"]:
            assert parts[e["part"]].buffer(1e-6).contains(Point(e["at"]))
