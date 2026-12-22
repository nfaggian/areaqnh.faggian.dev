import shapely

from areaqnh import zones

EXPECTED = {
    "20", "21", "22", "24", "30", "40", "41", "43", "44", "45", "50", "51", "52", "53",
    "60", "61", "62", "63", "64", "65", "66", "68", "69", "70", "80", "83", "84", "85",
    "86", "87", "88",
}


def test_all_bom_zones_present_valid_and_tiling():
    areas = zones.load_zones()
    assert {a.id for a in areas} == EXPECTED
    assert all(a.polygon.is_valid and a.polygon.area > 0 for a in areas)
    union = shapely.unary_union([a.polygon for a in areas])
    # Shared corners: no overlaps and no holes between zones.
    assert abs(union.area - sum(a.polygon.area for a in areas)) < 1e-6
    assert union.geom_type == "Polygon" and len(union.interiors) == 0
    west, south, east, north = union.bounds
    d = zones.DOMAIN
    assert d[0] <= west and east <= d[2] and d[1] <= south and north <= d[3]


def test_towns_fall_in_the_zones_the_bom_map_shows():
    where = {
        "Darwin": (130.84, -12.46, "80"),
        "Alice Springs": (133.88, -23.70, "85"),
        "Mount Isa": (139.49, -20.73, "43"),
        "Perth": (115.86, -31.95, "60"),
        "Kalgoorlie": (121.47, -30.75, "61"),
        "Adelaide": (138.60, -34.93, "50"),
        "Melbourne": (144.96, -37.81, "30"),
        "Hobart": (147.33, -42.88, "70"),
        "Brisbane": (153.03, -27.47, "40"),
        "Dubbo-ish": (147.5, -32.5, "22"),
        "Tamworth": (150.93, -31.08, "20"),
        "Port Hedland": (118.63, -20.38, "68"),
        "Broome": (122.23, -17.95, "69"),
    }
    areas = zones.load_zones()
    for town, (lon, lat, zid) in where.items():
        hits = [a.id for a in areas if a.polygon.covers(shapely.Point(lon, lat))]
        assert hits == [zid], (town, hits)


def test_points_are_australian_aerodromes_and_navaids():
    rows = zones.point_rows()
    assert len(rows) > 1500
    names = {r["name"] for r in rows}
    assert {"YSSY", "YMML", "YSMI", "YBYI"} <= names
    gaz = zones.load_points()
    assert gaz.nearest(145.08, -40.83).name in {"YSMI", "SMI"}  # aerodrome or its NDB
