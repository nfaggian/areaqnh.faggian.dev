"""Approximate Area QNH zone boundaries, traced from the BoM guide's map.

Source: the "Area QNH zones" map in the Bureau of Meteorology's
education note https://www.bom.gov.au/aviation/data/education/area-qnh.pdf
(map credited "© Copyright Bureau of Meteorology 2017"). The authoritative
boundaries are in Airservices Australia's Planning Chart Australia, which
isn't openly published as data.

Boundary corners were read by eye off a 954 x 822 pixel picture of that map.
Neighbouring zones share corner points, so the zones tile without gaps or
overlaps. 71 towns marked on the same map, with their known coordinates, fit
a quadratic pixel -> (lon, lat) transform by least squares, which places the
corners.

The towns fit with a median error of about 6 km (worst about 21 km). Expect
boundary errors of tens of km, since the map is small, its lines are a few
pixels wide, and the corners were judged by eye. Not for navigation.

Run from the repo root:  python tools/trace_area_qnh_zones.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "src" / "areaqnh" / "data" / "area_qnh_zones.geojson"

# Town dots on the map (pixel x, y) and their coordinates (lon, lat).
TOWNS = {
    "Darwin": ((404, 109), (130.84, -12.46)),
    "Kununurra": ((365, 172), (128.74, -15.78)),
    "Halls Creek": ((346, 220), (127.67, -18.23)),
    "Broome": ((245, 214), (122.23, -17.95)),
    "Port Hedland": ((179, 260), (118.63, -20.38)),
    "Karratha": ((145, 267), (116.77, -20.71)),
    "Telfer": ((246, 287), (122.23, -21.71)),
    "Balgo Hill": ((351, 256), (127.98, -20.15)),
    "Newman": ((201, 320), (119.80, -23.42)),
    "Carnarvon": ((87, 351), (113.67, -24.88)),
    "Shark Bay": ((87, 371), (113.58, -25.90)),
    "Meekatharra": ((178, 386), (118.54, -26.61)),
    "Wiluna": ((209, 385), (120.22, -26.63)),
    "Giles": ((356, 354), (128.30, -25.04)),
    "Tennant Creek": ((465, 246), (134.18, -19.65)),
    "Alice Springs": ((459, 329), (133.88, -23.70)),
    "Ayers Rock": ((407, 356), (130.98, -25.19)),
    "Oodnadatta": ((487, 402), (135.45, -27.55)),
    "Gove": ((514, 106), (136.82, -12.27)),
    "Weipa": ((609, 113), (141.93, -12.68)),
    "Kowanyama": ((605, 167), (141.75, -15.48)),
    "Borroloola": ((505, 178), (136.30, -16.08)),
    "Cooktown": ((668, 166), (145.25, -15.47)),
    "Cairns": ((678, 192), (145.75, -16.92)),
    "Innisfail": ((683, 206), (146.03, -17.52)),
    "Normanton": ((592, 209), (141.07, -17.67)),
    "Townsville": ((696, 239), (146.82, -19.26)),
    "Mount Isa": ((563, 266), (139.49, -20.73)),
    "Mackay": ((741, 276), (149.19, -21.14)),
    "Boulia": ((570, 311), (139.91, -22.91)),
    "Longreach": ((651, 321), (144.25, -23.44)),
    "Rockhampton": ((765, 320), (150.51, -23.38)),
    "Bundaberg": ((800, 351), (152.35, -24.87)),
    "Birdsville": ((561, 371), (139.35, -25.90)),
    "Charleville": ((687, 381), (146.26, -26.41)),
    "Brisbane": ((815, 401), (153.03, -27.47)),
    "Thargomindah": ((642, 414), (143.82, -28.00)),
    "Coober Pedy": ((475, 436), (134.72, -29.04)),
    "Tibooburra": ((610, 444), (142.01, -29.43)),
    "Bourke": ((681, 456), (145.95, -30.09)),
    "Coffs Harbour": ((815, 462), (153.11, -30.30)),
    "Tamworth": ((772, 480), (150.93, -31.08)),
    "Dubbo": ((730, 504), (148.60, -32.24)),
    "Port Augusta": ((531, 510), (137.72, -32.51)),
    "Ivanhoe": ((652, 518), (144.30, -32.90)),
    "Mildura": ((611, 547), (142.16, -34.19)),
    "Sydney": ((778, 542), (151.18, -33.94)),
    "Wollongong": ((770, 555), (150.89, -34.42)),
    "Adelaide": ((545, 564), (138.60, -34.93)),
    "Canberra": ((741, 571), (149.13, -35.28)),
    "Moruya": ((758, 584), (150.15, -35.91)),
    "Albury": ((700, 589), (146.91, -36.07)),
    "Cooma": ((737, 594), (149.13, -36.24)),
    "Horsham": ((612, 603), (142.20, -36.72)),
    "Melbourne": ((661, 625), (144.96, -37.81)),
    "Warrnambool": ((617, 641), (142.48, -38.38)),
    "East Sale": ((703, 636), (147.13, -38.10)),
    "Wynyard": ((678, 705), (145.73, -40.99)),
    "St Helens": ((725, 713), (148.28, -41.32)),
    "Strahan": ((670, 733), (145.33, -42.15)),
    "Hobart": ((710, 751), (147.33, -42.88)),
    "Port Lincoln": ((495, 556), (135.86, -34.72)),
    "Geraldton": ((107, 431), (114.61, -28.78)),
    "Leonora": ((229, 431), (121.33, -28.88)),
    "Kalgoorlie": ((231, 473), (121.47, -30.75)),
    "Perth": ((131, 498), (115.86, -31.95)),
    "Forrest": ((354, 473), (128.11, -30.84)),
    "Tarcoola": ((472, 471), (134.57, -30.71)),
    "Ceduna": ((456, 503), (133.70, -32.13)),
    "Esperance": ((238, 536), (121.89, -33.86)),
    "Albany": ((165, 564), (117.88, -35.02)),
}

# Boundary corners (pixel x, y), shared by every zone that touches them.
CORNERS = {
    # north-west
    "nw_a": (62, 214), "nw_b": (22, 234), "nw_c": (75, 272), "nw_d": (160, 215),
    "nw_e": (175, 215), "nw_f": (170, 156), "nw_g": (277, 137), "nw_h": (292, 82),
    "nw_i": (330, 51), "nw_j": (330, 140),
    # west coast and inland Western Australia
    "w_a": (60, 310), "w_b": (60, 330), "w_c": (132, 330), "w_d": (270, 262),
    "w_e": (270, 330), "w_f": (68, 402), "w_g": (170, 402), "w_h": (270, 402),
    "w_i": (187, 500), "w_j": (87, 530), "w_k": (272, 475), "w_l": (272, 560),
    "w_m": (130, 592),
    # the 128 E line (x 371) and Northern Territory / South Australia
    "c_top": (371, 51), "c_150": (371, 150), "c_172": (371, 172), "c_252": (371, 252),
    "c_298": (371, 298), "c_330": (371, 330), "c_372": (371, 372), "c_455": (371, 455),
    "c_520": (370, 520), "s_a": (400, 511), "s_b": (480, 446), "s_c": (530, 511),
    "s_d": (470, 552), "s_e": (450, 566),
    # Queensland / Gulf
    "q_top": (595, 55), "q_a": (536, 135), "q_b": (536, 233), "q_c": (640, 218),
    "q_d": (536, 316), "q_e": (725, 318), "q_f": (536, 372), "q_g": (593, 372),
    "q_h": (725, 218), "q_i": (750, 420),
    # east coast outer boundary
    "e_a": (650, 52), "e_b": (652, 100), "e_c": (690, 160), "e_d": (770, 260),
    "e_e": (812, 316), "e_f": (830, 350), "e_g": (846, 422), "e_h": (809, 538),
    "e_i": (800, 570), "e_j": (772, 628), "e_k": (762, 669),
    # New South Wales / Victoria / Tasman Sea
    "n_a": (593, 436), "n_b": (753, 433), "n_c": (730, 505), "n_d": (593, 546),
    "n_e": (610, 547), "n_f": (700, 590), "n_g": (593, 669), "n_h": (954, 427),
    "n_i": (954, 505),
    # Tasmania
    "t_a": (625, 669), "t_b": (710, 790), "t_c": (665, 780),
}

ZONES = {
    "88": ["nw_a", "nw_b", "nw_c", "nw_d"],
    "87": ["nw_g", "nw_f", "nw_a", "nw_d"],
    "86": ["nw_g", "nw_h", "nw_i", "c_top", "c_150", "nw_j"],
    "69": ["nw_d", "nw_g", "nw_j", "c_150", "c_172", "c_252", "w_d", "nw_e"],
    "68": ["w_a", "nw_c", "nw_d", "nw_e", "w_d", "w_e", "w_b"],
    "83": ["w_d", "c_252", "c_330", "w_e"],
    "65": ["w_b", "w_c", "w_g", "w_f"],
    "66": ["w_c", "w_e", "w_h", "w_g"],
    "64": ["w_e", "c_330", "c_372", "c_455", "w_k", "w_h"],
    "60": ["w_f", "w_g", "w_i", "w_j"],
    "61": ["w_g", "w_h", "w_k", "w_i"],
    "63": ["w_j", "w_i", "w_k", "w_l", "w_m"],
    "62": ["w_k", "c_455", "c_520", "w_l"],
    "80": ["c_top", "q_top", "q_a", "q_b", "c_172", "c_150"],
    "84": ["c_172", "q_b", "q_d", "c_298", "c_252"],
    "85": ["c_298", "q_d", "q_f", "c_372", "c_330"],
    "52": ["c_372", "q_f", "q_g", "n_a", "s_b", "c_455"],
    "53": ["c_455", "s_b", "s_c", "s_d", "s_e", "s_a", "c_520"],
    "51": ["s_b", "n_a", "n_d", "s_c"],
    "50": ["s_c", "n_d", "n_g", "s_e", "s_d"],
    "45": ["q_top", "e_a", "e_b", "e_c", "q_h", "q_c", "q_b", "q_a"],
    "43": ["q_b", "q_c", "q_e", "q_d"],
    "44": ["q_c", "q_h", "e_d", "e_e", "q_e"],
    "41": ["q_d", "q_e", "q_i", "n_b", "n_a", "q_g", "q_f"],
    "40": ["q_e", "e_e", "e_f", "e_g", "n_b", "q_i"],
    "22": ["n_a", "n_b", "n_c", "n_f", "n_e", "n_d"],
    "20": ["n_b", "e_g", "e_h", "n_c"],
    "24": ["e_g", "n_h", "n_i", "e_h"],
    "21": ["n_c", "e_h", "e_i", "e_j", "n_f"],
    "30": ["n_d", "n_e", "n_f", "e_j", "e_k", "t_a", "n_g"],
    "70": ["t_a", "e_k", "t_b", "t_c"],
}


JUNCTION_PX = 1.5
"""How near an edge a corner of another zone must be to count as on it."""


def design(pixels: np.ndarray) -> np.ndarray:
    """The terms of the quadratic transform at each ``(x, y)``."""
    x, y = pixels[:, 0] / 1000, pixels[:, 1] / 1000
    return np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])


def fit() -> tuple[np.ndarray, list[float]]:
    """The transform's coefficients, and how far (km) it puts each town from its place."""
    pixels = np.array([pixel for pixel, _ in TOWNS.values()], float)
    lonlat = np.array([place for _, place in TOWNS.values()], float)
    coefficients, *_ = np.linalg.lstsq(design(pixels), lonlat, rcond=None)
    error_km = [
        111.2 * math.hypot((fitted[0] - lon) * math.cos(math.radians(lat)), fitted[1] - lat)
        for fitted, (lon, lat) in zip(design(pixels) @ coefficients, lonlat)
    ]
    return coefficients, error_km


def with_junctions(names: list[str]) -> list[str]:
    """Add the corners of other zones that sit on this zone's edges, so that
    neighbouring zones share every vertex and tile without slivers."""
    ring = []
    for a, b in zip(names, names[1:] + names[:1]):
        (ax, ay), (bx, by) = CORNERS[a], CORNERS[b]
        dx, dy = bx - ax, by - ay
        length = math.hypot(dx, dy)
        on_edge = []
        for name, (px, py) in CORNERS.items():
            along = ((px - ax) * dx + (py - ay) * dy) / length**2
            distance = abs((px - ax) * dy - (py - ay) * dx) / length
            if name not in (a, b) and 0 < along < 1 and distance <= JUNCTION_PX:
                on_edge.append((along, name))
        ring += [a, *(name for _, name in sorted(on_edge))]
    return ring


def main() -> None:
    coefficients, error_km = fit()
    print(
        f"control points: {len(error_km)}, median error {np.median(error_km):.0f} km, "
        f"90th percentile {np.percentile(error_km, 90):.0f} km, max {max(error_km):.0f} km"
    )
    features = []
    for zone_id, names in ZONES.items():
        pixels = np.array([CORNERS[name] for name in with_junctions(names)], float)
        ring = [[round(float(lon), 3), round(float(lat), 3)] for lon, lat in design(pixels) @ coefficients]
        features.append(
            {
                "type": "Feature",
                "properties": {"id": zone_id},
                "geometry": {"type": "Polygon", "coordinates": [[*ring, ring[0]]]},
            }
        )
    doc = {
        "type": "FeatureCollection",
        "name": "area_qnh_zones",
        "description": (
            "Approximate Area QNH zones traced by eye from the map in the Bureau of "
            "Meteorology's Area QNH education note "
            "(https://www.bom.gov.au/aviation/data/education/area-qnh.pdf). "
            "Not authoritative; errors of tens of km. The official boundaries are in "
            "Airservices Australia's Planning Chart Australia. Generated by "
            "tools/trace_area_qnh_zones.py."
        ),
        "features": features,
    }
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {len(features)} zones to {OUT}")


if __name__ == "__main__":
    main()
