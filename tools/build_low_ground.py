"""Build the bundled low-ground mask: where real ground lies below 1,000 ft.

The Area QNH accuracy rule applies at low-level points, ground below
1,000 ft above mean sea level. A 0.25 degree model grid only knows the
cell's average height, which hides valleys and coastal plains inside
higher cells. This mask records, on a 0.02 degree grid over the
Australian domain, whether the ground there is below 1,000 ft (sea counts
as low).

Source: AWS Terrain Tiles (Mapzen "Terrarium" format, zoom 7), which
combine SRTM, GMTED2010, ETOPO1 and Geoscience Australia data. Required
attribution: Mapzen; Australia terrain data (c) Commonwealth of Australia
(Geoscience Australia) 2017; Global ETOPO1 terrain data U.S. National
Oceanic and Atmospheric Administration; GMTED2010 and SRTM terrain data
courtesy of the U.S. Geological Survey.

Needs Pillow (not a dependency of the package). Run from the repo root:
    python tools/build_low_ground.py
"""

from __future__ import annotations

import io
import math
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

TILES = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
ZOOM = 7
DOMAIN = (110.0, -45.0, 161.0, -9.0)
STEP = 0.02
LIMIT_M = 1000 * 0.3048
OUT = Path(__file__).resolve().parents[1] / "src" / "areaqnh" / "data" / "low_ground.npz"


def _tile_x(lon: float) -> int:
    return int((lon + 180) / 360 * 2**ZOOM)


def _tile_y(lat: float) -> int:
    r = math.radians(lat)
    return int((1 - math.log(math.tan(r) + 1 / math.cos(r)) / math.pi) / 2 * 2**ZOOM)


def main() -> None:
    west, south, east, north = DOMAIN
    x0, x1 = _tile_x(west), _tile_x(east)
    y0, y1 = _tile_y(north), _tile_y(south)
    mosaic = np.zeros(((y1 - y0 + 1) * 256, (x1 - x0 + 1) * 256), np.float32)
    for x in range(x0, x1 + 1):
        for y in range(y0, y1 + 1):
            with urllib.request.urlopen(TILES.format(z=ZOOM, x=x, y=y), timeout=120) as resp:
                rgb = np.asarray(Image.open(io.BytesIO(resp.read())).convert("RGB")).astype(float)
            elev = rgb[..., 0] * 256 + rgb[..., 1] + rgb[..., 2] / 256 - 32768
            mosaic[(y - y0) * 256 : (y - y0 + 1) * 256, (x - x0) * 256 : (x - x0 + 1) * 256] = elev
    lon = np.round(np.arange(west + STEP / 2, east, STEP), 4)
    lat = np.round(np.arange(south + STEP / 2, north, STEP), 4)
    n = 2**ZOOM * 256
    px = ((lon + 180) / 360 * n).astype(int) - x0 * 256
    r = np.radians(lat)
    py = ((1 - np.log(np.tan(r) + 1 / np.cos(r)) / math.pi) / 2 * n).astype(int) - y0 * 256
    low = mosaic[np.ix_(py, px)] < LIMIT_M
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT,
        lon=lon,
        lat=lat,
        low=np.packbits(low, axis=1),
        ncols=np.int64(lon.size),
    )
    print(f"wrote {OUT} ({low.mean():.1%} of the domain is below 1,000 ft)")


if __name__ == "__main__":
    main()
