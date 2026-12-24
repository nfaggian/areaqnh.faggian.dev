"""Build the bundled low-ground mask: where real ground lies below 1,000 ft.

The Area QNH accuracy rule applies at low-level points, ground below
1,000 ft above mean sea level. A 0.25 degree model grid only knows the
cell's average height, which hides valleys and coastal plains inside
higher cells. This mask records, on a 0.02 degree grid over the
Australian domain, whether the ground there is below 1,000 ft (sea counts
as low).

Source: AWS Terrain Tiles (Mapzen "Terrarium" format, zoom 7), which
combine SRTM, GMTED2010, ETOPO1 and Geoscience Australia data. Required
attribution: Mapzen; Australia terrain data © Commonwealth of Australia
(Geoscience Australia) 2017; Global ETOPO1 terrain data U.S. National
Oceanic and Atmospheric Administration; GMTED2010 and SRTM terrain data
courtesy of the U.S. Geological Survey.

Needs Pillow (not a dependency of the package). Run from the repo root:
    python tools/build_low_ground.py
"""

from __future__ import annotations

import io
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from areaqnh.zones import DOMAIN  # noqa: E402

TILES = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
ZOOM = 7
TILE_PX = 256
STEP_DEG = 0.02
LIMIT_M = 1000 * 0.3048
OUT = ROOT / "src" / "areaqnh" / "data" / "low_ground.npz"


def _pixel_columns(lon) -> np.ndarray:
    """Columns of the whole Web Mercator world image at ``ZOOM``."""
    return ((np.asarray(lon) + 180) / 360 * 2**ZOOM * TILE_PX).astype(int)


def _pixel_rows(lat) -> np.ndarray:
    phi = np.radians(lat)
    return ((1 - np.log(np.tan(phi) + 1 / np.cos(phi)) / np.pi) / 2 * 2**ZOOM * TILE_PX).astype(int)


def _tile_heights(x: int, y: int) -> np.ndarray:
    """One tile's heights in metres, from the Terrarium encoding."""
    with urllib.request.urlopen(TILES.format(z=ZOOM, x=x, y=y), timeout=120) as response:
        rgb = np.asarray(Image.open(io.BytesIO(response.read())).convert("RGB")).astype(float)
    return rgb[..., 0] * 256 + rgb[..., 1] + rgb[..., 2] / 256 - 32768


def main() -> None:
    west, south, east, north = DOMAIN
    lon = np.round(np.arange(west + STEP_DEG / 2, east, STEP_DEG), 4)
    lat = np.round(np.arange(south + STEP_DEG / 2, north, STEP_DEG), 4)
    columns, rows = _pixel_columns(lon), _pixel_rows(lat)
    low = np.zeros((lat.size, lon.size), bool)
    for y in np.unique(rows // TILE_PX):
        for x in np.unique(columns // TILE_PX):
            in_tile = np.ix_(rows // TILE_PX == y, columns // TILE_PX == x)
            nearest = np.ix_(rows[rows // TILE_PX == y] % TILE_PX, columns[columns // TILE_PX == x] % TILE_PX)
            low[in_tile] = _tile_heights(x, y)[nearest] < LIMIT_M
    np.savez_compressed(OUT, lon=lon, lat=lat, low=np.packbits(low, axis=1), ncols=np.int64(lon.size))
    print(f"wrote {OUT} ({low.mean():.1%} of the domain is below 1,000 ft)")


if __name__ == "__main__":
    main()
