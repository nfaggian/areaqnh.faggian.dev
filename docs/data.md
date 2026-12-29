# Data and where it comes from

The scripts in `tools/` build the bundled data files.

## Forecasts

ECMWF IFS open data, © ECMWF, under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), changed here:
cropped to Australia, converted to QNH and rounded.

It is fetched from ECMWF's own server, or from its copies on Google Cloud,
Amazon and Azure (`--mirror` picks one). Only the pressure and temperature
fields needed are downloaded (and the terrain height on the 0.1 degree
grid), then cropped to 110–161°E and 9–45°S. The run used is the newest
that started by the start of the window and is at least 8 hours old (10 on
the 0.1 degree grid), or the one before it when that isn't out yet. A run
already downloaded for the window is used again. `fetch-field` does so even
when a newer one is out; delete it to fetch afresh. Steps three hours apart
are interpolated to hourly values, which can't show a wiggle between them.
Downloads are kept in `~/.cache/areaqnh`. `--provider open-meteo` uses
[Open-Meteo](https://open-meteo.com)'s copy instead (CC BY 4.0). That one is
also kept and used again for the same window, and `fetch-field` says when it
was fetched.

### The page's downloads

While `areaqnh serve` runs, it keeps the newest run saved for the current
window and the next two, in `~/.cache/areaqnh/live`. It looks when it starts
and every ten minutes after that, and downloads nothing when it has the
newest already. On the 0.25 degree grid a window is about 4 MB, and a server
left running for a day fetches about 80 MB. The 0.1 degree grid takes
several times more.

It deletes files from that folder, and only that one: runs that a newer one
has replaced and windows that are over, once they are an hour old. When a
solve uses a saved run and a newer one is due, the page says so.

The past events and the hard cases in `tests/hardcases/data/` are ECMWF
runs saved in this repository, under the same licence.

## Observations

Station QNH from the BoM's anonymous FTP service, © Commonwealth of
Australia. Its terms allow personal, non-commercial use, so observations
are kept on the machine that fetched them (`~/.cache/areaqnh/bom-obs.csv`)
and none are in this repository. Each file holds only the latest
observation: fetch every 10 minutes or so during a window to build up a set.

## Zones

The 31 zones (20 to 88) were traced by eye from the map in the BoM's note
[Area QNH](https://www.bom.gov.au/aviation/data/education/area-qnh.pdf)
(`tools/trace_area_qnh_zones.py`). The map was placed by 71 towns on it,
with a median error of 6 km and a worst of 21 km. The official boundaries
are in Airservices Australia's Planning Chart Australia, which isn't open
data.

## Named points

1,998 Australian aerodromes (those with a four-letter Y code) and navaids
from [OurAirports](https://ourairports.com/data/), in the public domain.
Airservices' own location codes and waypoints, such as MARR in the BoM's
examples, aren't openly licensed and aren't included.

## Ground below 1,000 ft

A 0.02 degree mask built from the
[AWS Terrain Tiles](https://registry.opendata.aws/terrain-tiles/): Mapzen;
Australia terrain data © Commonwealth of Australia (Geoscience Australia)
2017; ETOPO1, U.S. National Oceanic and Atmospheric Administration;
GMTED2010 and SRTM, courtesy of the U.S. Geological Survey. It lets a
valley inside a high model cell count. It is used for live data, the past
events and the hard cases, though not for the made-up fields.

## Map

Land and borders are from
[Natural Earth](https://www.naturalearthdata.com), in the public domain,
clipped to the region and simplified. Tiles are from
[OpenFreeMap](https://openfreemap.org), with © OpenStreetMap contributors'
data, and are fetched by the browser. [Leaflet](https://leafletjs.com),
[MapLibre GL JS](https://maplibre.org) and
[maplibre-gl-leaflet](https://github.com/maplibre/maplibre-gl-leaflet) draw
them.

## Past events

Each is solved from the run a forecaster would have had, about 10 hours
old. It is checked against the next run, 6 hours later, at aerodromes below
1,000 ft. That stands in for observations, which aren't openly archived.

| Name | Event | Windows (UTC) | What makes it hard |
| --- | --- | --- | --- |
| `tc-zelia` | Severe Tropical Cyclone Zelia, Pilbara coast, 14 Feb 2025 | 04/07, 07/10 | a low near 976 hPa on the coast, 30 hPa across area 68 |
| `tc-alfred` | Tropical Cyclone Alfred off south-east Queensland, 7 Mar 2025 | 04/07, 07/10 | a 994 hPa low just off the coast |
| `ecl-july-2025` | East coast low off New South Wales, 1 Jul 2025 | 10/13, 13/16 | a 985 hPa low just offshore |
| `troughs-dec-2025` | Three troughs at once, 20 Dec 2025 | 04/07, 07/10 | shallow troughs, so most zones keep one value |

`areaqnh demo` solves three made-up fields: a cold front (`front`), a low
that deepens more than 10 hPa in three hours (`deepening-low`), and a slack
pattern (`calm`).
