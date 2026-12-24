# Area QNH solver

An **Area QNH** is the altimeter setting the Bureau of Meteorology (BoM)
forecasts for each of Australia's aviation forecast areas, every three
hours, for pilots at or below 10,000 ft who have no station QNH within
100 nm. Each value must be a whole hPa, within ±5 hPa of the real QNH at
every point below 1,000 ft in the area for the whole three hours, and
within 5 hPa of the areas next door. When one value can't do that, the
forecaster splits the area, or the three hours, and says where in the
message. This project does that job automatically: from a forecast
pressure field it picks the values and the splits that meet the rules,
writes them as BoM-style messages, shows them on a map, and scores them
against observations.

The rules come from the BoM note
[Area QNH](https://www.bom.gov.au/aviation/data/education/area-qnh.pdf).
[docs/spec.md](docs/spec.md) turns them into the problem the solver
solves and is the reference for every step below.

> A personal project, not a BoM product. The zones are traced by hand from
> a map and the forecasts are open model data: not for navigation.

Part of the forecast for Severe Tropical Cyclone Zelia on the Pilbara
coast (14 Feb 2025, one of the past events that ship with the package):

```
AREA QNH 04/07
AREA 51: 1010
AREA 52: NE OF YWMC/YMTX 1009, REST 1014
AREA 60: NW OF YMOG/3101S11519E/3009S113E 1013, REST 1018
AREA 68: 04/05 WITHIN 20NM OF 2016S11842E 985, BETWEEN 20NM OF 2016S11842E AND 25NM OF 2016S11842E 988, ... REST 1008
AREA 68: 05/07 WITHIN 8NM OF 2026S11846E 981, ... REST 1009
```

Area 52 is split by a straight line through two aerodromes. Area 68 sits
under the cyclone, so it is split into rings round the low's centre, and
into two periods as the low moves.

## Quick start

Needs Python 3.11 or later.

```bash
pip install -e ".[live]"        # with the ECMWF download client; plain "." works offline
areaqnh serve                   # map page at http://127.0.0.1:8000
areaqnh example tc-zelia        # one past event in the terminal (all four with no name)
areaqnh demo                    # made-up scenarios, written to examples/output/
```

For development:

```bash
pip install -e ".[dev]"
pytest -q -m "not slow"         # everything but the 0.1 degree hard cases
ruff check .
```

The Makefile has the same steps in a `.venv`: `make install`, `make test`
(the whole suite), `make lint` and `make serve`. Each one first updates the
`.venv` and compiles the C code again if either has changed, so after a
`git pull` just run `make serve`, or `make install` to only update. Without
`make`, run the `pip install` line again after a pull.

## The rules

| Rule | Value |
| --- | --- |
| Validity | 3 hours; windows start 0100 UTC and every 3 hours after (01/04, 04/07, ...) |
| Accuracy | within **±5 hPa** of QNH at every point below 1,000 ft, inside or on the area's boundary, for the whole window |
| Neighbours | adjoining areas (and adjoining parts of one area) differ by **at most 5 hPa** |
| Splits | an area may be split by place, by time on the hour, or both, only when one value can't meet the accuracy rule |
| Split shapes | a straight line of at most three points (`N OF A/B/C`) through aerodromes, navaids or coordinates, or a circle round a point where a line can't do it (`WITHIN 30NM OF YPPD`), such as round a cyclone; never a curve that follows the isobars |
| Every area | every area gets a forecast for the whole window |

## How it works

1. **Each point** below 1,000 ft accepts the whole-hPa values within 5 hPa
   of both its highest and lowest forecast over the window. The field is
   treated as smooth between grid points and checked four times finer
   than the grid.
2. **Each area** is cut into bands along its isobars. A dynamic programme
   finds the fewest bands, then the least mean error, with neighbouring
   bands at most 5 hPa apart. When one value can't cover the window, it
   also tries every way of splitting the window on the hour.
3. **A score chooses** among the splits that meet the rules: fewer
   periods, bands, line corners and coordinates first, then mean error,
   bias and worst error. The weights are a setting
   (`areaqnh solve --weights 'mae=2,unnamed=0.5'`).
4. **Neighbours:** touching bands in different areas must be within
   5 hPa. When no set of values works, the area at the clash first tries
   splitting off its high ground (where the ±5 hPa rule has no points),
   then is banded 1 hPa more strictly and tried again, and is stepped
   back afterwards to the least strict level that still works. A clash
   that can't be fixed is still issued, but reported as a conflict for a
   forecaster, and `areaqnh solve` exits with status 2.
5. **Straight splits:** each isobar is redrawn as a straight line of up
   to three points, or a circle, with its corners moved onto named
   points where the rules still hold. Every version that keeps every
   point within ±5 hPa is scored, and the best is issued. Where no line
   or circle fits, the area is drawn as strips instead, between parallel
   lines or rings round the low, so that every area gets a forecast. `NIL`
   is left only if even that fails, and no hard case or past event needs
   it (but see [Limitations](#limitations) on margins).

The map and the message describe the same split, give or take the
rounding of a coordinate to the minute.

## The map page

`areaqnh serve` runs a local page: a full-screen map of Australia with the
issued values, forecast isobars, zone outlines and stations.

- **Data:** the live ECMWF forecast for the current window and the next
  two, or one of the past events (link to one with `/?example=tc-zelia`).
  If no forecast source can be reached the page says so; it never swaps
  in other data. The page takes no uploads; solve your own files with
  `areaqnh solve`.
- **Layers:** issued values; the **coloured forecast QNH**, yellow for
  low to green for high, with an opacity slider; the **forecast error**,
  the issued value minus the forecast at every point below 1,000 ft, from
  −5 hPa (blue) to +5 hPa (red), with high ground hatched; isobars; zone
  outlines; stations; aerodromes and navaids. Hover for values.
- **Base map:** land and borders bundled with the package, so they show
  offline, plus optional [OpenFreeMap](https://openfreemap.org) vector
  tiles, which need internet and WebGL.
- **Timeline:** hour by hour through the window, with a play button.
- **Progress:** while it works, the page lists each stage: the forecast
  download (source, MB received, any source that failed), station
  observations, values for each region, split lines and neighbours, and
  the final checks. Every region has a tile and fills in on the map as it
  is solved. All of it is reported by the code as it runs, not estimated,
  and stays under "How this solve went" afterwards. Asking for something
  else, or closing the page, stops the solve under way.
- **Message:** the BoM-style message with a Copy button, each zone's
  values and worst error, and verification against observations.
- **Solver tab:** how the solver reached one zone's forecast, in seven
  steps with Back and Next, drawn on the map: the points the rule holds
  at, whether one value fits, the time splits it tried, the bands, the
  lines and circles it tried (which held, which broke a rule, which
  scored lower), the neighbour step, and the issued line. The tab reads
  a record the solver writes as it goes; nothing the solver computes
  reads it, and the tests check the forecast is the same with it on or
  off.
- **Settings:** a margin (0 to 2 hPa) held back from the ±5 hPa budget
  for forecast error, and an amendment (`AMD`) switch.
- **Phone:** the panels become sheets, switched by a Map, Message and
  Settings bar.

The server listens on 127.0.0.1 unless `--host` says otherwise.
`POST /api/solve` answers with one JSON object, or, for a request that
accepts `application/x-ndjson`, with a line of JSON for each step and the
same object in the last line.

## Options

- **0.1 degree grid:** `--grid 0.1` on `serve` and `fetch-field` uses
  ECMWF's 0.1° open data instead of the 0.25° default. It carries the
  model's own terrain height, can clear clashes the 0.25° grid can't and
  gives shorter messages, but solves several times slower. It appears
  about two hours after the 0.25° files; when no source has it yet, the
  0.25° grid is used and the page says so.
- **Coarse first:** `solve(..., coarse=2)` in Python, or
  `AREAQNH_COARSE=2` in the environment, solves on half as many sample
  points, then checks every band on the full grid and solves again on the
  full grid if any band is out there. On the hard cases it is about 1.3
  times faster on the 0.25° grid and 1.6 times on the 0.1° grid, but it
  can pick a different (still valid) forecast, so it is off by default.
- **Workers:** the solver works on several areas at once, in one thread
  per processor up to 8. `solve(..., workers=1)` or `AREAQNH_WORKERS=1`
  uses one thread. The answer is the same, and any number is safe in
  `areaqnh serve`. More threads aren't always faster: on a 4-processor
  machine the hard cases took about a quarter longer on the 0.25° grid with
  four threads than with one, and about 13% less time on the 0.1° grid.
- **C kernels:** installing compiles two C files (`_native.c` and
  `_fast.c`) on Linux and macOS when there is a C compiler (`cc`, `gcc` or
  `clang`). Without them the solver gives the same forecasts, more slowly.
  After either file changes, `make install` compiles them again, as does
  `python hatch_build.py` run with the Python that runs the solver.
  `AREAQNH_NATIVE=0` leaves them out.
- **Margin:** `--margin 1` solves to ±4 hPa, leaving 1 hPa for forecast
  error.

## Command line

| Command | What it does |
| --- | --- |
| `areaqnh serve` | the map page |
| `areaqnh example [NAME ...]` | solve the past events and print the messages and checks |
| `areaqnh demo` | solve the made-up scenarios into `examples/output/` |
| `areaqnh fetch-field` | download a forecast field (ECMWF, or `--provider open-meteo`) |
| `areaqnh fetch-obs` | add the latest BoM station QNH to a local cache |
| `areaqnh solve` | issue Area QNH for one window from a field file |
| `areaqnh verify` | score a solution against observations |
| `areaqnh check-sources` | try each forecast source and the BoM observations |

A full run from live data:

```bash
areaqnh fetch-field --window 2026-12-22T10:00Z --out field.npz
areaqnh fetch-obs
areaqnh solve --field field.npz --window 2026-12-22T10:00Z --geojson sol.geojson
areaqnh verify --solution sol.geojson --obs ~/.cache/areaqnh/bom-obs.csv
```

`solve` uses the bundled zones and named points unless `--areas` and
`--gazetteer` say otherwise; `--no-points` writes every split as
coordinates and `--amd` issues an amendment. `areaqnh <command> --help`
lists every option. Your own files:

- `field.npz`: `lon` (nx), `lat` (ny), `times` (datetime64, UTC), `qnh`
  (time, lat, lon) in hPa, `elev_ft` (lat, lon).
- `areas.geojson`: one polygon per area with an `id` property.
- `places.csv`: `name,lat,lon`.
- `obs.csv`: `time,lon,lat,elev_ft,qnh` and an optional `station`.

## Data

**Forecast:** ECMWF IFS open data (CC BY 4.0, © ECMWF), from ECMWF's own
server, then its copies on Google Cloud, Amazon and Azure. Only `msl`,
`sp` and `2t` are fetched, by byte range, over the Australian domain
(110–161°E, 9–45°S). The run used is the newest that is at least 8 hours
old (10 for the 0.1° grid) and started before the window, falling back
up to three runs. The 3-hourly steps are interpolated to hourly values,
which can't show a wiggle between steps; a margin of 0.5–1 hPa covers
that. On the 0.25° grid the terrain height is worked out from the
pressures by inverting ECMWF's reduction to sea level. Downloads are
cached in `~/.cache/areaqnh`. `--mirror` forces one source, and
`--provider open-meteo` uses Open-Meteo's ECMWF data instead. BoM's own
model output isn't openly published.

**Observations:** BoM station QNH from its anonymous FTP service
(© Commonwealth of Australia), whose terms allow personal,
non-commercial use. Observations are kept only on your machine
(`~/.cache/areaqnh/bom-obs.csv`), never committed or published. Each
file holds only the latest observation, so fetch every 10 minutes or so
during a window to build up a set.

**Zones:** the 31 Area QNH zones (20–88), traced by eye from the map in
the BoM note (`tools/trace_area_qnh_zones.py`). 71 towns on that map
georeference it, with a median fit error of 6 km and a worst of 21 km.
The official boundaries are in Airservices Australia's Planning Chart
Australia, which isn't open data.

**Named points:** 1,998 Australian aerodromes (ICAO codes such as YSMI)
and navaids from [OurAirports](https://ourairports.com/data/) (public
domain). Airservices' own location codes and waypoints (such as MARR or
MIKIS in the BoM examples) aren't openly licensed, so they aren't
included.

**Low ground:** a 0.02° mask of ground below 1,000 ft, built from the
[AWS Terrain Tiles](https://registry.opendata.aws/terrain-tiles/)
(Mapzen; Australia terrain data © Commonwealth of Australia (Geoscience
Australia) 2017; ETOPO1 (NOAA); GMTED2010 and SRTM (USGS)), so a valley
inside a high model cell still counts. An area with no low ground at
all, such as area 66 on the Murchison plateau, still gets a value, with
a warning.

**Base map:** [Natural Earth](https://www.naturalearthdata.com) (public
domain). Map tiles: OpenFreeMap (OpenStreetMap data), drawn by
[MapLibre GL JS](https://maplibre.org) through
[maplibre-gl-leaflet](https://github.com/maplibre/maplibre-gl-leaflet).

The scripts in `tools/` rebuild every bundled data file.

## Past events

Real ECMWF forecasts of hard weather, bundled so they run offline
(`areaqnh example`, or **Past events** on the page). Each uses the run a
forecaster would have had, about 10 hours old, and is checked against the
next run (6 hours later) at aerodromes below 1,000 ft, standing in for
observations, which aren't openly archived.

| Name | Event | Windows (UTC) | What makes it hard |
| --- | --- | --- | --- |
| `tc-zelia` | Severe Tropical Cyclone Zelia on the Pilbara coast, 14 Feb 2025 | 04/07, 07/10 | A low near 976 hPa on the coast: 30 hPa across Area 68, points moving almost 10 hPa in 3 hours |
| `tc-alfred` | Tropical Cyclone Alfred off south-east Queensland, 7 Mar 2025 | 04/07, 07/10 | A 994 hPa low just off the coast: many bands in Areas 40, 20 and 24 |
| `ecl-july-2025` | East coast low off New South Wales, 1 Jul 2025 | 10/13, 13/16 | A 985 hPa low just offshore: 5 or more bands in Areas 20 and 21 |
| `troughs-dec-2025` | Three troughs at once, 20 Dec 2025 | 04/07, 07/10 | Shallow troughs, so most zones keep one value |

`areaqnh demo` adds three made-up fields: a cold front (`front`), an east
coast low deepening more than 10 hPa in 3 hours (`deepening-low`), and a
slack pattern (`calm`). Open them on the page with `/?example=front`.

## Tests

Every change to the solver runs against a fixed set of the hardest
windows in `tests/hardcases/`: the four past events, both on ECMWF's own
grid fields and as the web page shows them over every zone; five days from
October to December 2026 (the tightest gradients over the Bight, Bass
Strait and the east coast, the hottest afternoon, and Area 66's clash
with its neighbours), each on both grids; and two made-up fields that
once exposed bugs.

Each window is solved, then checked by a separate checker
(`tests/hardcases/rules.py`) on its own sample points, packed along every
band edge: ±5 hPa at every point below 1,000 ft, the neighbour rule, a
value for every zone over the whole window, and a message clause for
every part of every band. A test fails if any zone is left without a
forecast. Band counts, message length and conflicts are kept in
`tests/hardcases/baselines.json`, and a change that grows them by more
than 25%, or adds a conflict, fails. The table of changes is printed
after the tests and in GitHub's job summary.

```bash
pytest -q -m "not slow"                            # everything but the 0.1 degree cases
pytest -q -m slow                                  # the 0.1 degree cases (a few minutes)
python tests/hardcases/run.py                      # the table for every case
python tests/hardcases/run.py --update-baselines   # after an intended change
```

GitHub runs the tests, the 0.1° cases (one job per case) and `ruff check`
on every pull request and push to `main`.

## Limitations

- Bands start from the isobars of the mid-period field before they are
  redrawn as lines or circles. That matches the BoM examples but isn't
  the only legal split.
- The high-ground box is written with up to four points snapped within
  25 km of its drawn corners, so its text can differ a little from the
  map.
- A band in several separate parts gets one clause per part, so messages
  grow when isobars cross an area more than once.
- With a margin held back, the hardest windows can still leave an area
  with no forecast (`NIL`, reported as a conflict): area 68 in `tc-zelia`
  at a margin of 1 hPa, and a few more areas at 2 hPa.
- Zone boundaries are traced, not official, with errors of tens of km.
- The live feeds are tested against sample files, not live downloads.

## Licence

The code is licensed under the [Apache License 2.0](LICENSE); see also
[NOTICE](NOTICE). The bundled data and third-party files keep their own
terms (see [Data](#data) and the licence files in `src/areaqnh/static/`).
