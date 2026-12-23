# areaqnh.faggian.dev

A solver for **Area QNH** forecasts, the whole-hPa altimeter settings the
Bureau of Meteorology issues for each aviation forecast area every three
hours. Given a forecast pressure field and the area polygons, it picks the
values (and any subdivisions) that meet the BoM accuracy rules, writes them
as BoM-style messages, and scores issued forecasts against observations.

Rules come from the BoM note
[Area QNH](https://www.bom.gov.au/aviation/data/education/area-qnh.pdf);
[docs/spec.md](docs/spec.md) turns them into the optimisation problem.

## The rules in brief

- Valid for 3 hours, windows starting 0100 UTC and every 3 hours after.
- Within **±5 hPa** of actual QNH at every point below 1,000 ft, inside or
  on the boundary of the area, for the whole window.
- Adjoining areas differ by **at most 5 hPa**.
- Split the area (by coordinates or PCA locations) or the window when one
  value can't meet the ±5 hPa rule.

## How it solves

1. **Per point:** over the period, each low-level grid point accepts the
   whole-hPa values within 5 hPa of both its highest and lowest forecast.
2. **Per area:** points are ordered by mid-period QNH and cut into isobar
   bands. A dynamic programme finds the fewest bands, then the least mean
   absolute error, with neighbouring bands at most 5 hPa apart. It is
   exact for this banding (a test checks the same search against brute
   force on small cases).
3. **Choosing among valid splits:** time splits on whole hours (01/02 +
   02/04, ...), each band's value and the shape of each split line are
   picked by a score: fewer periods, bands, line corners and coordinates,
   fewer split-up bands, then mean error, bias and worst error. Every
   candidate meets both rules. The weights are a setting:
   `areaqnh solve --weights 'mae=2,unnamed=0.5'` (see `docs/spec.md`).
4. **Neighbours:** touching bands across areas become difference
   constraints `|a - b| <= 5`; interval propagation finds a joint
   assignment. When none exists, the area at the clash is re-banded 1 hPa
   more strictly (narrower bands accept more values) and it tries again,
   up to 4 hPa stricter (less with a margin); once it works, each area is
   stepped back to the least strict level that still works. Before
   banding more strictly it tries splitting off an area's high ground,
   where the ±5 hPa rule has no points (see `docs/spec.md`). If nothing
   works, the values are still issued and the clash is reported as a
   conflict for a forecaster (`areaqnh solve` exits with status 2).
5. **Straight splits:** every split is a straight line of at most three
   points (`N OF A/B/C`) between named points (aerodromes, navaids) or
   coordinates, or a circle round a point where a line can't do it, such
   as round a cyclone (`WITHIN 30NM OF YPPD`). A split never bends to
   follow the isobars and is never a polygon; the map and the message
   show the same lines. If no straight split holds, the area is banded
   more strictly and drawn again; if it still only fits a curved split,
   it is drawn as strips instead: between parallel straight lines, or
   between circles round the low (with lines beyond them where the
   circles stop fitting), as many strips as the ±5 hPa rule needs. So
   every area gets a forecast; `NIL` is left only for an area where even
   that fails, which is then flagged for a forecaster. No hard case
   needs it.

The full rules and steps are in [docs/spec.md](docs/spec.md).

## Solving options

Neither changes the rules the answer meets.

- **Coarse first:** `solve(..., coarse=2)` or `AREAQNH_COARSE=2` solves
  on half as many sample points, checks every band on the full grid, and
  solves again on the full grid if any band is out there. About 1.7 times
  faster on the hard cases, but it can pick a different (still valid)
  forecast, so it is off by default.
- **Workers:** `solve(..., workers=4)` or `AREAQNH_WORKERS=4` bands and
  draws the areas in forked processes; the answer is the same. Leave it
  at 1 in a threaded server, such as `areaqnh serve`.

## Quick start

```bash
pip install -e ".[dev]"
pytest -q -m "not slow"         # everything but the 0.1 degree hard cases
ruff check .                    # lint
areaqnh serve                   # web page at http://127.0.0.1:8000
areaqnh demo                    # synthetic scenarios -> examples/output/
areaqnh example                 # real past events: cyclones, east coast low, troughs
```

## Web page

`areaqnh serve` (or `make serve`) runs a local page at
http://127.0.0.1:8000, styled like faggian.dev/blog: a full-screen map of
Australia with floating panels.

- **Top bar:** data source, the real ECMWF forecast or past events, a
  status pill and a light/dark switch. If no ECMWF source can be reached
  the page says so; it never swaps in other data. **Past events** opens a
  picker of real past forecasts (see [Past events](#past-events)); the
  title bar marks them as an example, not the live forecast. Link
  straight to one with `/?example=tc-zelia`. The made-up examples are for
  testing only: open `/?example=front` (or `calm`, `deepening-low`). The
  page takes no uploads; solve your own files with `areaqnh solve`.
- **Map:** the issued values shaded by QNH (lighter is lower), forecast
  isobars every 2 hPa for the hour shown, zone outlines, stations within
  or outside ±5 hPa, and optional aerodromes and navaids. Hover for
  details; click a zone for its values.
- **Forecast QNH layer:** the forecast QNH for the hour shown, coloured
  yellow (low) to green (high), with an opacity slider.
- **Forecast error layer:** the issued Area QNH minus the forecast QNH at
  every grid point below 1,000 ft, for the hour on the timeline, blue
  (issued below the forecast) through grey to red (above), −5 to +5 hPa.
  Ground above 1,000 ft is hatched, since the ±5 hPa rule doesn't apply
  there. Hover for the value.
- **Base map:** land, country borders and state borders from
  [Natural Earth](https://www.naturalearthdata.com) (public domain),
  bundled in `static/basemap.json` by `tools/build_basemap.py`, so they
  show with no internet. Map tiles are a separate switch.
- **Timeline:** the current 3-hour window and the next ones, hour by hour,
  with a play button.
- **Left panel:** the past-event picker or, for the live forecast, a
  button to fetch the latest BoM observations; the margin (0 to 2 hPa)
  and amendment switch; layer and base map switches.
- **Right panel:** the BoM-style message (with a Copy button), every
  zone's values and worst error, and verification against observations.
- **Solver tab:** how the solver reached one zone's forecast for the
  window, step by step (see [Solver view](#solver-view)).
- **Phone:** the panels become sheets, switched by a Map, Message and
  Settings bar.

The server listens on 127.0.0.1 unless `--host` says otherwise. Map tiles are
[OpenFreeMap](https://openfreemap.org)'s vector tiles (OpenStreetMap data,
free, no API key or sign-up), with its Dark and Positron styles to match
the page's dark and light modes and the place-name labels taken out. They
are drawn by [MapLibre GL JS](https://maplibre.org) (BSD-3-Clause) through
[maplibre-gl-leaflet](https://github.com/maplibre/maplibre-gl-leaflet)
(ISC), both bundled in `static/` and loaded only while tiles are on. Tiles
need internet and WebGL; when they can't load, the Map tiles switch says
so and the bundled base map stays. (CARTO's raster tiles, used before,
began asking for an API key in 2026.)

## Solver view

The **Solver** tab in the right panel shows how the solver reached one
zone's forecast for the window on screen, in seven steps with Back and
Next. Pick the zone in the tab, or click it on the map while the tab is
open; the map draws each step.

1. **Points:** the sample points below 1,000 ft the rule holds at,
   coloured by forecast QNH, with the highest and lowest marked.
2. **One value?** The values every point accepts (within ±5 of its
   highest and lowest forecast over the window) and whether one value
   covers the whole area, or how many hPa it falls short.
3. **Time:** every way of splitting the window on the hour, the bands
   each needs and its score; the winner is ticked.
4. **Bands:** each issued band's value, the values its points accept, its
   forecast range and worst error.
5. **Lines:** the isobar the split started from (dashed), the straight
   lines and circles tried, which held, which broke a rule and which
   scored higher, and the one issued.
6. **Neighbours:** every touching band in another area and how far apart
   the values are, and what the neighbour rule made the solver change
   (banding more strictly, splitting off high ground, strips).
7. **Issued:** the message line and the rule checks.

The view reads a record the solver writes as it goes
(`src/areaqnh/trace.py`, laid out by `src/areaqnh/explain.py`). Nothing
the solver computes reads the record, and the hard-case tests solve every
window with it on and off and check the forecasts are identical.

## Zones and named points

**Zones:** the 31 Area QNH zones (20–88) in
`src/areaqnh/data/area_qnh_zones.geojson`, traced by eye from the map in
the BoM's Area QNH guide by `tools/trace_area_qnh_zones.py`. 71 towns on
that map georeference it (median fit error 6 km, worst 21 km), and
neighbouring zones share corners so they tile with no gaps. They are
approximate, with errors of tens of km; the official boundaries are in
Airservices Australia's Planning Chart Australia, which isn't published
as open data.

**Named points:** BoM messages draw split lines through "coordinates or
PCA locations". `src/areaqnh/data/au_points.csv` holds 1,998 Australian
aerodromes (ICAO codes such as YSMI) and navaids from
[OurAirports](https://ourairports.com/data/) (public domain), built by
`tools/build_points.py`.

**Named split lines:** each split line is drawn as a straight line of at
most three points, and each corner is moved onto the nearest named point
within 75 km, 50, 30 or 15 km, or left as a coordinate. The zone is then
cut along each version and every low-level point is checked again; every
version that keeps each band within ±5 hPa and neighbouring bands within
5 hPa is scored, and the lowest score is issued (a named point usually
wins over a coordinate). Strip lines take named points within 15 or
30 km, and circle centres within 15 km, where the rules still hold. So the map and the
message show the same line, give or take the rounding of a coordinate to
the minute. Airservices' own geographic location codes and waypoints
(such as MARR or MIKIS in the BoM examples) come from the AIP, which is
copyright Airservices with no open licence, so they aren't included.

**Low ground:** the ±5 hPa rule applies at ground below 1,000 ft, and a
0.25 degree model cell only knows its average height. For live data, each
grid node is tested against `src/areaqnh/data/low_ground.npz`, a 0.02
degree mask of ground below 1,000 ft built by `tools/build_low_ground.py`
from the [AWS Terrain Tiles](https://registry.opendata.aws/terrain-tiles/)
(Mapzen). Attribution: Australia terrain data © Commonwealth of Australia
(Geoscience Australia) 2017; ETOPO1 (NOAA); GMTED2010 and SRTM (U.S.
Geological Survey). An area with no low ground at all, such as area 66 on
the Murchison plateau, still gets a value, with a warning that the
accuracy rule has no points to hold at there.

## Live data

**Forecast: ECMWF IFS 0.25° open data** (CC BY 4.0, © ECMWF), downloaded
directly from ECMWF with the `ecmwf-opendata` client (the `live` extra:
`pip install -e ".[live]"`). Only `msl`, `sp` and `2t` are fetched (by
byte range), cropped to the areas inside the Australian domain
(110–161°E, 9–45°S). BoM doesn't publish its own
forecast pressure field openly: ACCESS model output is for paid
Registered Users.

- **Run choice:** the newest run that is at least 8 hours old and started
  before the window. If it isn't published yet, up to three older runs are
  tried.
- **3-hourly steps:** the steps around the window (e.g. +6, +9, +12 h for
  a 07/10 window from the 00Z run) are interpolated linearly to hourly
  values. The ±5 hPa check then runs on every hour from the window's
  start to its end. Linear interpolation can't show a sub-3-hour wiggle
  between steps; a margin of 0.5–1 hPa covers that.
- **QNH:** computed from the model's surface pressure and terrain height
  with the ICAO standard atmosphere. The 0.25° open data has no orography, so the
  terrain height is recovered from surface pressure, MSLP and 2 m
  temperature by inverting ECMWF's reduction to mean sea level.
- **Sources and fallback:** ECMWF's own server first, then the copies
  ECMWF keeps on Google Cloud, Amazon and Azure. A source that can't be
  reached, is throttled or errors is skipped for the next one; a run not
  published yet falls back to the previous run on the same source. A
  download is cached in `~/.cache/areaqnh`, so the same window needs no
  network the second time. The page says which run and source it used.
  `--mirror ecmwf|google|aws|azure` forces one source.
- **0.1° grid:** `--grid 0.1` (on `fetch-field` and `serve`) uses ECMWF's
  0.1° open data, open since October 2026 and interpolated from the same
  9 km model. Those files carry the model's own orography (`z` at step
  0), so the terrain height is read rather than inferred. They appear about
  two hours after the 0.25° files, so the run must be at least 10 hours
  old; when no source has them, the 0.25° grid is used and the page says
  so. A 0.1° step is about 6 MB of global fields (only Australia is kept).
- **Checking the sources:** `areaqnh check-sources` tries a small
  download from each forecast source and the BoM observations and
  prints which answered and how fast.

**Observations: BoM station QNH** from the anonymous FTP service
(`ftp://ftp.bom.gov.au/anon/gen/fwo/IDx60920.xml`, one file per state,
updated every 10 minutes; Bureau of Meteorology, © Commonwealth of
Australia). The anonymous FTP terms allow personal, non-commercial use and
no supplying to others, so observations are cached only on your machine
(`~/.cache/areaqnh/bom-obs.csv`) and never committed or published. The
files hold the latest observation only, so fetch every 10 minutes or so
during a window to build up a verification set.

```bash
areaqnh fetch-field --areas areas.geojson --window 2026-12-22T10:00Z --out field.npz
areaqnh fetch-obs            # all states; one that fails doesn't stop the rest
areaqnh solve --field field.npz --areas areas.geojson --window 2026-12-22T10:00Z --geojson sol.geojson
areaqnh verify --solution sol.geojson --obs ~/.cache/areaqnh/bom-obs.csv
```

`fetch-field --provider open-meteo` uses Open-Meteo's ECMWF IFS 9 km hourly
data instead (CC BY 4.0, free for non-commercial use, 10,000 calls a day).

Scraping bom.gov.au pages, including the station JSON and the issued Area
QNH page, is ruled out by BoM's copyright terms and robots.txt, so the
issued product isn't pulled for comparison.

Solve your own field:

```bash
areaqnh solve --field field.npz --areas areas.geojson \
  --window 2026-12-22T01:00Z --geojson solution.geojson \
  [--gazetteer places.csv] [--no-points] [--margin 1] [--amd]
areaqnh verify --solution solution.geojson --obs obs.csv
```

`--areas` defaults to the bundled zones and `--gazetteer` to the bundled
aerodromes and navaids; `--no-points` writes every split line as
coordinates. `areaqnh <command> --help` lists every option.

- `field.npz`: `lon` (nx), `lat` (ny), `times` (datetime64, UTC),
  `qnh` (time, lat, lon) in hPa, `elev_ft` (lat, lon).
- `areas.geojson`: one polygon per area with an `id` property.
- `places.csv`: `name,lat,lon` (ICAO codes, PCA waypoints).
- `obs.csv`: `time,lon,lat,elev_ft,qnh` and optional `station`.
- `--margin` holds back part of the ±5 hPa budget for forecast error.

## Past events

Real ECMWF IFS forecasts of hard weather, saved with the package so they
run offline: `areaqnh example` (or one name, e.g. `areaqnh example
tc-zelia`), or **Past events** on the page.

| Name | Event | Windows (UTC) | What it tests |
| --- | --- | --- | --- |
| `tc-zelia` | Severe Tropical Cyclone Zelia crosses the Pilbara coast, 14 Feb 2025 | 04/07, 07/10 | A compact low near 976 hPa on the coast: 30 hPa across Area 68, points falling or rising almost 10 hPa in 3 hours |
| `tc-alfred` | Tropical Cyclone Alfred off south-east Queensland, 7 Mar 2025 | 04/07, 07/10 | A 994 hPa low just off the coastal zones: many bands in Areas 40, 20 and 24 |
| `ecl-july-2025` | East coast low off New South Wales, 1 Jul 2025 | 10/13, 13/16 | A 985 hPa low just offshore: 5 to 6 bands in Areas 20 and 21, little room left for forecast error |
| `troughs-dec-2025` | Three troughs at once, 20 Dec 2025 | 04/07, 07/10 | West coast trough, a trough from a low in the Bight, and an inland trough: shallow, so most zones keep one value |

How each one is built (`tools/build_examples.py`, which downloads them
again from ECMWF's copy on Google Cloud, no account needed):

- **Forecast:** the run a forecaster would have had, about 10 hours old
  at the start of the first window (for example the 18Z run for windows
  from 04Z), with `msl`, `sp` and `2t` turned into QNH as for live data.
- **Check:** the next run (6 hours later) sampled at aerodromes below
  1,000 ft stands in for station observations, which aren't openly
  archived. It measures how the issued values hold up against a newer
  forecast, so misses there are forecast change, not solver error.
- **Storage:** QNH to 0.01 hPa and terrain to the nearest foot, about
  350 kB per event. ECMWF open data is CC BY 4.0, © ECMWF.

## Made-up examples

`areaqnh demo` runs three made-up pressure fields over the real zones:
a cold front with a high and a heat low (`front`), an east coast low
deepening more than 10 hPa in 3 hours (`deepening-low`, which splits Area
24 in time), and a slack pattern (`calm`). The front example also shows
the neighbour rule at work: Area 63 can only take 1015 on its own, which
clashes with Areas 60 and 61, so the solver re-bands 63 more finely until
every touching pair is within 5 hPa.

Verification uses made-up stations: the forecast plus a smooth forecast
error and noise. The solver is exact against the *forecast*; misses come
from forecast error, which is what `--margin` is for.

## Hard-case test set

Every change to the solver is tested against a fixed set of the hardest
windows (`tests/hardcases/`), on both grids where the data exists:

| Case | Grids | Why it's hard |
| --- | --- | --- |
| `tc-zelia`, `tc-alfred`, `ecl-july-2025`, `troughs-dec-2025` | 0.25 | The four past events above (cyclones, east coast low, troughs) |
| `today-22dec` | 0.25, 0.1 | 22 Dec 2026 00Z run, 07Z and 10Z windows: Area 66's low corner clashing with its neighbours |
| `bight-heat-low-21dec` | 0.25, 0.1 | Tightest gradient over the Bight in Oct-Dec 2026 and a 999 hPa inland heat low |
| `bass-strait-6dec` | 0.25, 0.1 | Tightest gradient over Bass Strait in Oct-Dec 2026 |
| `east-coast-18dec` | 0.25, 0.1 | Tightest coastal gradient off NSW and Queensland in Oct-Dec 2026 |
| `hot-day-22nov` | 0.25, 0.1 | Hottest afternoon of Oct-Dec 2026 (47°C): terrain worked out from the pressures |
| `synthetic-deepening-low`, `synthetic-front` | 0.25 | The made-up fields that exposed the between-grid-point and multi-piece band bugs |

ECMWF's 0.1 degree open data starts on 21 October 2026, so the older
events are 0.25 only. The raw `msl`, `sp`, `2t` (and `z` at 0.1) are saved
in `tests/hardcases/data/` (7.6 MB, checked against `SHA256SUMS`) and
rebuilt by `tools/build_hard_cases.py`.

Each window is solved with the page's settings (over the zones the case
is about and their neighbours), then checked against every rule by a
separate checker (`tests/hardcases/rules.py`) on its own sample points,
offset from the solver's and packed along every band boundary: ±5 hPa at
every point below 1,000 ft, the neighbour rule, a value for every zone
over the whole window, and a message clause for every piece of every
band. A test also fails if any zone is left without a forecast (`NIL`, a
gap in time, or a split that would follow the isobars). Split shapes
(closed splits only where needed) are reported, not enforced. Band
counts, message length, conflicts and the bands in the zones each case
watches are kept in `tests/hardcases/baselines.json`; a change that grows
bands or message length by more than 25%, or adds a conflict, fails, and
the table of changes is printed after the tests and in GitHub's job
summary. The tests also solve every window with the solver view's record
on and check the forecast is the same.

```bash
pytest -q -m "not slow"              # everything but the 0.1 degree cases
pytest -q -m slow                    # the 0.1 degree cases (a few minutes)
python tests/hardcases/run.py        # the table for every case
python tests/hardcases/run.py --update-baselines   # after an intended change
```

GitHub runs both on every pull request and push to `main`, the 0.1 degree
cases in a job of their own per case, along with `ruff check`.

## Limitations and next steps

- Bands start from the isobars of the mid-period field and are then
  redrawn as straight lines or circles. That matches the BoM examples
  but isn't the only legal split.
- The high-ground box (see `docs/spec.md`) is written with up to four
  points snapped within 25 km of its drawn corners, so its text can
  differ a little from the map.
- A band in several separate parts gets one clause per part, so messages
  grow when isobars cross an area more than once.
- Zone boundaries are traced, not official, and Airservices' own location
  codes and waypoints aren't included (see above).
- The live feeds couldn't be reached from the environment this was built
  in, so they are tested against sample files, not live downloads.
