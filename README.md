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
   bands. A dynamic programme finds the fewest bands, then the smallest
   worst-case error, with neighbouring bands at most 5 hPa apart. It is
   exact for this banding (tests check it against brute force).
3. **Time splits:** only when no banding of the full window works, the
   window is split on whole hours (01/02 + 02/04, ...), fewest periods
   first.
4. **Neighbours:** touching bands across areas become difference
   constraints `|a - b| <= 5`; interval propagation finds a joint
   assignment or reports the conflict instead of issuing a bad forecast.
5. **Messages:** band boundaries are contours, simplified and written as
   coordinates (`2730S13115E`) or snapped to names from a gazetteer CSV.

## Quick start

```bash
pip install -e ".[dev]"
pytest -q
areaqnh serve                   # web page at http://127.0.0.1:8000
areaqnh demo                    # synthetic scenarios -> examples/output/
```

## Web page

`areaqnh serve` runs a local page styled like faggian.dev/blog. Pick a
synthetic scenario, the live forecast, or your own files, and it shows:

- the bands on a map, shaded by value (lighter is lower QNH), with forecast
  isobars and stations marked within or outside ±5 hPa
- the BoM-style message, ready to copy
- every piece with its worst error against the forecast
- verification against observations: hit rate, bias, MAE, worst error,
  by area, and each miss

The server listens on 127.0.0.1 only. Map tiles come from CARTO and
OpenStreetMap, so the base map needs internet; everything else is local.

## Live data

**Forecast: ECMWF IFS 0.25° open data** (CC BY 4.0, © ECMWF), downloaded
directly from ECMWF with the `ecmwf-opendata` client. Only `msl`, `sp` and
`2t` are fetched (by byte range), cropped to the areas inside the
Australian domain (110–155°E, 9–45°S). BoM doesn't publish its own
forecast pressure field openly: ACCESS model output is for paid
Registered Users.

- **Run choice:** the newest run that is at least 8 hours old and started
  before the window. If it isn't published yet, the previous run is used.
- **3-hourly steps:** the steps around the window (e.g. +6, +9, +12 h for
  a 07/10 window from the 00Z run) are interpolated linearly to hourly
  values. The ±5 hPa check then runs on every hour from the window's
  start to its end. Linear interpolation can't show a sub-3-hour wiggle
  between steps; a margin of 0.5–1 hPa covers that.
- **QNH:** computed from the model's surface pressure and terrain height
  with the ICAO standard atmosphere. The open data has no orography, so the
  terrain height is recovered from surface pressure, MSLP and 2 m
  temperature (hypsometric equation).
- **Mirrors:** `--mirror aws|azure|google` uses ECMWF's cloud mirrors.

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
areaqnh fetch-obs --states VIC,NSW,TAS,SA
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
  [--gazetteer places.csv] [--margin 1] [--amd]
areaqnh verify --solution solution.geojson --obs obs.csv
```

- `field.npz`: `lon` (nx), `lat` (ny), `times` (datetime64, UTC),
  `qnh` (time, lat, lon) in hPa, `elev_ft` (lat, lon).
- `areas.geojson`: one polygon per area with an `id` property.
- `places.csv`: `name,lat,lon` (ICAO codes, PCA waypoints).
- `obs.csv`: `time,lon,lat,elev_ft,qnh` and optional `station`.
- `--margin` holds back part of the ±5 hPa budget for forecast error.

## Synthetic examples

Areas S1-S4 and the pressure fields are made up (no real PCA geometry is
in the repo). Window 01/04 UTC:

```
== front ==
AREA QNH 01/04
AREA S1: NW OF 3356S141E/31S14530E 1019, BETWEEN 3356S141E/31S14530E AND 3503S14214E/3215S14633E 1014, REST 1010
AREA S2: W OF 3217S14633E/3134S14748E/3150S14830E/3455S14837E 1010, REST 1014
AREA S3: NW OF 3703S141E/3518S14342E 1012, REST 1007
AREA S4: 1012

== deepening-low ==   (S4 falls >10 hPa in 3 h, so its window splits)
AREA QNH 01/02
AREA S4: S OF 38S14905E/37S14905E/37S15050E/38S15050E 1007, REST 1011

AREA QNH 01/04
AREA S1: 1013
AREA S2: 1014
AREA S3: 1013

AREA QNH 02/04
AREA S4: WITHIN 3750S14954E/... 999, BETWEEN ... 1000, ..., REST 1010
```

Verification against synthetic stations (truth = forecast + a smooth
forecast-error field + noise, 136 hourly obs):

| Scenario | Hit rate (±5) | MAE | Worst | With `--margin 1` |
| --- | --- | --- | --- | --- |
| calm | 100% | 1.0 | -3.6 | 100% |
| front | 100% | 1.5 | +4.8 | 100% |
| deepening low | 96.3% | 1.6 | -5.8 | 100% |

The solver is exact against the *forecast*; misses come from forecast
error, which is what the margin is for.

## Limitations and next steps

- Bands follow isobars of the mid-period field. That matches the BoM
  examples but isn't the only legal split.
- A band boundary with several separate contour pieces is described by the
  longest one (flagged as a note).
- Needs real PCA area polygons and a PCA gazetteer. Live runs use the
  synthetic areas S1–S4 unless you load your own.
- The live feeds couldn't be reached from the environment this was built
  in, so they are tested against sample files, not live downloads.
