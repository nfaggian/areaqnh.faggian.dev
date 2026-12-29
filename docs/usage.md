# Using the solver

## The map page

`areaqnh serve` runs a page on this machine: a map of Australia with the
issued values, the forecast isobars, the zones and the stations. It listens
on 127.0.0.1 unless `--host` says otherwise.

- **Data:** the live ECMWF forecast for the current window and the next
  two, or a past event (`/?example=tc-zelia` links to one). When no
  forecast source answers, the page says so. It never shows made-up data
  instead, but what was on the map before stays there.
- **Background download:** while the server runs, it downloads the forecast
  for those three windows ahead of time, and looks for newer runs every ten
  minutes. A solve starts on the newest run saved, and waits for a download
  only when its window has none yet. [Data](data.md#the-pages-downloads)
  says what is kept.
- **While something downloads:** the page stays in use. Until a new forecast
  is here the last result stays up, and past events can be opened. Station
  observations are fetched apart from the solve, and the forecast on screen
  is checked against them when they arrive.
- **Layers:** issued values; the forecast QNH in colour; the forecast error
  (issued value minus forecast at every point below 1,000 ft, with high
  ground hatched); isobars; zone outlines; stations; aerodromes and navaids.
- **Message:** the message, with a Copy button.
- **Zones:** each zone's values and worst error.
- **Verification:** a check against station observations or, for a past event,
  against the next model run.
- **Solver:** how one zone's forecast was reached, in seven steps drawn on
  the map: the points the rule holds at, whether one value fits, the time
  splits, the bands, the lines and circles tried, the neighbours, and the
  issued line.
- **Settings:** a margin of 0 to 2 hPa held back for forecast error, and an
  amendment (`AMD`) switch.
- **Progress:** each stage of the download and the solve as it happens.
  Asking for something else, or closing the page, stops the solve, but not
  a download.

The land and borders are bundled. The optional map tiles need internet and
WebGL.

`POST /api/solve` answers with one JSON object. A request that accepts
`application/x-ndjson` gets a line of JSON for each step, with that object
as `data` in the last one: `{"event": "result", "data": ...}`. If the solve
fails, the last line is an `error` event.

`POST /api/observations` with `{}` fetches the latest station observations.
`POST /api/verify` with a live answer's `window` and `solution` checks it
against all those saved.

## A run from live data

```bash
areaqnh fetch-field --window 2026-12-22T10:00Z --out field.npz
areaqnh fetch-obs
areaqnh solve --field field.npz --window 2026-12-22T10:00Z --geojson sol.geojson
areaqnh verify --solution sol.geojson --obs ~/.cache/areaqnh/bom-obs.csv
```

`areaqnh solve` exits with status 2 when a rule is broken somewhere, and
lists the conflicts. `areaqnh <command> --help` lists every option.

## Your own files

`solve` uses the bundled zones and named points unless `--areas` and
`--gazetteer` name others. `--no-points` writes every split as coordinates.

| File | Contents |
| --- | --- |
| `field.npz` | `lon` (nx), `lat` (ny), `times` (datetime64, UTC), `qnh` (time, lat, lon) in hPa, `elev_ft` (lat, lon) |
| `areas.geojson` | one polygon for each area, with an `id` property |
| `places.csv` | `name,lat,lon` |
| `obs.csv` | `time,lon,lat,elev_ft,qnh`, and `station` if there is one |

## Options

- **Margin** (`--margin 1`): solves to ±4 hPa, which leaves 1 hPa for
  forecast error. It has to be at least 0 and below 5.
- **Weights** (`--weights 'mae=2,unnamed=0.5'`): what counts for more when
  several splits meet the rules. The [spec](spec.md#choosing-among-valid-splits)
  lists them.
- **0.1 degree grid** (`--grid 0.1` on `serve` and `fetch-field`): ECMWF's
  finer open data, with the model's own terrain height. It can clear
  clashes that the 0.25 degree grid can't, and solves several times slower.
  Each run comes out about two hours later than on the 0.25 degree grid;
  until then the run before it is used. When no source has the 0.1 degree
  grid for the window, the 0.25 degree grid is used, and the page says so.
- **Threads** (`AREAQNH_WORKERS=1`, or `solve(..., workers=1)`): the
  default is one for each processor, up to 8. The answer is the same. One
  is often faster on the 0.25 degree grid.
- **Coarse first** (`AREAQNH_COARSE=2`, or `solve(..., coarse=2)`): solves
  on half the sample points in each direction, checks the answer on all of
  them, and solves again on all of them if it is out. It is faster on the
  0.1 degree grid, and can give a different forecast that meets the same
  rules.
- **No C code** (`AREAQNH_NATIVE=0`): slower, with the same forecast.

## From Python

```python
import numpy as np
from areaqnh import solve, zones

solution = solve(field, zones.load_zones(), np.datetime64("2026-12-22T10:00"), points=zones.load_points())
print(solution.messages(zones.load_points()))
```

`field` is an `areaqnh.Field`, with the arrays of `field.npz` above.
