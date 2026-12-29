# Area QNH solver

An **Area QNH** is the altimeter setting forecast for each of Australia's
aviation forecast areas, every three hours. This project works the values
out from a forecast pressure field, writes them as Bureau of Meteorology
(BoM) style messages and shows them on a map.

Each value is a whole hPa and has to be within ±5 hPa of the real QNH at
every point below 1,000 ft in its area, for the whole three hours, and
within 5 hPa of the areas next to it. Where one value can't do that, the
area or the three hours has to be split, and the message has to say where.
The solver looks for the simplest splits that meet the rules, weighed
against the error they leave.

> **A personal project, not a BoM product, and not for navigation.** The
> zones are traced by eye from a map, and the forecasts are open model data.

![The map page, with rings of QNH values round Tropical Cyclone Zelia on the Pilbara coast](docs/map-page.png)

Part of the message for that window (the picture is from a slightly earlier
version, so its rings differ a little):

```
AREA QNH 04/07
AREA 51: 1009
AREA 53: NE OF MTP/YBTN/YLLA 1013, REST 1016
AREA 60: S OF YDMF/3102S11530E/3009S113E 1018, REST 1013
AREA 68: 04/05 WITHIN 20NM OF 2016S11842E 985, BETWEEN 20NM OF 2016S11842E AND 26NM OF 2016S11842E 988, ... REST 1008
AREA 68: 05/07 WITHIN 13NM OF 2024S11848E 982, ... REST 1008
```

Area 53 is split by a line through three named points. Area 68 is
under the cyclone, so it is split into rings round the low, and into two
periods as the low moves.

## Quick start

Needs `make` and Python 3.11 or later.

```bash
git clone https://github.com/nfaggian/areaqnh.faggian.dev
cd areaqnh.faggian.dev
make serve                   # the map page, at http://127.0.0.1:8000
make example NAME=tc-zelia   # or one past event in the terminal, offline
```

The first `make` command also installs everything into `.venv`. On Linux and
macOS that compiles the solver's inner loops when there is a C compiler.
Without one the forecasts are the same, and take longer.

| Command | What it does |
| --- | --- |
| `make serve` | run the map page, and download its forecasts in the background |
| `make example` | solve past events and check them (`NAME=tc-zelia` for one) |
| `make demo` | solve made-up scenarios into `examples/output/` |
| `make fetch-field WINDOW=2026-12-22T10:00Z` | download a forecast to `field.npz` |
| `make fetch-obs` | download the latest station QNH |
| `make solve WINDOW=2026-12-22T10:00Z` | issue one window from `field.npz`, into `sol.geojson` |
| `make verify` | score `sol.geojson` against the observations |
| `make check-sources` | try each ECMWF source and the BoM observations |

`make help` lists every command and the settings it takes. Any other option
goes in `ARGS`, such as `make serve ARGS="--grid 0.1"`. The commands run the
`areaqnh` program, which is at `.venv/bin/areaqnh`. Without `make`,
`pip install -e ".[live]"` installs it.

[docs/usage.md](docs/usage.md) covers the page, the options and solving
your own files.

## How it works

1. **Points.** Every point below 1,000 ft accepts the whole values within
   5 hPa of both its highest and its lowest forecast QNH over the window.
2. **Bands.** Each area is cut into bands along its isobars. A dynamic
   programme finds the fewest that will do, then the least mean error. When
   one value can't cover the window, every split of it on the hour is
   tried too.
3. **Neighbours.** Values are chosen so that touching bands stay within
   5 hPa of each other. An area that can't manage gives way: its high
   ground is split off, or it is cut into narrower bands.
4. **Lines.** Isobars are too wandering to write in a message, so each
   becomes a straight line of up to three points, or a circle. Corners move
   onto aerodromes and navaids close by. Every drawing that keeps the rules
   is scored for simplicity and error, and the best one is issued.
5. **Strips.** Where no such line or circle holds, the area is drawn as
   strips between parallel lines, or rings round the low.
6. **Checks.** The issued shapes are measured again, between the grid's
   points and along every line. Anything still out is reported as a
   conflict, for a forecaster to look at.

[docs/spec.md](docs/spec.md) states the problem in full and explains each
step. The rules are from the BoM note
[Area QNH](https://www.bom.gov.au/aviation/data/education/area-qnh.pdf).

## Limits

- The zones are traced, with errors of tens of kilometres. The official
  boundaries aren't open data.
- Forecasts are only as good as the model. A value within 5 hPa of the
  forecast can still be further than that from the real QNH. A margin
  (`ARGS="--margin 1"`) holds some of the 5 hPa back.
- With a margin the hardest windows can leave an area with no forecast,
  written `NIL` and reported as a conflict. With none, every test case gets
  a value for every area.
- Bands start from isobars of the middle value at each point, half way
  between its highest and lowest QNH over the period. That matches the
  BoM's examples, but other splits can be valid too.
- Results are checked against later model runs and a few recent
  observations, not against issued Area QNH forecasts.

## Development

```bash
make test-quick      # all but the 0.1 degree hard cases
make test            # every test
make lint
```

Each installs what it needs first, and compiles the C code again when it
has changed.

`tests/hardcases/` holds the hardest windows found so far: cyclones, east
coast lows, troughs, steep gradients and heat. Every change is run on them.
A separate checker holds each forecast to every rule, and one that gets
noticeably longer (by over a quarter, with a little slack for short ones)
fails. `make hardcases` prints the table, and `make baselines` accepts an
intended change.

| Where | What |
| --- | --- |
| `src/areaqnh/solver.py` | the solve, step by step, and the way into the rest |
| `src/areaqnh/_kernels.c`, `native.py` | the inner loops in C, which numpy stands in for when there is no compiler |
| `src/areaqnh/sources/` | forecast, terrain and observation downloads |
| `src/areaqnh/web.py`, `static/` | the map page |
| `tools/` | scripts that build the bundled data files |

[CONTRIBUTING.md](CONTRIBUTING.md) has the commit format and how AI help is
credited.

## Licence

The code is under the [Apache License 2.0](LICENSE). Bundled data and
third-party files keep their own terms, listed in [NOTICE](NOTICE);
[docs/data.md](docs/data.md) says where the data comes from. Station
observations are the BoM's, for personal, non-commercial use, and none are
in this repository.
