# Area QNH solver: problem specification

Source: Bureau of Meteorology, *Area QNH* (aviation education note,
https://www.bom.gov.au/aviation/data/education/area-qnh.pdf). This file
restates the rules in our own words and turns them into an optimisation
problem.

## The product

An Area QNH is a forecast altimeter setting for a defined area (the areas
come from Airservices Australia's Planning Chart Australia, PCA). Pilots at
or below 10,000 ft use it when no station QNH within 100 nm is available.

| Rule | Value |
| --- | --- |
| Validity | 3 hours, windows start 0100 UTC and repeat every 3 h (01/04, 04/07, ...) |
| Issue time | 45 minutes before the window starts |
| Units | whole hPa |
| Accuracy | within ±5 hPa of actual QNH at every low-level point (below 1,000 ft AMSL) inside or on the boundary of the area, for the whole window |
| Neighbours | adjoining areas must not differ by more than 5 hPa |
| Subdivision | an area may be split geographically (by coordinates or PCA locations), and the window may be split in time, when one value can't meet the accuracy rule |
| Amendments | `AMD AREA QNH` |

Message examples from the note:

```
AREA QNH 01/04
AREA 69: 1017

AREA QNH 01/04
AREA 52: E OF OBSH/27S131E/YERN 1017, REST 1020

AREA QNH 01/04
AREA 70: N OF MARR/YSMI/CPLD 1007,
BETWEEN YSRN/MIKIS/CLLN AND MARR/YSMI/CPLD 1004,
BETWEEN YSRN/MIKIS/CLLN AND LRP/MAYD/YBYI 1000,
REST 997
```

## Inputs

* **Area polygons** (lon/lat), each with an identifier such as `70`.
* **Forecast QNH field** on a regular lon/lat grid, `qnh[t, y, x]`, at a
  time step of an hour or less covering the window, plus terrain
  elevation `elev[y, x]` in feet AMSL.
* **Window** start hour (UTC), default 3-hour length.

Only grid cells below 1,000 ft count (the "low-level points"). A cell
counts for an area when its centre lies inside the area buffered by half a
grid cell, which covers points on the boundary.

## Per-cell feasible interval

For each low-level cell `i` in a period, let `hi_i` and `lo_i` be the
highest and lowest forecast QNH over the period. An issued whole-hPa value
`v` is acceptable at that cell when

    max(hi_i - v, v - lo_i) <= 5   <=>   v in [ceil(hi_i - 5), floor(lo_i + 5)]

so each cell carries an integer interval `I_i`. A cell whose own range over
the period exceeds 10 hPa has an empty interval: no spatial split can fix it
and the period must be split in time.

## Spatial subdivision (one area, one period)

Subdivisions follow isobars, like the BoM examples. Sort cells by their
mid-period value `m_i = (hi_i + lo_i) / 2` and cut the sorted list into
contiguous **bands**. Band boundaries are therefore contours of the `m`
field, which is how a forecaster would draw them.

Choose bands `B_1..B_k` and values `v_1..v_k` such that

1. every cell in `B_j` accepts `v_j` (`v_j` lies in every `I_i`, `i in B_j`),
2. neighbouring bands differ by at most 5 hPa, `|v_{j+1} - v_j| <= 5`
   (we apply the neighbour rule inside an area too, as the BoM examples do),

and, among the bandings with the fewest bands (the BoM rule: split only
when one value can't meet the tolerance), pick the one with the least
total mean absolute error, where a cell's error at value `v` is the mean
of `|q_t - v|` over the period's time steps. This is solved exactly by
dynamic programming over (number of bands, sorted position, issued value),
using prefix sums of each bin's error at each value. Cells are pre-binned
on `m` at 0.1 hPa so the cost stays small for large grids.

Each band's preferred value is the one in its accepted range with the
least mean absolute error plus `value_worst` x its worst-case error
(default 0.25), so it sits near the median of its points but keeps some
room for forecast error. The old rule, the value with the smallest
worst-case error, is `value_worst` set high.

## Time subdivision

The window may also be split on whole hours (`01/04` -> `01/02 + 02/04`,
`01/03 + 03/04`, `01/02 + 02/03 + 03/04`) when one period can't meet the
tolerance, or when splitting it scores better (below).

## Choosing among valid splits

Every candidate (time partition, banding of each period, shape of each
split line) meets the ±5 hPa rule at every low-level point and keeps
neighbouring bands within 5 hPa. The solver issues the candidate with the
lowest score (`areaqnh.scoring`):

    score = period  x (time periods - 1)
          + band    x (bands - 1, summed over periods)
          + corner  x (corners in the split lines)
          + unnamed x (corners written as coordinates, not named points)
          + part    x (extra separate pieces of a band)
          + mae     x (mean absolute error, hPa)
          + bias    x |mean error| (hPa)
          + worst   x (worst error, hPa)

| Weight | Default | Meaning |
| --- | --- | --- |
| `period` | 1.5 | an extra time period repeats every band in another message block |
| `band` | 1.0 | an extra band (message piece) |
| `corner` | 0.1 | a corner of a split line |
| `unnamed` | 0.25 | extra for a corner written as a coordinate |
| `part` | 0.5 | a band that falls in separate pieces |
| `mae` | 1.0 | per hPa of mean absolute error over the area's low points and hours |
| `bias` | 0.5 | per hPa of mean error |
| `worst` | 0.05 | per hPa of worst error |
| `value_worst` | 0.25 | when picking each band's value (see above) |
| `max_extra_bands` | 0 | bands beyond the fewest to consider per period |

So complexity is counted in bands and error in hPa: by default the solver
keeps the fewest bands, takes a time split only when it saves about 1.5
bands' worth of message, and among equally simple splittings takes the one
with the least error. A split line is re-drawn through named points
(aerodromes, navaids) with up to three corners, four or five, at snap
radii from 75 km down to none; a named point beats a coordinate unless it
costs more than 0.15 hPa of mean error. Setting `max_extra_bands=1` lets
an extra band in when it cuts the area's mean error by more than its cost
(`band` plus its line).

Weights are set with `--weights 'mae=2,unnamed=0.5'` on `areaqnh solve`
and `areaqnh demo`, `split_weights` in a web request, or
`solve(..., weights=SplitWeights(...))`.

## Neighbouring areas

After every area is solved, each band keeps the interval of values that
satisfy its own cells. Bands that touch (inside an area, or across a shared
area boundary) are linked by `|v_a - v_b| <= 5`. This is a system of
difference constraints: interval propagation reaches a fixpoint that is
non-empty exactly when a joint assignment exists. Values are then fixed
one band at a time, each as close as possible to its own error-minimising
value, re-propagating after each choice. If propagation empties an
interval, the solver reports the conflict rather than issuing a
non-compliant forecast.

## Message output

```
AREA QNH HH/HH
AREA <id>: <value>                                   (one band)
AREA <id>: <SIDE> OF <line> <v1>, BETWEEN <line> AND <line> <v2>, ..., REST <vk>
```

Lines are the band boundaries (contours), simplified and written as
coordinates (`2730S13115E`, minutes dropped when zero) or snapped to named
locations from an optional gazetteer (ICAO codes, PCA waypoints). `SIDE`
is the compass direction from the line to the band. `AMD` is prefixed for
amendments.

## Verification

Given an issued solution (band polygons and values) and observed station
QNH (`lon, lat, elev_ft, time, qnh`), score each low-level observation
against the piece that covers it: error, absolute error, and whether it is
within ±5 hPa. Reports overall and per-area hit rate, bias, MAE and worst
error. Also checks the issued values themselves for the neighbour rule.

## Defaults and assumptions

* Python 3.11+, numpy, shapely, contourpy.
* Time-split candidates use whole hours, matching the HH/HH format.
* The low-level threshold is strictly below 1,000 ft.
* Zones are approximate, traced from the BoM guide's map
  (`tools/trace_area_qnh_zones.py`); split-line points are OurAirports
  aerodromes and navaids. Airservices' PCA geometry and location codes are
  not openly licensed and are not included.
* When the neighbour rule can't be met, the clashing area is re-banded with
  a stricter tolerance (narrower bands, wider accepted ranges) before a
  conflict is reported.
