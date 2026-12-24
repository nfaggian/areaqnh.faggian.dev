# Area QNH solver: problem specification

Source: Bureau of Meteorology, *Area QNH* (aviation education note,
https://www.bom.gov.au/aviation/data/education/area-qnh.pdf). This file
restates the rules in our own words and turns them into an optimisation
problem.

Where each step is in `src/areaqnh/`:

| Step | Module |
| --- | --- |
| Sample points and the error of a value | `grid.py`, `cells.py` |
| Bands of one area and period, and time splits | `bands.py`, `periods.py` |
| Choosing among valid splits | `scoring.py` |
| Neighbouring areas | `neighbours.py`, `constraints.py`, `solver.py` |
| Final boundaries | `isobars.py`, `drawing.py` |
| Straight splits and circles | `splits.py`, `lines.py`, `circles.py`, `faces.py` |
| Leaving out drawings that can't win | `pointtest.py` |
| Strips | `redraw.py`, `strips/` |
| Final checks | `checks.py` |
| Message | `message.py` |
| Verification | `verify.py` |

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
* **Margin** (optional, default 0): hPa of the ±5 hPa budget held back for
  forecast error. The solver then works to `tol = 5 - margin` everywhere
  below where this file says "the tolerance"; the neighbour limit stays
  5 hPa.

The live field is ECMWF IFS open data on a 0.25 degree grid (the default)
or a 0.1 degree grid (`--grid 0.1`); see "Model terrain and QNH" for how
QNH is worked out from it.

Only points below 1,000 ft count (the "low-level points"). The rule is
about every point, not only grid nodes, so the field is treated as bilinear
between nodes and sampled 4 times finer than the grid in each direction
(`grid.REFINE`). At a sample point, the highest value over the period is
the bilinear value of the nodes' highest values, and likewise the lowest
and the elevation. The bilinear value of the nodes' maxima is never below
the maximum over time of the bilinear field (the reverse for minima), so
the sampled range can only be wider than the true one: errors measured this
way are safe upper bounds. A sample point counts for an area when it lies
inside the area buffered by half a grid cell, which covers points on the
boundary. "Cell" below means one of these sample points.

**Which ground is below 1,000 ft.** The BoM guide defines a low-level point
as one below 1,000 ft above MSL, so the test is on real ground, not on the
model's terrain. A 0.25 degree model node carries its cell's average
height, which hides valleys and coastal plains inside higher cells (and can
put a plateau edge below the limit). For live data the height used for the
test is corrected with a bundled 0.02 degree terrain mask
(`data/low_ground.npz`, built by `tools/build_low_ground.py` from the AWS
Terrain Tiles): a node whose cell holds any ground below 1,000 ft counts as
low-level, and one whose cell holds none does not. The forecast QNH at the
node is still the model's. The four past events in the package were saved
without this correction and use the model's own terrain, so a low valley
inside a higher cell is not checked there.

**An area with no ground below 1,000 ft** still gets a value. The
accuracy rule has no points to hold at there, so the area gets one value
for the window that may sit anywhere within 30 hPa of its median QNH: it
prefers that median and otherwise follows the neighbour rule. Holding it
to ±5 hPa of QNH reduced from high, hot ground would clash with the
lowland around it for no gain. The piece carries a warning saying so.

## Per-cell feasible interval

For each low-level cell `i` in a period, let `hi_i` and `lo_i` be the
highest and lowest forecast QNH over the period. An issued whole-hPa value
`v` is acceptable at that cell when

    max(hi_i - v, v - lo_i) <= 5   <=>   v in [ceil(hi_i - 5), floor(lo_i + 5)]

so each cell carries an integer interval `I_i`. A cell whose own range over
the period exceeds 10 hPa has an empty interval (one between 9 and 10 can
too, as values are whole): no spatial split can fix it and the period must
be split in time.

## Spatial subdivision (one area, one period)

Subdivisions follow isobars, like the BoM examples. Sort cells by their
mid-period value `m_i = (hi_i + lo_i) / 2` and cut the sorted list into
contiguous **bands**. Band boundaries are therefore contours of the `m`
field, which is how a forecaster would draw them. Which contour is decided
only once the values are final (see "Final boundaries").

Choose bands `B_1..B_k` and values `v_1..v_k` such that

1. every cell in `B_j` accepts `v_j` (`v_j` lies in every `I_i`, `i in B_j`),
2. neighbouring bands differ by at most 5 hPa, `|v_{j+1} - v_j| <= 5`
   (we apply the neighbour rule inside an area too, as the BoM examples do),

and, among the bandings with the fewest bands (the BoM rule: split only
when one value can't meet the tolerance), pick the one with the least
total mean absolute error, where a cell's error at value `v` is the mean
of `|q_t - v|` over the period's hourly samples. This is solved exactly by
dynamic programming over (number of bands, sorted position, issued value),
with prefix sums of each bin's error at each value. Cells are pre-binned on
`m` at 0.1 hPa so the cost stays small for large grids.
Only cuts that could be part of a banding are looked at: taking as many
bins as one value allows, band after band from the low end, says how far
the first `i` bands can reach, and the same from the high end says how
late the last `i` may start. No banding is left out by this.

Each band's preferred value (the one the neighbour step aims for) is the
value in its accepted range with the least mean absolute error plus
`value_worst` (default 0.25) times its worst-case error: near the median
of its points, with some room kept for forecast error. With a high
`value_worst` it is the value with the smallest worst-case error.

## Time subdivision

The window can be split on whole hours (`01/04` -> `01/02 + 02/04`,
`01/03 + 03/04`, `01/02 + 02/03 + 03/04`), each part solved on its own.
When one value meets the tolerance for the whole window nothing is split.
Otherwise all four splits of a 3-hour window are compared by the split
score below, on their periods, bands and errors only, since no lines are
drawn yet. An extra band costs 1 and an extra period 1.5, so with equal
error fewer message pieces nearly always win, and a tie goes to fewer
periods. Three single-value hours therefore beat one hour plus a two-hour
period that needs three bands.

## Choosing among valid splits

Every candidate the solver compares (time split, banding of each period,
shape of each split line) meets the ±5 hPa rule at every low-level point
and keeps neighbouring bands within 5 hPa. The score (`areaqnh.scoring`)
only decides which of them to issue; lower is better:

    score = period  x (time periods - 1)
          + band    x (bands - 1, summed over periods)
          + corner  x (points the split lines are written with)
          + unnamed x (those written as coordinates, not named points)
          + part    x (extra separate pieces of a band)
          + mae     x (mean absolute error, hPa)
          + bias    x |mean error| (hPa)
          + worst   x (worst error, hPa)

| Weight | Default | Meaning |
| --- | --- | --- |
| `period` | 1.5 | an extra time period repeats every band in another message block |
| `band` | 1.0 | an extra band (message piece) |
| `corner` | 0.1 | a point a split line is written with: two or three for a line, one (the centre) for a circle |
| `unnamed` | 0.25 | extra for a point written as a coordinate |
| `part` | 0.5 | a band in separate pieces; 0 also turns off folding stray pieces |
| `mae` | 1.0 | per hPa of mean absolute error over the area's low points and hours |
| `bias` | 0.5 | per hPa of mean error |
| `worst` | 0.05 | per hPa of worst error |
| `value_worst` | 0.25 | when picking each band's preferred value (above) |
| `max_extra_bands` | 0 | bands beyond the fewest to consider per period |

Complexity is counted in bands and error in hPa. Each period keeps the
fewest bands unless `max_extra_bands` is raised, in which case an extra
band is taken when it cuts the area's mean error by more than its cost.
Each split line is redrawn as a straight line of up to three points, moved
onto named points (aerodromes, navaids) within a radius from 75 km down to
none. Every version that keeps the final values valid is scored and the
lowest is used, so a named point beats a coordinate unless it costs more
than about 0.25 hPa of the area's mean error. Then each point still written
as a coordinate is tried on a named point of its own. See "Straight splits"
below.

Weights are set with `--weights 'mae=2,unnamed=0.5'` on `areaqnh solve`
and `areaqnh demo`, `split_weights` in a web request, or
`solve(..., weights=SplitWeights(...))`.

## Neighbouring areas

After every area is solved, each band keeps the interval of values that
satisfy its own cells. Bands that touch (inside an area, or across a shared
area boundary) are linked by `|v_a - v_b| <= 5`. This is a system of
difference constraints: interval propagation reaches a fixpoint that is
non-empty exactly when a joint assignment exists. Values are then fixed one
band at a time, each as close as possible to its own error-minimising
value, re-propagating after each choice. If propagation empties an
interval, the clashing area is re-banded to a tolerance 1 hPa stricter
(narrower bands, each accepting more values under the real tolerance) and
the step is retried, up to `tol - 1` stricter (4 hPa with no margin). A
stricter level is never used when it would leave any period of that area
with no banding (a fast-changing area whose range over an hour exceeds
twice the stricter tolerance): the area keeps its last workable level and
another area at the clash is tried. When nothing more can be tightened,
every area in the window is issued with the values its own banding prefers,
with no regard to its neighbours. The clash and every touching pair more
than 5 hPa apart are listed in `Solution.conflicts`, `Solution.ok` is False
and `areaqnh solve` exits with status 2, so a forecaster can set those
areas by hand.

Once the clashes are resolved, every tightened area is relaxed again to the
loosest level at which the whole solution still meets the neighbour rule
(including on the final boundaries). A step taken early in the retry can
become unnecessary once other areas were tightened, and this keeps each
area split no more finely than its clashes need.

Before tightening, the retry tries one cheaper step: **splitting off an
area's high ground**. The accuracy rule only holds at ground below 1,000 ft,
so when an area's low ground is a small part of it (a valley in one corner
of a plateau, like area 66), one value for the whole area is tied to that
corner and can clash with neighbours that only touch the high ground. The
split draws a four-cornered box (the smallest rotated rectangle round the
low sample points, grown by one grid step): the box keeps the banded value,
and the rest of the area becomes a band of its own that accepts any value
within 30 hPa of its median QNH, subject to the neighbour rule (also against
the box). This applies only when the low ground takes one value, its sample
points are at most half of the area's sample points, the high ground is
at least a tenth of the area, and every period of the area can be split
this way. The message then reads, for
example, `AREA 66: W OF 2353S11630E/YGIF 1006, REST 1011`. A split that is
no longer needed once the clashes are resolved is dropped again. The box's
edges are drawn as they are and do not go through the straight-split step
below; the message writes them with up to four corners, each moved onto a
named point within 25 km where there is one, so its text can differ a
little from the drawn box.

## Final boundaries

The error of a value `v` at a point is

    err(v) = max(hi - v, v - lo) = |v - m| + (hi - lo) / 2,   m = (hi + lo) / 2

so of two values the one nearer `m` is never the worse one. Once the
neighbour step has fixed the values, each piece is redrawn from them along
the isobars. This drawing is the guide for the issued lines, which are
straight or circles ("Straight splits" below). A high-ground split keeps
its box and is not redrawn.

* the distinct values are taken in increasing order (bands that ended with
  the same value merge; if the neighbour step left values out of order,
  the order is restored here);
* the boundary between consecutive values `a < b` is where
  `err(a) = err(b)`, which is the contour of `m` at `(a + b) / 2`, drawn on
  the refined grid;
* a value with no region inside the area is dropped;
* a stray piece of a value (any piece but its largest) is folded into the
  band it borders most, of those whose value is within the tolerance at
  every low-level sample point of the piece and within 5 hPa of every other
  value the piece touches. Pieces at the area's edge are folded too. If the
  message could then not describe every part of a band, or if two areas
  would clash, only pieces wholly inside the area are folded, and failing
  that none. Folding changes no value, only which points take it, so the
  accuracy check below still applies.

Before folding, every point on this drawing carries the value with the
smallest error there. The banding guaranteed each cell a value it accepts,
and the redraw can only swap it for a better one, so the accuracy rule
still holds at every cell. The issued lines give up some of that to be easy
to read, and are checked again. Consecutive values stay within 5 hPa (they
come from a chain of bands each within 5 hPa of the next).

Two checks run on the final geometry:

1. **Neighbour rule.** Redrawing can make bands touch across an area
   boundary that did not touch before. Touching issued bands more than
   5 hPa apart are linked as an extra constraint between the bands they
   came from and the values are reconciled again; if no new link can be
   added the clash is reported as a conflict.
2. **Accuracy between grid nodes.** For every issued polygon, the worst
   `err` is found over the low-level sample points inside it and at 12
   points per grid step along its split lines. Above the tolerance, it is a
   conflict. The error reported (`max_error_hpa` in the GeoJSON,
   `IssuedBand.max_error`) also counts the band's points up to half a grid
   cell outside the area. For high ground, where the accuracy rule has no
   points to hold at, it is the error at the high points, so it can be over
   5 hPa with no conflict.

Limits: the field between nodes is assumed bilinear, and the sample points
are 4 per grid step (12 per step along split lines, see "Straight
splits"), so a point between samples can exceed the reported worst error
by a small amount (second order in the sample spacing).

## Message output

```
AREA QNH HH/HH
AREA <id>: <value>                                   (one band)
AREA <id>: <SIDE> OF <line> <v1>, BETWEEN <line> AND <line> <v2>, ..., REST <vk>
AREA <id>: HH/HH <...>                               (one line per part of a time split)
```

The header always carries the full window (`01/04`, `04/07`, ...), the only
validity periods the BoM guide uses. The guide says a window may be split
in time but shows no format for it, so an area with a time split gets one
line per part, its period first, inside the window's message: no area
drops out of the message for its window.

Each split line carries its own text from the step that drew it ("Straight
splits" below): `A/B/C` for a straight line through named points (ICAO
codes, navaids) or coordinates (`2730S13115E`, minutes dropped when zero),
or `30NM OF YPPD` for a circle. The one exception is the high-ground box
("Neighbouring areas"), described from its drawn edges. `SIDE` is the
compass direction from the line to the band. `AMD` is prefixed for
amendments.

A band is not always one region. A trough leaves the higher band on both
sides, and closed isobars cut islands out of a band. A boundary can
likewise be several separate lines. The text is built region by region so
that it never puts part of a band under another band's value:

* `REST` goes to the end band (lowest or highest value) with the larger
  area;
* every other band is written one clause per separate region (one per
  strip, for strips), each with that band's value, listing every boundary
  line that bounds the region:
  - one open line: `<SIDE> OF <line> <v>`,
  - one closed line: `WITHIN <line> <v>` (or `OUTSIDE <line> <v>`),
  - two or more lines: `BETWEEN <line> AND <line> [AND <line> ...] <v>`.

So a band in two parts appears twice
(`SE OF a 1007, NW OF b 1007, REST 1004`), and a trough band is
`BETWEEN a AND b 1003, REST 1007`. Because each region is bounded exactly
by the lines named, the text and the GeoJSON polygons describe the same
split, with two small differences: a corner or a circle's centre written as
a coordinate is drawn at its exact position but written to the minute
(strip lines are drawn as written), and the high-ground box is written from
its edges as described above.

One case cannot be written: a region with no boundary line inside the area
(a detached part of the area lying wholly in one band). A drawing of
straight lines or circles that leaves one is dropped. If a high-ground box
leaves one, the text puts it under `REST`, and the solver checks the `REST`
value at the low-level sample points of that region: within tolerance it
adds a warning (the map and the text differ there), otherwise a conflict.

## Straight splits

Every split is a straight line of at most three points (BoM style,
`N OF A/B/C 1007`), or a circle round a point (`WITHIN 30NM OF YPPD`) where
a line can't do it, such as round a cyclone. A split never bends to follow
the isobars, and is never a polygon. The one exception is the box round an
area's low ground ("Neighbouring areas"). Three points keep a line easy to
read out and to draw from the message.

The isobars from "Final boundaries" are only a guide: each piece of one
becomes a line of up to three points, and the area is cut along those
lines, an open line carried straight on past its end points to the area's
edge (`N OF A/B/C` divides the whole area). Each part of the cut area takes
the final value that covers most of it on the isobar drawing, or the next
one, so long as every low-level point in it is within the tolerance of it.
A drawing is used only when

* every low-level sample point is within the tolerance of its value, and so
  is every low-level point just inside each band's edge along a split line
  (checked at 12 points per grid step: a straight line passes between the
  sample points, and the field there can be up to a few tenths of a hPa
  further out);
* touching bands are within the neighbour limit;
* every line separates one pair of consecutive values, and the message
  describes every part of every band with every line drawn.

So the map and the text show the same lines (up to the rounding of
coordinates to the minute), and the accuracy check runs on them.

The guide lines are tried in turn:

1. the isobars between the final values;
2. when no drawing from them holds, the middle of the room the tolerance
   leaves: for each pair of consecutive values, the line half way between
   the low-level points that need the lower value (the higher one is out by
   more than the tolerance there) and those that need the higher one. An
   isobar can wander about inside that room; the middle line is straighter.

For each guide, lines come first: up to three points as close to the guide
as they get, up to three along a simpler version of it, and two points.
Every one that holds is scored and the lowest score is used. A closed
isobar is cut off by a straight line in one of nine directions. Only when
no all-line drawing holds is a closed isobar drawn as a circle: the one
nearest its shape (a multiple of 5 NM), or one fitted to the points as
below. Both are centred on the middle of the innermost isobar, or on a
named point near it.

**Fitted circles.** Closed isobars round one centre (a cyclone or a deep
low) share that centre. A cyclone moves during the period, so the points at
one distance from its centre span a wider range than its isobars suggest. A
dynamic programme over the radii (whole nautical miles, or steps of 5)
finds circles such that the ring between two circles (widened by one sample
spacing) has a whole-hPa value within the tolerance of all its low-level
points, each within the neighbour limit of the next, and the points past
the last circle, inside the outermost isobar, take the value outside; up to
three circles more than the isobars may be added. The values inside the
circles are chosen again for this, nearest the ones they replace. A circle
that crosses the area's edge keeps the value it replaces, which the
neighbouring areas were reconciled with, and no circle crosses another
split line.

**When none holds.** The area is banded 1 hPa more strictly (narrower bands
give the values room to spare, as in the neighbour retry) and drawn again,
up to `tol - 1` stricter (4 hPa with no margin), keeping the stricter level
only when it leaves fewer splits on the isobars and the neighbour rule
still holds. This is skipped when a neighbour clash is left.

**Strips, so that every area gets a forecast.** A split that could still
only follow the isobars is not a valid forecast, and it is not issued.
The area is drawn again the other way round (`strips/`): the shape of
the split is fixed first and the area is banded along it.

* *Parallel lines*: twelve directions, lines of two points half a grid step
  apart at their closest. The lines are all written by two coordinates (to
  the minute, and drawn as written) or, where they still hold, all by two
  named points within 15 km (then 30 km) of the line and at least a degree
  apart.
* *Circles round the low*: the centre is a low the isobars curve round (a
  minimum of the period's mean QNH on or within 8° of the area, lower than
  everything within 1.5° and not on the edge of that search; the three
  deepest are tried), moved by up to about half a degree to where the QNH
  is most nearly the same along each circle, and onto a named point when
  one is within 15 km; radii are multiples of 5 NM.
* *Circles inside lines*: circles out to 30-400 NM, and parallel lines
  beyond them that leave the circles whole inside one strip. Far from a
  cyclone the QNH no longer follows circles round it.

Lines alone are tried first; circles only when no direction of lines
holds. Each shape makes a row of strips. A dynamic programme over the
places a line may go picks the fewest strips such that every strip has a
whole-hPa value within the tolerance of all its low-level points over the
period, strips next to each other differ by at most the neighbour limit,
and every strip is within the neighbour limit of each band of the other
areas it touches (their values are kept). Strips next to each other carry
consecutive values of the piece, so the message writes each strip by the
lines either side of it (`BETWEEN 50NM OF X AND 75NM OF X 1003`). The
points it plans on are twice as fine as the solver's sample points on a
grid of 0.2° or coarser, and the sample points themselves on a finer one.
Each strip also counts the points within one such step beyond its lines,
which leaves room for the points checked between them along the split
lines. Where the QNH changes so fast that a line must sit just so, the
places a line may go are made finer (a quarter of a grid step; radii of
whole nautical miles), and so are the points, twice over.

A plan is used only once it is drawn and passes every check the other
pieces pass: all low-level sample points and the points along the split
lines within the tolerance, touching bands within the neighbour limit,
lines that do not meet inside the area. At most eight plans of one shape
are drawn in full before the next shape is tried. If a piece cannot be
drawn over its own period, the area's window is split in time again (fewest
periods first) and each period without a valid forecast is drawn as strips.
Several such areas are taken in turn: up to three in every order, more in
the given order and its reverse, until one order leaves none out.

An area still left out is tried once more, with circles only. Round a
cyclone the QNH can change by the whole tolerance within a few miles, so
circles can hold round only a few centres a minute or two apart. This time
every third minute of latitude and longitude within a quarter of a degree
of the low is judged as a centre, then every minute round the best four,
with circles a nautical mile apart; and circles inside lines are tried out
to every tenth mile from 50 to 300 NM, with lines in 36 directions. That
takes a few seconds, so it is left until nothing else holds.

Only if all of that fails does the piece get no forecast (`AREA 68: NIL` in
the message); it is then reported as a conflict, like a neighbour clash,
for a forecaster to set by hand. The same goes for an area whose QNH
changes too fast for any value even in one hour. No hard case in the test
set needs it with no margin held back.

## Leaving out drawings that can't win

Most trial drawings of a split break the tolerance, or score worse than
one already found. Both show on the low-level points alone, before the
area is cut into polygons (`pointtest.py`).

* **Can it hold?** The lines cut each row of points into runs. Runs next to
  each other with no line between them are joined into parts, so a part
  never spans two faces of the drawing. If none of the piece's values is
  within the tolerance of all the points of some part, the drawing is
  dropped.
* **How good could it be?** Each part at the value that suits it best,
  with only the bands and lines it can't do without, gives a score the
  drawing can't be under. The drawings are cut up in order of that bound,
  until the next bound is above the lowest score found. Ties go to the
  drawing tried first, as when every one is drawn.

Both leave out only drawings that would not have been issued, so the
forecast is the same with or without them. `tests/test_pointtest.py` draws
everything and holds each drawing against what the test said of it. While
the solver record is on, as it always is on the web page, only the first is
used: every drawing that can hold is still drawn, since the Solver tab
shows its score.

## Compiled code

The inner loops that take the most time are in C, in `_kernels.c`, which is
compiled when the package is installed (`hatch_build.py`). `native.py`
passes numpy arrays to them.

Without the C code (no compiler, Windows, or `AREAQNH_NATIVE=0`) the solver
takes numpy paths instead and gives the same forecast, more slowly. There
is then no point test, so every drawing is cut up.

## Solving options

These change how fast the answer comes, never the rules it meets.

* **Coarse first** (`solve(..., coarse=2)`, or the environment variable
  `AREAQNH_COARSE=2`; off by default). The window is solved on a coarser
  grid of sample points (2 per grid step instead of 4), then every issued
  band is checked at every sample point of the full grid, and along its
  split lines, as in "Final boundaries". If any band is over the tolerance
  on the full grid where the coarse grid had it within, the window is
  solved again on the full grid. On the hard cases it saves next to nothing
  on the 0.25 degree grid, and is about 1.3 to 2 times faster on the 0.1
  degree grid. It can give a different (still valid) forecast, so it is not
  the default.
* **Workers** (`solve(..., workers=n)`, or `AREAQNH_WORKERS=n`; by default
  one per processor, up to 8). Areas are banded, drawn and checked in `n`
  threads of one process, and so are the strips of an area. The answer is
  the same for any `n`, and it is safe in the web server, which runs other
  threads. Starting and sharing threads has a cost: with four on a
  4-processor machine the hard cases took about half as long again as with
  one on the 0.25 degree grid, and about as long on the 0.1 degree grid.
* **C kernels** (on when they were compiled; `AREAQNH_NATIVE=0` leaves
  them out, at install or at run time). The answer is the same.
* **Solver record** (`areaqnh.trace`). Every solve on the web page keeps a
  record of each step for the Solver tab (time splits, bands, the lines
  tried and why each was kept or dropped, the neighbour step). It is off
  everywhere else. Nothing the solver computes reads it, and the hard-case
  tests solve every window with it on and off and check the forecasts are
  identical.

None of these is a flag on the command line.

## Verification

Given an issued solution (band polygons and values) and observed station
QNH (`lon, lat, elev_ft, time, qnh`), score each low-level observation
against the piece that covers it: error, absolute error, and whether it is
within ±5 hPa. Reports overall and per-area hit rate, bias, MAE and worst
error. Also checks the issued values themselves for the neighbour rule.
A station with no known height (`elev_ft` empty or `nan`) cannot be called
low-level: it is not scored and is counted as `no_height_obs`.

## Model terrain and QNH (ECMWF open data)

QNH is computed from the model's surface pressure and terrain height with
the ICAO standard atmosphere. The 0.25 degree open data has no orography
field, so there the height `z` is recovered from surface pressure `sp` and
mean sea level pressure `msl` by inverting ECMWF's own reduction (IFS
documentation, after Trenberth et al. 1993). With `T*` the surface
temperature, `gamma = 0.0065 K/m` and `T0 = T* + gamma z`:

* if `T* < 255`: `T* = (T* + 255) / 2`;
* if `T0 > 290.5`: when `T* > 290.5`, `gamma = 0` and
  `T* = (290.5 + T*) / 2`; otherwise `gamma = (290.5 - T*) / z`;
* `x = gamma z / T*`, `msl = sp exp(g z / (R T*) (1 - x/2 + x^2/3))`.

The right-hand side increases with `z`, so `z` is found by bisection at
every grid point. A plain standard-lapse hypsometric inversion ignores the
290.5 K cap and overestimates `z` in hot weather (about 11 m at 300 m and
310 K, which is about 1.3 hPa of QNH).

Assumption: the 2 m temperature is used for `T*`. ECMWF takes `T*` from the
lowest model level, which the open data does not carry, so a residual error
remains where the two differ (about 0.35% of the height per kelvin, and
half that where the 290.5 K cap applies). The height worked out this way is
averaged over the forecast steps used.

The 0.1 degree files carry the model's own orography (surface geopotential
`z` at step 0), so on that grid the height is read, and only worked out as
above if that field is missing.

Downloaded fields (ECMWF and Open-Meteo) are rounded to 0.001 hPa of QNH
and 0.01 ft of height, so that every machine gives the same forecast from
the same files: processors differ in the last bits of exponentials, and
the solver's choices can turn on those bits where two options tie.

## Defaults and assumptions

* Python 3.11+, numpy, shapely, contourpy; `ecmwf-opendata` and `eccodes`
  (the `live` extra) for downloading the forecast.
* Time splits are on whole hours, matching the HH/HH format.
* The low-level threshold is strictly below 1,000 ft.
* Zones are approximate, traced from the BoM guide's map
  (`tools/trace_area_qnh_zones.py`); split-line points are OurAirports
  aerodromes and navaids. Airservices' PCA geometry and location codes are
  not openly licensed and are not included.
* When the neighbour rule can't be met, the clashing area or a neighbour
  has its high ground split off, or is re-banded with a stricter tolerance
  (narrower bands, wider accepted ranges), before a conflict is reported,
  but never to a level that leaves it with no forecast.
