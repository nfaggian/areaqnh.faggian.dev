"""The hard cases: weather windows every solver change is tested against.

Each case is a window (or two) that has been hard for the solver, or that
once exposed a bug. ``why`` says what it guards. Real cases replay an
ECMWF IFS open-data run saved in ``data/`` (see
``tools/build_hard_cases.py``); synthetic cases use the made-up fields in
:mod:`areaqnh.synthetic`.

ECMWF's 0.1 degree open data starts on 21 October 2026, so the cases
before then are on the 0.25 degree grid only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from areaqnh import zones

ALL = None
"""``areas=ALL`` solves every zone, as the live page does."""


@dataclass(frozen=True)
class Case:
    name: str
    title: str
    why: str
    windows: tuple[str, ...]
    """Window starts (UTC), ``YYYY-MM-DDTHH:MM``; synthetic cases give hours after ``synthetic.DAY``."""
    areas: tuple[str, ...] | None = ALL
    kind: str = "ecmwf"
    run: str = ""
    """ECMWF run (UTC) the fields come from."""
    grids: tuple[str, ...] = ("0.25",)
    scenario: str = ""
    """Synthetic scenario name, for ``kind="synthetic"``."""
    rings_allowed: bool = False
    """A closed split (WITHIN or a circle) is expected here, e.g. round a cyclone's eye."""
    watch: tuple[str, ...] = ()
    """Zones whose band counts are kept as their own baselines."""
    terrain_check: bool = False
    """Compare terrain worked out from the pressures with ECMWF's orography (0.1 only)."""
    known: dict = field(default_factory=dict)
    """Rules this case is known to break on main, ``{(grid, window, rule): why}``.
    Each is an expected failure; once the solver is fixed the test passes,
    and fails until the entry is removed (strict)."""
    slow: tuple[str, ...] = ()
    """Grids on which this case is slow enough to run in the separate CI job."""

    def window_starts(self) -> list[np.datetime64]:
        return [np.datetime64(w, "m") for w in self.windows]

    def span(self) -> tuple[np.datetime64, np.datetime64]:
        starts = self.window_starts()
        return starts[0], starts[-1] + np.timedelta64(3, "h")

    def steps(self) -> list[int]:
        """3-hourly forecast steps (hours) covering every window."""
        run = np.datetime64(self.run, "h")
        start, end = self.span()
        s0 = int((np.datetime64(start, "h") - run).astype(int)) // 3 * 3
        s1 = -(-int((np.datetime64(end, "h") - run).astype(int)) // 3) * 3
        return list(range(s0, s1 + 1, 3))

    def area_ids(self) -> list[str]:
        if self.areas is ALL:
            return [a.id for a in zones.load_zones()]
        return list(self.areas)

    def bbox(self, pad: float = 1.5) -> tuple[float, float, float, float]:
        """The box of data the case needs: its zones, padded, within the domain."""
        if self.areas is ALL:
            return zones.DOMAIN
        polys = {a.id: a.polygon for a in zones.load_zones()}
        bounds = np.array([polys[a].bounds for a in self.areas])
        west, south, east, north = zones.DOMAIN
        return (
            max(west, float(np.floor(bounds[:, 0].min() - pad))),
            max(south, float(np.floor(bounds[:, 1].min() - pad))),
            min(east, float(np.ceil(bounds[:, 2].max() + pad))),
            min(north, float(np.ceil(bounds[:, 3].max() + pad))),
        )


def data_name(case: str, grid: str) -> str:
    return f"{case}-{grid.replace('.', 'p')}.npz"


def _neighbours(*ids: str) -> tuple[str, ...]:
    """The zones given and every zone touching them, in numeric order."""
    polys = {a.id: a.polygon for a in zones.load_zones()}
    out = set(ids)
    for i in ids:
        grown = polys[i].buffer(1e-3)
        out |= {j for j, p in polys.items() if grown.intersects(p)}
    return tuple(sorted(out, key=int))


CASES: dict[str, Case] = {
    c.name: c
    for c in (
        # --- Past events (0.25 degree only) -------------------------------
        Case(
            name="tc-zelia",
            title="TC Zelia crosses the Pilbara coast, 14 Feb 2025",
            why=(
                "A 975 hPa cyclone on the coast: over 20 hPa across area 68, which "
                "needs a time split and 10 or more bands, and the neighbour retry "
                "once dropped area forecasts when it tightened too far."
            ),
            run="2025-02-13T18:00",
            windows=("2025-02-14T04:00", "2025-02-14T07:00"),
            areas=_neighbours("68", "66", "83", "85"),
            rings_allowed=True,
            watch=("68",),
            known={
                ("0.25", "2025-02-14T04:00", "coverage"): (
                    "area 68: no split of straight lines (at most three points) or circles fits; flagged for a forecaster, no forecast issued"
                ),
                ("0.25", "2025-02-14T07:00", "coverage"): (
                    "area 68: no split of straight lines (at most three points) or circles fits; flagged for a forecaster, no forecast issued"
                ),
            },
        ),
        Case(
            name="tc-alfred",
            title="TC Alfred off south-east Queensland, 7 Mar 2025",
            why="A cyclone just off the coastal zones: a tight gradient across 40 and 24.",
            run="2025-03-06T18:00",
            windows=("2025-03-07T04:00", "2025-03-07T07:00"),
            areas=_neighbours("40", "24", "20"),
            rings_allowed=True,
            watch=("40", "24"),
            known={
                ("0.25", "2025-03-07T04:00", "coverage"): (
                    "area 40: no split of straight lines (at most three points) or circles fits; flagged for a forecaster, no forecast issued"
                ),
                ("0.25", "2025-03-07T07:00", "coverage"): (
                    "area 40: no split of straight lines (at most three points) or circles fits; flagged for a forecaster, no forecast issued"
                ),
            },
        ),
        Case(
            name="ecl-july-2025",
            title="East coast low off New South Wales, 1 Jul 2025",
            why="A 985 hPa low packing isobars against the coast in 20, 21 and 24.",
            run="2025-07-01T00:00",
            windows=("2025-07-01T10:00", "2025-07-01T13:00"),
            areas=_neighbours("20", "21", "24"),
            rings_allowed=True,
            watch=("20", "21", "24"),
            known={
                ("0.25", "2025-07-01T13:00", "coverage"): (
                    "area 21: no split of straight lines (at most three points) or circles fits; flagged for a forecaster, no forecast issued"
                ),
            },
        ),
        Case(
            name="troughs-dec-2025",
            title="Three troughs across the continent, 20 Dec 2025",
            why=(
                "Pressure valleys through zones in WA, SA and NSW: bands in several "
                "separate pieces, each of which the message must describe."
            ),
            run="2025-12-19T18:00",
            windows=("2025-12-20T04:00", "2025-12-20T07:00"),
            watch=("60", "53", "22"),
        ),
        # --- 0.1 degree era (both grids) ---------------------------------
        Case(
            name="today-22dec",
            title="Area 66 plateau, 22 Dec 2026 00Z run",
            why=(
                "Area 66's only low ground is a corner near 1006 hPa while its "
                "neighbours sit at 1014-1021: neighbour clashes across Australia "
                "until its high ground is split off (0.25) or banded apart (0.1)."
            ),
            run="2026-12-22T00:00",
            windows=("2026-12-22T07:00", "2026-12-22T10:00"),
            grids=("0.25", "0.1"),
            watch=("66",),
            known={
                ("0.25", "2026-12-22T10:00", "coverage"): (
                    "area 30 (and 52 when solved on its own): no split of straight lines (at most three points) or circles fits; flagged for a forecaster, no forecast issued"
                ),
            },
            slow=("0.1",),
        ),
        Case(
            name="bight-heat-low-21dec",
            title="Front across the Bight and a deep inland heat low, 21 Dec 2026",
            why=(
                "The tightest gradient over the Bight in Oct-Dec 2026 and the "
                "deepest inland heat low (near 999 hPa, 46°C): hot-day terrain "
                "and a front through 50, 53 and 62."
            ),
            run="2026-12-21T00:00",
            windows=("2026-12-21T04:00", "2026-12-21T07:00"),
            areas=_neighbours("50", "53", "62", "52", "85"),
            grids=("0.25", "0.1"),
            terrain_check=True,
            slow=("0.1",),
            watch=("50", "53", "62"),
        ),
        Case(
            name="bass-strait-6dec",
            title="Tight gradient over Bass Strait, 6 Dec 2026",
            why="The strongest Bass Strait gradient in Oct-Dec 2026, across 30 and 70.",
            run="2026-12-06T00:00",
            windows=("2026-12-06T04:00", "2026-12-06T07:00"),
            areas=_neighbours("30", "70", "21"),
            grids=("0.25", "0.1"),
            slow=("0.1",),
            watch=("30", "70"),
        ),
        Case(
            name="east-coast-18dec",
            title="Tight gradient off the NSW and Queensland coast, 18 Dec 2026",
            why="The tightest coastal gradient in Oct-Dec 2026, across 20, 24 and 40.",
            run="2026-12-18T00:00",
            windows=("2026-12-18T04:00", "2026-12-18T07:00"),
            areas=_neighbours("20", "24", "40"),
            grids=("0.25", "0.1"),
            slow=("0.1",),
            watch=("20", "24", "40"),
        ),
        Case(
            name="hot-day-22nov",
            title="Hottest afternoon of Oct-Dec 2026 (47°C), 22 Nov 2026",
            why=(
                "Hot-day heights: ECMWF caps the temperature it reduces to sea "
                "level with, so terrain worked out from the pressures ran high "
                "and QNH up to 1.3 hPa out until that was inverted properly."
            ),
            run="2026-11-22T00:00",
            windows=("2026-11-22T04:00",),
            grids=("0.25", "0.1"),
            terrain_check=True,
            slow=("0.1",),
            watch=("66", "64"),
        ),
        # --- Synthetic fields that exposed bugs ---------------------------
        Case(
            name="synthetic-deepening-low",
            title="Made-up low deepening fast off the NSW coast",
            why=(
                "Band edges between grid points: values up to 5.5 hPa out next to "
                "band boundaries before they were drawn from the final values."
            ),
            kind="synthetic",
            scenario="deepening-low",
            windows=("1", "4"),
            areas=_neighbours("24", "20"),
            rings_allowed=True,
            watch=("24",),
            known={
                ("0.25", "1", "coverage"): (
                    "area 24: no split of straight lines (at most three points) or circles fits; flagged for a forecaster, no forecast issued"
                ),
                ("0.25", "4", "coverage"): (
                    "areas 20 and 24: no split of straight lines (at most three points) or circles fits; flagged for a forecaster, no forecast issued"
                ),
            },
        ),
        Case(
            name="synthetic-front",
            title="Made-up cold front crossing the south-east",
            why=(
                "Multi-piece bands: a band in two parts either side of the front "
                "was written with one boundary, leaving the other part under REST."
            ),
            kind="synthetic",
            scenario="front",
            windows=("1", "4"),
            watch=("30", "21"),
        ),
    )
}
