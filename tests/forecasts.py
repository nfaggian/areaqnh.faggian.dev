"""A few windows solved with one thing changed, to see that the forecast stays the same."""

import numpy as np

from areaqnh import synthetic
from areaqnh.solver import solve

from hardcases import run
from hardcases.cases import CASES

WINDOW = synthetic.DAY + np.timedelta64(1, "h")
FORECASTS = ["front", "deepening-low"] + [
    f"{case}|{window}" for case, grid, window in run.params()
    if grid == "0.25" and case in ("bass-strait-6dec", "tc-alfred")
]
"""Synthetic scenarios, and windows of the hard cases with and without circles."""


def forecast(name, workers=1):
    if name in synthetic.SCENARIOS:
        return solve(synthetic.field(name), synthetic.areas(), WINDOW, workers=workers)
    case, window = name.split("|")
    areas = [run.all_zones()[a] for a in CASES[case].area_ids()]
    return solve(run.load_field(case, "0.25"), areas, run.window_start(CASES[case], window),
                 points=run.gazetteer(), workers=workers)


def outline(solution):
    """Everything issued, to the last bit, and the checked error of each band."""
    issued = solution.messages(), solution.conflicts, [
        (
            p.area_id, p.period, p.warnings, p.line_labels,
            [(b.value, b.band.lower, b.band.upper, b.polygon.wkb) for b in p.bands],
            [None if line is None else line.wkb for line in p.lines],
        )
        for p in solution.pieces
    ]
    return issued, [b.checked_error for p in solution.pieces for b in p.bands]
