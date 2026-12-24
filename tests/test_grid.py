"""The errors of a value at the sample points and along the edges of a band."""

import numpy as np
import shapely

from areaqnh import synthetic
from areaqnh.grid import ON_LINE_DEG, AreaGrid


def test_beyond_agrees_with_worst():
    """``beyond`` plus the lines says what ``worst(..., along) > limit`` says,
    and ``worst`` finds the same points row by row as with the plain test."""
    fld, area = synthetic.field("deepening-low"), synthetic.areas()[0]
    start = synthetic.DAY + np.timedelta64(1, "h")
    end = start + np.timedelta64(3, "h")
    grid = AreaGrid(fld, area)
    plain = AreaGrid(fld, area)
    plain._low_rows[0].usable = False  # test every point
    hi, lo = grid.hi_lo(start, end)
    mid = float(np.median((hi + lo) / 2))
    minx, miny, maxx, maxy = area.polygon.bounds
    rng = np.random.default_rng(3)
    seen = set()
    for trial in range(60):
        x0, x1 = np.sort(rng.uniform(minx, maxx, 2))
        y0, y1 = np.sort(rng.uniform(miny, maxy, 2))
        poly = shapely.box(x0, y0, x1, y1).intersection(area.polygon)
        if trial % 5 == 0:
            poly = poly.difference(shapely.box(x0, y0, x1, y1).buffer(-0.3 * min(x1 - x0, y1 - y0)))
        ends = [(x0, y0 - 1), (x0, y1 + 1)] if trial % 3 else [(x0 - 1, y1), (x1 + 1, y1)]
        along = shapely.LineString(ends)
        value = round(mid + rng.uniform(-6, 6))
        want = grid.worst(poly, value, start, end, along)
        assert want == plain.worst(poly, value, start, end, along)
        # A fixed limit, and one that only points on the edges can pass.
        for limit in (float(rng.choice([0.5, 2.0, 5.0])) + 1e-9, grid.worst(poly, value, start, end)):
            over, points = grid.beyond(poly, value, start, end, limit)
            if not over and points[0].size:
                over = bool(shapely.dwithin(shapely.points(*points), along, ON_LINE_DEG).any())
                seen.add(("edge", over))
            assert over == (want > limit)
            seen.add(over)
    assert seen == {True, False, ("edge", True), ("edge", False)}
