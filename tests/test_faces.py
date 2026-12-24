"""Cutting an area into bands along split lines."""

import numpy as np
import pytest
import shapely

from areaqnh.cells import LowPoints, ZoneCells
from areaqnh.faces import Cutter
from areaqnh.lines import SplitPart, carried_on


def test_bands_are_cut_along_the_line_as_written():
    area = shapely.box(0, 0, 4, 2)
    zone = area.buffer(0.25)
    x, y = (a.ravel() for a in np.meshgrid(np.linspace(0, 4, 41), np.linspace(0, 2, 21)))
    qnh = 1000.0 + 3.0 * x  # 1000 to 1012 west to east
    guide = [shapely.box(0, 0, 2.1, 2), shapely.box(2.1, 0, 4, 2)]
    cutter = Cutter(area, ZoneCells(zone, x, y, reach=0.12), LowPoints(x, y, qnh, qnh), guide, tol=5, max_diff=6)

    def cut_at(lon):
        corners = [(lon, 0.5), (lon, 1.5)]  # stops short of the area's edge
        line = SplitPart(shapely.LineString(corners), ["A", "B"], "A/B", *carried_on(corners, zone))
        return cutter.draw([line], [1003, 1009])

    west, east = cut_at(2.0).polygons
    assert west.bounds[2] == pytest.approx(2.0) and east.bounds[0] == pytest.approx(2.0)
    assert west.area + east.area == pytest.approx(area.area)  # the line runs on to the edge
    assert cut_at(3.0) is None  # the west value no longer holds beside the line
