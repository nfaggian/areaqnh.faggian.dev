"""Splits that a message can always describe: parallel straight lines, or circles round one centre.

Where the isobars curve too much for a line of three points and don't close
either (a cyclone just off the area, a low deepening against the coast), no
line along them holds. This module goes the other way round: it fixes the
shape of the split first, and bands the area along it.

* **Parallel straight lines**, each written by two points (``A/B``), in one
  of a set of directions.
* **Circles round one centre** (``60NM OF X``), the low that the isobars
  curve round. It need not be inside the area.
* **Circles inside lines**: circles round the low out to some radius, whole
  inside one strip of a set of lines. Far from a cyclone the QNH no longer
  follows circles round it.

The area becomes a row of strips, as narrow as the tolerance needs. That
holds wherever the QNH along a strip, over the period, changes by less than
the tolerance allows. Strips side by side stay within the neighbour limit of
each other and of every band of the neighbouring areas they touch.
"""

from __future__ import annotations

from .search import strip_piece

__all__ = ["strip_piece"]
