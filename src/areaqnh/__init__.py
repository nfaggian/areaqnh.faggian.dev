"""Area QNH solver: whole-hPa area forecasts that meet the BoM ±5 hPa rules."""

from .bands import Band
from .geometry import Gazetteer, Location
from .solver import Area, Field, Piece, Solution, load_areas, solve, solve_area
from .verify import Observation, verify

__all__ = [
    "Area",
    "Band",
    "Field",
    "Gazetteer",
    "Location",
    "Observation",
    "Piece",
    "Solution",
    "load_areas",
    "solve",
    "solve_area",
    "verify",
]
__version__ = "0.1.0"
