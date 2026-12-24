"""Real past weather events, saved with the package for showing and testing the solver.

Each is a short-range ECMWF IFS forecast (0.25 degree open data, CC BY 4.0,
© ECMWF) from the run a forecaster would have had, about 10 hours old at the
start of the first window. The issued values are checked against the next
run's short-range forecast at aerodromes below 1,000 ft, standing in for
station observations, which are not openly archived.

``tools/build_examples.py`` writes ``data/examples/<name>.npz``:

``lon``, ``lat``, ``times``
    The grid (0.25 degree, :data:`areaqnh.zones.DOMAIN`) and hourly times.
``qnh_c``
    Forecast QNH in hundredths of a hPa above 1000 (``int16``), shape
    ``(time, lat, lon)``.
``elev_ft``
    Model terrain in feet (``int16``).
``check_name``, ``check_lon``, ``check_lat``, ``check_elev_ft``, ``check_qnh_c``
    The later run's QNH at aerodromes below 1,000 ft, hour by hour
    (``check_qnh_c`` has shape ``(station, time)``).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from importlib import resources

import numpy as np

from .model import Field
from .verify import Observation

DATA = resources.files("areaqnh") / "data" / "examples"


@dataclass(frozen=True)
class Example:
    name: str
    title: str
    when: str
    summary: str
    forecast_run: str
    """Base time of the ECMWF run the values are issued from (UTC)."""
    check_run: str
    """Base time of the later run used to check them (UTC)."""
    windows: tuple[str, ...]
    """Window starts (UTC) the example covers."""
    focus: tuple[float, float, float, float]
    """West, south, east, north: where the page zooms to."""
    areas: tuple[str, ...]
    """The zones the event affects most."""

    @property
    def window_starts(self) -> list[np.datetime64]:
        return [np.datetime64(w, "m") for w in self.windows]

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "title": self.title,
            "when": self.when,
            "summary": self.summary,
            "forecast_run": self.forecast_run + "Z",
            "check_run": self.check_run + "Z",
            "windows": [w + "Z" for w in self.windows],
            "focus": list(self.focus),
            "areas": list(self.areas),
            "kind": "real",
        }


EXAMPLES: dict[str, Example] = {
    e.name: e
    for e in (
        Example(
            name="tc-zelia",
            title="Tropical Cyclone Zelia crosses the Pilbara coast",
            when="14 Feb 2025",
            summary=(
                "Severe Tropical Cyclone Zelia came ashore east of Port Hedland on the "
                "afternoon of 14 February 2025. The model has a compact low near 975 hPa "
                "on the coast, so pressure changes by more than 20 hPa across one zone."
            ),
            forecast_run="2025-02-13T18:00",
            check_run="2025-02-14T00:00",
            windows=("2025-02-14T04:00", "2025-02-14T07:00"),
            focus=(113.0, -25.0, 125.0, -16.0),
            areas=("68", "87", "88", "66", "83"),
        ),
        Example(
            name="tc-alfred",
            title="Tropical Cyclone Alfred off south-east Queensland",
            when="7 Mar 2025",
            summary=(
                "Tropical Cyclone Alfred stalled off Brisbane and the Gold Coast on "
                "7 March 2025 before crossing the coast as a tropical low. The low sits "
                "just off the edge of the coastal zones, so the gradient runs across them."
            ),
            forecast_run="2025-03-06T18:00",
            check_run="2025-03-07T00:00",
            windows=("2025-03-07T04:00", "2025-03-07T07:00"),
            focus=(147.0, -32.0, 158.0, -23.0),
            areas=("40", "41", "20", "24"),
        ),
        Example(
            name="ecl-july-2025",
            title="East coast low off New South Wales",
            when="1 Jul 2025",
            summary=(
                "An east coast low deepened quickly off the Hunter and Sydney coast on "
                "1 July 2025, with damaging winds and heavy rain. The model low is near "
                "985 hPa just offshore, packing the isobars against the coast."
            ),
            forecast_run="2025-07-01T00:00",
            check_run="2025-07-01T06:00",
            windows=("2025-07-01T10:00", "2025-07-01T13:00"),
            focus=(144.0, -39.0, 158.0, -28.0),
            areas=("20", "21", "24", "22", "30"),
        ),
        Example(
            name="troughs-dec-2025",
            title="Three troughs across the continent",
            when="20 Dec 2025",
            summary=(
                "A summer afternoon with three troughs at once: the west coast trough in "
                "Western Australia, a trough running north-east from a low in the Bight "
                "across South Australia, and an inland trough west of the ranges in New "
                "South Wales and Queensland. Each puts a pressure valley through a zone."
            ),
            forecast_run="2025-12-19T18:00",
            check_run="2025-12-20T00:00",
            windows=("2025-12-20T04:00", "2025-12-20T07:00"),
            focus=(112.0, -40.0, 154.0, -18.0),
            areas=("60", "63", "65", "53", "51", "52", "22", "41"),
        ),
    )
}
NAMES = tuple(EXAMPLES)


@lru_cache(maxsize=4)
def _arrays(name: str) -> dict[str, np.ndarray]:
    with resources.as_file(DATA / f"{name}.npz") as path, np.load(path) as data:
        return {key: data[key] for key in data.files}


def _hpa(centi_above_1000: np.ndarray) -> np.ndarray:
    return 1000.0 + centi_above_1000.astype(float) / 100.0


def field(name: str) -> Field:
    """The saved forecast for an example, hourly over its windows."""
    data = _arrays(name)
    fld = Field(data["lon"], data["lat"], data["times"], _hpa(data["qnh_c"]), data["elev_ft"].astype(float))
    example = EXAMPLES[name]
    fld.provenance = {
        "source": "example",
        "run": example.forecast_run + "Z",
        "check_run": example.check_run + "Z",
        "failed": [],
    }
    return fld


def check_observations(name: str) -> list[Observation]:
    """The later run's QNH at aerodromes below 1,000 ft, as observations."""
    data = _arrays(name)
    times = data["times"].astype("datetime64[m]")
    stations = zip(
        data["check_name"], data["check_lon"], data["check_lat"], data["check_elev_ft"], _hpa(data["check_qnh_c"])
    )
    return [
        Observation(t, float(lon), float(lat), float(elev_ft), round(float(qnh), 1), str(station))
        for station, lon, lat, elev_ft, hourly_qnh in stations
        for t, qnh in zip(times, hourly_qnh)
    ]


def catalogue() -> list[dict]:
    """Every example's description, for the page's picker."""
    return [example.to_dict() for example in EXAMPLES.values()]
