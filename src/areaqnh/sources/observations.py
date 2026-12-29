"""Station QNH from the Bureau of Meteorology's anonymous FTP service.

One XML file per state, updated every 10 minutes and holding only the
latest observation. For personal, non-commercial use: what is fetched stays
on this machine (see :mod:`areaqnh.sources`).
"""

from __future__ import annotations

import csv
import http.client
import math
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .. import progress
from ..verify import Observation
from .shared import FT_PER_M, short_error

BOM_FTP = "ftp://ftp.bom.gov.au/anon/gen/fwo/"
BOM_STATES = {
    "NT": "IDD60920",
    "NSW": "IDN60920",
    "ACT": "IDN60920",
    "QLD": "IDQ60920",
    "SA": "IDS60920",
    "TAS": "IDT60920",
    "VIC": "IDV60920",
    "WA": "IDW60920",
}
ALL_STATES = ("NSW", "NT", "QLD", "SA", "TAS", "VIC", "WA")
"""One name for each file: New South Wales' file covers the ACT."""
BOM_ATTRIBUTION = (
    "Observations: Bureau of Meteorology, © Commonwealth of Australia. "
    "Anonymous FTP data, personal non-commercial use only; not for redistribution."
)
OBS_COLUMNS = ["station", "time", "lon", "lat", "elev_ft", "qnh"]
FETCH_TRIES = 2
TIMEOUT_S = 20.0


def _number(text: str | None) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def parse_bom_observations(xml_bytes: bytes) -> list[Observation]:
    """The latest QNH of each station in an ``IDx60920.xml`` file.

    Only reported QNH (``qnh_pres``) is used, not mean sea level pressure. A
    station with no height gets ``nan``, which verification doesn't score,
    since it can't tell whether the station is low-level.
    """
    observations = []
    for station in ET.fromstring(xml_bytes).iter("station"):
        lat, lon = _number(station.get("lat")), _number(station.get("lon"))
        if lat is None or lon is None:
            continue
        height_m = _number(station.get("stn-height"))
        elev_ft = float("nan") if height_m is None else height_m * FT_PER_M
        wmo_id = station.get("wmo-id") or ""
        name = station.get("description") or station.get("stn-name") or wmo_id
        for period in station.iter("period"):
            when = period.get("time-utc")
            qnh = _period_qnh(period)
            if when and qnh is not None:
                observations.append(
                    Observation(np.datetime64(when[:16], "m"), lon, lat, elev_ft, qnh, f"{wmo_id} {name}".strip())
                )
    return observations


def _period_qnh(period: ET.Element) -> float | None:
    qnh = None
    for element in period.iter("element"):
        if element.get("type") == "qnh_pres":
            qnh = _number(element.text)
    return qnh


def _ftp_bytes(url: str, timeout: float = TIMEOUT_S) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read()


def fetch_bom_observations(states=ALL_STATES, fetch=_ftp_bytes) -> tuple[list[Observation], list[str]]:
    """The latest QNH observations for ``states``, and the files that couldn't be fetched.

    Raises ``RuntimeError`` only when every file fails.
    """
    products = sorted({BOM_STATES[state.upper()] for state in states})
    observations: list[Observation] = []
    failed: list[str] = []
    for i, product in enumerate(products, 1):
        where = " and ".join(state for state, p in BOM_STATES.items() if p == product)
        progress.emit("detail", text=f"Fetching the Bureau's latest observations for {where} ({i} of {len(products)})")
        for attempt in range(1, FETCH_TRIES + 1):
            try:
                observations.extend(parse_bom_observations(fetch(f"{BOM_FTP}{product}.xml")))
                break
            except (OSError, http.client.HTTPException, ET.ParseError, ValueError) as exc:
                if attempt == FETCH_TRIES:
                    failed.append(f"{product}: {short_error(exc)}")
                    progress.emit("note", text=f"The Bureau's file for {where} didn't come through.")
    if products and len(failed) == len(products):
        raise RuntimeError("could not fetch BoM observations (" + "; ".join(failed) + ")")
    return observations, failed


def append_observations(path: str | Path, observations: list[Observation]) -> int:
    """Add observations to a local CSV, skipping (station, time) repeats; returns how many were new."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        write_observations(path, observations)
        return len(observations)
    with open(path, newline="") as fh:
        seen = {(row["station"], row["time"]) for row in csv.DictReader(fh)}
    new = [o for o in observations if (o.station, f"{o.time}Z") not in seen]
    with open(path, "a", newline="") as fh:
        csv.writer(fh).writerows(_csv_row(o) for o in new)
    return len(new)


def write_observations(path: str | Path, observations: list[Observation]) -> None:
    """Write observations to a new CSV, replacing any file there."""
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(OBS_COLUMNS)
        writer.writerows(_csv_row(o) for o in observations)


def _csv_row(o: Observation) -> list:
    elev_ft = "nan" if math.isnan(o.elev_ft) else round(o.elev_ft)
    return [o.station, f"{o.time}Z", o.lon, o.lat, elev_ft, round(o.qnh, 1)]
