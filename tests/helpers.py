"""Checks and sample files shared by several test files."""

import json
from collections import Counter

import numpy as np
import pytest

from areaqnh.bands import banding_options

SOLVER_STAGES = ["values", "lines", "checks"]


def fewest_bands(hi, lo, **options):
    """The bands of the best banding with the fewest of them, or ``None``."""
    found = banding_options(hi, lo, extra=0, **options)
    return found and found[min(found)].bands


def assert_same_forecast(a, b):
    assert a.messages() == b.messages()
    assert json.dumps(a.to_geojson(), sort_keys=True) == json.dumps(b.to_geojson(), sort_keys=True)
    assert a.conflicts == b.conflicts
    assert [p.warnings for p in a.pieces] == [p.warnings for p in b.pieces]


def check_events(events, region_ids):
    """The solver's progress events are complete and in order for these regions."""
    assert [e["stage"] for e in events if e["event"] == "stage"] == SOLVER_STAGES
    regions = [e for e in events if e["event"] == "region"]
    assert {e["id"] for e in regions} == set(region_ids)
    under_way = Counter()
    for e in regions:
        key = (e["id"], e["step"])
        under_way[key] += 1 if e["state"] == "start" else -1
        assert under_way[key] >= 0, f"{key} ended before it started"
    assert not +under_way, "started but never ended"
    at = {s: next(i for i, e in enumerate(events) if e.get("stage") == s) for s in SOLVER_STAGES}
    first = [e for e in events[at["values"] : at["lines"]] if e["event"] == "region"]
    last = [e for e in events[at["checks"] :] if e["event"] == "region"]
    assert {e["step"] for e in first} <= {"values"}
    assert {e["id"] for e in last} == set(region_ids) and {e["step"] for e in last} == {"checks"}


def check_steps(sol, steps, tol=5.0):
    """What the Solver tab shows is what was issued."""
    for piece in sol.pieces:
        area = steps[piece.area_id]
        (shown,) = [p for p in area["pieces"] if p["period"] == piece.period]
        assert [b["value"] for b in shown["bands"]] == [b.value for b in piece.bands]
        for band in shown["bands"]:
            assert band["worst"] <= tol + 1e-6 or area["points"].get("no_low_ground") or area["checks"]["flagged"]
        if shown["split"] and shown["split"]["won"] is not None:
            won = shown["split"]["attempts"][shown["split"]["won"]]["chosen"]
            assert won["outcome"] == "held"
            assert sorted(won["text"]) == sorted(piece.part_texts.values())
        elif len(piece.bands) > 1 and not piece.high_ground_split:
            assert shown["strips"], f"area {piece.area_id}: a split with no record of how it was drawn"
    for area in steps.values():
        chosen = [row for row in area["time_splits"] or [] if row["chosen"]]
        assert len(chosen) <= 1
        strips = any(p["strips"] for p in area["pieces"])
        if chosen and not area["split_high"] and not strips:
            assert chosen[0]["periods"] == [p["period"] for p in area["pieces"]]
        assert area["checks"]["neighbours"] == all(n["ok"] for n in area["neighbours"])


def write_grib(path, run, fields, west, north, step_deg):
    """Write ``{(shortName, step): values[row from the north, column]}`` as a GRIB2 file."""
    eccodes = pytest.importorskip("eccodes")
    with open(path, "wb") as fh:
        for (name, step), values in fields.items():
            nj, ni = values.shape
            message = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
            for key, value in {
                "Ni": ni,
                "Nj": nj,
                "latitudeOfFirstGridPointInDegrees": north,
                "latitudeOfLastGridPointInDegrees": north - step_deg * (nj - 1),
                "longitudeOfFirstGridPointInDegrees": west,
                "longitudeOfLastGridPointInDegrees": west + step_deg * (ni - 1),
                "iDirectionIncrementInDegrees": step_deg,
                "jDirectionIncrementInDegrees": step_deg,
                "dataDate": int(str(run)[:10].replace("-", "")),
                "dataTime": int(str(run)[11:13]) * 100,
                "shortName": name,
                "stepUnits": "h",
                "endStep": step,
            }.items():
                eccodes.codes_set(message, key, value)
            eccodes.codes_set_values(message, values.ravel())
            eccodes.codes_write(message, fh)
            eccodes.codes_release(message)


GRIB_BBOX = (140.0, -40.0, 142.0, -38.0)
"""The box :func:`write_forecast` covers."""


def write_forecast(path, run, steps, params, step_deg=0.25):
    """A small made-up ECMWF forecast: MSLP rising eastward and with time, high ground east of 141E.

    The pressures imply 500 m there. ``z`` says 50 m more everywhere, so a
    test can tell which of the two a height came from.
    """
    west, south, east, north = GRIB_BBOX
    lon = west + step_deg * np.arange(round((east - west) / step_deg) + 1)
    lat = north - step_deg * np.arange(round((north - south) / step_deg) + 1)
    xx, _ = np.meshgrid(lon, lat)
    elev_m = np.where(xx > 141 + 1e-6, 500.0, 0.0)
    t2 = np.full(xx.shape, 290.0)
    column_t = t2 + 0.5 * 0.0065 * elev_m
    fields = {}
    for step in steps:
        msl = 101000.0 + 100.0 * (xx - 140) + 30.0 * step
        sp = msl * np.exp(-9.80665 * elev_m / (287.05 * column_t))
        made = {"msl": msl, "sp": sp, "2t": t2, "z": 9.80665 * (elev_m + 50.0)}
        fields.update({(name, step): made[name] for name in params})
    write_grib(path, run, fields, west, north, step_deg)
