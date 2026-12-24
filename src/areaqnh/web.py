"""Local web frontend: ``areaqnh serve`` then open http://127.0.0.1:8000.

A small standard-library HTTP server. It serves the static page in
``areaqnh/static`` and one JSON endpoint, ``POST /api/solve``, which runs
the solver on the live ECMWF forecast, a named past-event example or a
synthetic test scenario, and returns the messages, the band polygons,
isobars and the verification report.

A request that accepts ``application/x-ndjson`` gets the same answer with
progress on the way: one JSON object a line as things happen (see
:mod:`areaqnh.progress`), then ``{"event": "result", "data": ...}`` or
``{"event": "error", "error": ..., "stage": ...}`` as the last line. Each
request has its own solve, so two tabs don't mix, and a solve whose client
has gone away is stopped.
"""

from __future__ import annotations

import base64
import contextlib
import contextvars
import csv
import io
import json
import mimetypes
import queue
import threading
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources

import numpy as np
import shapely
from contourpy import LineType, contour_generator
from shapely.geometry import mapping, shape

from . import examples, progress, sources, synthetic, trace, zones
from .explain import explain
from .labels import add_label_points
from .scoring import SplitWeights
from .solver import Area, Field, solve
from .verify import Observation, verify

MAX_BODY_BYTES = 1024 * 1024  # requests name a source and settings; no uploads
STATIC = resources.files("areaqnh") / "static"


class BadRequest(ValueError):
    pass


def _available_windows(fld: Field, hours: int = 3) -> list[np.datetime64]:
    """Window starts at 01, 04, 07 ... UTC fully covered by the field."""
    first, last = fld.times.min(), fld.times.max()
    day = first.astype("datetime64[D]").astype("datetime64[m]")
    start = day + np.timedelta64(60, "m") - np.timedelta64(3 * 60, "m")
    out = []
    while start + np.timedelta64(hours * 60, "m") <= last:
        if start >= first:
            out.append(start)
        start = start + np.timedelta64(hours * 60, "m")
    return out


def _isobar_lines(gen, mean, clip, step):
    lo = np.floor(np.nanmin(mean) / step) * step
    hi = np.ceil(np.nanmax(mean) / step) * step
    feats = []
    for level in np.arange(lo, hi + step / 2, step):
        for arr in gen.lines(float(level)):
            if len(arr) < 2:
                continue
            geom = shapely.LineString(arr).simplify(0.05).intersection(clip)
            if geom.is_empty:
                continue
            feats.append(
                {
                    "type": "Feature",
                    "geometry": mapping(geom),
                    "properties": {"level": int(round(level))},
                }
            )
    return {"type": "FeatureCollection", "features": feats}


def _isobars(fld: Field, start, end, bbox, step: float = 2.0) -> dict:
    """Forecast isobars averaged over the window (kept for the API)."""
    idx = fld.period_slice(start, end)
    mean = fld.qnh[idx].mean(axis=0)
    gen = contour_generator(x=fld.lon, y=fld.lat, z=mean, line_type=LineType.Separate)
    return _isobar_lines(gen, mean, shapely.box(*bbox), step)


def _hourly_isobars(fld: Field, start, hours: int, bbox, step: float = 2.0) -> list[dict]:
    """Isobars at each whole hour from the window start to its end."""
    clip = shapely.box(*bbox)
    out = []
    for h in range(hours + 1):
        t = start + np.timedelta64(h * 60, "m")
        idx = np.argmin(np.abs((fld.times - t).astype("timedelta64[m]").astype(float)))
        q = fld.qnh[idx]
        gen = contour_generator(x=fld.lon, y=fld.lat, z=q, line_type=LineType.Separate)
        fc = _isobar_lines(gen, q, clip, step)
        fc["time"] = str(fld.times[idx]) + "Z"
        out.append(fc)
    return out


def _areas_geojson(areas: list[Area]) -> dict:
    return add_label_points(
        {
            "type": "FeatureCollection",
            "features": [
                {"type": "Feature", "properties": {"id": a.id}, "geometry": mapping(a.polygon)}
                for a in areas
            ],
        }
    )


def _parse_obs(text: str) -> list[Observation]:
    out = []
    for row in csv.DictReader(io.StringIO(text)):
        try:
            out.append(
                Observation(
                    np.datetime64(row["time"].strip().rstrip("Z"), "m"),
                    float(row["lon"]),
                    float(row["lat"]),
                    float(row["elev_ft"]),
                    float(row["qnh"]),
                    row.get("station", "") or "",
                )
            )
        except (KeyError, ValueError) as exc:
            raise BadRequest(f"observations CSV: bad row {row!r} ({exc})") from exc
    return out


LIVE_OBS_CSV = sources.CACHE_DIR / "bom-obs.csv"


def live_windows(now: np.datetime64 | None = None, count: int = 3) -> list[np.datetime64]:
    """The current 3-hour window (starts 01, 04, 07 ... UTC) and the next ones."""
    now = np.datetime64("now", "m") if now is None else np.datetime64(now, "m")
    day = now.astype("datetime64[D]").astype("datetime64[m]")
    start = day + np.timedelta64(60, "m")
    while start > now:
        start -= np.timedelta64(180, "m")
    while start + np.timedelta64(180, "m") <= now:
        start += np.timedelta64(180, "m")
    return [start + np.timedelta64(180 * i, "m") for i in range(count)]


def _load_live(req: dict, fetch_field=None, fetch_obs=None):
    """Open-model forecast for a live window plus locally cached BoM obs."""
    if fetch_field is None:
        def fetch_field(*a, **kw):
            return sources.fetch_ecmwf_field(*a, grid=LIVE_GRID, **kw)
    fetch_obs = fetch_obs or sources.fetch_bom_observations
    areas = synthetic.areas()
    windows = live_windows()
    window = np.datetime64(str(req["window"]).rstrip("Z"), "m") if req.get("window") else windows[0]
    if window not in windows:
        raise BadRequest("pick the current window or one of the next two")
    end = window + np.timedelta64(3, "h")
    progress.emit("regions", areas=_areas_geojson(areas))
    progress.stage("forecast")
    try:
        fld = fetch_field(sources.bbox_of(areas), window, end, res=float(req.get("res", 0.5)))
    except BadRequest:
        raise
    except Exception as exc:  # noqa: BLE001 - network problems go back to the page
        raise BadRequest(f"Live forecast unavailable: {exc}.") from exc
    obs_note = None
    if req.get("refresh_obs"):
        progress.stage("stations")
        states = req.get("states") or list(sources.ALL_STATES)
        try:
            got = fetch_obs(states)
            added = sources.append_observations(LIVE_OBS_CSV, got)
            obs_note = f"Added {added} new BoM observations to the local cache."
            if getattr(got, "failed", None):
                obs_note += " Missing: " + "; ".join(got.failed) + "."
        except Exception:  # noqa: BLE001
            obs_note = "Could not reach the BoM observations server."
            progress.emit("note", text=obs_note)
    obs = []
    if LIVE_OBS_CSV.exists():
        obs = _parse_obs(LIVE_OBS_CSV.read_text())
    return fld, areas, obs, windows, window, obs_note


def _load_inputs(req: dict):
    """Field, areas and observations for a request."""
    name = req.get("example")
    if name:
        if name not in examples.EXAMPLES:
            raise BadRequest(f"unknown example {name!r}")
        return examples.field(name), synthetic.areas(), examples.check_observations(name), False
    scenario = req.get("scenario")
    if scenario:
        if scenario not in synthetic.SCENARIOS:
            raise BadRequest(f"unknown scenario {scenario!r}")
        fld = synthetic.field(scenario)
        return fld, synthetic.areas(), synthetic.observations(fld, seed=1), True
    raise BadRequest("pick the live forecast, a past event or a test scenario")


ERROR_SCALE = 20  # int8 steps per hPa: 0.05 hPa resolution, +/-6.35 hPa range


def error_grid(fld: Field, geo: dict, window: np.datetime64, hours: int,
               low_level_ft: float = 1000.0) -> dict:
    """Issued Area QNH minus forecast QNH at every grid point, hour by hour.

    Each hour is a base64 ``int8`` array (row by row, ``lat`` then ``lon``)
    of ``round(error * ERROR_SCALE)``, clipped to +/-126. ``-128`` marks a
    point outside every area and ``-127`` a point on ground at or above
    ``low_level_ft``, where the +/-5 hPa rule doesn't apply. A point uses the band whose period covers that hour (the
    later period at a split hour, the last at the window end).
    """
    lon2, lat2 = np.meshgrid(fld.lon, fld.lat)
    low = fld.elev_ft < low_level_ft
    feats = []
    for f in geo["features"]:
        g = shape(f["geometry"])
        if g.is_empty:
            continue
        pr = f["properties"]
        inside = np.zeros(lon2.shape, bool)
        x0, y0, x1, y1 = g.bounds
        box = (lon2 >= x0) & (lon2 <= x1) & (lat2 >= y0) & (lat2 <= y1)
        inside[box] = shapely.contains_xy(g, lon2[box], lat2[box])
        feats.append((np.datetime64(pr["start"].rstrip("Z"), "m"),
                      np.datetime64(pr["end"].rstrip("Z"), "m"), pr["value"], inside))
    out, worst = [], 0.0
    for h in range(hours + 1):
        t = window + np.timedelta64(h, "h")
        k = int(np.argmin(np.abs(fld.times - t)))
        issued = np.full(lon2.shape, np.nan)
        for start, end, value, inside in feats:
            if start <= t < end or (t == end == window + np.timedelta64(hours, "h")):
                issued[inside] = value
        err = issued - fld.qnh[k]
        high = np.isfinite(err) & ~low
        err[~low] = np.nan
        if np.isfinite(err).any():
            worst = max(worst, float(np.nanmax(np.abs(err))))
        q = np.where(np.isfinite(err), np.clip(np.round(err * ERROR_SCALE), -126, 126), -128)
        q[high] = -127
        out.append(base64.b64encode(q.astype(np.int8).tobytes()).decode())
    return {
        "lon": [float(fld.lon[0]), float(fld.lon[-1])],
        "lat": [float(fld.lat[0]), float(fld.lat[-1])],
        "nx": int(fld.lon.size),
        "ny": int(fld.lat.size),
        "scale": ERROR_SCALE,
        "hours": out,
        "max_abs_hpa": round(worst, 2),
        "low_level_ft": low_level_ft,
    }


def qnh_grid(fld: Field, window: np.datetime64, hours: int) -> dict | None:
    """Forecast QNH at every grid point, hour by hour, for the page's colour layer.

    Each hour is a base64 ``uint8`` array (row by row, ``lat`` then ``lon``) of
    ``round((qnh - base) / step)``, with ``255`` where the field has no value.
    ``base`` and ``step`` are shared by every hour of the window, so a colour
    means the same pressure at 01Z as at 04Z. ``step`` spreads the window's range
    over 254 levels: about 0.1 to 0.2 hPa on a normal day. ``p02_hpa`` and
    ``p98_hpa`` (2nd and 98th percentiles) are where the page's colours stop.
    """
    ks = [int(np.argmin(np.abs(fld.times - (window + np.timedelta64(h, "h"))))) for h in range(hours + 1)]
    q = np.asarray(fld.qnh[ks], float)
    finite = np.isfinite(q)
    if not finite.any():
        return None
    lo, hi = float(q[finite].min()), float(q[finite].max())
    step = max((hi - lo) / 254, 0.01)
    codes = np.where(finite, np.clip(np.round((q - lo) / step), 0, 254), 255).astype(np.uint8)
    return {
        "lon": [float(fld.lon[0]), float(fld.lon[-1])],
        "lat": [float(fld.lat[0]), float(fld.lat[-1])],
        "nx": int(fld.lon.size),
        "ny": int(fld.lat.size),
        "base": lo,
        "step": step,
        "min_hpa": round(lo, 2),
        "max_hpa": round(hi, 2),
        # Where the page's colour scale stops, so a deep low over the sea
        # doesn't flatten the colours over the areas.
        "p02_hpa": round(float(np.percentile(q[finite], 2)), 2),
        "p98_hpa": round(float(np.percentile(q[finite], 98)), 2),
        "hours": [base64.b64encode(c.tobytes()).decode() for c in codes],
    }


def _provenance(fld: Field) -> str | None:
    prov = getattr(fld, "provenance", None)
    if not prov:
        return None
    if prov["source"] == "example":
        return (
            f"Past event, not the live forecast. ECMWF run {prov['run']}, from ECMWF's copy on "
            f"Google Cloud. Stations are the {prov['check_run']} run's QNH at aerodromes below "
            "1,000 ft, standing in for observations."
        )
    grid = f" ({prov['grid']}° grid)" if prov.get("grid") else ""
    if prov["source"] == "cache":
        text = f"ECMWF run {prov['run']}{grid}, from the copy saved on this machine."
    else:
        text = f"ECMWF run {prov['run']}{grid}, from {sources.ECMWF_SOURCE_NAMES[prov['source']]}."
    if prov.get("failed"):
        text += " Skipped: " + "; ".join(prov["failed"]) + "."
    return text


def run(req: dict, fetch_field=None, fetch_obs=None) -> dict:
    """Solve one request; the JSON the page renders."""
    obs_note = None
    if req.get("source") == "live":
        fld, areas, obs, windows, window, obs_note = _load_live(req, fetch_field, fetch_obs)
        synthetic_obs = False
        source = "live"
    else:
        progress.stage("forecast")
        progress.emit("detail", text="Loading the forecast saved with the page")
        fld, areas, obs, synthetic_obs = _load_inputs(req)
        progress.emit("regions", areas=_areas_geojson(areas))
        source = "example" if req.get("example") else "synthetic"
        windows = _available_windows(fld)
        if not windows:
            raise BadRequest(
                "the field does not cover a full 3-hour window starting 01, 04, 07 ... UTC"
            )
        if req.get("window"):
            window = np.datetime64(str(req["window"]).rstrip("Z"), "m")
            if window not in windows:
                raise BadRequest(f"window {req['window']} is not covered by the field")
        else:
            window = windows[0]
    margin = float(req.get("margin", 0) or 0)
    if not 0 <= margin < 5:
        raise BadRequest("margin must be at least 0 and below 5 hPa")
    if req.get("points", True):
        gaz = zones.load_points()
    else:
        gaz = None

    try:
        weights = SplitWeights.parse(req.get("split_weights"))
    except (TypeError, ValueError) as exc:
        raise BadRequest(f"split_weights: {exc}") from exc

    # The record of what the solver tried feeds the page's solver view; it
    # does not change the forecast (see areaqnh.trace).
    with trace.recording() as record:
        sol = solve(fld, areas, window, tol=5 - margin, points=gaz, weights=weights)
    progress.stage("page")
    steps = explain(sol, fld, areas, record, tol=5 - margin)
    geo = add_label_points(sol.to_geojson())
    end = window + np.timedelta64(3, "h")
    in_window = [o for o in obs if window <= o.time <= end]
    report = verify(geo, in_window) if in_window else None

    obs_points = []
    if report is not None:
        missed = {(m["station"], m["time"]) for m in report.misses}
        covered = shapely.unary_union([shape(f["geometry"]) for f in geo["features"]]).buffer(1e-6)
        for o in in_window:
            if not o.elev_ft < 1000 or not covered.covers(shapely.Point(o.lon, o.lat)):
                continue
            obs_points.append(
                {
                    "station": o.station,
                    "time": str(o.time) + "Z",
                    "lon": o.lon,
                    "lat": o.lat,
                    "qnh": o.qnh,
                    "hit": (o.station, str(o.time) + "Z") not in missed,
                }
            )

    union = shapely.unary_union([a.polygon for a in areas])
    minx, miny, maxx, maxy = union.bounds
    pad = 0.5
    bbox = (minx - pad, miny - pad, maxx + pad, maxy + pad)
    notes = []
    if {a.id for a in areas} == {a.id for a in zones.load_zones()}:
        notes.append(zones.ZONES_NOTE)
    if gaz is not None:
        notes.append(zones.POINTS_NOTE)

    return {
        "window": str(window) + "Z",
        "windows": [str(w) + "Z" for w in windows],
        "messages": sol.messages(gazetteer=gaz, amendment=bool(req.get("amendment"))),
        "ok": sol.ok,
        "conflicts": sol.conflicts,
        "notes": [
            f"area {p.area_id} {p.period}: {w}" for p in sol.pieces for w in p.warnings
        ],
        "pieces": [
            {
                "area_id": p.area_id,
                "period": p.period,
                "start": str(p.start) + "Z",
                "end": str(p.end) + "Z",
                "values": [b.value for b in p.bands],
                "max_error_hpa": round(p.max_error, 2),
            }
            for p in sol.pieces
        ],
        "solution": geo,
        "areas": _areas_geojson(areas),
        "isobars": _isobars(fld, window, end, bbox),
        "isobars_hourly": _hourly_isobars(fld, window, 3, bbox),
        "error_grid": error_grid(fld, geo, window, 3),
        "qnh_grid": qnh_grid(fld, window, 3),
        "bbox": bbox,
        "verification": report.to_dict() if report else None,
        "observations": obs_points,
        "synthetic": synthetic_obs,
        "source": source,
        "obs_note": obs_note,
        "attribution": notes
        + ([sources.ECMWF_ATTRIBUTION, sources.BOM_ATTRIBUTION] if source == "live" else [])
        + ([examples.ATTRIBUTION] if source == "example" else []),
        "provenance": _provenance(fld) if source in ("live", "example") else None,
        "example": examples.EXAMPLES[req["example"]].to_dict() if source == "example" else None,
        "points": [
            [r["name"], round(float(r["lon"]), 4), round(float(r["lat"]), 4), r["kind"]]
            for r in zones.point_rows()
        ]
        if gaz is not None
        else [],
        "tolerance_hpa": 5 - margin,
        "solver": steps,
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "areaqnh"

    def log_message(self, fmt, *args):  # quieter than the default
        if getattr(self.server, "verbose", False):
            super().log_message(fmt, *args)

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: dict) -> None:
        self._send(status, json.dumps(payload).encode(), "application/json")

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/api/scenarios":
            self._json(HTTPStatus.OK, {"scenarios": list(synthetic.SCENARIOS)})
            return
        if path == "/api/examples":
            self._json(HTTPStatus.OK, {"examples": examples.catalogue()})
            return
        name = "index.html" if path in ("/", "") else path.lstrip("/")
        if "/" in name or name.startswith("."):
            self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
            return
        target = STATIC / name
        if not target.is_file():
            self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
            return
        ctype = mimetypes.guess_type(name)[0] or "application/octet-stream"
        self._send(HTTPStatus.OK, target.read_bytes(), ctype)

    def do_POST(self) -> None:  # noqa: N802
        if self.path.split("?", 1)[0] != "/api/solve":
            self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
            return
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_BODY_BYTES:
            self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "request too large or empty"})
            return
        try:
            req = json.loads(self.rfile.read(length))
            if NDJSON in (self.headers.get("Accept") or ""):
                self._stream(req)
            else:
                self._json(HTTPStatus.OK, run(req))
        except BadRequest as exc:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except json.JSONDecodeError:
            self._json(HTTPStatus.BAD_REQUEST, {"error": "request is not JSON"})


    def _stream(self, req: dict) -> None:
        """Answer with progress, one JSON line at a time, then the result."""
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", NDJSON)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")  # a proxy must not hold the lines back
        self.end_headers()
        # The solve runs on a thread of its own and this one writes, so a
        # slow connection never holds the solver up.
        events: queue.SimpleQueue = queue.SimpleQueue()
        gone = threading.Event()
        ctx = contextvars.copy_context()
        threading.Thread(target=ctx.run, args=(_solve_for_stream, req, events, gone), daemon=True).start()
        try:
            while True:
                try:
                    lines = [events.get(timeout=KEEP_ALIVE_S)]
                except queue.Empty:
                    # Nothing new. An empty line is how a closed tab is
                    # noticed while a download or a hard region takes a while.
                    self.wfile.write(b"\n")
                    continue
                with contextlib.suppress(queue.Empty):
                    while True:
                        lines.append(events.get_nowait())
                self.wfile.write(b"".join(json.dumps(e).encode() + b"\n" for e in lines if e is not None))
                if lines[-1] is None:
                    return
        except OSError:
            gone.set()  # the page was closed or has asked for something else


NDJSON = "application/x-ndjson"
KEEP_ALIVE_S = 1.0


def _solve_for_stream(req: dict, events: queue.SimpleQueue, gone: threading.Event) -> None:
    """Run one request, putting its progress and then its answer in ``events``.

    ``None`` marks the end. The solve stops at its next event once ``gone``
    is set.
    """
    stage = None

    def report(event: dict) -> None:
        nonlocal stage
        if gone.is_set():
            raise progress.Cancelled
        if event["event"] == "stage":
            stage = event["stage"]
        events.put(event)

    try:
        with progress.reporting(report):
            events.put({"event": "result", "data": run(req)})
    except progress.Cancelled:
        pass
    except BadRequest as exc:
        events.put({"event": "error", "error": str(exc), "stage": stage})
    except Exception as exc:  # noqa: BLE001 - the page says which stage failed
        traceback.print_exc()
        events.put({"event": "error", "error": f"The solver stopped: {exc or type(exc).__name__}", "stage": stage})
    finally:
        events.put(None)


LIVE_GRID = "0.25"
"""ECMWF open-data grid for live windows; ``serve(grid=...)`` sets it."""


def serve(host: str = "127.0.0.1", port: int = 8000, verbose: bool = False, grid: str = "0.25") -> None:
    global LIVE_GRID
    LIVE_GRID = grid
    httpd = ThreadingHTTPServer((host, port), Handler)
    httpd.verbose = verbose
    print(f"Area QNH solver running at http://{host}:{port}  (Ctrl+C to stop)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


__all__ = ["run", "serve", "Handler", "BadRequest"]
