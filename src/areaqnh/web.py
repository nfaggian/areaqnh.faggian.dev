"""The local web page: ``areaqnh serve``, then open http://127.0.0.1:8000.

A standard-library HTTP server for the static page in ``areaqnh/static`` and
``POST /api/solve``, which solves the live ECMWF forecast, a past event or a
made-up scenario and answers with the messages, the band polygons, the map
layers and the verification report. ``/api/examples`` and ``/api/scenarios``
list the events and scenarios.

``POST /api/observations`` downloads the Bureau's latest station observations,
and ``POST /api/verify`` scores a live solution the page already has against
all those saved. Neither is part of a solve, so a slow download holds none up.

A solve that accepts ``application/x-ndjson`` gets the same answer with
progress on the way: one JSON object a line as things happen (see
:mod:`areaqnh.progress`), then ``{"event": "result", "data": ...}`` or
``{"event": "error", "error": ..., "stage": ...}`` as the last line. Each
request has its own solve, and one that reports progress stops when its client
goes away. Live forecasts come from :mod:`areaqnh.live`, which downloads them
in the background.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import mimetypes
import queue
import threading
import traceback
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources

import numpy as np
import shapely
from shapely.geometry import shape

from . import examples, layers, progress, sources, synthetic, trace, zones
from .bands import TOLERANCE_HPA
from .explain import explain
from .labels import add_label_points, areas_geojson
from .live import WINDOW, LiveData, live_windows, window_at
from .scoring import SplitWeights
from .solver import LOW_LEVEL_FT, WINDOW_HOURS, Area, Field, Solution, solve
from .verify import Observation, Report, verify

MAX_BODY_BYTES = 1024 * 1024
MAX_SOLUTION_BYTES = 64 * MAX_BODY_BYTES
STATIC = resources.files("areaqnh") / "static"
NDJSON = "application/x-ndjson"
KEEP_ALIVE_S = 1.0
MAP_MARGIN_DEG = 0.5


class BadRequest(ValueError):
    """A request that can't be answered; the message goes to the page."""


def _windows_covered(fld: Field) -> list[np.datetime64]:
    """Every window the field covers from start to end."""
    first, last = fld.times.min(), fld.times.max()
    start = window_at(first)
    windows = []
    while start + WINDOW <= last:
        if start >= first:
            windows.append(start)
        start += WINDOW
    return windows


def _requested_window(req: dict, default: np.datetime64) -> np.datetime64:
    return np.datetime64(str(req["window"]).rstrip("Z"), "m") if req.get("window") else default


@dataclass
class _Inputs:
    """What one request solves: a forecast, a window of it and observations to check against."""

    source: str
    """``live``, ``example`` or ``synthetic``."""
    fld: Field
    areas: list[Area]
    windows: list[np.datetime64]
    """The windows on offer."""
    window: np.datetime64
    observations: list[Observation]


def _live_inputs(req: dict, live: LiveData) -> _Inputs:
    """The open-data forecast for a current window, and the Bureau observations on this machine."""
    areas = zones.load_zones()
    windows = live_windows()
    window = _requested_window(req, windows[0])
    if window not in windows:
        raise BadRequest("pick the current window or one of the next two")
    progress.emit("regions", areas=areas_geojson(areas))
    progress.stage("forecast")
    try:
        fld = live.forecasts.field(window)
    except Exception as exc:  # whatever stops the download is told on the page
        raise BadRequest(f"Live forecast unavailable: {exc}.") from exc
    return _Inputs("live", fld, areas, windows, window, _saved_observations(live))


def _saved_observations(live: LiveData) -> list[Observation]:
    try:
        return live.observations.saved()
    except ValueError as exc:
        raise BadRequest(str(exc)) from exc


def _bundled_inputs(req: dict) -> _Inputs:
    """A past event or a made-up scenario."""
    progress.stage("forecast")
    progress.emit("detail", text="Loading the forecast saved with the page")
    if name := req.get("example"):
        if name not in examples.EXAMPLES:
            raise BadRequest(f"unknown example {name!r}")
        source, fld, observations = "example", examples.field(name), examples.check_observations(name)
    elif scenario := req.get("scenario"):
        if scenario not in synthetic.SCENARIOS:
            raise BadRequest(f"unknown scenario {scenario!r}")
        source, fld = "synthetic", synthetic.field(scenario)
        observations = synthetic.observations(fld, seed=1)
    else:
        raise BadRequest("pick the live forecast, a past event or a test scenario")
    areas = zones.load_zones()
    progress.emit("regions", areas=areas_geojson(areas))
    windows = _windows_covered(fld)
    window = _requested_window(req, windows[0])
    if window not in windows:
        raise BadRequest(f"window {req['window']} is not covered by the field")
    return _Inputs(source, fld, areas, windows, window, observations)


def run(req: dict, live: LiveData | None = None) -> dict:
    """Solve one request; returns the JSON the page renders.

    ``live`` supplies the live windows and the observations.
    """
    if req.get("source") == "live":
        inputs = _live_inputs(req, live or LiveData())
    else:
        inputs = _bundled_inputs(req)
    margin = float(req.get("margin", 0) or 0)
    if not 0 <= margin < TOLERANCE_HPA:
        raise BadRequest("margin must be at least 0 and below 5 hPa")
    tol = TOLERANCE_HPA - margin
    points = zones.load_points() if req.get("points", True) else None
    try:
        weights = SplitWeights.parse(req.get("split_weights"))
    except (TypeError, ValueError) as exc:
        raise BadRequest(f"split_weights: {exc}") from exc

    with trace.recording() as record:
        sol = solve(inputs.fld, inputs.areas, inputs.window, tol=tol, points=points, weights=weights)
    progress.stage("page")
    steps = explain(sol, inputs.fld, inputs.areas, record, tol=tol)
    return {
        "messages": sol.messages(gazetteer=points, amendment=bool(req.get("amendment"))),
        "tolerance_hpa": tol,
        "solver": steps,
        "points": _point_list() if points is not None else [],
        **_describe_inputs(inputs, has_points=points is not None),
        **_describe_solution(sol),
        **_map_and_checks(inputs, sol),
        "example": examples.EXAMPLES[req["example"]].to_dict() if inputs.source == "example" else None,
    }


def _describe_inputs(inputs: _Inputs, has_points: bool) -> dict:
    attribution = [zones.ZONES_NOTE]
    if has_points:
        attribution.append(zones.POINTS_NOTE)
    if inputs.source != "synthetic":
        attribution.append(sources.ECMWF_ATTRIBUTION)
    if inputs.source == "live":
        attribution.append(sources.BOM_ATTRIBUTION)
    return {
        "source": inputs.source,
        "synthetic": inputs.source == "synthetic",
        "window": f"{inputs.window}Z",
        "windows": [f"{w}Z" for w in inputs.windows],
        "areas": areas_geojson(inputs.areas),
        "attribution": attribution,
        "provenance": _provenance(inputs.fld),
    }


def _provenance(fld: Field) -> str | None:
    """Where the forecast came from, in words; ``None`` for a made-up field."""
    prov = getattr(fld, "provenance", None)
    if not prov:
        return None
    if prov["source"] == "example":
        return (
            f"Past event, not the live forecast. ECMWF run {prov['run']}, from ECMWF's copy on "
            f"Google Cloud. Stations are the {prov['check_run']} run's QNH at aerodromes below "
            "1,000 ft, standing in for observations."
        )
    origin = "the copy saved on this machine"
    if prov["source"] != "cache":
        origin = sources.ECMWF_SOURCE_NAMES[prov["source"]]
    text = f"ECMWF run {prov['run']} ({prov['grid']}° grid), from {origin}."
    if prov["failed"]:
        text += " Skipped: " + "; ".join(prov["failed"]) + "."
    if prov.get("newer_due"):
        text += " A newer run is due and is being fetched; if it is out, the next solve uses it."
    return text


def _describe_solution(sol: Solution) -> dict:
    return {
        "ok": sol.ok,
        "conflicts": sol.conflicts,
        "notes": [f"area {p.area_id} {p.period}: {w}" for p in sol.pieces for w in p.warnings],
        "pieces": [
            {
                "area_id": p.area_id,
                "period": p.period,
                "start": f"{p.start}Z",
                "end": f"{p.end}Z",
                "values": [b.value for b in p.bands],
                "max_error_hpa": round(p.max_error, 2),
            }
            for p in sol.pieces
        ],
    }


def _map_and_checks(inputs: _Inputs, sol: Solution) -> dict:
    """What the page draws, and how the issued values score against the observations."""
    fld, window, end = inputs.fld, inputs.window, inputs.window + WINDOW
    geo = add_label_points(sol.to_geojson())
    west, south, east, north = shapely.unary_union([a.polygon for a in inputs.areas]).bounds
    bbox = (west - MAP_MARGIN_DEG, south - MAP_MARGIN_DEG, east + MAP_MARGIN_DEG, north + MAP_MARGIN_DEG)
    return {
        "bbox": bbox,
        "solution": geo,
        "isobars": layers.mean_isobars(fld, window, end, bbox),
        "isobars_hourly": layers.hourly_isobars(fld, window, WINDOW_HOURS, bbox),
        "error_grid": layers.error_grid(fld, geo, window, WINDOW_HOURS),
        "qnh_grid": layers.qnh_grid(fld, window, WINDOW_HOURS),
        **_score(geo, inputs.observations, window),
    }


def _score(geo: dict, observations: list[Observation], window: np.datetime64) -> dict:
    """How the issued values compare with the observations made in the window."""
    observations = [o for o in observations if window <= o.time <= window + WINDOW]
    report = verify(geo, observations) if observations else None
    return {
        "verification": report.to_dict() if report else None,
        "observations": _scored_stations(geo, observations, report) if report else [],
    }


def check_again(req: dict, live: LiveData) -> dict:
    """Score a live solution against the observations saved by now; ``req`` has its ``solution`` and ``window``."""
    observations = _saved_observations(live)
    try:
        window = np.datetime64(str(req["window"]).rstrip("Z"), "m")
        return _score(req["solution"], observations, window)
    except (KeyError, TypeError, ValueError, shapely.errors.ShapelyError) as exc:
        raise BadRequest(f"not a solution that can be checked ({type(exc).__name__}: {exc})") from exc


def _scored_stations(geo: dict, observations: list[Observation], report: Report) -> list[dict]:
    """The observations that were scored, each marked as a hit or a miss."""
    missed = {(miss["station"], miss["time"]) for miss in report.misses}
    covered = shapely.unary_union([shape(f["geometry"]) for f in geo["features"]]).buffer(1e-6)
    return [
        {
            "station": o.station,
            "time": f"{o.time}Z",
            "lon": o.lon,
            "lat": o.lat,
            "qnh": o.qnh,
            "hit": (o.station, f"{o.time}Z") not in missed,
        }
        for o in observations
        if o.elev_ft < LOW_LEVEL_FT and covered.covers(shapely.Point(o.lon, o.lat))
    ]


def _point_list() -> list[list]:
    return [
        [row["name"], round(float(row["lon"]), 4), round(float(row["lat"]), 4), row["kind"]]
        for row in zones.point_rows()
    ]


class Server(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], verbose: bool = False, grid: str = "0.25"):
        super().__init__(address, Handler)
        self.verbose = verbose
        self.live = LiveData(grid)


class Handler(BaseHTTPRequestHandler):
    server: Server
    server_version = "areaqnh"

    def log_message(self, fmt, *args):
        if self.server.verbose:
            super().log_message(fmt, *args)

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: dict) -> None:
        self._send(status, json.dumps(payload).encode(), "application/json")

    def _send_not_found(self) -> None:
        self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/api/scenarios":
            self._send_json(HTTPStatus.OK, {"scenarios": list(synthetic.SCENARIOS)})
        elif path == "/api/examples":
            self._send_json(HTTPStatus.OK, {"examples": examples.catalogue()})
        else:
            self._send_static(path.lstrip("/") or "index.html")

    def _send_static(self, name: str) -> None:
        # Only files directly in the static folder, never a path out of it.
        if "/" in name or name.startswith(".") or not (STATIC / name).is_file():
            self._send_not_found()
            return
        content_type = mimetypes.guess_type(name)[0] or "application/octet-stream"
        self._send(HTTPStatus.OK, (STATIC / name).read_bytes(), content_type)

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path not in ("/api/solve", "/api/observations", "/api/verify"):
            self._send_not_found()
            return
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 < length <= (MAX_SOLUTION_BYTES if path == "/api/verify" else MAX_BODY_BYTES):
            self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "request too large or empty"})
            return
        try:
            req = json.loads(self.rfile.read(length))
        except json.JSONDecodeError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "request is not JSON"})
            return
        if path == "/api/solve" and NDJSON in (self.headers.get("Accept") or ""):
            self._stream(req)
            return
        try:
            answer = self._answer(path, req)
        except BadRequest as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        else:
            self._send_json(HTTPStatus.OK, answer)

    def _answer(self, path: str, req: dict) -> dict:
        if path == "/api/observations":
            return {"note": self.server.live.observations.fetch()}
        if path == "/api/verify":
            return check_again(req, self.server.live)
        return run(req, self.server.live)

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
        context = contextvars.copy_context()
        solving = threading.Thread(
            target=context.run, args=(_solve_for_stream, req, self.server.live, events, gone), daemon=True
        )
        solving.start()
        try:
            self._write_events(events)
        except OSError:
            gone.set()  # the page was closed or has asked for something else

    def _write_events(self, events: queue.SimpleQueue) -> None:
        """Write events as they come, until the ``None`` that ends them."""
        while True:
            try:
                batch = [events.get(timeout=KEEP_ALIVE_S)]
            except queue.Empty:
                # An empty line is how a closed tab is noticed while a
                # download or a hard region takes a while.
                self.wfile.write(b"\n")
                continue
            with contextlib.suppress(queue.Empty):
                while True:
                    batch.append(events.get_nowait())
            self.wfile.write(b"".join(json.dumps(e).encode() + b"\n" for e in batch if e is not None))
            if batch[-1] is None:
                return


def _solve_for_stream(req: dict, live: LiveData, events: queue.SimpleQueue, gone: threading.Event) -> None:
    """Run one request, putting its progress, then its answer, then ``None`` in ``events``.

    The solve stops at its next event once ``gone`` is set.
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
            events.put({"event": "result", "data": run(req, live)})
    except progress.Cancelled:
        pass
    except BadRequest as exc:
        events.put({"event": "error", "error": str(exc), "stage": stage})
    except Exception as exc:  # a fault in the solver is told on the page, not left as a stream that just ends
        traceback.print_exc()
        events.put({"event": "error", "error": f"The solver stopped: {exc or type(exc).__name__}", "stage": stage})
    finally:
        events.put(None)


def serve(host: str = "127.0.0.1", port: int = 8000, verbose: bool = False, grid: str = "0.25") -> None:
    """Serve the page until interrupted; ``grid`` is the ECMWF open-data grid for live windows.

    The forecast for the live windows is downloaded in the background meanwhile.
    """
    server = Server((host, port), verbose=verbose, grid=grid)
    server.live.forecasts.keep_ready()
    print(f"Area QNH solver running at http://{host}:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
