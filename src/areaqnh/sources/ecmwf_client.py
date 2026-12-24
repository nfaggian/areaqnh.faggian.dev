"""The ``ecmwf-opendata`` client, set up to report what it is doing.

Imported only when something is downloaded: ``ecmwf-opendata`` is optional.
"""

from __future__ import annotations

import contextlib
import re
import urllib.parse

from ecmwf.opendata import Client
from requests import RequestException, Response
from requests.adapters import HTTPAdapter

from .. import progress
from .ecmwf_download import ECMWF_SOURCE_NAMES


class ReportingClient(Client):
    expected_bytes = 0
    """Bytes wanted so far, from the index files. The terrain of the 0.1
    degree grid is a second request, so requests add up."""

    def _get_urls(self, *args, **kwargs):
        result = super()._get_urls(*args, **kwargs)
        with contextlib.suppress(TypeError, ValueError):
            self.expected_bytes += sum(length for _, parts in result.urls for _, length in parts)
        return result


class ReportingAdapter(HTTPAdapter):
    def __init__(self, source: str):
        super().__init__()
        self.source = source

    def send(self, request, **kwargs):
        try:
            return super().send(request, **kwargs)
        except RequestException:
            # The client waits a few seconds and tries again.
            progress.emit("detail", text=f"No answer yet from {ECMWF_SOURCE_NAMES[self.source]}")
            raise


def report_response(response: Response, *_args, **_kwargs) -> Response:
    """Say what a request was for, from the file it names."""
    name = urllib.parse.urlsplit(response.url).path.rsplit("/", 1)[-1]
    step = re.search(r"-(\d+)h-", name)
    ahead = ""
    if step:
        ahead = f" for {int(step[1])} hours ahead" if int(step[1]) else " for the start of the run"
    if response.status_code == 429 or response.status_code >= 500:
        progress.emit("note", text=f"The server answered {response.status_code}{ahead}; the download tries again.")
    elif response.ok and name.endswith(".index"):
        progress.emit("detail", text=f"Reading the list of fields{ahead}")
    elif response.ok and response.request.method == "GET":
        progress.emit("detail", text=f"Downloading the forecast{ahead}")
    return response


def open_client(source: str) -> Client:
    """A client for one source, reporting its progress when anything listens."""
    # Few, short retries: a run that isn't published yet should fall back to
    # the one before it rather than wait for minutes.
    settings = {"source": source, "model": "ifs", "resol": "0p25", "maximum_retries": 2, "retry_after": 5}
    if not progress.active():
        return Client(**settings)
    client = ReportingClient(**settings)
    client.session.hooks["response"].append(report_response)
    client.session.mount("https://", ReportingAdapter(source))
    return client
