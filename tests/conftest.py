"""Shared fixtures, and the hard-case table printed after the tests."""

import os
import threading

import pytest

from areaqnh import live, web

from hardcases import run


@pytest.fixture(autouse=True)
def no_saved_downloads(tmp_path, monkeypatch):
    """Nothing saved from earlier, in place of the downloads the page uses."""
    monkeypatch.setattr(live, "FORECAST_DIR", tmp_path / "live")
    monkeypatch.setattr(live, "OBSERVATIONS_CSV", tmp_path / "bom-obs.csv")


@pytest.fixture()
def server():
    """The web page's server on a free port."""
    httpd = web.Server(("127.0.0.1", 0))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()


def _annotate_failures(reports):
    """Show each failure beside its test in GitHub's view of the change."""
    for report in reports:
        message = str(report.longrepr).splitlines()[-1] if report.longrepr else "failed"
        file_path, line, _ = report.location
        print(f"::error file={file_path},line={(line or 0) + 1}::{report.nodeid}: {message}")


def pytest_terminal_summary(terminalreporter):
    if os.environ.get("GITHUB_ACTIONS"):
        _annotate_failures(terminalreporter.stats.get("failed", []))
    rows = run.solved()
    if not rows:
        return
    text = run.table(rows, run.load_baselines())
    terminalreporter.write_sep("-", "hard cases")
    terminalreporter.write_line(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(
                f"### Hard cases\n\n{text}\n\n"
                "Numbers in brackets are the change from `tests/hardcases/baselines.json`.\n"
            )
