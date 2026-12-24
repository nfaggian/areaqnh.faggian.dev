"""Print the hard-case table at the end of a run (and on GitHub, in the job summary)."""

import os


def pytest_terminal_summary(terminalreporter):
    if os.environ.get("GITHUB_ACTIONS"):
        for rep in terminalreporter.stats.get("failed", []):
            msg = str(rep.longrepr).splitlines()[-1] if rep.longrepr else "failed"
            loc = getattr(rep, "location", None)
            if loc:
                file_path, lineno, _ = loc
                print(f"::error file={file_path},line={(lineno or 0) + 1}::{rep.nodeid}: {msg}")
            else:
                print(f"::error::{rep.nodeid}: {msg}")
    try:
        from hardcases import run
    except ImportError:  # pragma: no cover
        return
    rows = run.solved()
    if not rows:
        return
    text = run.table(rows, run.load_baselines())
    terminalreporter.write_sep("-", "hard cases")
    terminalreporter.write_line(text)
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write("### Hard cases\n\n" + text + "\n\n"
                     "Numbers in brackets are the change from `tests/hardcases/baselines.json`.\n")
