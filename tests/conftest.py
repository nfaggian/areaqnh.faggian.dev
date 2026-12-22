"""Print the hard-case table at the end of a run (and on GitHub, in the job summary)."""

import os


def pytest_terminal_summary(terminalreporter):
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
