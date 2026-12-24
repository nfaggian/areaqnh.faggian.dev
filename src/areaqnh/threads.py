"""Run one job per item on a few threads."""

from __future__ import annotations

import concurrent.futures
import contextvars
from collections.abc import Callable, Sequence


def in_threads(job: Callable, items: Sequence, workers: int) -> list:
    """``[job(x) for x in items]``, on up to ``workers`` threads.

    Threads help because the long work is in C, GEOS and numpy, which let
    other threads run meanwhile. Each job sees the caller's context
    variables, so the trace and the progress reports work as on one thread.
    """
    n = min(workers, len(items))
    if n <= 1:
        return [job(x) for x in items]
    ctx = contextvars.copy_context()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
        return list(pool.map(lambda x: ctx.copy().run(job, x), items))
