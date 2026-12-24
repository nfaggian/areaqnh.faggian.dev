"""Run one job per item on a few threads."""

from __future__ import annotations

import concurrent.futures
import contextvars
from collections.abc import Callable, Sequence


def in_threads(job: Callable, items: Sequence, workers: int) -> list:
    """``[job(x) for x in items]``, on up to ``workers`` threads.

    Threads help because GEOS, numpy and the C kernels let others run while
    they work. Each job sees a copy of the caller's context variables, which
    is how the trace and the progress reports reach it.
    """
    n = min(workers, len(items))
    if n <= 1:
        return [job(x) for x in items]
    ctx = contextvars.copy_context()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
        return list(pool.map(lambda x: ctx.copy().run(job, x), items))
