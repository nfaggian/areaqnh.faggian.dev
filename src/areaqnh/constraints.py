"""Neighbour constraints ``|v_a - v_b| <= d`` over integer intervals.

The constraints form a system of difference constraints. Interval
propagation (tighten each bound against its neighbours until nothing
changes) is complete for such systems: it reaches a non-empty fixpoint
exactly when a joint assignment exists.
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Hashable, Iterable, Mapping


class InfeasibleError(RuntimeError):
    """Raised when no assignment satisfies every neighbour constraint."""

    def __init__(self, node: Hashable, message: str):
        super().__init__(message)
        self.node = node


def _build_adj(edges: Iterable[tuple[Hashable, Hashable]]) -> dict[Hashable, set[Hashable]]:
    adj: dict[Hashable, set[Hashable]] = defaultdict(set)
    for a, b in edges:
        if a != b:
            adj[a].add(b)
            adj[b].add(a)
    return adj


def _propagate_from(
    bounds: dict[Hashable, list[int]],
    adj: dict[Hashable, set[Hashable]],
    max_diff: int,
    seeds: Iterable[Hashable],
) -> None:
    queue = deque(seeds)
    queued = set(queue)
    while queue:
        x = queue.popleft()
        queued.discard(x)
        lo_x, hi_x = bounds[x]
        if lo_x > hi_x:
            raise InfeasibleError(x, f"no value fits {x!r}")
        for y in adj[x]:
            lo_y, hi_y = bounds[y]
            new_lo = max(lo_y, lo_x - max_diff)
            new_hi = min(hi_y, hi_x + max_diff)
            if (new_lo, new_hi) != (lo_y, hi_y):
                bounds[y] = [new_lo, new_hi]
                if new_lo > new_hi:
                    raise InfeasibleError(
                        y, f"{y!r} cannot be within {max_diff} hPa of {x!r}"
                    )
                if y not in queued:
                    queue.append(y)
                    queued.add(y)


def propagate(
    bounds: dict[Hashable, list[int]],
    edges: Iterable[tuple[Hashable, Hashable]],
    max_diff: int,
) -> None:
    """Tighten ``bounds`` in place; raise :class:`InfeasibleError` if empty."""
    _propagate_from(bounds, _build_adj(edges), max_diff, bounds)


def assign(
    bounds: Mapping[Hashable, tuple[int, int]],
    preferred: Mapping[Hashable, int],
    edges: Iterable[tuple[Hashable, Hashable]],
    max_diff: int,
    order: Iterable[Hashable] | None = None,
) -> dict[Hashable, int]:
    """Pick one value per node, each as close to its preference as allowed.

    Nodes are fixed one at a time (in ``order``, default: tightest interval
    first) and the remaining bounds are re-propagated after each choice, so
    a feasible system always yields a feasible assignment.
    """
    adj = _build_adj(edges)
    work = {k: [int(v[0]), int(v[1])] for k, v in bounds.items()}
    _propagate_from(work, adj, max_diff, work)
    if order is None:
        order = sorted(work, key=lambda k: (work[k][1] - work[k][0], str(k)))
    result: dict[Hashable, int] = {}
    for node in order:
        lo, hi = work[node]
        value = min(max(preferred[node], lo), hi)
        if work[node] != [value, value]:
            work[node] = [value, value]
            _propagate_from(work, adj, max_diff, (node,))
        result[node] = value
    return result
