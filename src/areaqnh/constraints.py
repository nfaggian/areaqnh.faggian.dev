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


def assign(
    bounds: Mapping[Hashable, tuple[int, int]],
    preferred: Mapping[Hashable, int],
    edges: Iterable[tuple[Hashable, Hashable]],
    max_diff: int,
) -> dict[Hashable, int]:
    """Pick one value per node, each as close to its preference as allowed.

    Nodes are fixed one at a time, the tightest interval first, and the
    bounds propagated again after each, so a feasible system always gets an
    assignment. Raises :class:`InfeasibleError` when there is none.
    """
    neighbours: dict[Hashable, set[Hashable]] = defaultdict(set)
    for a, b in edges:
        if a != b:
            neighbours[a].add(b)
            neighbours[b].add(a)
    allowed = {node: (int(lo), int(hi)) for node, (lo, hi) in bounds.items()}
    _propagate(allowed, neighbours, max_diff, changed=allowed)
    result: dict[Hashable, int] = {}
    for node in sorted(allowed, key=lambda n: (allowed[n][1] - allowed[n][0], str(n))):
        lo, hi = allowed[node]
        value = min(max(preferred[node], lo), hi)
        if (lo, hi) != (value, value):
            allowed[node] = (value, value)
            _propagate(allowed, neighbours, max_diff, changed=(node,))
        result[node] = value
    return result


def _propagate(
    bounds: dict[Hashable, tuple[int, int]],
    neighbours: Mapping[Hashable, set[Hashable]],
    max_diff: int,
    changed: Iterable[Hashable],
) -> None:
    """Tighten ``bounds`` in place, starting from the nodes whose bounds changed."""
    queue = deque(changed)
    queued = set(queue)
    while queue:
        x = queue.popleft()
        queued.discard(x)
        lo_x, hi_x = bounds[x]
        if lo_x > hi_x:
            raise InfeasibleError(x, f"no value fits {x!r}")
        for y in neighbours[x]:
            lo_y, hi_y = bounds[y]
            tightened = max(lo_y, lo_x - max_diff), min(hi_y, hi_x + max_diff)
            if tightened == (lo_y, hi_y):
                continue
            bounds[y] = tightened
            if tightened[0] > tightened[1]:
                raise InfeasibleError(y, f"{y!r} cannot be within {max_diff} hPa of {x!r}")
            if y not in queued:
                queue.append(y)
                queued.add(y)
