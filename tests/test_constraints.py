import numpy as np
import pytest

from areaqnh.constraints import InfeasibleError, assign


def test_values_keep_their_preference_where_neighbours_allow():
    bounds = {"a": (1000, 1006), "b": (1003, 1012), "c": (1015, 1020)}
    values = assign(bounds, {"a": 1002, "b": 1008, "c": 1018}, [("a", "b"), ("b", "c")], 5)
    # c needs 1015 or more, so b must be 1010 or more, and a 1005 or more.
    assert values == {"a": 1005, "b": 1010, "c": 1015}


def test_preferences_outside_the_bounds_are_clamped():
    bounds = {"a": (1000, 1010), "b": (1005, 1015), "alone": (1020, 1030)}
    preferred = {"a": 990, "b": 1040, "alone": 1025}
    edges = [("a", "a"), ("a", "b"), ("b", "a")]
    # a is fixed first and gets its nearest value.
    assert assign(bounds, preferred, edges, 5) == {"a": 1000, "b": 1005, "alone": 1025}


@pytest.mark.parametrize(
    "bounds",
    [
        {"a": (1000, 1000), "b": (1010, 1012)},
        {"a": (1000, 1004), "b": (1003, 1012), "c": (1015, 1020)},
        {"a": (1010, 1005)},
    ],
)
def test_a_clash_names_a_node(bounds):
    nodes = list(bounds)
    with pytest.raises(InfeasibleError) as err:
        assign(bounds, {k: lo for k, (lo, _) in bounds.items()}, list(zip(nodes, nodes[1:])), 5)
    assert err.value.node in bounds


def test_every_feasible_system_gets_an_assignment():
    rng = np.random.default_rng(12)
    for _ in range(25):
        n = int(rng.integers(3, 15))
        truth = rng.integers(1000, 1015, size=n)
        bounds = {i: (int(truth[i] - rng.integers(0, 4)), int(truth[i] + rng.integers(0, 4))) for i in range(n)}
        preferred = {i: int(rng.integers(995, 1020)) for i in range(n)}
        edges = [
            (i, j)
            for i in range(n)
            for j in range(i + 1, n)
            if abs(int(truth[i] - truth[j])) <= 5 and rng.random() < 0.35
        ]
        values = assign(bounds, preferred, edges, 5)
        assert all(lo <= values[i] <= hi for i, (lo, hi) in bounds.items())
        assert all(abs(values[i] - values[j]) <= 5 for i, j in edges)
