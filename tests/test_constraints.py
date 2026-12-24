import pytest

from areaqnh.constraints import InfeasibleError, assign, propagate


def test_propagate_tightens_chain():
    b = {"a": [1000, 1000], "b": [990, 1030], "c": [990, 1030]}
    propagate(b, [("a", "b"), ("b", "c")], 5)
    assert b["b"] == [995, 1005]
    assert b["c"] == [990, 1010]


def test_propagate_detects_conflict():
    b = {"a": [1000, 1000], "b": [1010, 1012]}
    with pytest.raises(InfeasibleError):
        propagate(b, [("a", "b")], 5)


def test_assign_keeps_preferences_when_possible_and_fixes_conflicts():
    bounds = {"a": (1000, 1006), "b": (1003, 1012), "c": (1015, 1020)}
    preferred = {"a": 1002, "b": 1008, "c": 1018}
    edges = [("a", "b"), ("b", "c")]
    values = assign(bounds, preferred, edges, 5)
    assert all(bounds[k][0] <= v <= bounds[k][1] for k, v in values.items())
    assert abs(values["a"] - values["b"]) <= 5
    assert abs(values["b"] - values["c"]) <= 5


def test_assign_raises_when_chain_cannot_be_met():
    bounds = {"a": (1000, 1004), "b": (1003, 1012), "c": (1015, 1020)}
    with pytest.raises(InfeasibleError) as exc:
        assign(bounds, {k: v[0] for k, v in bounds.items()}, [("a", "b"), ("b", "c")], 5)
    assert exc.value.node in bounds


def test_constraints_empty_self_edges_infeasible_initial_and_custom_order():
    assert assign({}, {}, [], 5) == {}
    b = {"x": [1010, 1005]}
    with pytest.raises(InfeasibleError) as exc:
        propagate(b, [], 5)
    assert exc.value.node == "x"

    # Self-edges and duplicate edges are ignored; disconnected components solved independently.
    bounds = {"a": (1000, 1010), "b": (1005, 1015), "iso": (1020, 1030)}
    pref = {"a": 990, "b": 1040, "iso": 1025}  # preferences outside bounds get clamped
    edges = [("a", "a"), ("a", "b"), ("b", "a"), ("a", "b")]
    got = assign(bounds, pref, edges, 5, order=["b", "a", "iso"])
    assert got["b"] == 1015 and got["a"] == 1010 and got["iso"] == 1025


def test_assign_satisfies_random_feasible_graphs():
    import numpy as np

    rng = np.random.default_rng(12)
    for _ in range(25):
        n = int(rng.integers(3, 15))
        truth = rng.integers(1000, 1015, size=n)
        bounds = {i: (int(truth[i] - rng.integers(0, 4)), int(truth[i] + rng.integers(0, 4))) for i in range(n)}
        pref = {i: int(rng.integers(995, 1020)) for i in range(n)}
        edges = [
            (i, j)
            for i in range(n)
            for j in range(i + 1, n)
            if abs(int(truth[i] - truth[j])) <= 5 and rng.random() < 0.35
        ]
        got = assign(bounds, pref, edges, 5)
        for i, (lo, hi) in bounds.items():
            assert lo <= got[i] <= hi
        for i, j in edges:
            assert abs(got[i] - got[j]) <= 5
