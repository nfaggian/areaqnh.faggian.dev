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
    with pytest.raises(InfeasibleError):
        assign(bounds, {k: v[0] for k, v in bounds.items()}, [("a", "b"), ("b", "c")], 5)
