"""Cutting cells into bands, held against trying every way."""

import itertools
import math

import numpy as np
import pytest

from areaqnh import native
from areaqnh.bands import _unique_keys, banding_options, best_value, bin_value_costs, feasible_interval

from helpers import fewest_bands


def test_uniform_field_takes_one_value():
    hi = np.full(50, 1017.4)
    lo = np.full(50, 1016.6)
    bands = fewest_bands(hi, lo)
    assert len(bands) == 1
    assert bands[0].value == 1017
    assert bands[0].error() <= 0.5


def test_range_of_exactly_ten_fits_one_band():
    hi = np.array([1010.0, 1020.0])
    bands = fewest_bands(hi, hi.copy())
    assert [b.value for b in bands] == [1015]


def test_range_just_over_ten_needs_two_bands():
    hi = np.array([1010.0, 1020.5])
    bands = fewest_bands(hi, hi.copy())
    assert len(bands) == 2
    assert abs(bands[1].value - bands[0].value) <= 5
    assert all(b.error() <= 5 for b in bands)


def test_static_gradient_needs_five_bands_for_thirty_hpa():
    # Values 5 apart at most, each covering ±5: 1005, 1010, ..., 1025.
    q = np.linspace(1000, 1030, 3001)
    bands = fewest_bands(q, q)
    assert len(bands) == 5
    vals = [b.value for b in bands]
    assert all(0 < b - a <= 5 for a, b in zip(vals, vals[1:]))
    assert max(b.error() for b in bands) <= 5


def test_cell_whose_own_range_exceeds_ten_is_infeasible():
    assert fewest_bands(np.array([1020.0, 1015.0]), np.array([1009.0, 1014.0])) is None


def test_band_constraints_hold_for_random_fields():
    rng = np.random.default_rng(3)
    for _ in range(25):
        mid = rng.uniform(995, 1030, 400)
        spread = rng.uniform(0, 6, 400)
        hi, lo = mid + spread / 2, mid - spread / 2
        bands = fewest_bands(hi, lo)
        assert bands is not None
        assert sum(b.n_cells for b in bands) == 400
        for a, b in zip(bands, bands[1:]):
            assert abs(b.value - a.value) <= 5
            assert a.m_max <= b.m_min
        for b in bands:
            assert b.lower <= b.value <= b.upper
            assert b.error() <= 5 + 1e-9


def _mean_errors(samples, values):
    """Each cell's mean error at each value."""
    return np.abs(samples[:, :, None] - values).mean(axis=1)


def _brute_force_by_count(samples, tol=5, max_diff=5):
    """Least total mean absolute error for each band count (contiguous in mid order)."""
    hi, lo = samples.max(axis=1), samples.min(axis=1)
    order = np.argsort((hi + lo) / 2, kind="stable")
    samples, hi, lo = samples[order], hi[order], lo[order]
    n = len(hi)
    best = {}
    for k in range(1, n + 1):
        for cuts in itertools.combinations(range(1, n), k - 1):
            bounds = [0, *cuts, n]
            groups = list(zip(bounds, bounds[1:]))
            ranges = [feasible_interval(hi[a:b].max(), lo[a:b].min(), tol) for a, b in groups]
            if any(x > y for x, y in ranges):
                continue
            for vals in itertools.product(*[range(x, y + 1) for x, y in ranges]):
                if any(abs(v2 - v1) > max_diff for v1, v2 in zip(vals, vals[1:])):
                    continue
                cost = sum(
                    np.abs(samples[a:b] - v).mean(axis=1).sum() for (a, b), v in zip(groups, vals)
                )
                if k not in best or cost < best[k] - 1e-9:
                    best[k] = cost
    return best


@pytest.mark.parametrize("seed", range(30))
def test_banding_options_match_brute_force(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 7))
    mid = np.sort(rng.choice(np.arange(9960, 10200, 3), n, replace=False)) / 10
    drift = rng.uniform(-2, 2, n)
    samples = mid[:, None] + drift[:, None] * np.linspace(-0.5, 0.5, 4)[None, :]
    hi, lo = samples.max(axis=1), samples.min(axis=1)
    opts = banding_options(hi, lo, samples, extra=1)
    expected = _brute_force_by_count(samples)
    if not expected:
        assert opts is None
        return
    kmin = min(expected)
    assert min(opts) == kmin
    for k, banding in opts.items():
        assert math.isclose(banding.abs_err, expected[k], abs_tol=1e-6)


def test_banding_options_meet_the_rules_on_random_fields():
    rng = np.random.default_rng(7)
    for _ in range(20):
        mid = rng.uniform(995, 1030, 600)
        samples = mid[:, None] + rng.uniform(-3, 3, 600)[:, None] * np.linspace(-0.5, 0.5, 4)
        hi, lo = samples.max(axis=1), samples.min(axis=1)
        opts = banding_options(hi, lo, samples, extra=1)
        mids = (hi + lo) / 2
        for banding in opts.values():
            bands = banding.bands
            assert sum(b.n_cells for b in bands) == 600
            for a, b in zip(bands, bands[1:]):
                assert abs(b.value - a.value) <= 5
                assert a.m_max <= b.m_min
            for b in bands:
                assert b.lower <= b.value <= b.upper
                assert b.lower <= b.preferred <= b.upper
                assert b.error(b.preferred) <= 5 + 1e-9
            in_band = [samples[(mids >= b.m_min) & (mids <= b.m_max)] for b in bands]
            errors = [np.abs(cells - b.value).mean(axis=1).sum() for cells, b in zip(in_band, bands)]
            assert banding.abs_err == pytest.approx(sum(errors))


def test_best_value_trades_mean_error_for_room():
    # Most cells sit low, one sits high: least mean error is low, the middle is higher.
    samples = np.array([[1010.0]] * 9 + [[1018.0]])
    lower, upper = feasible_interval(1018.0, 1010.0)
    assert best_value(samples, 1018.0, 1010.0, lower, upper) == 1013
    assert best_value(samples, 1018.0, 1010.0, lower, upper, worst_weight=10) == 1014


def test_margin_shrinks_tolerance():
    q = np.array([1010.0, 1018.5])
    assert len(fewest_bands(q, q, tol=5)) == 1
    assert len(fewest_bands(q, q, tol=4)) == 2


def test_bin_value_costs_match_summed__mean_errors():
    rng = np.random.default_rng(1)
    for trial in range(60):
        n, nt = int(rng.integers(1, 2000)), int(rng.integers(1, 6))
        samples = rng.uniform(980, 1030, n)[:, None] + rng.normal(0, 2, (n, nt))
        if trial % 4 == 0:
            samples = np.round(samples)  # samples exactly on whole hPa
        keys = np.floor(samples.mean(axis=1) / 0.1).astype(np.int64)
        uniq, inv = np.unique(keys, return_inverse=True)
        vmin = int(np.floor(samples.min() - 5)) - 1
        nv = int(np.ceil(samples.max() + 5)) + 1 - vmin + 1
        order = np.argsort(inv, kind="stable")
        starts = np.searchsorted(inv[order], np.arange(uniq.size))
        ref = np.add.reduceat(_mean_errors(samples[order], np.arange(vmin, vmin + nv)), starts, axis=0)
        got = bin_value_costs(samples, inv, uniq.size, vmin, nv)
        assert np.allclose(got, ref, rtol=0, atol=1e-9), trial


def test_bin_value_costs_take_samples_beyond_the_values():
    samples = np.array([[990.2, 1001.0], [1012.7, 1020.0], [1005.0, 1005.5]])
    inv = np.array([0, 1, 1])
    vmin, nv = 1000, 10  # values 1000..1009; samples lie on both sides
    vals = np.arange(vmin, vmin + nv)
    ref = np.vstack([_mean_errors(samples[:1], vals).sum(0), _mean_errors(samples[1:], vals).sum(0)])
    assert np.allclose(bin_value_costs(samples, inv, 2, vmin, nv), ref, rtol=0, atol=1e-9)


def test_banding_options_break_exact_ties_by_the_first_value():
    # Two cells at 1012 and two at 1008: every value from 1008 to 1012 has
    # the same mean error for the one-band banding, so the lowest is kept.
    hi = np.array([1012.0, 1008.0, 1012.0, 1008.0])
    lo = hi.copy()
    for _ in range(3):
        (one,) = banding_options(hi, lo, tol=5, extra=0)[1].bands
        assert one.value == 1008


def _least_cost(hi, lo, samples, tol, max_diff, k):
    """The least total error of ``k`` bands, by looking at every cut and value."""
    bins = np.floor((hi + lo) / 2 / 0.1).astype(int)
    order = np.unique(bins)
    groups = [bins == b for b in order]
    values = range(int(lo.min()) - 6, int(hi.max()) + 8)
    cost = {
        (s, e, v): float(np.abs(samples[held] - v).mean(axis=1).sum())
        for s in range(len(order)) for e in range(s + 1, len(order) + 1)
        for held in [np.any(groups[s:e], axis=0)]
        for v in values if hi[held].max() - v <= tol + 1e-9 and v - lo[held].min() <= tol + 1e-9
    }
    best = {(0, v): 0.0 for v in values}
    for i in range(k):
        new = {}
        for (s, e, v), c in cost.items():
            for (at, u), sofar in best.items():
                if at == s and (i == 0 or abs(u - v) <= max_diff):
                    new[e, v] = min(new.get((e, v), np.inf), sofar + c)
        best = new
    return min((c for (e, _), c in best.items() if e == len(order)), default=np.inf)


@pytest.mark.parametrize("compiled", [True, False])
def test_banding_leaves_out_no_better_one(monkeypatch, compiled):
    if not compiled:
        monkeypatch.setattr(native, "kernels", None)
    rng = np.random.default_rng(9)
    several = 0
    for _ in range(40):
        n = int(rng.integers(2, 13))
        mid = 1010 + np.round(rng.uniform(0, rng.choice([8, 18, 26]), n), 1)
        samples = mid[:, None] + rng.uniform(-1.5, 1.5, (n, 4))
        hi, lo = samples.max(axis=1), samples.min(axis=1)
        max_diff = int(rng.choice([3, 5]))
        got = banding_options(hi, lo, tol=5, max_diff=max_diff, samples=samples, extra=1)
        fewest = min(got) if got else None
        for k in range(1, n + 1):
            want = _least_cost(hi, lo, samples, 5, max_diff, k)
            if fewest is None or k < fewest:
                assert want == np.inf
            elif k in got:
                assert got[k].abs_err == pytest.approx(want, abs=1e-6)
                several += k > 1
            if fewest is not None and k > fewest:
                break
    assert several > 10


def test_unique_keys_matches_numpy():
    rng = np.random.default_rng(5)
    for _ in range(50):
        keys = rng.integers(-500, 500, int(rng.integers(1, 4000))).astype(np.int64)
        uniq, inv = np.unique(keys, return_inverse=True)
        got_uniq, got_inv = _unique_keys(keys)
        assert np.array_equal(uniq, got_uniq) and np.array_equal(inv.ravel(), got_inv)
    wide = np.array([0, 10**12, 5], dtype=np.int64)
    assert np.array_equal(_unique_keys(wide)[0], np.unique(wide))
