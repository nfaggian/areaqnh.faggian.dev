import itertools
import math

import numpy as np
import pytest

from areaqnh.bands import feasible_interval, solve_bands


def test_uniform_field_is_one_band():
    hi = np.full(50, 1017.4)
    lo = np.full(50, 1016.6)
    bands = solve_bands(hi, lo)
    assert len(bands) == 1
    assert bands[0].value == 1017
    assert bands[0].error() <= 0.5


def test_range_of_exactly_ten_fits_one_band():
    hi = np.array([1010.0, 1020.0])
    bands = solve_bands(hi, hi.copy())
    assert [b.value for b in bands] == [1015]


def test_range_just_over_ten_needs_two_bands():
    hi = np.array([1010.0, 1020.5])
    bands = solve_bands(hi, hi.copy())
    assert len(bands) == 2
    assert abs(bands[1].value - bands[0].value) <= 5
    assert all(b.error() <= 5 for b in bands)


def test_static_gradient_needs_five_bands_for_thirty_hpa():
    # Values 5 apart at most, each covering ±5: 1005, 1010, ..., 1025.
    q = np.linspace(1000, 1030, 3001)
    bands = solve_bands(q, q)
    assert len(bands) == 5
    vals = [b.value for b in bands]
    assert all(0 < b - a <= 5 for a, b in zip(vals, vals[1:]))
    assert max(b.error() for b in bands) <= 5


def test_cell_whose_own_range_exceeds_ten_is_infeasible():
    assert solve_bands(np.array([1020.0, 1015.0]), np.array([1009.0, 1014.0])) is None


def test_band_constraints_hold_for_random_fields():
    rng = np.random.default_rng(3)
    for _ in range(25):
        mid = rng.uniform(995, 1030, 400)
        spread = rng.uniform(0, 6, 400)
        hi, lo = mid + spread / 2, mid - spread / 2
        bands = solve_bands(hi, lo)
        assert bands is not None
        assert sum(b.n_cells for b in bands) == 400
        for a, b in zip(bands, bands[1:]):
            assert abs(b.value - a.value) <= 5
            assert a.m_max <= b.m_min
        for b in bands:
            assert b.lower <= b.value <= b.upper
            assert b.error() <= 5 + 1e-9


def _brute_force(hi, lo, tol=5, max_diff=5):
    """Exhaustive search over contiguous partitions of sorted cells."""
    order = np.argsort((hi + lo) / 2, kind="stable")
    hi, lo = hi[order], lo[order]
    n = len(hi)
    best = None
    for k in range(1, n + 1):
        for cuts in itertools.combinations(range(1, n), k - 1):
            bounds = [0, *cuts, n]
            groups = [(hi[a:b].max(), lo[a:b].min()) for a, b in zip(bounds, bounds[1:])]
            ranges = [feasible_interval(h, low, tol) for h, low in groups]
            if any(a > b for a, b in ranges):
                continue
            for vals in itertools.product(*[range(a, b + 1) for a, b in ranges]):
                if any(abs(y - x) > max_diff for x, y in zip(vals, vals[1:])):
                    continue
                err = max(max(h - v, v - low) for (h, low), v in zip(groups, vals))
                key = (k, err)
                if best is None or key < best:
                    best = key
        if best is not None:
            return best
    return None


@pytest.mark.parametrize("seed", range(30))
def test_matches_brute_force_on_small_cases(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 7))
    # Distinct mids at least one bin apart so binning doesn't merge cells.
    mid = np.sort(rng.choice(np.arange(9950, 10250, 3), n, replace=False)) / 10
    spread = rng.uniform(0, 4, n)
    hi, lo = mid + spread / 2, mid - spread / 2
    bands = solve_bands(hi, lo)
    expected = _brute_force(hi, lo)
    if expected is None:
        assert bands is None
        return
    assert len(bands) == expected[0]
    assert math.isclose(max(b.error() for b in bands), expected[1], abs_tol=1e-9)


def test_margin_shrinks_tolerance():
    q = np.array([1010.0, 1018.5])
    assert len(solve_bands(q, q, tol=5)) == 1
    assert len(solve_bands(q, q, tol=4)) == 2


def test_bin_value_costs_match_summed_value_errors():
    from areaqnh.bands import bin_value_costs, value_errors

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
        ref = np.add.reduceat(value_errors(samples[order], np.arange(vmin, vmin + nv)), starts, axis=0)
        got = bin_value_costs(samples, inv, uniq.size, vmin, nv)
        assert np.allclose(got, ref, rtol=0, atol=1e-9), trial


def test_bin_value_costs_take_samples_beyond_the_values():
    from areaqnh.bands import bin_value_costs, value_errors

    samples = np.array([[990.2, 1001.0], [1012.7, 1020.0], [1005.0, 1005.5]])
    inv = np.array([0, 1, 1])
    vmin, nv = 1000, 10  # values 1000..1009; samples lie on both sides
    vals = np.arange(vmin, vmin + nv)
    ref = np.vstack([value_errors(samples[:1], vals).sum(0), value_errors(samples[1:], vals).sum(0)])
    assert np.allclose(bin_value_costs(samples, inv, 2, vmin, nv), ref, rtol=0, atol=1e-9)


def test_banding_options_break_exact_ties_by_the_first_value():
    from areaqnh.bands import banding_options

    # Two cells at 1012 and two at 1008: every value from 1008 to 1012 has
    # the same mean error for the one-band banding, so the lowest is kept.
    hi = np.array([1012.0, 1008.0, 1012.0, 1008.0])
    lo = hi.copy()
    for _ in range(3):
        (one,) = banding_options(hi, lo, tol=5, extra=0)[1].bands
        assert one.value == 1008
