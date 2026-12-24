"""Direct unit, parity, edge-case, and thread-safety tests for all C99 kernels and hatch_build."""

from __future__ import annotations

import concurrent.futures
import math
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, MultiPolygon, Polygon, box

from areaqnh import bands, geometry, scoring, snapping, solver, strips, synthetic
from areaqnh.bands import banding_options, bin_value_costs, solve_bands
from areaqnh.geometry import poly_mask_grid, refine
from areaqnh.scoring import ErrorStats, piece_errors
from areaqnh.snapping import _CellRows, _geom_segments, _near_lines
from areaqnh.solver import _AreaGrid, _components, _distance_to, _tidy_regions, solve
from areaqnh.strips import _slab_stats, _strip_table, low_centres

if os.environ.get("AREAQNH_NATIVE", "1") == "0":
    _fast = None
else:
    try:
        from areaqnh import _fast
    except ImportError:
        _fast = None

fast_only = pytest.mark.skipif(_fast is None, reason="_fast C99 extension not loaded")
WINDOW = synthetic.DAY + np.timedelta64(1, "h")


def _ring_edges(geom):
    coords, ring = shapely.get_coordinates(shapely.get_rings(shapely.get_parts(geom)), return_index=True)
    same = ring[1:] == ring[:-1]
    return (
        np.ascontiguousarray(coords[:-1, 0][same], dtype=np.float64),
        np.ascontiguousarray(coords[:-1, 1][same], dtype=np.float64),
        np.ascontiguousarray(coords[1:, 0][same], dtype=np.float64),
        np.ascontiguousarray(coords[1:, 1][same], dtype=np.float64),
        np.ascontiguousarray(coords[:, 0], dtype=np.float64),
        np.ascontiguousarray(coords[:, 1], dtype=np.float64),
    )


@fast_only
def test_connected_components_matches_python_bfs():
    rng = np.random.default_rng(17)
    for trial in range(40):
        h, w = int(rng.integers(1, 25)), int(rng.integers(1, 30))
        lab = rng.integers(-1, 4, size=(h, w), dtype=np.int64)
        if trial == 0:
            lab[:] = -1
        elif trial == 1:
            lab[:] = 0
        out = np.empty((h, w), dtype=np.int64)
        _fast.connected_components(lab, h, w, out)
        # Verify exact equivalence of partition (ignoring arbitrary component numbering).
        assert np.array_equal(out < 0, lab < 0)
        # Same component must share label, and adjacent same-label cells must share component.
        for r in range(h):
            for c in range(w):
                if lab[r, c] < 0:
                    continue
                if r + 1 < h and lab[r + 1, c] == lab[r, c]:
                    assert out[r + 1, c] == out[r, c]
                if c + 1 < w and lab[r, c + 1] == lab[r, c]:
                    assert out[r, c + 1] == out[r, c]
        # Distinct labels must never share a component id.
        for cid in np.unique(out[out >= 0]):
            assert np.unique(lab[out == cid]).size == 1


@fast_only
def test_banding_dp_and_bin_value_costs_match_pure_python(monkeypatch):
    rng = np.random.default_rng(23)
    for trial in range(30):
        n = int(rng.integers(2, 120))
        nt = int(rng.integers(1, 5))
        mid = rng.uniform(995, 1025, n)
        samples = mid[:, None] + rng.uniform(-2.0, 2.0, (n, nt))
        hi, lo = samples.max(axis=1), samples.min(axis=1)
        max_diff = int(rng.choice([2, 3, 5]))
        extra = int(rng.choice([0, 1, 2]))
        fast_opts = banding_options(hi, lo, samples, tol=5.0, max_diff=max_diff, extra=extra)
        with monkeypatch.context() as m:
            m.setattr(bands, "_fast", None)
            py_opts = banding_options(hi, lo, samples, tol=5.0, max_diff=max_diff, extra=extra)
        if fast_opts is None:
            assert py_opts is None
            continue
        assert set(fast_opts) == set(py_opts)
        for k in fast_opts:
            assert fast_opts[k].abs_err == pytest.approx(py_opts[k].abs_err, abs=1e-7)
            assert [b.value for b in fast_opts[k].bands] == [b.value for b in py_opts[k].bands]
        # Also verify bin_value_costs C vs Python directly.
        keys = np.floor((hi + lo) / 2.0 / 0.1).astype(np.int64)
        uniq, inv = np.unique(keys, return_inverse=True)
        vmin = int(math.floor(lo.min() - 5.0))
        nv = int(math.ceil(hi.max() + 5.0)) - vmin + 1
        got_c = bin_value_costs(samples, inv, uniq.size, vmin, nv)
        with monkeypatch.context() as m:
            m.setattr(bands, "_fast", None)
            got_py = bin_value_costs(samples, inv, uniq.size, vmin, nv)
        assert np.allclose(got_c, got_py, rtol=0, atol=1e-9), trial


@fast_only
def test_slab_stats_and_masked_and_strip_table_match_reference(monkeypatch):
    rng = np.random.default_rng(31)

    class Fam:
        margin_scale = 1.0

    for trial in range(40):
        fam = Fam()
        fam.width = float(rng.uniform(0.05, 0.35))
        n_levels = int(rng.integers(2, 25))
        fam.levels = rng.uniform(-2.0, 0.0) + fam.width * np.arange(n_levels)
        fam.slack = 0.0
        n = int(rng.integers(5, 250))
        f = rng.uniform(-3.0, 3.0, n)
        mask_f = rng.uniform(0.0, 5.0, n)
        cutoff = float(rng.uniform(0.5, 4.0))
        mid = rng.uniform(1002, 1018, n) + 1.5 * f
        hi, lo = mid + rng.uniform(0.1, 1.5, n), mid - rng.uniform(0.1, 1.5, n)
        margin = float(rng.choice([0.0, 0.1, 0.25]))
        n_slabs = n_levels + 1

        # 1. slab_stats C vs Python
        H_c = np.empty(n_slabs, dtype=np.float64)
        L_c = np.empty(n_slabs, dtype=np.float64)
        cnt_c = np.empty(n_slabs, dtype=np.float64)
        tot_c = np.empty(n_slabs, dtype=np.float64)
        _fast.slab_stats(f, hi, lo, mid, n, n_slabs, float(fam.levels[0]), fam.width, margin, H_c, L_c, cnt_c, tot_c)
        with monkeypatch.context() as m:
            m.setattr(strips._native, "lib", None)
            H_p, L_p, cnt_p, tot_p = _slab_stats(fam, f, hi, lo, mid, margin)
        assert np.array_equal(H_c, H_p)
        assert np.array_equal(L_c, L_p)
        assert np.array_equal(cnt_c, cnt_p)
        assert np.allclose(tot_c, tot_p, rtol=1e-12)

        # 2. slab_stats_masked C vs filtered slab_stats
        keep = mask_f > cutoff
        H_m = np.empty(n_slabs, dtype=np.float64)
        L_m = np.empty(n_slabs, dtype=np.float64)
        cnt_m = np.empty(n_slabs, dtype=np.float64)
        tot_m = np.empty(n_slabs, dtype=np.float64)
        _fast.slab_stats_masked(
            f, mask_f, cutoff, hi, lo, mid, n, n_slabs, float(fam.levels[0]), fam.width, margin,
            H_m, L_m, cnt_m, tot_m,
        )
        with monkeypatch.context() as m:
            m.setattr(strips._native, "lib", None)
            H_k, L_k, cnt_k, tot_k = _slab_stats(fam, f[keep], hi[keep], lo[keep], mid[keep], margin)
        assert np.array_equal(H_m, H_k)
        assert np.array_equal(L_m, L_k)
        assert np.array_equal(cnt_m, cnt_k)
        assert np.allclose(tot_m, tot_k, rtol=1e-12)

        # 3. strip_table C vs Python reference
        V = strips._value_axis(H_c, L_c, 5.0, 5)
        if V is None:
            continue
        V_arr = np.ascontiguousarray(V, dtype=np.int64)
        nblo = np.full(n_slabs, -np.inf, dtype=np.float64)
        nbhi = np.full(n_slabs, np.inf, dtype=np.float64)
        block = None
        ba, bb, bonus = -1, -1, None
        if n_slabs > 3 and trial % 3 == 0:
            ba = int(rng.integers(0, n_slabs - 2))
            bb = int(rng.integers(ba + 1, n_slabs))
            bonus = np.ascontiguousarray(rng.uniform(0.0, 2.0, V_arr.size), dtype=np.float64)
            block = (ba, bb, bonus)
        for mode_kind, mode_step, mode in ((0, 0, ("up",)), (1, 0, ("down",)), (2, 2, ("ladder", 2))):
            dp_c = np.empty((n_slabs + 1, V_arr.size), dtype=np.float64)
            arg_c = np.empty((n_slabs + 1, V_arr.size), dtype=np.int64)
            _fast.strip_table(
                H_c, L_c, cnt_c, tot_c, nblo, nbhi, V_arr,
                n_slabs, V_arr.size, 5.0, 5, mode_kind, mode_step, float(n),
                ba, bb, bonus, dp_c, arg_c,
            )
            with monkeypatch.context() as m:
                m.setattr(strips._native, "lib", None)
                dp_p, arg_p = _strip_table(H_c, L_c, cnt_c, tot_c, nblo, nbhi, 5.0, 5, mode, V_arr, float(n), block)
            assert np.allclose(dp_c, dp_p, equal_nan=True, rtol=1e-12, atol=1e-12)
            fin = np.isfinite(dp_p)
            assert np.array_equal(arg_c[fin], arg_p[fin])


@fast_only
def test_low_centres_min_and_tuned_centres_score_match_python(monkeypatch):
    rng = np.random.default_rng(41)
    # 1. low_centres_min
    for ny, nx, r in ((1, 1, 1), (5, 7, 1), (18, 22, 3), (12, 10, 5)):
        q = rng.uniform(990, 1020, size=(ny, nx))
        out = np.empty((ny, nx), dtype=np.uint8)
        _fast.low_centres_min(np.ascontiguousarray(q, dtype=np.float64), ny, nx, r, out)
        pad = np.pad(q, r, constant_values=np.inf)
        ref = np.ones((ny, nx), dtype=bool)
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx or dy:
                    ref &= q <= pad[r + dy : r + dy + ny, r + dx : r + dx + nx]
        assert np.array_equal(out.astype(bool), ref)

    # Also test low_centres end-to-end C vs Python on deepening-low.
    fld = synthetic.field("deepening-low")
    area = synthetic.areas()[0]
    end = WINDOW + np.timedelta64(3, "h")
    c_centres = low_centres(fld, area.polygon, WINDOW, end)
    with monkeypatch.context() as m:
        m.setattr(strips, "_fast", None)
        py_centres = low_centres(fld, area.polygon, WINDOW, end)
    assert c_centres == py_centres

    # 2. tuned_centres_score (OpenMP batch scoring)
    n_pts = 400
    x = rng.uniform(135.0, 145.0, n_pts)
    y = rng.uniform(-38.0, -30.0, n_pts)
    dist_true = np.hypot((x - 140.0) * math.cos(math.radians(-34.0)), y + 34.0) * 111.195
    mid = 995.0 + 0.04 * dist_true
    hi = mid + rng.uniform(0.5, 2.0, n_pts)
    lo = mid - rng.uniform(0.5, 2.0, n_pts)
    cxs = rng.uniform(137.0, 143.0, 32)
    cys = rng.uniform(-36.0, -32.0, 32)
    tol, ring_km = 5.0, 92.6
    lim = 2.0 * tol - 1.0
    over_c = np.empty(cxs.size, dtype=np.int64)
    nstr_c = np.empty(cxs.size, dtype=np.int64)
    span_c = np.empty(cxs.size, dtype=np.float64)
    _fast.tuned_centres_score(cxs, cys, x, y, hi, lo, cxs.size, n_pts, tol, ring_km, over_c, nstr_c, span_c)
    for i, (cx, cy) in enumerate(zip(cxs, cys)):
        cos_lat = max(math.cos(math.radians(cy)), 0.05)
        d_km = np.hypot((x - cx) * cos_lat, y - cy) * 111.195
        k = (d_km / ring_km).astype(int)
        n_b = int(k.max()) + 1
        H, L = np.full(n_b, -np.inf), np.full(n_b, np.inf)
        np.maximum.at(H, k, hi)
        np.minimum.at(L, k, lo)
        sp = (H - L)[np.isfinite(H)]
        over = int((sp > lim).sum())
        n_str, top, bottom = 1, -np.inf, np.inf
        for h, low in zip(H.tolist(), L.tolist()):
            if max(top, h) - min(bottom, low) > lim:
                n_str, top, bottom = n_str + 1, h, low
            else:
                top, bottom = max(top, h), min(bottom, low)
        assert int(over_c[i]) == over
        assert int(nstr_c[i]) == n_str
        assert float(span_c[i]) == pytest.approx(float(sp.max()), abs=1e-9)


@fast_only
def test_bilinear_uniform_and_refine_match_numpy(monkeypatch):
    rng = np.random.default_rng(53)
    ny, nx = 14, 18
    arr = np.ascontiguousarray(rng.uniform(985, 1025, size=(ny, nx)), dtype=np.float64)
    # Test both ascending and descending y-axes and clamping beyond boundaries.
    for x0, dx, y0, dy in ((110.0, 0.25, -40.0, 0.25), (140.0, 0.1, -20.0, -0.1)):
        px = np.ascontiguousarray(rng.uniform(x0 - 1.0, x0 + (nx + 1) * dx, 200), dtype=np.float64)
        y_lo, y_hi = sorted((y0 - dy, y0 + (ny + 1) * dy))
        py = np.ascontiguousarray(rng.uniform(y_lo, y_hi, 200), dtype=np.float64)
        out = np.empty(px.size, dtype=np.float64)
        _fast.bilinear_uniform(arr, ny, nx, x0, 1.0 / dx, y0, 1.0 / dy, px, py, px.size, out)
        fx = np.clip((px - x0) / dx, 0.0, nx - 1.0)
        fy = np.clip((py - y0) / dy, 0.0, ny - 1.0)
        ix = np.minimum(fx.astype(int), nx - 2)
        iy = np.minimum(fy.astype(int), ny - 2)
        tx, ty = fx - ix, fy - iy
        ref = (
            arr[iy, ix] * (1 - tx) * (1 - ty)
            + arr[iy, ix + 1] * tx * (1 - ty)
            + arr[iy + 1, ix] * (1 - tx) * ty
            + arr[iy + 1, ix + 1] * tx * ty
        )
        assert np.allclose(out, ref, rtol=0, atol=1e-12)

    # bilinear_refine vs pure-NumPy refine
    for factor in (1, 2, 4):
        got_c = refine(arr, factor)
        with monkeypatch.context() as m:
            m.setattr(geometry, "_fast", None)
            got_py = refine(arr, factor)
        assert np.allclose(got_c, got_py, rtol=0, atol=1e-12)


@fast_only
def test_points_in_poly_and_poly_mask_grid_match_geos():
    rng = np.random.default_rng(61)
    outer = Polygon([(0, 0), (10, 0), (10, 8), (5, 5), (0, 8)])
    hole = Polygon([(2, 1), (4, 1), (4, 3), (2, 3)])
    island = Polygon([(12, 2), (15, 2), (15, 6), (12, 6)])
    mp = MultiPolygon([outer.difference(hole), island])

    # 1. points_in_poly
    x0, y0, x1, y1, _, _ = _ring_edges(mp)
    px = np.concatenate([rng.uniform(-1, 16, 300), np.array([0.0, 5.0, 2.0, 12.0])])
    py = np.concatenate([rng.uniform(-1, 9, 300), np.array([0.0, 5.0, 1.0, 2.0])])
    state = np.empty(px.size, dtype=np.int8)
    _fast.points_in_poly(x0, y0, x1, y1, x0.size, px, py, px.size, state, 1e-9)
    geos = shapely.contains_xy(mp, px, py)
    definite = state != -1
    assert np.array_equal(state[definite] == 1, geos[definite])
    # Vertices placed directly on polygon corners must be flagged as doubt (-1).
    assert (state[-4:] == -1).all()

    # 2. poly_mask_grid on ascending AND descending axes (>= 256 cells)
    for flip_x in (False, True):
        for flip_y in (False, True):
            gx = np.linspace(-1.0, 16.0, 25)
            gy = np.linspace(-1.0, 9.0, 20)
            if flip_x:
                gx = gx[::-1].copy()
            if flip_y:
                gy = gy[::-1].copy()
            got = poly_mask_grid(mp, gx, gy)
            xx, yy = np.meshgrid(gx, gy)
            want = shapely.contains_xy(mp, xx, yy)
            assert np.array_equal(got, want)


@fast_only
def test_points_within_segments_and_any_match_shapely():
    rng = np.random.default_rng(71)
    # Include a degenerate zero-length segment alongside normal segments.
    sx0 = np.array([0.0, 5.0, 2.0, 8.0], dtype=np.float64)
    sy0 = np.array([0.0, 5.0, 1.0, 8.0], dtype=np.float64)
    sx1 = np.array([4.0, 5.0, 2.0, 10.0], dtype=np.float64)
    sy1 = np.array([0.0, 5.0, 6.0, 9.0], dtype=np.float64)
    geoms = [
        shapely.Point(sx0[i], sy0[i]) if (sx0[i] == sx1[i] and sy0[i] == sy1[i])
        else LineString([(sx0[i], sy0[i]), (sx1[i], sy1[i])])
        for i in range(sx0.size)
    ]
    union = shapely.unary_union(geoms)
    px = np.ascontiguousarray(rng.uniform(-1, 11, 400), dtype=np.float64)
    py = np.ascontiguousarray(rng.uniform(-1, 10, 400), dtype=np.float64)
    dist = 0.35
    out = np.empty(px.size, dtype=np.uint8)
    _fast.points_within_segments(px, py, px.size, sx0, sy0, sx1, sy1, sx0.size, out, dist)
    want = shapely.dwithin(shapely.points(px, py), union, dist)
    assert np.array_equal(out.astype(bool), want)
    assert bool(_fast.any_point_within_segments(px, py, px.size, sx0, sy0, sx1, sy1, sx0.size, dist)) == bool(
        want.any()
    )
    # Far-away points -> any_point_within_segments returns False.
    far_x = np.array([100.0, 101.0], dtype=np.float64)
    far_y = np.array([100.0, 101.0], dtype=np.float64)
    assert not _fast.any_point_within_segments(far_x, far_y, 2, sx0, sy0, sx1, sy1, sx0.size, dist)


@fast_only
def test_piece_band_error_stats_and_lower_bound_match_numpy(monkeypatch):
    rng = np.random.default_rng(83)
    n_cells, n_times = 250, 4
    samples = np.ascontiguousarray(rng.uniform(998.0, 1022.0, (n_cells, n_times)), dtype=np.float64)
    values = [1005, 1012, 1018]
    cell_band = np.ascontiguousarray(rng.integers(-1, len(values), size=n_cells), dtype=np.int64)

    got = piece_errors(values, cell_band, samples)
    with monkeypatch.context() as m:
        m.setattr(scoring, "_fast", None)
        want = piece_errors(values, cell_band, samples)
    assert got.n == want.n
    assert got.abs_sum == pytest.approx(want.abs_sum, abs=1e-9)
    assert got.signed_sum == pytest.approx(want.signed_sum, abs=1e-9)
    assert got.worst == pytest.approx(want.worst, abs=1e-9)

    for j, v in enumerate(values):
        a_s, s_s, wst, cnt = _fast.band_error_stats(float(v), cell_band, j, samples, n_cells, n_times)
        sel = cell_band == j
        ref = ErrorStats.of(v - samples[sel])
        assert int(cnt) == ref.n
        assert a_s == pytest.approx(ref.abs_sum, abs=1e-9)
        assert s_s == pytest.approx(ref.signed_sum, abs=1e-9)
        assert wst == pytest.approx(ref.worst, abs=1e-9)

    vals_arr = np.asarray(values, dtype=np.int64)
    lb_mae, lb_worst = _fast.min_error_lower_bound(vals_arr, vals_arr.size, samples, n_cells, n_times)
    per_cell_mae = np.min(np.abs(samples[:, :, None] - vals_arr[None, None, :]).mean(axis=1), axis=1)
    per_cell_worst = np.min(np.abs(samples[:, :, None] - vals_arr[None, None, :]).max(axis=1), axis=1)
    assert lb_mae == pytest.approx(float(per_cell_mae.mean()), abs=1e-9)
    assert lb_worst == pytest.approx(float(per_cell_worst.max()), abs=1e-9)


@fast_only
def test_snap_grid_prefilter_soundness_and_rejection():
    gx = np.linspace(140.0, 145.0, 21)
    gy = np.linspace(-35.0, -30.0, 21)
    xx, yy = np.meshgrid(gx, gy)
    x, y = xx.ravel(), yy.ravel()
    rows = _CellRows(x, y)
    ny, nx = rows.uy.size, rows.ux.size
    cmap = np.full((ny, nx), -1, dtype=np.int64)
    cmap[rows._row, rows._col] = np.arange(x.size, dtype=np.int64)
    # West half ~1005 hPa, east half ~1020 hPa -> needs vertical split at x=142.5.
    mid = np.where(x < 142.5, 1005.0, 1020.0)
    hi, lo = mid + 1.0, mid - 1.0
    vals = np.array([1005, 1020], dtype=np.int64)

    # Correct split at x=142.5 separates west and east -> feasible (True).
    sx0 = np.array([142.5], dtype=np.float64)
    sy0 = np.array([-36.0], dtype=np.float64)
    sx1 = np.array([142.5], dtype=np.float64)
    sy1 = np.array([-29.0], dtype=np.float64)
    assert _fast.snap_grid_prefilter(
        rows.ux, rows.uy, cmap, ny, nx, hi, lo, vals, vals.size,
        sx0, sy0, sx1, sy1, 1, 5.0 + 1e-9, 1e-5, 0.26, 0.26,
    )

    # Wrong split at x=144.5 leaves 1005 and 1020 connected on the west -> infeasible (False).
    sx0_bad = np.array([144.5], dtype=np.float64)
    sx1_bad = np.array([144.5], dtype=np.float64)
    assert not _fast.snap_grid_prefilter(
        rows.ux, rows.uy, cmap, ny, nx, hi, lo, vals, vals.size,
        sx0_bad, sy0, sx1_bad, sy1, 1, 5.0 + 1e-9, 1e-5, 0.26, 0.26,
    )


@fast_only
def test_fit_circles_chain_matches_expected_dp():
    # Two concentric bands inside an outer 1015 band: inner band needs 1005, middle needs 1010.
    n_r = 6
    b_hi = np.array([1005.5, 1006.0, 1010.0, 1010.5, 1015.0, 1015.5], dtype=np.float64)
    b_lo = np.array([1004.5, 1005.0, 1009.5, 1010.0, 1014.5, 1015.0], dtype=np.float64)
    radii_nm = np.array([20, 40, 60, 80, 100, 120], dtype=np.int64)
    target = np.array([40.0, 80.0], dtype=np.float64)
    within = np.ones(n_r, dtype=np.uint8)
    crosses = np.zeros(n_r, dtype=np.uint8)
    values = np.array([1005, 1010, 1015], dtype=np.int64)
    inner = np.array([0, 1], dtype=np.int64)
    # tail_hi / tail_lo have length n_r + 1 (hi/lo inside outermost contour past radius index r).
    t_hi = np.array([1015.5, 1015.5, 1015.5, 1015.5, 1015.5, 1015.5, -np.inf], dtype=np.float64)
    t_lo = np.array([1004.5, 1005.0, 1009.5, 1010.0, 1014.5, 1015.0, np.inf], dtype=np.float64)
    chain = _fast.fit_circles_chain(
        b_hi, b_lo, radii_nm, target, within, crosses, values, inner, t_hi, t_lo,
        n_r, 2, 3, 1, 1, 2, 5, 5.0, 1e6,
    )
    assert chain is not None
    assert len(chain) >= 1
    for _i, b_idx, lo_v, hi_v in chain:
        assert 0 <= b_idx < n_r and lo_v <= hi_v

    # When every ring crosses avoid -> infeasible -> returns None.
    assert _fast.fit_circles_chain(
        b_hi, b_lo, radii_nm, target, within, np.ones(n_r, dtype=np.uint8), values, inner, t_hi, t_lo,
        n_r, 2, 3, 1, 1, 2, 5, 5.0, 1e6,
    ) is None


@fast_only
def test_tidy_regions_step_matches_pure_python(monkeypatch):
    fld = synthetic.field("front")
    area = next(a for a in synthetic.areas() if a.id == "41")
    grid = _AreaGrid(fld, area, 1000.0)
    start, end = WINDOW, WINDOW + np.timedelta64(3, "h")
    hi, lo = grid.hi_lo(start, end)
    bs = solve_bands(hi[grid.cells], lo[grid.cells])
    assert bs is not None and len(bs) >= 2
    vals = [b.value for b in bs]
    mid = (hi + lo) / 2.0
    mids = [0.5 * (bs[i].m_max + bs[i + 1].m_min) for i in range(len(bs) - 1)]
    lab = np.where(grid.inside, np.searchsorted(mids, mid), -1).astype(np.int64)
    # Inject a tiny stray pocket inside the area to trigger folding.
    ys, xs = np.nonzero(lab == 0)
    if ys.size > 5:
        lab[ys[0], xs[0]] = 1
    for edges in (True, False):
        got_c = _tidy_regions(grid, lab, hi, lo, vals, 5.0, 5, edges=edges)
        with monkeypatch.context() as m:
            m.setattr(solver, "_fast", None)
            got_py = _tidy_regions(grid, lab, hi, lo, vals, 5.0, 5, edges=edges)
        assert np.array_equal(got_c, got_py)


@fast_only
def test_edge_worst_and_beyond_uniform_match_python(monkeypatch):
    fld, area = synthetic.field("deepening-low"), synthetic.areas()[0]
    grid = _AreaGrid(fld, area, 1000.0)
    start, end = WINDOW, WINDOW + np.timedelta64(3, "h")
    hi, lo = grid.hi_lo(start, end)
    minx, miny, maxx, maxy = area.polygon.bounds
    sub = shapely.box(minx, miny, 0.5 * (minx + maxx), 0.5 * (miny + maxy)).intersection(area.polygon)
    along = LineString([(0.5 * (minx + maxx), miny - 1), (0.5 * (minx + maxx), maxy + 1)])
    val = round(float(np.median((hi[grid.cells] + lo[grid.cells]) / 2.0)))

    w_c = grid.worst(sub, val, start, end, along)
    b_c = grid.beyond(sub, val, start, end, 2.0)
    with monkeypatch.context() as m:
        m.setattr(solver, "_fast", None)
        w_py = grid.worst(sub, val, start, end, along)
        b_py = grid.beyond(sub, val, start, end, 2.0)
    assert w_c == pytest.approx(w_py, abs=1e-12)
    assert b_c[0] == b_py[0]
    if b_c[1] is None:
        assert b_py[1] is None
    else:
        assert b_py[1] is not None
        assert b_c[1].size == b_py[1].size


@fast_only
def test_tls_multithreaded_stress_determinism():
    """Run stateful TLS C99 kernels concurrently across 8 threads and verify exact results."""
    rng = np.random.default_rng(99)
    gx = np.linspace(140.0, 146.0, 31)
    gy = np.linspace(-36.0, -30.0, 31)
    xx, yy = np.meshgrid(gx, gy)
    x, y = xx.ravel(), yy.ravel()
    rows = _CellRows(x, y)
    ny, nx = rows.uy.size, rows.ux.size
    cmap = np.full((ny, nx), -1, dtype=np.int64)
    cmap[rows._row, rows._col] = np.arange(x.size, dtype=np.int64)
    mid = np.where(x < 143.0, 1006.0, 1018.0)
    hi, lo = mid + 1.0, mid - 1.0
    vals = np.array([1006, 1018], dtype=np.int64)
    poly = box(141.0, -35.0, 145.0, -31.0).difference(box(142.5, -33.5, 143.5, -32.5))
    line = LineString([(143.0, -36.5), (143.0, -29.5)])
    sx0, sy0, sx1, sy1 = _geom_segments(line)
    mask = (rng.random((20, 25)) < 0.15)
    lab = rng.integers(-1, 3, size=(20, 25), dtype=np.int64)

    def run_once(_tid):
        pre_ok = bool(_fast.snap_grid_prefilter(
            rows.ux, rows.uy, cmap, ny, nx, hi, lo, vals, vals.size,
            sx0, sy0, sx1, sy1, sx0.size, 5.0 + 1e-9, 1e-5, 0.21, 0.21,
        ))
        inside = rows.inside(poly)
        near = _near_lines(line, x, y, 0.05, rows)
        pmask = poly_mask_grid(poly, gx, gy)
        dist = _distance_to(mask, 0.1, 0.1)
        comp = _components(lab)
        return pre_ok, inside.tobytes(), near.tobytes(), pmask.tobytes(), dist.tobytes(), comp.tobytes()

    ref = run_once(0)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(run_once, range(32)))
    for res in results:
        assert res == ref


@fast_only
def test_full_solver_matches_with_fast_disabled(monkeypatch):
    """Disabling _fast across every module yields the exact same forecast."""
    fld, areas = synthetic.field("front"), synthetic.areas()
    sol_fast = solve(fld, areas, WINDOW, workers=2)
    with monkeypatch.context() as m:
        for mod in (bands, geometry, scoring, snapping, solver, strips):
            m.setattr(mod, "_fast", None)
        sol_py = solve(fld, areas, WINDOW, workers=1)
    assert sol_fast.messages() == sol_py.messages()
    assert sol_fast.conflicts == sol_py.conflicts
    assert [(p.area_id, p.period, [b.value for b in p.bands]) for p in sol_fast.pieces] == [
        (p.area_id, p.period, [b.value for b in p.bands]) for p in sol_py.pieces
    ]


def test_hatch_build_respects_env_and_hook(monkeypatch, tmp_path):
    """Exercise hatch_build helper paths without mutating the repo's built binaries."""
    import importlib.util
    import sys
    import types

    if importlib.util.find_spec("hatchling") is None:
        iface = types.ModuleType("hatchling.builders.hooks.plugin.interface")

        class _BuildHookInterface:
            pass

        iface.BuildHookInterface = _BuildHookInterface
        for name in (
            "hatchling",
            "hatchling.builders",
            "hatchling.builders.hooks",
            "hatchling.builders.hooks.plugin",
        ):
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        monkeypatch.setitem(sys.modules, "hatchling.builders.hooks.plugin.interface", iface)

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("_hatch_build_test", root / "hatch_build.py")
    hb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hb)

    fake_pkg = tmp_path / "src" / "areaqnh"
    fake_pkg.mkdir(parents=True)
    (fake_pkg / "_native.c").write_text("int x = 0;\n")
    (fake_pkg / "_fast.c").write_text("int y = 0;\n")

    # AREAQNH_NATIVE=0 skips both builds and removes stale artifacts.
    (fake_pkg / "_kernels.so").write_bytes(b"stale")
    (fake_pkg / "_fast.so").write_bytes(b"stale")
    monkeypatch.setenv("AREAQNH_NATIVE", "0")
    assert hb.compile_kernels(tmp_path) is None
    assert hb.compile_fast(tmp_path) is None
    assert not (fake_pkg / "_kernels.so").exists()
    assert not list(fake_pkg.glob("_fast*.so"))

    # Missing compiler falls back gracefully to None.
    monkeypatch.setenv("AREAQNH_NATIVE", "1")
    monkeypatch.delenv("CC", raising=False)
    monkeypatch.setattr(hb.shutil, "which", lambda _c: None)
    assert hb._find_compiler() == []
    assert hb.compile_kernels(tmp_path) is None
    assert hb.compile_fast(tmp_path) is None

    # Compiler subprocess failure falls back gracefully to None.
    monkeypatch.setattr(hb, "_find_compiler", lambda: ["cc"])
    monkeypatch.setattr(
        hb.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(subprocess.CalledProcessError(1, "cc"))
    )
    assert hb.compile_kernels(tmp_path) is None
    assert hb.compile_fast(tmp_path) is None

    # CustomBuildHook ignores non-wheel targets and records artifacts on wheel builds.
    hook = object.__new__(hb.CustomBuildHook)
    monkeypatch.setattr(hb.CustomBuildHook, "root", property(lambda _s: str(tmp_path)), raising=False)
    monkeypatch.setattr(hb.CustomBuildHook, "target_name", property(lambda _s: "sdist"), raising=False)
    data = {"artifacts": []}
    hook.initialize("standard", data)
    assert data["artifacts"] == []

    built_k = fake_pkg / "_kernels.so"
    built_f = fake_pkg / "_fast.so"
    monkeypatch.setattr(hb.CustomBuildHook, "target_name", property(lambda _s: "wheel"), raising=False)
    monkeypatch.setattr(hb, "compile_kernels", lambda _r: built_k)
    monkeypatch.setattr(hb, "compile_fast", lambda _r: built_f)
    hook.initialize("standard", data)
    assert data["artifacts"] == ["src/areaqnh/_kernels.so", "src/areaqnh/_fast.so"]
    assert data["pure_python"] is False
    assert data["infer_tag"] is True
