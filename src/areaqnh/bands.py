"""Exact isobar banding for one area and one period.

Each low-level cell ``i`` carries the highest (``hi``) and lowest (``lo``)
forecast QNH over the period. A whole-hPa value ``v`` is acceptable at the
cell when ``max(hi - v, v - lo) <= tol``. Cells are ordered by their
mid-period value and cut into contiguous bands; neighbouring bands must
differ by at most ``max_diff``. Two dynamic programmes find the banding
with the fewest bands: :func:`solve_bands` breaks ties by the smallest
worst-case error, and :func:`banding_options`, which the solver uses, by
the least total mean absolute error (and can also give bandings with a
few more bands).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np

try:
    from . import _fast as _fast_mod

    _fast = None if os.environ.get("AREAQNH_NATIVE", "1") == "0" else _fast_mod
except ImportError:  # pragma: no cover - pure-Python fallback
    _fast = None

TOLERANCE_HPA = 5
MAX_NEIGHBOUR_DIFF_HPA = 5


@dataclass(frozen=True)
class Band:
    """One subdivision produced by :func:`solve_bands`."""

    value: int
    """Value chosen by the banding (may be adjusted later for neighbours)."""
    lower: int
    """Lowest whole-hPa value every cell in the band accepts."""
    upper: int
    """Highest whole-hPa value every cell in the band accepts."""
    preferred: int
    """Value in ``[lower, upper]`` with the smallest worst-case error."""
    hi: float
    """Highest forecast QNH of any cell in the band over the period."""
    lo: float
    """Lowest forecast QNH of any cell in the band over the period."""
    m_min: float
    """Smallest mid-period value in the band (sets the contour below it)."""
    m_max: float
    """Largest mid-period value in the band (sets the contour above it)."""
    n_cells: int

    def error(self, value: int | None = None) -> float:
        v = self.value if value is None else value
        return max(self.hi - v, v - self.lo)


def feasible_interval(hi: float, lo: float, tol: float = TOLERANCE_HPA) -> tuple[int, int]:
    """Whole-hPa values within ``tol`` of every value in ``[lo, hi]``."""
    return math.ceil(hi - tol - 1e-9), math.floor(lo + tol + 1e-9)


def preferred_value(hi: float, lo: float, lower: int, upper: int) -> int:
    """Value in ``[lower, upper]`` that minimises ``max(hi - v, v - lo)``."""
    return int(min(max(round((hi + lo) / 2), lower), upper))


def solve_bands(
    hi: np.ndarray,
    lo: np.ndarray,
    tol: float = TOLERANCE_HPA,
    max_diff: int = MAX_NEIGHBOUR_DIFF_HPA,
    bin_width: float = 0.1,
) -> list[Band] | None:
    """Optimal banding of cells, or ``None`` when no banding is feasible.

    Bands are returned in increasing order of mid-period QNH.
    """
    hi = np.asarray(hi, dtype=float).ravel()
    lo = np.asarray(lo, dtype=float).ravel()
    if hi.shape != lo.shape:
        raise ValueError("hi and lo must have the same shape")
    if hi.size == 0:
        return []
    if np.any(lo > hi):
        raise ValueError("lo must not exceed hi")

    mid = (hi + lo) / 2
    keys = np.floor(mid / bin_width).astype(np.int64)
    uniq, inv = np.unique(keys, return_inverse=True)
    nb = uniq.size
    bin_hi = np.full(nb, -np.inf)
    bin_lo = np.full(nb, np.inf)
    bin_mmin = np.full(nb, np.inf)
    bin_mmax = np.full(nb, -np.inf)
    bin_n = np.bincount(inv, minlength=nb)
    np.maximum.at(bin_hi, inv, hi)
    np.minimum.at(bin_lo, inv, lo)
    np.minimum.at(bin_mmin, inv, mid)
    np.maximum.at(bin_mmax, inv, mid)

    vmin = math.floor(lo.min() - tol) - 1
    vmax = math.ceil(hi.max() + tol) + 1
    values = np.arange(vmin, vmax + 1)
    nv = values.size

    # best_k[e, j], best_err[e, j]: best banding of bins [0, e) whose last
    # band takes value values[j]. Parents allow backtracking.
    best_k = np.full((nb + 1, nv), np.inf)
    best_err = np.full((nb + 1, nv), np.inf)
    parent_s = np.full((nb + 1, nv), -1, dtype=np.int64)
    parent_j = np.full((nb + 1, nv), -1, dtype=np.int64)

    shifts = np.arange(-max_diff, max_diff + 1)

    for s in range(nb):
        if s == 0:
            prev_k = np.zeros(nv)
            prev_err = np.full(nv, -np.inf)
            prev_j = np.full(nv, -1, dtype=np.int64)
        else:
            if not np.isfinite(best_k[s]).any():
                continue
            # For each value j, the best predecessor value within max_diff.
            idx = np.arange(nv)[None, :] + shifts[:, None]
            valid = (idx >= 0) & (idx < nv)
            idxc = np.clip(idx, 0, nv - 1)
            k = np.where(valid, best_k[s][idxc], np.inf)
            err = np.where(valid, best_err[s][idxc], np.inf)
            score = np.where(np.isfinite(k), k * 1e6 + err, np.inf)
            pick = np.argmin(score, axis=0)
            cols = np.arange(nv)
            prev_k = k[pick, cols]
            prev_err = err[pick, cols]
            prev_j = idxc[pick, cols]

        band_hi = -np.inf
        band_lo = np.inf
        for e in range(s + 1, nb + 1):
            band_hi = max(band_hi, bin_hi[e - 1])
            band_lo = min(band_lo, bin_lo[e - 1])
            lower, upper = feasible_interval(band_hi, band_lo, tol)
            if lower > upper:
                break
            j0, j1 = lower - vmin, upper - vmin + 1
            band_err = np.maximum(band_hi - values[j0:j1], values[j0:j1] - band_lo)
            cand_k = prev_k[j0:j1] + 1
            cand_err = np.maximum(prev_err[j0:j1], band_err)
            cur_k = best_k[e, j0:j1]
            cur_err = best_err[e, j0:j1]
            better = np.isfinite(cand_k) & (
                (cand_k < cur_k) | ((cand_k == cur_k) & (cand_err < cur_err - 1e-12))
            )
            if better.any():
                sl = np.arange(j0, j1)[better]
                best_k[e, sl] = cand_k[better]
                best_err[e, sl] = cand_err[better]
                parent_s[e, sl] = s
                parent_j[e, sl] = prev_j[j0:j1][better]

    final = np.where(np.isfinite(best_k[nb]), best_k[nb] * 1e6 + best_err[nb], np.inf)
    if not np.isfinite(final).any():
        return None

    bands: list[Band] = []
    e, j = nb, int(np.argmin(final))
    while e > 0:
        s = int(parent_s[e, j])
        sl = slice(s, e)
        band_hi = float(bin_hi[sl].max())
        band_lo = float(bin_lo[sl].min())
        lower, upper = feasible_interval(band_hi, band_lo, tol)
        bands.append(
            Band(
                value=int(values[j]),
                lower=lower,
                upper=upper,
                preferred=preferred_value(band_hi, band_lo, lower, upper),
                hi=band_hi,
                lo=band_lo,
                m_min=float(bin_mmin[sl].min()),
                m_max=float(bin_mmax[sl].max()),
                n_cells=int(bin_n[sl].sum()),
            )
        )
        e, j = s, int(parent_j[e, j])
    bands.reverse()
    return bands


# ---------------------------------------------------------------------------
# Banding options scored by mean absolute error
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Banding:
    """The lowest-error banding found for one band count."""

    bands: list[Band]
    abs_err: float
    """Sum over cells of the cell's mean absolute error over the period."""
    n_cells: int

    @property
    def mae(self) -> float:
        return self.abs_err / self.n_cells if self.n_cells else 0.0


def value_errors(samples: np.ndarray, values: np.ndarray) -> np.ndarray:
    """``(n_cells, n_values)``: each cell's mean ``|q - v|`` over its samples."""
    samples = np.asarray(samples, dtype=float)
    if samples.ndim == 1:
        samples = samples[:, None]
    out = np.zeros((samples.shape[0], values.size))
    for t in range(samples.shape[1]):
        out += np.abs(samples[:, t, None] - values[None, :])
    return out / samples.shape[1]


TIE_HPA = 1e-9
"""Costs closer than this are ties, as in the dynamic programme's updates."""


def _first_min(a: np.ndarray, axis: int | None = None):
    """Index of the first entry within :data:`TIE_HPA` of the minimum.

    A plain ``argmin`` would let rounding (about 1e-11 here) pick between
    bandings of equal cost; this keeps the first, whatever the rounding.
    All-``inf`` runs give index 0, as ``argmin`` does.
    """
    m = np.min(a, axis=axis, keepdims=axis is not None)
    return np.argmax(a <= m + TIE_HPA, axis=axis)


def bin_value_costs(
    samples: np.ndarray, inv: np.ndarray, nb: int, vmin: int, nv: int
) -> np.ndarray:
    """``(nb, nv)``: for each bin, the sum over its cells of :func:`value_errors`.

    The same numbers as summing ``value_errors(samples, vmin + arange(nv))``
    over the cells of each bin (equal up to rounding, about 1e-10), without
    the ``cells x values`` array. Every value is a whole hPa, so a sample
    ``q`` lies above value ``v`` exactly when ``floor(q) >= v``: counting
    the samples of each bin by ``floor(q)``, with their sums, gives
    ``sum |q - v|`` for every ``v`` from cumulative sums.

    ``inv`` gives each cell's bin; the values are ``vmin`` to
    ``vmin + nv - 1`` (samples may lie outside them).
    """
    samples = np.asarray(samples, dtype=float)
    if samples.ndim == 1:
        samples = samples[:, None]
    nt = samples.shape[1]
    if _fast is not None and nb > 0 and nv > 0:
        s_c = np.ascontiguousarray(samples, dtype=np.float64)
        inv_c = np.ascontiguousarray(inv, dtype=np.int64)
        out = np.empty((nb, nv), dtype=np.float64)
        _fast.bin_value_costs(s_c, inv_c, int(s_c.shape[0]), int(nt), int(nb), int(vmin), int(nv), out)
        return out
    # Offsets from vmin keep the sums small, so the differences below lose
    # almost nothing to rounding.
    q = (samples - vmin).ravel()
    k = np.floor(q).astype(np.int64)
    if k.size and (k.min() < 0 or k.max() >= nv):
        # Samples beyond the values: work on a range that holds them all,
        # then keep the columns asked for.
        below = int(min(k.min(), 0))
        wide = bin_value_costs(samples, inv, nb, vmin + below, int(max(k.max() + 1, nv)) - below)
        return wide[:, -below : -below + nv]
    b = np.repeat(np.asarray(inv, dtype=np.int64), nt)
    flat = b * nv + k
    cnt = np.bincount(flat, minlength=nb * nv).reshape(nb, nv).astype(float)
    tot = np.bincount(flat, weights=q, minlength=nb * nv).reshape(nb, nv)
    # Samples with floor(q) >= j, and their sum: suffix sums along values.
    n_ge = np.cumsum(cnt[:, ::-1], axis=1)[:, ::-1]
    s_ge = np.cumsum(tot[:, ::-1], axis=1)[:, ::-1]
    n_all, s_all = n_ge[:, :1], s_ge[:, :1]
    j = np.arange(nv, dtype=float)[None, :]
    above = s_ge - j * n_ge
    below = j * (n_all - n_ge) - (s_all - s_ge)
    return (above + below) / nt


def best_value(
    samples: np.ndarray,
    hi: float,
    lo: float,
    lower: int,
    upper: int,
    worst_weight: float = 0.0,
) -> int:
    """Value in ``[lower, upper]`` with the least mean absolute error.

    ``worst_weight`` adds that many hPa of cost per hPa of worst-case
    error, which pulls the value towards the middle of the band's range
    (more room for forecast error). Ties go to the smaller worst case.
    """
    if lower > upper:
        raise ValueError("empty interval")
    vals = np.arange(lower, upper + 1)
    if _fast is not None and samples.size > 0:
        s = np.asarray(samples, dtype=np.float64)
        if s.ndim == 1:
            s = s[:, None]
        inv0 = np.zeros(s.shape[0], dtype=np.int64)
        mae = bin_value_costs(s, inv0, 1, int(lower), int(vals.size))[0] / s.shape[0]
    else:
        mae = value_errors(samples, vals).mean(axis=0)
    worst = np.maximum(hi - vals, vals - lo)
    key = mae + worst_weight * worst
    best = np.flatnonzero(key <= key.min() + 1e-9)
    return int(vals[best[np.argmin(worst[best])]])


def _unique_keys(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``np.unique(keys, return_inverse=True)`` for whole numbers, by counting.

    The keys span a small range (a few hundred bins), so marking which
    are present and numbering them in order gives the same two arrays as
    sorting does.
    """
    first = int(keys.min())
    span = int(keys.max()) - first + 1
    if span > 4 * keys.size + 1024:
        uniq, inv = np.unique(keys, return_inverse=True)
        return uniq, inv.ravel()
    off = keys - first
    present = np.bincount(off, minlength=span) > 0
    uniq = np.flatnonzero(present) + first
    inv = (np.cumsum(present) - 1)[off]
    return uniq, inv


def banding_options(
    hi: np.ndarray,
    lo: np.ndarray,
    samples: np.ndarray | None = None,
    tol: float = TOLERANCE_HPA,
    max_diff: int = MAX_NEIGHBOUR_DIFF_HPA,
    bin_width: float = 0.1,
    extra: int = 1,
    worst_weight: float = 0.0,
) -> dict[int, Banding] | None:
    """Lowest-error banding for the fewest bands and up to ``extra`` more.

    Bands are contiguous runs of cells sorted by mid-period value, exactly
    as in :func:`solve_bands`, and must meet the same tolerance and
    neighbour rules. Among the bandings with a given number of bands, the
    one returned has the least total mean absolute error, where a cell's
    error at value ``v`` is the mean of ``|q - v|`` over ``samples`` (the
    cell's QNH at each time step; ``[hi, lo]`` when omitted).

    Returns ``{k: Banding}`` keyed by band count, or ``None`` when no
    banding is feasible.
    """
    hi = np.asarray(hi, dtype=float).ravel()
    lo = np.asarray(lo, dtype=float).ravel()
    if hi.shape != lo.shape:
        raise ValueError("hi and lo must have the same shape")
    if hi.size == 0:
        return {}
    if np.any(lo > hi):
        raise ValueError("lo must not exceed hi")
    if samples is None:
        samples = np.stack([hi, lo], axis=1)
    samples = np.asarray(samples, dtype=float).reshape(hi.size, -1)

    if extra == 0:
        all_hi = float(hi.max())
        all_lo = float(lo.min())
        lo_v, hi_v = feasible_interval(all_hi, all_lo, tol)
        if lo_v <= hi_v:
            nv_1 = hi_v - lo_v + 1
            vals_1 = np.arange(lo_v, hi_v + 1)
            inv0 = np.zeros(hi.size, dtype=np.int64)
            errs = bin_value_costs(samples, inv0, 1, lo_v, nv_1)[0]
            j_best = int(_first_min(errs))
            mae = errs / hi.size
            worst = np.maximum(all_hi - vals_1, vals_1 - all_lo)
            key = mae + worst_weight * worst
            best_i = np.flatnonzero(key <= key.min() + 1e-9)
            pref = int(vals_1[best_i[np.argmin(worst[best_i])]])
            mid = (hi + lo) / 2
            band = Band(
                value=int(vals_1[j_best]),
                lower=lo_v,
                upper=hi_v,
                preferred=pref,
                hi=all_hi,
                lo=all_lo,
                m_min=float(mid.min()),
                m_max=float(mid.max()),
                n_cells=int(hi.size),
            )
            return {1: Banding([band], float(errs[j_best]), int(hi.size))}

    mid = (hi + lo) / 2
    keys = np.floor(mid / bin_width).astype(np.int64)
    uniq, inv = _unique_keys(keys)
    nb = uniq.size
    bin_hi = np.full(nb, -np.inf)
    bin_lo = np.full(nb, np.inf)
    bin_mmin = np.full(nb, np.inf)
    bin_mmax = np.full(nb, -np.inf)
    bin_n = np.bincount(inv, minlength=nb)
    if nb <= 65536 and bin_n.min() > 0:
        # Cells gathered bin by bin (a stable sort of 16-bit keys is a
        # radix sort), then the extremes of each run: the same numbers as
        # ``np.maximum.at`` and ``np.minimum.at`` below, much faster.
        order = np.argsort(inv.astype(np.uint16), kind="stable")
        starts = np.cumsum(bin_n) - bin_n
        mid_sorted = mid[order]
        bin_hi = np.maximum.reduceat(hi[order], starts)
        bin_lo = np.minimum.reduceat(lo[order], starts)
        bin_mmin = np.minimum.reduceat(mid_sorted, starts)
        bin_mmax = np.maximum.reduceat(mid_sorted, starts)
    else:
        np.maximum.at(bin_hi, inv, hi)
        np.minimum.at(bin_lo, inv, lo)
        np.minimum.at(bin_mmin, inv, mid)
        np.maximum.at(bin_mmax, inv, mid)

    vmin = math.floor(lo.min() - tol) - 1
    vmax = math.ceil(hi.max() + tol) + 1
    values = np.arange(vmin, vmax + 1)
    nv = values.size
    cols = np.arange(nv)

    bin_cost = bin_value_costs(samples, inv, nb, vmin, nv)
    prefix = np.ascontiguousarray(np.vstack([np.zeros((1, nv)), np.cumsum(bin_cost, axis=0)]), dtype=np.float64)

    if _fast is not None:
        dp_res = _fast.banding_dp(
            np.ascontiguousarray(bin_hi, dtype=np.float64),
            np.ascontiguousarray(bin_lo, dtype=np.float64),
            prefix,
            int(nb),
            int(nv),
            float(tol),
            int(vmin),
            int(max_diff),
            int(extra),
        )
        if dp_res is None:
            return None
        out_fast: dict[int, Banding] = {}
        for k, (total, segs) in dp_res.items():
            bands: list[Band] = []
            for s, e, j in segs:
                sl = slice(s, e)
                band_hi = float(bin_hi[sl].max())
                band_lo = float(bin_lo[sl].min())
                lower, upper = feasible_interval(band_hi, band_lo, tol)
                n_c = int(bin_n[sl].sum())
                j0, j1 = lower - vmin, upper - vmin + 1
                if 0 <= j0 and j1 <= nv and n_c > 0:
                    v_sl = values[j0:j1]
                    mae = (prefix[e, j0:j1] - prefix[s, j0:j1]) / n_c
                    worst = np.maximum(band_hi - v_sl, v_sl - band_lo)
                    key = mae + worst_weight * worst
                    best = np.flatnonzero(key <= key.min() + 1e-9)
                    pref = int(v_sl[best[np.argmin(worst[best])]])
                else:
                    in_band = (inv >= s) & (inv < e)
                    pref = best_value(samples[in_band], band_hi, band_lo, lower, upper, worst_weight)
                bands.append(
                    Band(
                        value=int(values[j]),
                        lower=lower,
                        upper=upper,
                        preferred=pref,
                        hi=band_hi,
                        lo=band_lo,
                        m_min=float(bin_mmin[sl].min()),
                        m_max=float(bin_mmax[sl].max()),
                        n_cells=n_c,
                    )
                )
            out_fast[k] = Banding(bands, float(total), int(hi.size))
        return out_fast

    shifts = np.arange(-max_diff, max_diff + 1)
    sh_idx = cols[None, :] + shifts[:, None]
    sh_valid = (sh_idx >= 0) & (sh_idx < nv)
    sh_idx = np.clip(sh_idx, 0, nv - 1)

    # The cuts worth looking at. Taking as many bins as one value allows, band
    # after band from the low end, no ``i`` bands reach further than
    # ``reach[i]``; the same from the high end says how late the last ``i``
    # bands may start. (Both ignore ``max_diff``, so they leave out nothing
    # that a banding within it could use.)
    reach = _furthest(bin_hi, bin_lo, tol)
    if reach is None:
        return None
    back = _furthest(bin_hi[::-1], bin_lo[::-1], tol)
    fewest = len(reach) - 1

    out: dict[int, Banding] = {}
    kmin = None
    for k in range(fewest, nb + 1):
        # ``k`` bands: cut ``i`` lies between ``first[i]`` and ``last[i]``.
        last = [reach[min(i, fewest)] for i in range(k)] + [nb]
        first = [0] + [max(nb - back[min(k - i, fewest)], i) for i in range(1, k)] + [nb]
        layers: list[tuple[np.ndarray, np.ndarray]] = []
        cur = np.zeros((1, nv))
        for i in range(1, k + 1):
            # Best predecessor value within max_diff, for every start at once.
            if i == 1:
                pv, pj = cur, np.full((1, nv), -1, dtype=np.int64)
            else:
                cand = np.where(sh_valid[None, :, :], cur[:, sh_idx], np.inf)
                pick = _first_min(cand, axis=1)
                pv = np.take_along_axis(cand, pick[:, None, :], axis=1)[:, 0, :]
                pj = sh_idx[pick, cols[None, :]]
            lo_e, hi_e = first[i], last[i]
            cur = np.full((hi_e - lo_e + 1, nv), np.inf)
            par = np.full((hi_e - lo_e + 1, nv, 2), -1, dtype=np.int64)
            for s, row, row_j in zip(range(first[i - 1], last[i - 1] + 1), pv, pj):
                e0 = max(lo_e, s + 1)
                if e0 > hi_e or not np.isfinite(row).any():
                    continue
                # Feasible band ends: feasibility only shrinks as a band grows.
                bh = np.maximum.accumulate(bin_hi[s:hi_e])[e0 - s - 1:]
                bl = np.minimum.accumulate(bin_lo[s:hi_e])[e0 - s - 1:]
                lower, upper = np.ceil(bh - tol - 1e-9), np.floor(bl + tol + 1e-9)
                ok = lower <= upper
                n = int(ok.size if ok.all() else np.argmin(ok))
                if not n:
                    continue
                accepts = (values >= lower[:n, None]) & (values <= upper[:n, None])
                tot = np.where(accepts, row + (prefix[e0 : e0 + n] - prefix[s]), np.inf)
                seg = cur[e0 - lo_e : e0 - lo_e + n]
                better = tot < seg - TIE_HPA
                if better.any():
                    seg[better] = tot[better]
                    p = par[e0 - lo_e : e0 - lo_e + n]
                    p[..., 0][better] = s
                    p[..., 1][better] = np.broadcast_to(row_j, tot.shape)[better]
            layers.append((cur, par))
            if not np.isfinite(cur).any():
                break
        if len(layers) == k and np.isfinite(cur[-1]).any():
            kmin = k if kmin is None else kmin
            out[k] = _read_bands(
                layers, first, values, inv, samples, (bin_hi, bin_lo, bin_mmin, bin_mmax, bin_n), tol, worst_weight
            )
        if kmin is not None and k >= kmin + extra:
            break
    return out or None


def _furthest(bin_hi: np.ndarray, bin_lo: np.ndarray, tol: float) -> list[int] | None:
    """How many bins 0, 1, 2, ... bands can cover from the first, each as many as one value allows.

    Ends at the number that covers them all; ``None`` when no value fits
    some bin. No banding does better with as many bands: a band that starts
    no later ends no later.
    """
    hi, lo = bin_hi.tolist(), bin_lo.tolist()
    reach, e = [0], 0
    while e < len(hi):
        s, band_hi, band_lo = e, -math.inf, math.inf
        while e < len(hi):
            band_hi, band_lo = max(band_hi, hi[e]), min(band_lo, lo[e])
            lower, upper = feasible_interval(band_hi, band_lo, tol)
            if lower > upper:
                break
            e += 1
        if e == s:
            return None
        reach.append(e)
    return reach


def _read_bands(layers, first, values, inv, samples, bins, tol, worst_weight) -> Banding:
    """The banding behind the lowest cost in the last of ``layers``."""
    bin_hi, bin_lo, bin_mmin, bin_mmax, bin_n = bins
    cost = layers[-1][0][-1]
    j = int(_first_min(cost))
    total = float(cost[j])
    e = bin_n.size
    bands: list[Band] = []
    for i in range(len(layers), 0, -1):
        s, before = (int(v) for v in layers[i - 1][1][e - first[i], j])
        sl = slice(s, e)
        band_hi = float(bin_hi[sl].max())
        band_lo = float(bin_lo[sl].min())
        lower, upper = feasible_interval(band_hi, band_lo, tol)
        in_band = (inv >= s) & (inv < e)
        pref = best_value(samples[in_band], band_hi, band_lo, lower, upper, worst_weight)
        bands.append(
            Band(
                value=int(values[j]),
                lower=lower,
                upper=upper,
                preferred=pref,
                hi=band_hi,
                lo=band_lo,
                m_min=float(bin_mmin[sl].min()),
                m_max=float(bin_mmax[sl].max()),
                n_cells=int(bin_n[sl].sum()),
            )
        )
        e, j = s, before
    bands.reverse()
    return Banding(bands, total, int(inv.size))
