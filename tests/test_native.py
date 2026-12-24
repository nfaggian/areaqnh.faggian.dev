"""The point test, the C kernels and the banding's cut windows leave every forecast as it was."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from areaqnh import _native, snapping, strips, synthetic
from areaqnh.bands import banding_options
from areaqnh.pointtest import UNKNOWN, PointTest
from areaqnh.scoring import Score
from areaqnh.solver import solve

from hardcases import run
from hardcases.cases import CASES

ROOT = Path(__file__).resolve().parents[1]
WINDOW = synthetic.DAY + np.timedelta64(1, "h")
native = pytest.mark.skipif(_native.lib is None, reason="C kernels not built")


def _solve(name):
    if name in synthetic.SCENARIOS:
        return solve(synthetic.field(name), synthetic.areas(), WINDOW, workers=1)
    case, window = name.split("|")
    areas = [run.all_zones()[a] for a in CASES[case].area_ids()]
    return solve(
        run.load_field(case, "0.25"), areas, run.window_start(CASES[case], window), points=run.gazetteer(), workers=1,
    )


def _shape(sol):
    return sol.messages(), sol.conflicts, [
        (p.area_id, p.period, [(b.value, b.polygon.wkt) for b in p.bands], [ln.wkt for ln in p.lines if ln is not None])
        for p in sol.pieces
    ]


def _windows():
    hard = [f"{c}|{w}" for c, g, w in run.params() if g == "0.25" and c in ("bass-strait-6dec", "tc-alfred")]
    return ["front", "deepening-low", *hard]


@native
@pytest.mark.parametrize("name", _windows())
def test_point_test_is_never_wrong(monkeypatch, name):
    """Draw everything, and hold each drawing against what the point test said of it.

    It may turn down only drawings that ``straight_piece`` turns down, and no
    score may be under its bound. Leaving out what it rules out gives the
    same forecast as drawing everything.
    """
    want = _shape(_solve(name))

    said, now, seen = {}, [None], {"held": 0, "ruled out": 0, "bounded": 0}
    check, draw, total = PointTest.check, snapping.straight_piece, Score.total

    def record(self, parts):
        said[id(parts)] = (parts, check(self, parts))
        return UNKNOWN

    def drawn(*args, **kwargs):
        out = draw(*args, **kwargs)
        now[0] = said.get(id(args[9]), (None, UNKNOWN))[1]
        if now[0] is None:
            seen["ruled out"] += 1
            assert out is None, "the point test ruled out a drawing that holds"
        elif out is not None:
            seen["held"] += 1
        if out is None:
            now[0] = UNKNOWN
        return out

    def scored(self, *args, **kwargs):
        score = total(self, *args, **kwargs)
        least, now[0] = now[0], UNKNOWN
        if least is not None and least != UNKNOWN:
            seen["bounded"] += 1
            assert least <= score
        return score

    monkeypatch.setattr(PointTest, "check", record)
    monkeypatch.setattr(snapping, "straight_piece", drawn)
    monkeypatch.setattr(Score, "total", scored)
    assert _shape(_solve(name)) == want
    if name not in synthetic.SCENARIOS:
        assert min(seen.values()) > 0, seen


@native
@pytest.mark.parametrize("name", _windows())
def test_same_forecast_without_the_kernels(monkeypatch, name):
    want = _shape(_solve(name))
    monkeypatch.setattr(_native, "lib", None)
    assert _shape(_solve(name)) == want


@native
def test_strip_kernels_match_numpy(monkeypatch):
    """To the last bit: the slabs' extremes at every depth, and the strips' costs and starts."""
    rng = np.random.default_rng(5)

    class Fam:
        margin_scale = 1.0

    for trial in range(150):
        fam = Fam()
        fam.width = float(rng.uniform(0.02, 0.4))
        fam.levels = rng.uniform(-3, 0) + fam.width * np.arange(int(rng.integers(0, 40)))
        fam.slack = float(rng.choice([0.0, 0.05]))
        n = int(rng.integers(1, 400))
        f = rng.uniform(-4, 4, n)
        mid = rng.uniform(1000, 1020) + 2 * f + rng.normal(0, 1, n)
        hi, lo = mid + rng.uniform(0, 2, n), mid - rng.uniform(0, 2, n)
        k = int(rng.integers(1, 5))
        depth = rng.integers(0, k + 1, n) if trial % 2 else None
        margin = float(rng.uniform(0, 0.3))
        got = strips._slab_stats(fam, f, hi, lo, mid, margin, depth, k)
        with monkeypatch.context() as m:
            m.setattr(_native, "lib", None)
            want = strips._slab_stats(fam, f, hi, lo, mid, margin, depth, k)
            if depth is not None:
                for q in range(k):
                    deep = depth > q
                    alone = strips._slab_stats(fam, f[deep], hi[deep], lo[deep], mid[deep], margin)
                    assert all(np.allclose(a[q], b, rtol=1e-12) for a, b in zip(want, alone))
        for a, b in zip(got[:3], want[:3]):
            assert np.array_equal(a, b)
        assert np.allclose(got[3], want[3], rtol=1e-12)

        H, L, count, total = (a if a.ndim == 1 else a[0] for a in got)
        V = strips._value_axis(H, L, 5, 5)
        if V is None:
            continue
        free = np.full(H.size, -np.inf), np.full(H.size, np.inf)
        block = None
        if H.size > 3 and trial % 3 == 0:
            a = int(rng.integers(0, H.size - 2))
            block = (a, int(rng.integers(a + 1, H.size)), rng.uniform(0, 3, V.size))
        for mode in (("up",), ("down",), ("ladder", 2)):
            args = (H, L, count, total, *free, 5, 5, mode, V, float(n), block)
            dp, arg = strips._strip_table(*args)
            with monkeypatch.context() as m:
                m.setattr(_native, "lib", None)
                dp0, arg0 = strips._strip_table(*args)
            assert np.array_equal(dp, dp0)
            finite = np.isfinite(dp)
            assert np.array_equal(arg[finite], arg0[finite])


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


def test_banding_windows_leave_out_no_better_banding():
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


def test_kernels_from_another_source_are_not_used(tmp_path):
    """A library left over from an older checkout is ignored, as is a broken one."""
    package = tmp_path / "areaqnh"
    package.mkdir()
    for name in ("_native.py", "_native.c"):
        shutil.copy(ROOT / "src" / "areaqnh" / name, package / name)
    ask = "import _native; print(_native.lib is not None)"

    def loads(**env):
        done = subprocess.run(
            [sys.executable, "-c", ask], cwd=package, capture_output=True, text=True, check=True,
            env={k: v for k, v in os.environ.items() if k != "AREAQNH_NATIVE"} | env,
        )
        return done.stdout.strip() == "True"

    assert not loads()  # nothing built
    built = Path(_native.__file__).with_name("_kernels.so")
    if built.exists():
        shutil.copy(built, package / "_kernels.so")
        assert loads() and not loads(AREAQNH_NATIVE="0")
        with (package / "_native.c").open("a") as f:
            f.write("\n")
        assert not loads()
    (package / "_kernels.so").write_bytes(b"not a library")
    assert not loads()


def test_point_test_without_kernels_says_nothing(monkeypatch):
    monkeypatch.setattr(_native, "lib", None)
    assert PointTest(None, None, None, None, [1010], 5, None).check([object()]) == UNKNOWN
