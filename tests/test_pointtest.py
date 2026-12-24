"""The point test only leaves out drawings that can't win, so every forecast is as it is without it."""

import pytest

from areaqnh import native, synthetic
from areaqnh.faces import Cutter
from areaqnh.pointtest import UNKNOWN, PointTest
from areaqnh.scoring import Score

from forecasts import FORECASTS, forecast, outline


@pytest.mark.skipif(native.kernels is None, reason="needs the C code")
@pytest.mark.parametrize("name", FORECASTS)
def test_point_test_is_never_wrong(monkeypatch, name):
    """Draw everything, and hold each drawing against what the point test said of it.

    It may turn down only drawings that :meth:`Cutter.draw` turns down, and no
    score may be under its bound. Leaving out what it rules out gives the
    same forecast as drawing everything.
    """
    want = outline(forecast(name))

    said, now, seen = {}, [None], {"held": 0, "ruled out": 0, "bounded": 0}
    check, draw, total = PointTest.check, Cutter.draw, Score.total

    def record(self, parts):
        said[id(parts)] = (parts, check(self, parts))
        return UNKNOWN

    def drawn(self, parts, values):
        out = draw(self, parts, values)
        now[0] = said.get(id(parts), (None, UNKNOWN))[1]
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
    monkeypatch.setattr(Cutter, "draw", drawn)
    monkeypatch.setattr(Score, "total", scored)
    assert outline(forecast(name)) == want
    if name not in synthetic.SCENARIOS:
        assert min(seen.values()) > 0, seen


def test_point_test_without_the_c_code_says_nothing(monkeypatch):
    monkeypatch.setattr(native, "kernels", None)
    assert PointTest(None, None, None, None, [1010], 5, None).check([object()]) == UNKNOWN
