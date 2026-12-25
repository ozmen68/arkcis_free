"""Sayısal çizim komutları."""
import numpy as np
import pytest

from pafta import cogo
from pafta.core import PaftaError


def run(*lines, start=()):
    pts, end = list(start), False
    for l in lines:
        pts, end = cogo.command(l, pts)
    return np.array(pts), end


def test_coordinates_sides_and_angles():
    p, end = run("500100,25 4400200,5", "@10 -5", "20<100", "30<+100", "10<-100", "geri", "kapat")
    assert end and p[:, 0].tolist() == pytest.approx([500100.25, 500110.25, 500130.25, 500130.25, 500100.25])
    assert p[:, 1].tolist() == pytest.approx([4400200.5, 4400195.5, 4400195.5, 4400165.5, 4400200.5])
    p, _ = run("0;0", "10,5 < 50")
    assert p[1] == pytest.approx([10.5 / 2 ** .5] * 2)
    p, _ = run("dik 4 2", "dik 1 -1", start=[(0, 0), (0, 10)])          # kuzeye giden kenar: sağ taraf doğu
    assert p[2] == pytest.approx([2, 4])


def test_arc_passes_through_three_points():
    p, _ = run("yay", start=[(-50, -50), (-10, 0), (0, 10), (10, 0)])
    assert np.hypot(*p[1:].T) == pytest.approx(10) and (p[1:, 1] > -1e-9).all() and p[-1].tolist() == [10, 0] and [0, 10] in p.tolist()
    mid = (p[1:-1] + p[2:]) / 2
    assert (10 - np.hypot(*mid.T)).max() <= .0021
    big = [(500000, 4400000), (500000, 4400020), (500020, 4400020)]
    q, _ = run("yay", start=big)
    assert np.hypot(*(q - [500010, 4400010]).T) == pytest.approx(200 ** .5, abs=1e-6)


@pytest.mark.parametrize("text,start,match", [("abc", [], "İki sayı"), ("@1 2", [], "ilk nokta"), ("5<+10", [(0, 0)], "kenar"), ("-5<10", [(0, 0)], "sıfırdan"), ("5<x", [(0, 0)], "sayı değil"),
                                              ("yay", [(0, 0), (1, 1), (2, 2)], "doğru"), ("kapat", [(0, 0)], "en az üç"), ("nan 5", [], "sayı değil")])
def test_wrong_commands_are_explained(text, start, match):
    with pytest.raises(PaftaError, match=match):
        cogo.command(text, start)
