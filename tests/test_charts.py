import numpy as np
import pandas as pd
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest

from pafta import charts, chartui
from pafta.core import PaftaError
from test_stats import app, city
from test_timeui import wait, win  # noqa: F401


def frame():
    return pd.DataFrame({"il": ["Çorum", "Ankara", "Çorum", "Iğdır", None, "İzmir"], "n": [1.0, 2, 3, 4, 5, np.nan], "k": [10, 20, 30, 40, 50, 60],
                         "tarih": pd.to_datetime(["2024-01-05", "2024-01-20", "2024-03-01", "2024-03-02", None, "2024-06-30"])})


def test_histogram_counts_everything_once():
    g = pd.DataFrame({"v": np.random.default_rng(0).normal(50, 10, 999)})
    for bins in (0, 7):
        p = charts.histogram(g, "v", bins)
        assert p.table["sayı"].sum() == 999 and sorted(np.concatenate([m.rows for m in p.marks])) == list(range(999))
        for m in p.marks:
            assert ((g["v"][m.rows] >= m.box[0] - 1e-9) & (g["v"][m.rows] <= m.box[1] + 1e-9)).all()
    assert (charts.histogram(pd.DataFrame({"v": [1, 1, 2, 3, 3]}), "v").table["sayı"] > 0).sum() == 3
    with pytest.raises(PaftaError, match="aynı"):
        charts.histogram(pd.DataFrame({"v": [2, 2]}), "v")


def test_bars():
    p = charts.bars(frame(), "il")
    assert p.y[1][0] == "Çorum" and p.table["Kayıt sayısı"].sum() == 6 and "(boş)" in p.y[1]
    assert charts.bars(frame(), "il", by_name=True).y[1] == ["Ankara", "Çorum", "Iğdır", "İzmir", "(boş)"]
    p = charts.bars(frame(), "il", "mean", "n")
    assert dict(zip(p.table["değer"], p.table["n (ortalama)"])) == {"(boş)": 5, "Iğdır": 4, "Çorum": 2, "Ankara": 2}
    many = pd.DataFrame({"c": [f"s{i}" for i in range(100)] + ["s0"] * 5, "p": ["a", "b", "c"] * 35})
    p = charts.bars(many, "c")
    assert len(p.y[1]) == charts.MAX_BARS and p.table["Kayıt sayısı"].sum() == 105 and "61" in p.note
    p = charts.bars(many, "c", split="p")
    assert [n for n, _ in p.legend] == ["a", "b", "c"] and sum(len(m.rows) for m in p.marks) == 105
    with pytest.raises(PaftaError, match="toplam"):
        charts.bars(frame(), "il", "mean", "n", "il")


def test_scatter_line_box_qq_heat():
    g = pd.DataFrame({"a": np.arange(50.0), "b": 3 - 2 * np.arange(50.0), "g": list("vwxyz") * 10})
    p = charts.scatter(g, "a", "b", "g")
    assert "R² 1,000" in p.note and p.refs[0][3] == "b = 3 - 2 · a" and [n for n, _ in p.legend][-1] == "Diğer"
    p = charts.over_time(frame(), "tarih")
    assert p.table["Kayıt sayısı"].tolist() == [2, 0, 2, 0, 0, 1]
    assert np.isnan(charts.over_time(frame(), "tarih", how="mean", value="k").table["k (ortalama)"][1])
    p = charts.box_plot(pd.DataFrame({"v": [1, 2, 3, 4, 100.0]}), "v")
    assert p.boxes[0][1:] == (1, 2, 3, 4, 4) and p.points[0].tolist() == [100]
    r = np.random.default_rng(1)
    assert "ayırt edilemiyor" in charts.normal_qq(pd.DataFrame({"v": r.normal(size=300)}), "v").note
    assert "normal dağılmıyor" in charts.normal_qq(pd.DataFrame({"v": r.exponential(size=300)}), "v").note
    p = charts.heat(frame(), "tarih", "il", "ay")
    assert p.x[1] == charts.MONTHS and "Çorum" in p.y[1] and p.table["Kayıt sayısı"].sum() == 5
    assert charts.heat(frame(), "tarih", "tarih", "haftanın günü", "yıl").y[1] == ["2024"]


def test_ticks_stay_readable():
    for low, high in ((0, 1), (0, 1234567), (-3e-4, 2e-4), (99.5, 100.5)):
        t = chartui._ticks(("num", low, high), 6)
        assert 2 <= len(t) <= 7 and len({s for _, s in t}) == len(t)
    s = lambda d: pd.Timestamp(d).timestamp()
    assert [t for _, t in chartui._ticks(("time", s("2020-01-01"), s("2024-01-01")), 8)] == ["2020", "2021", "2022", "2023", "2024"]


def test_window_draws_every_chart_and_shares_the_selection(win, tmp_path):
    c = city(300)
    win.add_layers([c])
    errors = []
    win.error = errors.append
    w = win.open_chart()
    for i in range(w.kind.count()):
        w.kind.setCurrentIndex(i)
        for how in range(w.w["how"].count()) if "how" in chartui.KINDS[w.kind.currentData()][1] else [0]:
            w.w["how"].setCurrentIndex(how)
            app.processEvents()
            assert w.plot is not None, (w.kind.currentText(), w.view.error)
            w.save_image(str(tmp_path / f"{i}{how}.png"))
            w.save_image(str(tmp_path / f"{i}{how}.svg"))
            assert (tmp_path / f"{i}{how}.svg").stat().st_size > 1000
        w.w["how"].setCurrentIndex(0)
    w.kind.setCurrentIndex(w.kind.findData("bar"))
    w.w["cat"].setCurrentIndex(w.w["cat"].findData("tür"))
    _, fx, fy = w.view._layout(w.view.fontMetrics(), w.view.width(), w.view.height())
    first = w.plot.marks[0]
    spot = w.view._bar(first, fx, fy).center().toPoint()
    QTest.mouseClick(w.view, Qt.LeftButton, Qt.NoModifier, spot)
    assert set(np.flatnonzero(c.selected)) == set(first.rows)       # çubuğa tıklamak haritada seçer
    QTest.mouseClick(w.view, Qt.LeftButton, Qt.ControlModifier, spot)
    assert not c.selected.any()
    c.selected[:7] = True                                           # haritada seçmek grafiği boyar, süzgeç varsa süzer
    w.only_picked.setChecked(True)
    assert w.plot.table.iloc[:, -1].sum() == 7
    c.selected = np.arange(300) < 9
    win.canvas.refresh()
    QTest.qWait(200)
    assert w.plot.table.iloc[:, -1].sum() == 9
    w.only_picked.setChecked(False)
    w.only_seen.setChecked(True)
    b = c.gdf.total_bounds
    win.canvas.set_extent([b[0], b[1], b[0] + 500, b[1] + 500], 1.0)
    QTest.qWait(250)
    assert 0 < w.plot.table.iloc[:, -1].sum() < 300
    w.add_table()
    assert win.layers[0].kind == "table" and not errors
    win.layers.remove(c)
    win.sync()
    QTest.qWait(250)
    assert not w.isVisible()                                        # katman kaldırılınca pencere kapanır


def test_dragging_selects_points(win):
    c = city(200)
    win.add_layers([c])
    w = win.open_chart()
    w.kind.setCurrentIndex(w.kind.findData("scatter"))
    v = w.view
    app.processEvents()
    QTest.mousePress(v, Qt.LeftButton, Qt.NoModifier, QPoint(2, 2))
    QTest.mouseMove(v, QPoint(v.width() // 2, v.height() - 2))
    QTest.mouseRelease(v, Qt.LeftButton, Qt.NoModifier, QPoint(v.width() // 2, v.height() - 2))
    assert 0 < c.selected.sum() < 200
