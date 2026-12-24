import json

import numpy as np
import pandas as pd
import pytest
import shapely
from PIL import Image
from PySide6.QtCore import Qt

from pafta import core, timestat, timeui
from pafta.window import MainWindow
from test_raster import X, Y, vec
from test_stats import app, city


def wait(app, win, more=lambda: False):
    for _ in range(600):
        app.processEvents()
        if not (win._job or win.canvas.busy or more()):
            return
        import time
        time.sleep(.01)


@pytest.fixture
def win():
    w = MainWindow()
    w.show()
    w.crs = core.parse_crs("5254")
    w.ok_to_discard = lambda: True
    yield w
    w.time.timer.stop()
    wait(app, w)
    w.close()


def test_steps_follow_the_calendar():
    e = timestat.steps("2024-02-10", "2024-05-01", "Ay")
    assert e[0] == pd.Timestamp("2024-02-01") and e[-1] == pd.Timestamp("2024-06-01") and len(e) == 5
    assert timestat.steps("2024-05-15", "2024-05-16", "Hafta")[0].day_name() == "Monday"
    assert timestat.steps("2024-01-01", "2024-12-31", "Ay", 5)[-1] > pd.Timestamp("2024-12-31")
    with pytest.raises(core.PaftaError, match="uzun"):
        timestat.steps("1900-01-01", "2024-01-01", "Saat")
    for days, want in ((1, "Saat"), (30, "Gün"), (300, "Hafta"), (900, "Ay"), (3000, "Üç ay"), (20000, "Yıl")):
        assert timeui.suggest(pd.Timestamp(0), pd.Timestamp(0) + pd.Timedelta(days=days)) == want


def test_bar_filters_plays_and_saves(win, tmp_path):
    c, plain = city(200), vec(shapely.box(X, Y, X + 2000, Y + 2000))
    win.add_layers([plain, c])
    win.time.toggle(True)
    bar = win.time
    assert c.time_field == "tarih" and plain.time_field is None and plain.window is None
    bar.step.setCurrentText("Üç ay")
    n = len(bar.edges) - 1
    seen = 0
    for k in range(n):
        bar.slider.setValue(k)
        seen += int(c.in_window().sum())
    assert seen == 200                                  # her olay tam bir adımda
    bar.total.setChecked(True)
    assert c.in_window().all()
    bar.total.setChecked(False)
    bar.slider.setValue(2)
    at = bar.edges[2]
    bar.step.setCurrentText("Ay")
    assert bar.edges[bar.slider.value()] == at          # adım değişince tarih korunur
    bar.step.setCurrentText("Üç ay")
    bar.slider.setValue(0)
    win.list.setCurrentRow(win.layers.index(c))
    win.select_box((X - 1, Y - 1, X + 3000, Y + 3000), Qt.NoModifier)
    assert c.selected.tolist() == c.in_window().tolist()     # gizli nesneler seçilmez
    bar.timer.setInterval(1)
    bar.play.setChecked(True)
    wait(app, win, lambda: bar.play.isChecked())
    assert bar.slider.value() == n - 1 and not bar.play.isChecked()
    before = c.window
    bar.save_gif(str(tmp_path / "z.gif"))
    wait(app, win)
    img = Image.open(tmp_path / "z.gif")
    assert img.n_frames == n and c.window == before
    first = np.asarray(img.convert("RGB")).copy()
    img.seek(n - 1)
    assert (first != np.asarray(img.convert("RGB"))).any()
    core.save_project(tmp_path / "p.pafta", win.layers, win.crs, win.canvas.extent())
    assert [l["time_field"] for l in json.loads((tmp_path / "p.pafta").read_text(encoding="utf-8"))["layers"]].count("tarih") == 1
    bar.toggle(False)
    assert c.window is None
    bar.toggle(True)
    win.layers.remove(c)
    win.sync()
    assert bar.edges is None and not bar.play.isEnabled()
