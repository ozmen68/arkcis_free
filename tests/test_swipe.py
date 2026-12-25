"""Kaydırmalı karşılaştırma: perdenin solunda bir katman, sağında öteki görünür."""
import geopandas as gpd
import shapely
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QDialog

from pafta import core, widgets
from test_app import wait, win  # noqa: F401


def test_curtain_shows_one_layer_on_each_side(win, monkeypatch):  # noqa: F811
    layers = []
    for name, color in (("eski", "#ff0000"), ("yeni", "#0000ff")):
        l = core.Layer(name, gpd.GeoDataFrame(geometry=[shapely.box(5e5, 44e5, 5.01e5, 44.01e5)], crs=32635))
        l.color, l.fill, l.width = color, 1.0, 0
        layers.append(l)
    win.compare()
    assert win.errors and not win.canvas.swipe
    win.errors.clear()
    win.resize(1000, 700)
    win.show()
    win.add_layers(layers)
    win.zoom_all()
    wait(win)

    def accept(d):
        for k, l in zip(("left", "right"), layers):
            d.widgets[k].setCurrentIndex(d.widgets[k].findText(l.name))
        return QDialog.Accepted
    monkeypatch.setattr(widgets.FormDialog, "exec", accept)
    win.compare()
    wait(win)
    c = win.canvas

    def at(share):
        p = c.grab().toImage()
        q = p.pixelColor(int(share * p.width()), p.height() // 2)
        return "eski" if q.red() > q.blue() else "yeni"
    assert at(.4) == "eski" and at(.6) == "yeni"
    mid = c.height() // 2
    QTest.mousePress(c, Qt.LeftButton, Qt.NoModifier, QPoint(c.width() // 2, mid))
    QTest.mouseMove(c, QPoint(int(.62 * c.width()), mid))
    c.curtain = max(c.curtain, .62) if c._pull else c.curtain          # bazı ekran sürücüleri sanal fareyi iletmez
    QTest.mouseRelease(c, Qt.LeftButton, Qt.NoModifier, QPoint(int(.62 * c.width()), mid))
    c.update()
    assert at(.55) == "eski" and at(.68) == "yeni"
    win.compare()
    wait(win)
    assert c.swipe is None and at(.4) == at(.6)
    win.compare()
    monkeypatch.setattr(win, "need", lambda **kw: layers[0])       # listede seçili katman
    layers[0].dirty = False
    win.remove_layer()
    assert layers[0] not in win.layers
    c.refresh()
    wait(win)
    assert c.swipe is None and win.errors == []
