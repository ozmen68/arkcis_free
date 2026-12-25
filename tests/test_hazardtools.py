"""Arazi ve afet menüsü, su düzeyi çubuğu ve elle düzeltme pencereleri."""
import geopandas as gpd
import numpy as np
import pytest
import rasterio
import shapely
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QDialog

from pafta import cloud, cloudedit, core, hazardtools, tools, widgets
from pafta.handui import CloudEditor, DemEditor
from test_automation import win  # noqa: F401
from test_cloudedit import path as las  # noqa: F401
from test_flood import layer, surface
from test_rastertools import wait_job

X, Y = 500000, 4500000


def valley(tmp_path, twin=False):
    r, c = np.mgrid[0:80, 0:80]
    if twin:
        return surface(tmp_path / "arazi.tif", 100 - r * .1 + np.minimum(np.abs(c - 20), np.abs(c - 60)) * .5)
    return surface(tmp_path / "arazi.tif", 100 - r * .1 + np.abs(c - 40) * .5 + np.sin(r / 5) * .3)


def pick(form, want):
    for k, v in want.items():
        w = form.widgets[k]
        if hasattr(w, "findData"):
            w.setCurrentIndex(next(i for i in range(w.count()) if w.itemData(i) is v or (not isinstance(v, core.Layer) and w.itemData(i) == v)))
        elif hasattr(w, "setValue"):
            w.setValue(v)
        else:
            (w.edit if hasattr(w, "edit") else w).setText(str(v))


@pytest.mark.parametrize("key", [*hazardtools.RASTERS, *hazardtools.TOOLS])
def test_every_tool_from_the_menu(win, tmp_path, monkeypatch, key):  # noqa: F811
    dem = valley(tmp_path, key == "ridges")
    slope = tools.execute("raster_slope", {"r": dem}, str(tmp_path / "eğim.tif"))[0]
    slope.name = "eğim"
    wet = tools.execute("hazard_rising", {"r": dem}, str(tmp_path / "su.tif"))[0]
    spots = np.random.default_rng(1).uniform(50, 750, (20, 2))
    homes = layer([shapely.Point(X + a, Y - b).buffer(8) for a, b in spots], nüfus=np.arange(20))
    win.add_layers([dem, slope, wet, homes])
    errors = []
    monkeypatch.setattr(win, "error", errors.append)
    out = tmp_path / "çıktı.tif"
    want = {"depth": {"r": wet, "level": "102,5"}, "extent": {"r": wet, "level": "102.5"}, "affected": {"r": wet, "things": homes, "level": "110"},
            "levels": {"r": wet, "things": homes, "amount": "nüfus"}, "erosion": {"ls": slope, "r": 900.0, "k": .03, "out": "sınıf"}, "landslide": {"slides": homes},
            "river": {"r": dem, "cells": 200.0}, "ridges": {"r": dem, "cells": 100.0}, "subbasins": {"r": dem, "cells": 100.0}, "landforms": {"r": dem, "reach": 200.0}}.get(key, {"r": dem})

    def accept(dlg):
        pick(dlg, want)
        if key == "landslide":
            for i in range(dlg.widgets["factors"].count()):
                item = dlg.widgets["factors"].item(i)
                item.setCheckState(Qt.Checked if item.text() in (dem.name, "eğim") else Qt.Unchecked)
        return QDialog.Accepted
    monkeypatch.setattr(widgets.FormDialog, "exec", accept)
    monkeypatch.setattr(widgets.QFileDialog, "getSaveFileName", lambda *a, **k: (str(out), ""))
    before = list(win.layers)
    win.run_tool("hazard_" + key)
    wait_job(win)
    assert errors == []
    new = [l for l in win.layers if l not in before]
    assert len(new) == (3 if key == "landslide" else 1)
    if key in ("landforms", "erosion"):
        assert new[0].raster_classes
    assert (new[0].water is not None) == (key in ("rising", "river"))


def test_water_bar_follows_the_slider(win, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(win, "error", lambda t: pytest.fail(t))
    wet = tools.execute("hazard_rising", {"r": valley(tmp_path)}, str(tmp_path / "su.tif"))[0]
    homes = layer([shapely.box(X + 400, Y - 700, X + 410, Y - 690), shapely.box(X + 20, Y - 700, X + 30, Y - 690)], nüfus=[5, 7])
    win.add_layers([wet, homes])
    bar = win.water
    bar.toggle(True)
    wait_job(win)
    assert bar.current() is wet and bar.curve is not None
    bar.things.setCurrentIndex(bar.things.findData(id(homes)))
    bar._fields("nüfus")
    bar.load()
    wait_job(win)
    bar.level.setValue(97)
    assert wet.water == 97 and "Etkilenen 1 / 2" in bar.numbers.text() and "nüfus toplamı 5" in bar.numbers.text()
    bar.select()
    assert homes.selected.tolist() == [True, False]
    bar.slider.setValue(bar.slider.maximum())
    assert wet.water == pytest.approx(bar.high.value(), abs=.01)
    bar.save_gif(str(tmp_path / "su.gif"), 4)
    wait_job(win)
    from PIL import Image
    assert Image.open(tmp_path / "su.gif").n_frames == 4
    bar.level.setValue(97)
    bar.to_layer()
    wait_job(win)
    assert win.layers[0].gdf["düzey_m"].tolist() == [97]
    assert [r[0] for r in wet.legend()][0] == "Sığ su (su kotu 97 m)"
    # düzey projeyle saklanır
    win.project_path = str(tmp_path / "p.pafta")
    core.save_project(win.project_path, win.layers, win.crs, None)
    again = core.load_project(win.project_path)
    assert 97 in [l.water for l in again[0]]
    bar.toggle(False)
    win.layers.clear()
    bar.toggle(True)
    assert "yok" in bar.numbers.text() and not bar.play.isEnabled()


def test_dem_editor_draws_on_the_map(win, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(win, "error", lambda t: pytest.fail(t))
    dem = valley(tmp_path)
    win.add_layers([dem])
    win.show()
    win.zoom_all()
    ed = win.edit_dem()
    assert isinstance(ed, DemEditor)
    ed.start(str(tmp_path / "yeni.tif"))
    wait_job(win)
    ed.what.setCurrentIndex(ed.what.findData("flat"))
    ed.value.setValue(42)
    c = win.canvas
    assert c.mode == "zone"
    for x, y in ((200, 200), (400, 200), (400, 400)):
        QTest.mouseClick(c, Qt.LeftButton, pos=c.to_screen(X + x, Y - y).toPoint())
    q = c.to_screen(X + 200, Y - 400).toPoint()
    QTest.mouseClick(c, Qt.LeftButton, pos=q)
    QTest.mouseDClick(c, Qt.LeftButton, pos=q)

    def at(l):
        with rasterio.open(l.raster) as s:
            return s.read(1)[30, 30]
    assert at(ed.layer) == 42 and at(dem) != 42
    ed.undo()
    assert at(ed.layer) == at(dem)
    ed.close()
    assert "zone" not in win.takers and c.mode == "pan"


def test_cloud_editor_reclassifies_in_the_section(win, tmp_path, monkeypatch, las):  # noqa: F811
    monkeypatch.setattr(win, "error", lambda t: pytest.fail(t))
    l = cloud.open_cloud(las)
    l.path = str(las)
    l.gdf = l.gdf.set_crs(5254, allow_override=True)
    win.add_layers([l])
    win.show()
    win.zoom_all()
    ed = win.edit_cloud()
    assert isinstance(ed, CloudEditor)
    wait_job(win)
    c = win.canvas
    assert c.mode == "cutline"
    for x in (5, 195):
        QTest.mouseClick(c, Qt.LeftButton, pos=c.to_screen(500000 + x, 4400050).toPoint())
    assert len(ed.points) > 200
    ed.kind.setCurrentIndex(ed.kind.findData(6))
    ed.how.setCurrentIndex(ed.how.findData("above"))
    ed.show(); QTest.qWait(50)
    p = ed.plot
    p.grab()
    a, b = (QPoint(*map(int, p.to_screen(s, 105))) for s in (1, 188))
    QTest.mouseClick(p, Qt.LeftButton, pos=a)
    QTest.mouseClick(p, Qt.LeftButton, pos=b)
    QTest.mouseDClick(p, Qt.LeftButton, pos=b)
    roof = p.z > 105
    assert roof.any() and (p.kind[roof] == 6).all() and (p.kind[~roof] == 2).all()
    n = ed.session.changed()
    ed.move_cut(1)
    assert ed.session.changed() == n and not (p.kind == 6).any()
    ed.kind.setCurrentIndex(ed.kind.findData(cloudedit.GONE))
    ed.take_zone([(500000, 4400000), (500020, 4400000), (500020, 4400100), (500000, 4400100)])
    assert ed.session.changed() > n + 3000
    asked = []
    monkeypatch.setattr("pafta.handui.QMessageBox.question", lambda *a: asked.append(1) or 0)
    ed.close()
    assert asked and ed.isVisible()
    ed.save(str(tmp_path / "yeni.laz"))
    wait_job(win)
    assert win.layers[0].path.endswith("yeni.laz") and not ed._unsaved()
    ed.close()
    assert not win.takers
