import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from PySide6.QtCore import QEventLoop, QPoint, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog
from rasterio.transform import from_origin
from shapely.geometry import LineString, Point, box

from pafta import core, window

app = QApplication.instance() or QApplication([])


@pytest.fixture
def parcels():
    return gpd.GeoDataFrame({"ad": ["Işık", "İnci", "çam"], "kat": [1, 2, 3], "tur": ["konut", "konut", "ticari"]},
                            geometry=[box(500000, 4400000, 500100, 4400100), box(500100, 4400000, 500200, 4400100),
                                      box(500500, 4400000, 500600, 4400100)], crs=5254)


@pytest.fixture
def zone():
    return gpd.GeoDataFrame({"bolge": ["A"]}, geometry=[box(500050, 4399950, 500150, 4400050)], crs=5254)


def test_analysis(parcels, zone):
    assert core.buffer(zone, 10).area[0] == pytest.approx(10000 + 4 * 100 * 10 + np.pi * 100, rel=0.01)
    geo = core.buffer(zone.to_crs(4326), 10)
    assert geo.crs.to_epsg() == 4326
    assert geo.to_crs(5254).area[0] == pytest.approx(14314, rel=0.01)
    assert core.clip(parcels, zone.to_crs(4326)).area.sum() == pytest.approx(5000, rel=1e-4)
    assert core.overlay(parcels, zone, "intersection").columns.tolist() == ["ad", "kat", "tur", "bolge", "geometry"]
    assert core.overlay(parcels, zone, "difference").area.sum() == pytest.approx(25000)
    assert core.overlay(parcels, zone, "union").area.sum() == pytest.approx(35000)
    d = core.dissolve(parcels, "tur").set_index("tur")
    assert d["adet"].to_dict() == {"konut": 2, "ticari": 1} and d.area["konut"] == pytest.approx(20000)
    assert core.spatial_join(parcels, zone)["bolge"].notna().tolist() == [True, True, False]
    assert core.location_mask(parcels, zone).tolist() == [True, True, False]
    m = core.add_measures(parcels)
    assert m["alan_m2"][0] == pytest.approx(10000, rel=1e-3) and m["uzunluk_m"][0] == pytest.approx(400, rel=1e-3)
    assert len(core.merge(parcels, zone)) == 4
    with pytest.raises(core.PaftaError):
        core.clip(parcels.set_crs(None, allow_override=True), zone)


def test_masks(parcels):
    f = lambda *a: core.attribute_mask(parcels, *a).tolist()
    assert f("ad", "=", "IŞIK") == [True, False, False]
    assert f("ad", "içerir", "İN") == [False, True, False]
    assert f("kat", "≥", "2") == [False, True, True]
    with pytest.raises(core.PaftaError):
        f("kat", "=", "x")


def test_edit(parcels):
    layer = core.Layer("p", parcels)
    layer.set_value(0, "kat", "9")
    layer.set_value(0, "ad", "Ağaç")
    assert layer.gdf.kat[0] == 9 and layer.gdf.ad[0] == "Ağaç"
    with pytest.raises(core.PaftaError):
        layer.set_value(0, "kat", "1,5")


@pytest.mark.parametrize("ext", [".gdb", ".gpkg", ".shp", ".geojson"])
def test_roundtrip(tmp_path, parcels, ext):
    path = tmp_path / f"veri{ext}"
    core.export(parcels, path, "parsel")
    back = core.open_vector(path, core.list_sublayers(path)[0][0])
    assert back.gdf["ad"].tolist() == ["Işık", "İnci", "çam"]
    assert back.gdf.to_crs(5254).area.sum() == pytest.approx(30000, rel=1e-3)
    assert back.gdf["kat"].dtype.kind == "i"
    with pytest.raises(core.PaftaError):
        core.export(parcels, path, "parsel")


def test_old_turkish_shapefile(tmp_path, parcels):
    path = tmp_path / "eski.shp"
    parcels.to_file(path, encoding="cp1254")
    path.with_suffix(".cpg").unlink()
    raw = bytearray(path.with_suffix(".dbf").read_bytes())
    raw[29] = 0
    path.with_suffix(".dbf").write_bytes(raw)
    assert core.open_vector(path).gdf["ad"].tolist() == ["Işık", "İnci", "çam"]


def test_csv_points(tmp_path):
    path = tmp_path / "n.csv"
    pd.DataFrame({"enlem": [39.9, None], "boylam": [32.8, 33]}).to_csv(path, index=False)
    layer = core.open_vector(path)
    assert layer.kind == "vector" and layer.crs.to_epsg() == 4326 and layer.gdf.geometry[1] is None


def wait(win):
    loop = QEventLoop()
    t = QTimer(interval=20)
    t.timeout.connect(lambda: win._job is None and not win.canvas.busy and loop.quit())
    t.start()
    QTimer.singleShot(20000, loop.quit)
    loop.exec()
    assert win._job is None
    QTest.qWait(150)


@pytest.fixture
def win(monkeypatch):
    w = window.MainWindow()
    w.errors = []
    monkeypatch.setattr(w, "error", lambda t: w.errors.append(t))
    w.show()
    yield w
    w.modified = False
    w.close()


def test_window_flow(win, tmp_path, parcels, zone, monkeypatch):
    gdb = tmp_path / "kent.gdb"
    core.export(parcels, gdb, "parsel")
    core.export(zone, gdb, "bolge")
    pts = gpd.GeoDataFrame({"no": [1]}, geometry=[Point(500020, 4400020)], crs=5254).to_crs(4326)
    core.export(pts, tmp_path / "nokta.geojson")
    lines = gpd.GeoDataFrame({"no": [1]}, geometry=[LineString([(500000, 4400000), (500600, 4400100)])], crs=5254)
    core.export(lines, tmp_path / "yol.shp")
    with rasterio.open(tmp_path / "r.tif", "w", driver="GTiff", width=80, height=30, count=1, dtype="float32",
                       crs="EPSG:5254", transform=from_origin(499900, 4400200, 10, 10), nodata=-9999) as dst:
        dst.write(np.tile(np.arange(80, dtype="float32"), (30, 1)), 1)
    monkeypatch.setattr(win, "pick_sublayers", lambda name, subs: [n for n, _ in subs])
    win.open_paths([str(tmp_path / "r.tif"), str(gdb), str(tmp_path / "nokta.geojson"), str(tmp_path / "yol.shp")])
    wait(win)
    assert win.errors == [] and len(win.layers) == 5 and win.crs.to_epsg() == 5254
    errs = []
    win.canvas.failed.connect(errs.append)
    win.canvas.redraw()
    wait(win)
    assert errs == []
    row = next(i for i, l in enumerate(win.layers) if l.name == "parsel")
    win.list.setCurrentRow(row)
    layer = win.current()
    layer.label_field = "ad"
    layer.categorize("tur")

    # haritadan tıklayarak seçim, tabloyla eşitleme
    win.canvas.set_mode("select")
    at = win.canvas.to_screen(500550, 4400050).toPoint()
    QTest.mouseClick(win.canvas, Qt.LeftButton, Qt.NoModifier, at)
    assert layer.selected.tolist() == [False, False, True]
    assert len(win.table.view.selectionModel().selectedRows()) == 1
    # sıralama seçimi bozmamalı
    win.table.view.sortByColumn(1, Qt.DescendingOrder)
    assert layer.selected.tolist() == [False, False, True]
    win.table.view.selectRow(2)
    assert layer.selected.tolist() == [True, False, False]
    win.table.only.setChecked(True)
    assert win.table.model.rowCount() == 1
    win.table.only.setChecked(False)
    # düzenleme
    idx = win.table.model.index(0, 0)
    assert win.table.model.setData(idx, "Yeni") and layer.dirty

    win.identify(500020, 4400020, 1)
    assert "Işık" in win.info.toPlainText()

    # araç yalnızca seçili nesneyle çalışır
    monkeypatch.setattr(window.FormDialog, "exec", lambda self: QDialog.Accepted)
    win.run_tool("buffer")
    wait(win)
    assert win.errors == [] and len(win.layers) == 6 and len(win.layers[0].gdf) == 1

    for name in ("h.pdf", "h.png"):
        assert win.write_map(str(tmp_path / name), title="Deneme") == []
        assert (tmp_path / name).stat().st_size > 5000

    # proje kaydet ve geri aç
    win.project_path = str(tmp_path / "p.pafta")
    assert win.save_project()
    win.open_project(win.project_path)
    wait(win)
    assert win.errors == [] and len(win.layers) == 6
    again = next(l for l in win.layers if l.name == "parsel")
    assert "Yeni" in again.gdf["ad"].tolist() and again.cat_field == "tur"
    assert core.open_vector(gdb, "parsel").gdf["ad"].tolist() == ["Işık", "İnci", "çam"]  # kaynak değişmedi
    assert win.save_project()  # kendi veri dosyasının üzerine yeniden yazabilmeli


def test_measure(win):
    win.crs = win.canvas.crs = core.parse_crs(5254)
    win.canvas.centre, win.canvas.res = (500000, 4400000), 1.0
    win.canvas.set_mode("measure")
    c = QPoint(win.canvas.width() // 2, win.canvas.height() // 2)
    QTest.mouseClick(win.canvas, Qt.LeftButton, Qt.NoModifier, c)
    QTest.mouseClick(win.canvas, Qt.LeftButton, Qt.NoModifier, c + QPoint(100, 0))
    assert "Uzunluk: 100,0" in win.message.text()


def test_editing_with_mouse(win, tmp_path, parcels, monkeypatch):
    core.export(parcels, tmp_path / "p.gpkg", "parsel")
    win.open_paths([str(tmp_path / "p.gpkg")])
    wait(win)
    layer = win.current()
    c = win.canvas
    at = lambda x, y: c.to_screen(x, y).toPoint()
    left = (Qt.LeftButton, Qt.NoModifier)

    # çizim: ilk nokta var olan köşeye yakalanır, Enter bitirir
    win.modes["draw"].trigger()
    assert c.draw_kind == "Polygon"
    for x, y in ((500201, 4400001), (500300, 4400000), (500300, 4400080)):
        QTest.mouseClick(c, *left, at(x, y))
    QTest.keyClick(c, Qt.Key_Return)
    assert win.errors == [] and len(layer.gdf) == 4
    assert layer.gdf.geometry[3].exterior.coords[0] == (500200, 4400000)

    # köşe taşıma, ekleme, silme
    win.modes["vertex"].trigger()
    QTest.mouseClick(c, *left, at(500550, 4400050))
    assert win.target == (layer, 2) and len(c.handles) == 5
    win.snap_on = False
    QTest.mousePress(c, *left, at(500600, 4400100))
    QTest.mouseMove(c, at(500640, 4400130))
    c._cursor = (500640.0, 4400130.0)
    QTest.mouseRelease(c, *left, at(500640, 4400130))
    assert layer.gdf.geometry[2].bounds[2:] == (500640, 4400130)
    c.vertexAdded.emit(500550.0, 4399990.0)
    assert len(c.handles) == 6
    c.vertexDeleted.emit(1)
    assert len(c.handles) == 5 and win.errors == []

    # taşıma, bölme, birleştirme, silme, geri alma
    win.modes["move"].trigger()
    assert c.ghost is not None
    before = layer.gdf.geometry[2].bounds
    c.dragged.emit((0, 0), (10, 0))
    assert layer.gdf.geometry[2].bounds[0] == pytest.approx(before[0] + 10)
    win.clear_selection()
    win.modes["split"].trigger()
    for x, y in ((500050, 4399980), (500050, 4400120)):
        QTest.mouseClick(c, *left, at(x, y))
    QTest.keyClick(c, Qt.Key_Return)
    assert len(layer.gdf) == 5 and layer.selected.sum() == 2
    win.merge_selection()
    assert len(layer.gdf) == 4
    win.delete_selection()
    assert len(layer.gdf) == 3 and win.errors == []
    for _ in range(20):
        win._history("undo")
    assert layer.gdf["ad"].tolist() == ["Işık", "İnci", "çam"]
    assert layer.gdf.geometry[2].equals(parcels.geometry[2])
    for _ in range(20):
        win._history("redo")
    assert len(layer.gdf) == 3

    # kaynağa kayıt
    monkeypatch.setattr(win, "confirm", lambda t: True)
    win.save_source()
    wait(win)
    assert win.errors == [] and not layer.dirty
    assert len(core.open_vector(tmp_path / "p.gpkg", "parsel").gdf) == 3
    assert len(list(tmp_path.glob("p_yedek_*.gpkg"))) == 1


def test_new_layer(win, monkeypatch):
    monkeypatch.setattr(window.FormDialog, "exec", lambda self: QDialog.Accepted)
    win.new_layer()
    assert win.errors == [] and win.current().kind == "vector" and win.canvas.mode == "draw"
    c = QPoint(200, 200)
    for d in (QPoint(0, 0), QPoint(60, 0), QPoint(60, 60)):
        QTest.mouseClick(win.canvas, Qt.LeftButton, Qt.NoModifier, c + d)
    QTest.mouseDClick(win.canvas, Qt.LeftButton, Qt.NoModifier, c + QPoint(0, 60))
    assert win.errors == [] and len(win.current().gdf) == 1
    lon = win.current().gdf.to_crs(4326).geometry[0].centroid.x
    assert 25 < lon < 45
