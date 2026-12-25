"""Görüntü araçları, coğrafi referanslama penceresi ve sınıflı raster gösterimi (arayüzle)."""
import numpy as np
import pytest
import rasterio
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QDialog

from pafta import core, deep, georefui, imagery, imagetools, model, render, widgets
from rasterio.rpc import RPC
from test_automation import idle, until, win  # noqa: F401
from test_imagery import scene, training
from test_raster import X, Y, dem, values, vec
from shapely.geometry import box


@pytest.mark.parametrize("key", [k for k in imagetools.TOOLS if k not in ("infer", "land", "buildings", "building_change", "trees", "cars", "outline", "reflectance", "heat", "s1", "sharpen", "sharpen_check", "trend", "clearest", "mosaic_clear", "series", "fields", "words",
                                                                            "library_map", "library_match", "library_table", "insar_open", "insar_split", "insar_places", "insar_zones")])
def test_every_image_tool_from_the_menu(win, tmp_path, monkeypatch, key):  # noqa: F811
    s, _ = scene(tmp_path)
    other, _ = scene(tmp_path, seed=5, name="s2")
    area = training()
    area.name = "örnek"
    if key == "pansharpen":
        other = dem(tmp_path, np.random.default_rng(0).integers(1, 250, (180, 180)), "pan", cell=5, dtype="uint8", nodata=None)
    model_file, extra = None, []
    if key == "class_changes":
        other = imagery.classify(other, tmp_path / "c2.tif", area, "tür")
    if key in ("classify_objects", "object_accuracy"):
        two = box(X, Y, X + 900, Y + 900).intersection
        parts = [two(box(X + i * 150, Y + j * 450, X + i * 150 + 150, Y + j * 450 + 450)) for i in range(6) for j in range(2)]
        extra = [vec(*parts, no=list(range(12)))]
        extra[0].name = "parça"
        area = vec(*[p.buffer(-20) for p in parts], tür=[("su", "orman", "kent")[i // 4] for i in range(12)])
        area.name = "örnek"
    if key in ("detect", "pixels"):
        pytest.importorskip("torch")
        model_file = tmp_path / "m.onnx"
        deep.train(s, area, "tür", model_file, deep.OBJECT if key == "detect" else deep.PIXEL, cell=20 if key == "detect" else 0, epochs=1, size="Hafif (hızlı)", tile=32)
    if key == "accuracy" or key.startswith("class_") or key == "check_points":
        s = imagery.classify(s, tmp_path / "c.tif", area, "tür")
    if key == "ortho":
        one = [1.0] + [0.0] * 19
        with rasterio.open(s.raster, "r+") as d:
            d.rpcs = RPC(height_off=0, height_scale=100, lat_off=39.7, lat_scale=.01, long_off=33, long_scale=.01, line_off=45, line_scale=-45,
                         samp_off=45, samp_scale=45, line_num_coeff=[0, 0, 1.0] + [0.0] * 17, line_den_coeff=one,
                         samp_num_coeff=[0, 1.0] + [0.0] * 18, samp_den_coeff=one, err_bias=None, err_rand=None)
    win.add_layers([other, *extra, area, s])

    def accept(d):
        if model_file:
            d.widgets["model"].edit.setText(str(model_file))
        if key == "class_merge":
            d.widgets["text"].setText("su = ıslak, kent = kuru")
        for k in ("seg", "truth"):
            if k in d.widgets:
                d.widgets[k].setCurrentIndex(d.widgets[k].findText("parça" if k == "seg" else "örnek"))
        if "v" in d.widgets:
            d.widgets["v"].setCurrentIndex(d.widgets["v"].findText("parça" if key == "object_accuracy" else "örnek"))
        for k, l in {"r": s, "after": other, "pan": other}.items():
            if k in d.widgets:
                d.widgets[k].setCurrentIndex(d.widgets[k].findText(l.name))
        if "crs" in d.widgets:
            d.widgets["crs"].setText("4326")
        if key == "unmix":
            d.widgets["field"].setCurrentIndex(d.widgets["field"].findText("tür"))
        if key == "mnf":
            d.widgets["count"].setValue(3)
        return QDialog.Accepted
    monkeypatch.setattr(widgets.FormDialog, "exec", accept)
    win.run_tool("image_" + key)
    idle(win)
    assert win.errors == [] and len(win.layers) == 4 + len(extra) + (key in ("class_changes", "object_accuracy", "change_multi", "unmix"))
    entry = win.log.entries[-1]
    m = model.from_history([entry])
    assert model.problems(m) == []
    again = model.validated(m)
    assert model.to_python(again).count("pafta.calistir") == 1
    win.canvas.redraw()


def test_multi_raster_model_and_script(win, tmp_path):  # noqa: F811
    a, b = dem(tmp_path, np.full((20, 20), 1.0), "a"), dem(tmp_path, np.full((20, 20), 3.0), "b")
    m = model.new()
    m["inputs"] = [{"id": i, "label": i, "kind": "raster", "value": None} for i in "ab"]
    m["steps"] = [{"id": "s", "label": "M", "tool": "image_mosaic", "keep": True,
                   "values": {"list": [{"from": "a"}, {"from": "b"}], "method": "ortalama"}}]
    assert model.problems(m) == []
    out = model.run(m, {"a": a, "b": b}, tmp_path)
    assert (values(out[0]) == 2).all()
    win.add_layers([a, b])
    win.python.run("x = pafta.calistir('image_mosaic', list=['a', 'b'], method='en büyük')\npafta.ekle(x, 'son')")
    idle(win)
    assert win.layers[0].name == "son" and values(win.layers[0]).max() == 3
    w = win.new_model({"name": "x", "inputs": m["inputs"], "steps": [{**m["steps"][0], "values": {}}]})
    assert "en az iki" in w.hint.text()
    w.connect_nodes("a", "s")
    w.connect_nodes("b", "s")
    assert model.problems(w.model) == []
    w.edit_node("s")
    assert len(w.model["steps"][0]["values"]["list"]) == 2


def test_class_colours_legend_and_project(win, tmp_path):  # noqa: F811
    l = dem(tmp_path, np.repeat([[1, 2]], 10, 0).repeat(5, 1), "k", dtype="int32", nodata=0)
    dlg = widgets.StyleDialog(None, l)
    dlg.as_classes.setChecked(True)
    dlg.apply()
    assert [c[0] for c in l.raster_classes] == [1, 2] and len(l.legend()) == 2
    dlg = widgets.StyleDialog(None, l)
    dlg.class_table.item(0, 1).setText("Orman")
    dlg.class_table.cellWidget(0, 2).set("#00ff00")
    dlg.apply()
    win.add_layers([l])
    from PySide6.QtGui import QImage, QPainter
    img = QImage(100, 100, QImage.Format_RGB32)
    p = QPainter(img)
    assert render.draw_map(p, [l], l.crs, (X, Y, X + 100, Y + 100), 100, 100) == []
    p.end()
    assert img.pixelColor(20, 50).name() == "#00ff00"
    win.identify(X + 20, Y + 50, 1)
    assert "Orman (1)" in win.info.toPlainText()
    core.save_project(tmp_path / "p.pafta", win.layers, win.crs, None)
    assert core.load_project(tmp_path / "p.pafta")[0][0].raster_classes[0] == [1.0, "Orman", "#00ff00"]
    many = dem(tmp_path, np.random.default_rng(0).random((30, 30)), "çok")
    with pytest.raises(core.PaftaError, match="256"):
        core.value_classes(many.raster)


def test_band_combination(tmp_path):
    s, _ = scene(tmp_path)
    dlg = widgets.StyleDialog(None, s)
    for w, b in zip(dlg.band_boxes, (4, 3, 2)):
        w.setCurrentIndex(w.findData(b))
    dlg.apply()
    assert s.stretch[0] == [4, 3, 2]
    dlg = widgets.StyleDialog(None, s)
    dlg.bands_mode.setCurrentIndex(1)
    dlg.apply()
    assert s.stretch[0] == [4] and len(s.stretch[1]) == 1


def test_georeference_window(win, tmp_path, monkeypatch):  # noqa: F811
    r, c = np.mgrid[0:100, 0:120]
    path = tmp_path / "tarama.png"
    with rasterio.open(path, "w", driver="PNG", width=120, height=100, count=1, dtype="uint8") as d:
        d.write((c + r).astype("uint8"), 1)
    win.add_layers([dem(tmp_path, np.zeros((40, 40)), "zemin")])
    image = core.open_raster(path)
    g = georefui.GeorefWindow(win, image)
    g.show()
    monkeypatch.setattr(georefui.QMessageBox, "question", lambda *a: georefui.QMessageBox.Yes)
    g.image.redraw()
    until(lambda: not g.image.busy)
    shot = g.image.grab().toImage()
    seen = []  # görüntü, tıklanan yerle aynı konumda çizilir (kontrast gerildiği için doğrusal ilişkiye bakılır)
    for px, py in ((10, 10), (110, 12), (60, 90), (20, 70), (90, 40)):
        q = g.image.to_screen(px + .5, 100 - py - .5).toPoint()
        seen.append((px + py, shot.pixelColor(q).red()))
    assert np.corrcoef(np.array(seen).T)[0, 1] > .999
    f = lambda px, py: (X + 50 + px * 2, Y + 300 - py * 2)
    for px, py in ((10, 10), (110, 12), (60, 90)):
        QTest.mouseClick(g.image, Qt.LeftButton, Qt.NoModifier, g.image.to_screen(px, 100 - py).toPoint())
        assert "haritada aynı yere" in g.hint.text()
        x, y = f(px, py)
        QTest.mouseClick(g.map, Qt.LeftButton, Qt.NoModifier, g.map.to_screen(x, y).toPoint())
    pts = g.points()
    assert len(pts) == 3 and np.abs(pts[:, 0] - [10, 110, 60]).max() < 1 and np.abs(pts[:, 1] - [10, 12, 90]).max() < 1
    assert "sıfıra yakın" in g.hint.text()
    g.table.setRowCount(0)
    for px, py in ((10, 10), (110, 12), (60, 90), (20, 80)):
        g.add_row(px, py, *f(px, py))
    assert g.fit.rms < 1e-6
    g.table.item(0, 2).setText("abc")
    assert "sayı olmayan" in g.hint.text()
    g.table.item(0, 2).setText(str(f(10, 10)[0]))
    monkeypatch.setattr(georefui.QFileDialog, "getSaveFileName", lambda *a: (str(tmp_path / "n.csv"), ""))
    g.save_points()
    before = g.points()
    g.load_points(tmp_path / "n.csv")
    assert np.allclose(g.points(), before)
    g.create(str(tmp_path / "son.tif"))
    idle(win)
    assert win.errors == [] and win.layers[0].name == "tarama (konumlu)"
    with rasterio.open(win.layers[0].raster) as s:
        assert np.allclose(s.bounds, (X + 50, Y + 100, X + 290, Y + 300), atol=1e-3) and s.res == pytest.approx((2, 2))
        assert (s.read(1)[1:-1, 1:-1] == (c + r)[1:-1, 1:-1]).all()
    g.close()
