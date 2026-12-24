import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pyogrio
import pytest
import shapely
from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box

from pafta import cloud, core, edit, multipatch, scene3d, sceneui, script, surface, tools, toolui, window
from pafta.core import PaftaError
from test_cloud import town, write  # noqa: F401
from test_raster import X, Y, dem, grid, vec

app = QApplication.instance() or QApplication([])


@pytest.fixture
def hill(tmp_path):
    x, y = grid(40, 40)
    return dem(tmp_path, 100 + 60 * np.exp(-((x - X - 200)**2 + (y - Y - 200)**2) / 8000), "tepe")


@pytest.fixture
def win(monkeypatch):
    w = window.MainWindow()
    w.errors = []
    monkeypatch.setattr(w, "error", lambda t: w.errors.append(t))
    w.resize(1100, 700)
    w.show()
    yield w
    w.modified = False
    for x in w.model_windows:
        x.close()
    w.canvas.stop()
    w.close()


def wait(w, ok=lambda: True, ms=15000):
    for _ in range(ms // 20):
        QTest.qWait(20)
        if w._job is None and ok():
            return
    raise AssertionError("zaman aşımı")


def test_every_surface_tool_runs(tmp_path, hill):
    pts = vec(*[Point(X + a, Y + b) for a in (50, 200, 350) for b in (60, 210, 330)], z=[100.0, 110, 105, 120, 160, 118, 102, 111, 109], ad=list("abcdefghi"))
    line, area = vec(LineString([(X + 20, Y + 200), (X + 380, Y + 200)])), vec(box(X + 100, Y + 100, X + 300, Y + 300))
    run = lambda k, **v: tools.execute("3d_" + k, v, str(tmp_path / f"{k}.tif") if tools.ALL["3d_" + k].suffix else None)
    assert run("tin", points=pts, field="z")[0].geometry_name() == "Alan"
    assert run("tin_raster", points=pts, field="z", cell=10)[0].raster
    fark, table = run("volume", dem=hill, level=100.0, areas=area)
    assert fark.raster and table.name == "Kazı ve dolgu" and table.gdf["kazı_m3"][0] > 1e5
    assert run("profile", lines=line, dem=hill)[0].gdf["tepe"].max() == pytest.approx(160, abs=2)
    up = run("add_z", layer=line, dem=hill)[0]
    assert run("measures", layer=up)[0].gdf["uzunluk_3b_m"][0] >= 360
    out = run("sight", dem=hill, eyes=vec(Point(X + 20, Y + 200)), targets=vec(Point(X + 380, Y + 200)))
    assert [l.name for l in out] == ["Görüş hattı", "Görüşü kesen noktalar"]
    assert len(run("sight", dem=hill, eyes=vec(Point(X + 200, Y + 200)), targets=vec(Point(X + 215, Y + 200)))) == 1
    assert run("viewshed", dem=hill, eyes=vec(Point(X + 20, Y + 200)))[0].raster
    assert run("sunshine", dem=hill, every=2)[0].raster


def test_cloud_opens_like_any_other_layer_and_tools_write_new_files(tmp_path, town):  # noqa: F811
    path = write(tmp_path / "kent.laz", *town)
    assert core.list_sublayers(path) == [("kent", "Point")]
    layer = tools.open_any(path)
    assert cloud.is_cloud(layer) and tools.fits(layer, "cloud") and not tools.fits(vec(Point(0, 0)), "cloud")
    out = tools.execute("3d_cloud_classify", {"cloud": layer, "window": 30.0, "file": str(tmp_path / "sinif")})[0]
    assert Path(out.path).name == "sinif.laz" and out.cat_field == "sınıf"
    with pytest.raises(PaftaError, match="zaten var"):
        tools.execute("3d_cloud_classify", {"cloud": layer, "file": str(tmp_path / "sinif.laz")})
    with pytest.raises(PaftaError, match="Çıktı dosyasını seç"):
        tools.execute("3d_cloud_extract", {"cloud": layer})
    for k in ("dtm", "dsm", "height", "density"):
        assert tools.execute("3d_cloud_" + k, {"cloud": layer}, str(tmp_path / f"{k}.tif"))[0].raster
    assert len(tools.execute("3d_cloud_summary", {"cloud": layer})[0].gdf) > 1
    assert tools.execute("3d_cloud_buildings", {"cloud": layer})[0].geometry_name() == "Alan"
    form = toolui.ToolForm(None, tools.ALL["3d_cloud_extract"], [layer])
    assert form.widgets["file"].pattern.startswith("Sıkıştırılmış") and form.widgets["file"].edit.text() == ""
    with pytest.raises(PaftaError, match="desteklenmiyor"):
        edit.check_saveable(layer)
    assert "3d_cloud_dtm" in tools.ALL and script


def cube(x, y, z, s):
    p = [(x, y), (x + s, y), (x + s, y + s), (x, y + s), (x, y)]
    walls = [Polygon([(*a, z), (*b, z), (*b, z + s), (*a, z + s)]) for a, b in zip(p, p[1:])]
    return MultiPolygon([Polygon([(*q, z) for q in p]), Polygon([(*q, z + s) for q in p]), *walls])


def test_multipatch(tmp_path):
    g = cube(5e5, 44e5, 10, 6)
    raw = bytearray(shapely.to_wkb(g, flavor="iso", output_dimension=3))
    assert int.from_bytes(raw[1:5], "little") == 1006
    tin = bytearray(shapely.to_wkb(MultiPolygon([Polygon([(0, 0, 1), (1, 0, 1), (0, 1, 2)]), Polygon([(1, 0, 1), (1, 1, 2), (0, 1, 2)])]), flavor="iso", output_dimension=3))
    tin[1:5] = (1016).to_bytes(4, "little")
    at = 9
    for _ in range(2):      # her üçgenin türü 1017
        assert int.from_bytes(tin[at + 1:at + 5], "little") == 1003
        tin[at + 1:at + 5] = (1017).to_bytes(4, "little")
        at += 5 + 4 + 4 + 4 * 24
    both = b"\x01" + (1007).to_bytes(4, "little") + (2).to_bytes(4, "little") + bytes(raw) + bytes(tin)
    out = multipatch.geometry(both)
    assert out.geom_type == "MultiPolygon" and len(out.geoms) == 8 and out.has_z
    path = tmp_path / "kutu.shp"
    pyogrio.write_dataframe(gpd.GeoDataFrame({"ad": ["küp"]}, geometry=[g], crs=5254), path, SHPT="MULTIPATCH")
    layer = core.open_vector(path)
    assert layer.geometry_name() == "Alan" and surface.measures(layer)["alan_3b_m2"][0] == pytest.approx(216)
    with pytest.raises(PaftaError, match="multipatch"):
        edit.check_saveable(layer)


@pytest.mark.skipif(not scene3d.usable(), reason="bu makinede OpenGL yok; Linux işinde denenir")
def test_scene_window(win, hill, tmp_path):
    b = vec(box(X + 180, Y + 180, X + 220, Y + 220), kat=[12])
    b.name = "bina"
    win.add_layers([hill, b])
    s = win.open_scene()
    wait(win, lambda: s.view.img is not None)
    assert win.errors == [] and s.dem.currentData() is hill
    assert [(m.currentData(), f.currentData(), f.isHidden()) for _, m, f in s.rows] == [("extrude", "kat", False)]
    QTest.qWait(250)
    before, turn = s.view.img.copy(), s.scene.turn
    c = s.view.rect().center()
    QTest.mousePress(s.view, Qt.LeftButton, pos=c)
    QTest.mouseMove(s.view, c + QPointF(60, 10).toPoint())
    QTest.mouseRelease(s.view, Qt.LeftButton, pos=c + QPointF(60, 10).toPoint())
    assert s.scene.turn != turn and s.view.img != before
    s.top()
    QTest.mouseClick(s.view, Qt.LeftButton, pos=c)
    z = float(s.hint.text().split("Yükseklik ")[1].split(" m")[0].replace(",", "."))
    assert z == pytest.approx(154.3 + 36, abs=1)          # köşelerdeki zemin ile 12 kat
    s.rows[0][1].setCurrentIndex(s.rows[0][1].findData("off"))
    s.rebuild()
    wait(win)
    assert s.scene.model.meshes == [] and s.rows[0][1].currentData() == "off"      # seçim korunur
    s.export_image(tmp_path / "s.png")
    s.export_model(tmp_path / "s")
    assert (tmp_path / "s.png").stat().st_size > 5000 and (tmp_path / "s.gltf").exists()
    assert win.open_scene() is s
    wait(win)
    assert win.errors == []


def test_scene_needs_a_crs(win):
    win.crs = None
    assert win.open_scene() is None and "koordinat" in win.errors[0]


def test_profile_window(win, hill, tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        win.add_layers([hill])
    wait(win)
    win.modes["profile"].trigger()
    assert win.canvas.mode == "profile"
    win.canvas.drawn.emit("profile", [(X + 20, Y + 200), (X + 380, Y + 200)])
    p = win.model_windows[-1]
    wait(win, lambda: p.table is not None)
    assert isinstance(p, sceneui.ProfileWindow) and "Uzunluk 360,0 m" in p.info.text() and "yüksek 159,6" in p.info.text()
    QTest.mouseMove(p.chart, p.chart.rect().center())
    p.save_table(tmp_path / "k.csv")
    p.save_image(tmp_path / "k.png")
    assert (tmp_path / "k.csv").read_text("utf-8-sig").startswith("hat,x,y,uzaklık_m,tepe") and (tmp_path / "k.png").exists()
    p.add()
    assert win.layers[0].name == "Kesit" and win.errors == []
    win.modes["pan"].trigger()
    assert win.canvas.mode == "pan" and not win.modes["profile"].isChecked()


def test_profile_without_a_surface(win):
    win.crs = core.parse_crs("5254")
    assert win.open_profile(vec(LineString([(X, Y), (X + 9, Y)]))) is None and "yükseklik" in win.errors[0].lower()
