import datetime
import time

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from shapely.geometry import LineString, box

from pafta import core, flight, scene3d
from pafta.core import PaftaError
from test_raster import X, Y, vec
from test_tools3d import app, hill, wait, win  # noqa: F401

needs_gl = pytest.mark.skipif(not scene3d.usable(), reason="bu makinede OpenGL yok; Linux işinde denenir")


@pytest.fixture
def scene(win, hill):  # noqa: F811
    b = vec(box(X + 180, Y + 180, X + 220, Y + 220), box(X + 60, Y + 60, X + 90, Y + 90), yükseklik=[12.0, 9.0])
    b.name = "bina"
    win.add_layers([hill, b])
    s = win.open_scene()
    wait(win, lambda: s.view.img is not None)
    s.top()
    return s


def spot(s, x, y, z=None):
    """Sahne koordinatının penceredeki yeri."""
    m = s.scene.model
    z = float(m.height(x, y)) if z is None else z
    best = None
    w, h = s.view.width(), s.view.height()
    from vtkmodules.vtkRenderingCore import vtkCoordinate
    c = vtkCoordinate()
    c.SetCoordinateSystemToWorld()
    c.SetValue(x - m.origin[0], y - m.origin[1], (z - m.origin[2]) * s.scene.scale)
    s.view.draw()
    px, py = c.GetComputedDoubleViewportValue(s.scene.renderer)
    k = s.view.img.width() / w
    best = QPoint(round(px / k), round(h - py / k))
    assert s.view.rect().contains(best)
    return best


def click(s, p, keys=Qt.NoModifier):
    QTest.mouseClick(s.view, Qt.LeftButton, keys, p)


def drag(s, a, b):
    QTest.mousePress(s.view, Qt.LeftButton, pos=a)
    QTest.mouseMove(s.view, (a + b) / 2)
    QTest.mouseMove(s.view, b)
    QTest.mouseRelease(s.view, Qt.LeftButton, pos=b)


@needs_gl
def test_select_change_height_and_undo(win, scene):  # noqa: F811
    s, layer = scene, win.layers[-1] if win.layers[-1].kind == "vector" else win.layers[0]
    s.modes["sec"].trigger()
    click(s, spot(s, X + 200, Y + 200, 166))
    assert layer.selected.tolist() == [True, False] and "yükseklik" in s.about.text() and s.new_height.value() == 12
    click(s, spot(s, X + 75, Y + 75), Qt.ControlModifier)
    assert layer.selected.tolist() == [True, True] and "2 nesne" in s.about.text()
    s.new_height.setValue(20)
    s.apply.click()
    assert layer.gdf["yükseklik"].tolist() == [20, 20]
    top = max(m.points[:, 2].max() for m in s.scene.model.meshes)
    QTest.keyClick(s.view, Qt.Key_Z, Qt.ControlModifier)
    assert layer.gdf["yükseklik"].tolist() == [12, 9]
    assert max(m.points[:, 2].max() for m in s.scene.model.meshes) == pytest.approx(top - 8, abs=.01)
    QTest.keyClick(s.view, Qt.Key_Y, Qt.ControlModifier)
    assert layer.gdf["yükseklik"].tolist() == [20, 20]
    s.modes["sec"].trigger()
    click(s, spot(s, X + 330, Y + 100))        # boş araziye tıklamak seçimi kaldırır
    assert not layer.selected.any() and s.about.text() == ""
    assert win.errors == []


@needs_gl
def test_move_raise_and_delete(win, scene):  # noqa: F811
    s = scene
    layer = next(l for l in win.layers if l.name == "bina")
    s.modes["tasi"].trigger()
    drag(s, spot(s, X + 200, Y + 200, 166), spot(s, X + 250, Y + 200, 166))
    a = layer.gdf.geometry[0].bounds
    assert a == pytest.approx((X + 230, Y + 180, X + 270, Y + 220), abs=4)
    assert layer.gdf.geometry[1].bounds == pytest.approx((X + 60, Y + 60, X + 90, Y + 90))
    s.scene.tilt = 20
    s.modes["boy"].trigger()
    p = spot(s, X + 250, Y + 200, float(s.scene.model.height(X + 250, Y + 200)) + 6)
    drag(s, p, p - QPoint(0, 30))
    assert layer.gdf["yükseklik"][0] > 15 and layer.gdf["yükseklik"][1] == 9
    s.modes["sec"].trigger()
    QTest.keyClick(s.view, Qt.Key_Delete)
    assert len(layer.gdf) == 1
    s.editor.undo()
    assert len(layer.gdf) == 2 and win.errors == []


@needs_gl
def test_draw_building_line_and_point(win, scene):  # noqa: F811
    s, n = scene, len(win.layers)
    s.new_height.setValue(15)
    s.modes["bina"].trigger()
    corners = [(X + 280, Y + 60), (X + 320, Y + 60), (X + 322, Y + 100), (X + 281, Y + 101)]
    for i, c in enumerate(corners):
        click(s, spot(s, *c), Qt.ShiftModifier if i > 1 else Qt.NoModifier)
    assert len(s.editor.points) == 4
    QTest.keyClick(s.view, Qt.Key_Return)
    made = [l for l in win.layers if l.geometry_name() == "Alan" and len(l.gdf) and l.gdf["yükseklik"].iloc[-1] == 15]
    assert len(made) == 1 and s.editor.points == []
    g = made[0].gdf.geometry.iloc[-1]
    assert g.area == pytest.approx(1600, rel=.12)
    c = np.array(g.exterior.coords)[:4, :2]
    e = np.diff(c, axis=0)
    assert abs(e[0] @ e[1]) < 1e-3 * np.linalg.norm(e[0]) * np.linalg.norm(e[1])      # Shift: dik köşe
    s.modes["cizgi"].trigger()
    for c in ((X + 100, Y + 200), (X + 150, Y + 250), (X + 160, Y + 300)):
        click(s, spot(s, *c))
    QTest.keyClick(s.view, Qt.Key_Backspace)
    QTest.keyClick(s.view, Qt.Key_Return)
    line = next(l for l in win.layers if l.name == "3B çizgiler").gdf.geometry[0]
    assert line.has_z and len(line.coords) == 2
    for x, y, z in line.coords:
        assert z == pytest.approx(float(s.scene.model.height(x, y)), abs=1)
    s.modes["nokta"].trigger()
    click(s, spot(s, X + 300, Y + 300))
    click(s, spot(s, X + 330, Y + 300))
    dots = next(l for l in win.layers if l.name == "3B noktalar")
    assert len(dots.gdf) == 2 and dots.gdf.geometry[0].has_z and len(win.layers) <= n + 3
    s.rebuild()
    wait(win)
    assert {m.name for m in s.scene.model.meshes} and win.errors == []


@needs_gl
def test_fixed_height_becomes_a_field(win, scene):  # noqa: F811
    s = scene
    layer = next(l for l in win.layers if l.name == "bina")
    combo = next(f for l, _, f in s.rows if l is layer)
    fixed = next(i for i in range(combo.count()) if not isinstance(combo.itemData(i), str))
    combo.setCurrentIndex(fixed)
    layer.edit(layer.gdf.drop(columns="yükseklik"), layer.selected)
    layer.selected = np.array([True, False])
    s.editor.set_height(18)
    assert layer.gdf["yükseklik"].tolist()[0] == 18 and layer.gdf["yükseklik"].tolist()[1] == pytest.approx(6)
    assert combo.currentData() == "yükseklik" and win.errors == []


@needs_gl
def test_sun_shadow_and_animation(win, scene, tmp_path):  # noqa: F811
    s = scene
    before = s.scene.image(300, 200).copy()
    s.shade.setChecked(True)
    s.hour.setValue(9 * 12)
    assert "09.00" in s.clock.text() and 0 < s.up.value() < 90
    assert np.abs(s.scene.image(300, 200).astype(int) - before).mean() > 1
    f = s.movie
    f.record(tmp_path / "bos.mp4")
    assert "en az iki kare" in win.errors.pop()
    f.add()
    s.scene.turn += 80
    s.scene.distance *= .6
    f.add()
    f.seconds.setValue(.5)
    keep = s.scene.state()
    f.record(tmp_path / "uçuş", size=(320, 180))
    end = time.time() + 60
    while f.film is not None and time.time() < end:
        app.processEvents()
    v = cv2.VideoCapture(str(tmp_path / "uçuş.mp4"))
    assert (int(v.get(3)), int(v.get(4)), int(v.get(7))) == (320, 180, 13) and v.read()[1].std() > 5
    assert s.scene.state() == keep
    f.record(tmp_path / "yarim.mp4", size=(320, 180))
    f.save.click()
    assert f.film is None and not (tmp_path / "yarim.mp4").exists()
    road = vec(LineString([(X + 40, Y + 40), (X + 200, Y + 100), (X + 360, Y + 340)]))
    road.name = "yol"
    win.add_layers([road])
    win.current = lambda: road
    f.above.setValue(20)
    f.along()
    assert f.timer.isActive() and len(f.shots) >= 150
    f.stop()
    assert win.errors == []


def test_camera_path():
    a = {"focus": [0, 0, 0], "distance": 100, "turn": 350, "tilt": 30, "sun": (100, 40)}
    b = {"focus": [10, 0, 0], "distance": 400, "turn": 10, "tilt": 60, "sun": (120, 40)}
    p = flight.between([a, b], 2)
    assert len(p) == 51 and p[0]["turn"] == pytest.approx(350) and p[25]["turn"] % 360 == pytest.approx(0, abs=1e-6) and p[25]["distance"] == pytest.approx(200)
    assert len(flight.between([a, b, a], [1, 1])) == 51
    with pytest.raises(PaftaError, match="iki kare"):
        flight.between([a], 1)
    with pytest.raises(PaftaError, match="en çok"):
        flight.between([a, b], 200)
    assert len({round(q["turn"], 3) for q in flight.orbit(a, 2)}) == 50


def test_sun_clock():
    # NOAA güneş hesaplayıcısı: İstanbul, 21 Haziran, öğle 13.06 (UTC+3); öğlede yükseklik 90 - 41 + 23,44
    day = datetime.date(2026, 6, 21)
    ups = [flight.sun_at(29, 41, day, h, 3)[1] for h in np.arange(11, 15, 1 / 60)]
    assert 11 + np.argmax(ups) / 60 == pytest.approx(13 + 6 / 60, abs=.04) and max(ups) == pytest.approx(72.4, abs=.2)
    assert flight.sun_at(29, 41, day, 9, 3)[0] < 120 and flight.sun_at(29, 41, day, 18, 3)[0] > 240


@pytest.mark.parametrize("ext", ["mp4", "gif"])
def test_film(tmp_path, ext):
    path = tmp_path / "çığ" / f"şehir.{ext}"
    path.parent.mkdir()
    f = flight.Film(path, 161, 120, 10)
    for i in range(12):
        img = np.zeros((120, 161, 3), "uint8")
        img[:, :10 * i + 10, 0] = 255
        f.add(img)
    f.close()
    if ext == "gif":
        from PIL import Image
        assert Image.open(path).n_frames == 12
    else:
        ok, img = cv2.VideoCapture(str(path)).read()
        assert ok and img.shape == (120, 160, 3) and img[60, 3, 2] > 200 and img[60, 100].max() < 40


@needs_gl
def test_many_selected_buildings_stay_quick(win, scene):  # noqa: F811
    s = scene
    many = vec(*[box(X + 20 + i % 60 * 6, Y + 20 + i // 60 * 6, X + 24 + i % 60 * 6, Y + 24 + i // 60 * 6) for i in range(1500)], yükseklik=[4.0] * 1500)
    win.add_layers([many])
    s.fill()
    s.rebuild()
    wait(win)
    many.selected[:] = True
    start = time.time()
    s.editor.mark()
    assert time.time() - start < 2 and s.about.text().startswith("1500")
    s.editor.set_height(2, relative=True)
    assert (many.gdf["yükseklik"] == 6).all() and win.errors == []
