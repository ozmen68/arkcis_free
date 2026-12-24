import json

import numpy as np
import pytest
import shapely
from PySide6.QtWidgets import QApplication
from shapely.geometry import LineString, Point, Polygon, box

from pafta import cloud, core, scene3d, surface
from pafta.core import PaftaError
from test_cloud import town, write  # noqa: F401
from test_raster import X, Y, dem, grid, vec

EXT = (X, Y, X + 400, Y + 400)
needs_card = pytest.mark.skipif(not scene3d.usable(), reason="bu makinede OpenGL yok; Linux işinde denenir")
qt = QApplication.instance() or QApplication([])


@pytest.fixture
def hill(tmp_path):
    x, y = grid(40, 40)
    return dem(tmp_path, 100 + 60 * np.exp(-((x - X - 200)**2 + (y - Y - 200)**2) / 8000), "tepe")


@pytest.fixture
def scene():
    if not scene3d.usable():
        pytest.skip("bu makinede OpenGL yok; Linux işinde denenir")
    s = scene3d.Scene()
    yield s
    s.close()


def near(img, colour, tol=60):
    return (np.abs(img.astype(int) - colour).sum(2) < tol).mean()


def test_ground_follows_the_dem_and_shows_the_map(hill, scene):
    red = vec(box(X, Y, X + 400, Y + 200))
    red.color, red.fill = "#ff0000", 1.0
    m = scene3d.prepare([red], core.parse_crs("5254"), EXT, hill, detail=200, image=512)
    assert m.errors == [] and m.ground.max() == pytest.approx(160, abs=2)
    assert float(m.height(X + 200, Y + 200)) == pytest.approx(160, abs=2)
    assert m.texture[-20, 200].tolist() == [255, 0, 0] and m.texture[20, 200].tolist() == [228, 231, 226]       # güney kırmızı
    scene.load(m)
    scene.reset()
    scene.tilt = 89.5
    img = scene.image(300, 300)
    low, high = img[160:240, 100:200].astype(int), img[60:140, 100:200].astype(int)
    assert (low[..., 0] - low[..., 1]).mean() > 80 and abs(high[..., 0] - high[..., 1]).mean() < 20      # kuzey yukarıda, dönmemiş
    p = scene.pick(150, 150, 300)
    assert p == pytest.approx((X + 200, Y + 200, 160), abs=6)
    assert scene.pick(1, 1, 300) is None
    # yükseklik abartması seçilen yerin gerçek yüksekliğini bozmaz
    scene.exaggerate(3)
    scene.image(300, 300)
    assert scene.pick(150, 150, 300)[2] == pytest.approx(160, abs=6)


def test_nothing_is_drawn_outside_the_dem(hill, scene):
    m = scene3d.prepare([], core.parse_crs("5254"), (X - 400, Y, X + 400, Y + 400), hill, detail=80, image=64)
    scene.load(m)
    scene.reset()
    scene.tilt = 89.5
    scene.image(300, 300)
    assert scene.pick(100, 150, 300) is None and scene.pick(200, 150, 300)[0] > X


def test_buildings_stand_on_the_ground(hill, scene):
    b = vec(Polygon([(X + 40, Y + 40), (X + 100, Y + 40), (X + 100, Y + 100), (X + 40, Y + 100)], [[(X + 60, Y + 60), (X + 80, Y + 60), (X + 80, Y + 80), (X + 60, Y + 80)]]),
            box(X + 300, Y + 300, X + 340, Y + 340), box(X + 5000, Y, X + 5001, Y + 1), kat=[10, 2, 4])
    b.color = "#0000ff"
    assert scene3d.default_mode(b) == ("extrude", "kat")
    m = scene3d.prepare([b], core.parse_crs("5254"), EXT, hill, detail=100, image=256)
    mesh = m.meshes[0]
    first = mesh.points[mesh.points[:, 0] < X + 150]
    assert first[:, 2].max() - 100 == pytest.approx(30, abs=1) and mesh.points[:, 0].max() < X + 1000
    p = mesh.points[mesh.faces]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    roof = np.abs(n[:, 2]) / 2
    assert roof.sum() == pytest.approx(60 * 60 - 20 * 20 + 40 * 40)          # avlu kapanmaz
    scene.load(m)
    scene.reset()
    blue = scene.image(400, 300).astype(int)
    assert ((blue[..., 2] - blue[..., 0]) > 90).mean() > .01
    m = scene3d.prepare([b], core.parse_crs("5254"), EXT, hill, {id(b): ("extrude", 12.0)}, 100, 256)
    assert m.meshes[0].points[m.meshes[0].points[:, 0] < X + 150][:, 2].max() - 100 == pytest.approx(12, abs=1)
    assert scene3d.prepare([b], core.parse_crs("5254"), EXT, hill, {id(b): ("off", None)}, 100, 256).meshes == []


def test_solids_keep_their_own_z(hill):
    wall = Polygon([(X, Y, 100), (X + 10, Y, 100), (X + 10, Y, 120), (X + 5, Y, 130), (X, Y, 120)])
    for g in (wall, Polygon([(X, Y, 1), (X + 9, Y, 2), (X + 9, Y + 9, 3), (X, Y + 9, 2)])):
        t = scene3d._triangles(g).reshape(-1, 3, 3)
        size = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum() / 2
        assert size == pytest.approx(surface._area(g))
    many = [vec(wall), vec(LineString([(X, Y, 5), (X + 50, Y + 50, 90)])), vec(Point(X + 5, Y + 5, 7), Point(X + 6, Y + 6, 9))]
    m = scene3d.prepare(many, core.parse_crs("5254"), EXT, None, detail=50, image=64)
    assert [len(x.points) for x in m.meshes] == [9, 2, 2] and m.meshes[2].points[:, 2].tolist() == [7, 9]


def test_cloud_in_the_scene(tmp_path, town, scene):  # noqa: F811
    layer = cloud.open_cloud(write(tmp_path / "a.laz", *town))
    layer.path = str(tmp_path / "a.laz")
    m = scene3d.prepare([layer], core.parse_crs("4326"), tuple(layer.gdf.to_crs(4326).total_bounds), None, detail=50, image=64)
    assert m.crs.to_epsg() in (32635, 32636) and len(m.meshes[0].points) > 150_000      # örnek değil, dosyanın tamamı
    layer.cat_field, layer.cats = "sınıf", [["6", "#ff0000"]]
    m = scene3d.prepare([layer], layer.crs, tuple(layer.gdf.total_bounds), None, detail=50, image=64)
    assert (m.meshes[0].colors == [255, 0, 0]).all(1).mean() == pytest.approx((town[1] == 6).mean(), rel=.05)
    scene.load(m)
    scene.reset()
    assert near(scene.image(300, 300), [255, 0, 0]) > .002


def test_camera_and_export(hill, scene, tmp_path):
    m = scene3d.prepare([], core.parse_crs("5254"), EXT, hill, detail=60, image=64)
    scene.load(m)
    scene.reset()
    a = scene.image(200, 150)
    scene.rotate(90, 0)
    assert scene.eye()[1][0] < -100 and a.shape == (150, 200, 3)            # doğuya bakan göz batıdadır
    scene.rotate(0, -200)
    assert scene.tilt == 2
    scene.zoom(1e-9)
    scene.image(100, 100)
    eye = scene.renderer.GetActiveCamera().GetPosition()
    assert eye[2] + m.origin[2] > float(m.height(eye[0] + m.origin[0], eye[1] + m.origin[1]))
    before = scene.focus[:]
    scene.turn = 0
    scene.pan(0, 50, 150)
    assert scene.focus[1] > before[1]
    scene.export(tmp_path / "s.gltf")
    assert json.loads((tmp_path / "s.gltf").read_text())["meshes"]


def test_clear_errors(hill):
    with pytest.raises(PaftaError, match="kapsamıyor"):
        scene3d.prepare([], core.parse_crs("5254"), (X + 9000, Y, X + 9100, Y + 100), hill)
    with pytest.raises(PaftaError, match="geniş"):
        scene3d.prepare([], core.parse_crs("5254"), (0, 0, 9e6, 9e6), None)
    with pytest.raises(PaftaError, match="koordinat"):
        scene3d.prepare([], None, EXT, None)
    assert shapely.get_num_geometries(box(0, 0, 1, 1)) == 1


def test_no_opengl_gives_a_message_instead_of_a_crash(monkeypatch):
    monkeypatch.setattr(scene3d, "usable", lambda: False)
    with pytest.raises(PaftaError, match="OpenGL"):
        scene3d.Scene()


@needs_card
def test_trial_scene():
    assert scene3d.trial()
