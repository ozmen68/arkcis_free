from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import shapely
from pyproj import CRS

from pafta import core, drone, meshmodel, scene3d
from pafta.core import PaftaError
from test_drone import E0, N0, SIDE, control, height
from test_drone import flight as flight_  # noqa: F401
from test_tools3d import app, wait, win  # noqa: F401

GREEN, RED, BLUE = (40, 160, 60), (200, 40, 40), (50, 60, 210)


@pytest.fixture
def town(monkeypatch):
    """Düz zeminde 12 m'lik bir bina; fotoğraflar gerçek geometriden çizilir."""
    k = np.array([[500.0, 319.5, 239.5, 0, 0]])
    down = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]])
    photos, look = [], {}
    u, v = np.meshgrid(np.arange(640), np.arange(480))
    ray = np.stack([(u - 319.5) / 500, (v - 239.5) / 500, np.ones(u.shape)], -1)
    for x in (-40, -20, 0, 20, 40):
        for y in (-40, -20, 0, 20, 40):
            tilt = drone.rodrigues(np.array([[-.35 * np.sign(y), -.35 * np.sign(x), 0]]))[0] if x or y else np.eye(3)
            R, C = down @ tilt.T, np.array([x, y, 60.0])
            if (C + 60 * R[2])[:2] @ [x, y] > np.hypot(x, y)**2:        # içeriye baksın
                R = down @ tilt
            d = ray @ R
            t = -60 / d[..., 2]
            im = np.empty((480, 640, 3), "u1")
            im[:] = GREEN
            for axis in (0, 1):         # duvarlar
                for side in (-10, 10):
                    with np.errstate(all="ignore"):
                        s = (side - C[axis]) / d[..., axis]
                        q = C + d * s[..., None]
                    on = (s > 0) & (s < t) & (np.abs(q[..., 1 - axis]) <= 10) & (q[..., 2] > 0) & (q[..., 2] < 12)
                    im[on], t = BLUE, np.where(on, s, t)
            s = (12 - 60) / d[..., 2]
            q = C + d * s[..., None]
            on = (np.abs(q[..., :2]) <= 10).all(-1) & (s < t)
            im[on] = RED
            p = drone.Photo(f"{x},{y}", 640, 480, 500.0, "k", R=R, C=C)
            photos.append(p)
            look[p.path] = im[:, :, ::-1]
    monkeypatch.setattr(drone, "image", lambda p, s=1.0, gray=False: look[p.path] if s == 1 else cv2.resize(look[p.path], None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
    n = 240
    c = -30 + (np.arange(n) + .5) * .25
    xx, yy = np.meshgrid(c, -c)
    dsm = np.where((np.abs(xx) < 10) & (np.abs(yy) < 10), 12.0, 0.0).astype("f4")
    dsm[:12, :12] = np.nan
    return SimpleNamespace(used=photos, K=k, dsm=dsm, corner=np.array([-30.0, 30.0]), cell=.25, ground=lambda: .12, _gains=lambda: np.ones(len(photos)), crs=CRS.from_epsg(5254), origin=np.array([5e5, 44e5, 100.0]))


def painted(parts):
    """Yüz ortaları, birim normaller ve dokudan okunan renk"""
    mid, normal, color = [], [], []
    for p, f, uv, img in parts:
        t = p[f]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        q = uv[f].mean(1) * img.shape[1::-1] - .5
        mid.append(t.mean(1))
        normal.append(n)
        color.append(img[np.clip(q[:, 1].round().astype(int), 0, img.shape[0] - 1), np.clip(q[:, 0].round().astype(int), 0, img.shape[1] - 1)])
    return np.vstack(mid), np.vstack(normal) / 2, np.vstack(color).astype(int)


def test_walls_roof_and_hidden_ground(town):
    mid, n, color = painted(meshmodel.build(town, most=30000, textures=1))
    area = np.linalg.norm(n, axis=1)
    assert (n[:, 2] > 0).all() and n[:, 2].sum() == pytest.approx(3600 - 9, rel=.01)
    is_ = lambda c: np.abs(color - c).max(1) < 60
    wall = (n[:, 2] / area < .2) & (mid[:, 2] > 2) & (mid[:, 2] < 10)
    assert area[wall].sum() > 400 and np.average(is_(BLUE)[wall], weights=area[wall]) > .9
    roof = (mid[:, 2] > 11.9) & (np.abs(mid[:, :2]).max(1) < 9)
    assert np.average(is_(RED)[roof], weights=area[roof]) > .99
    near = (mid[:, 2] < .1) & (np.abs(mid[:, :2]).max(1) > 10.8)          # bina dibi: önünü kapatan fotoğraf seçilmez
    assert np.average(is_(GREEN)[near], weights=area[near]) > .98


def test_files_and_layer(town, tmp_path):
    parts = meshmodel.build(town, most=8000, textures=1)
    path = tmp_path / "ışık.glb"
    meshmodel.write_glb(path, parts, town.crs, town.origin)
    back, crs, origin = meshmodel.read_glb(path)
    assert crs.to_epsg() == 5254 and origin.tolist() == [5e5, 44e5, 100]
    for a, b in zip(parts, back):
        assert np.abs(a[0] - b[0]).max() < 1e-4 and (a[1] == b[1]).all() and np.abs(a[2] - b[2]).max() < 1e-5 and np.abs(a[3].astype(int) - b[3]).mean() < 6
    layer = core.open_vector(path)
    assert meshmodel.is_model(layer) and layer.gdf.area[0] == pytest.approx(3600, rel=.02) and layer.gdf.geometry[0].centroid.x == pytest.approx(5e5, abs=1)
    assert core.list_sublayers(path) == [("ışık", "Polygon")]
    meshmodel.write_obj(tmp_path / "m.obj", parts, town.crs, town.origin)
    rows = (tmp_path / "m.obj").read_text(encoding="utf-8").splitlines()
    assert sum(r.startswith("v ") for r in rows) == sum(r.startswith("vt ") for r in rows) == sum(len(p[0]) for p in parts)
    assert sum(r.startswith("f ") for r in rows) == sum(len(p[1]) for p in parts) and (tmp_path / "m_1.jpg").exists() and "EPSG:5254" in (tmp_path / "m.txt").read_text(encoding="utf-8")
    bad = tmp_path / "x.glb"
    bad.write_bytes(b"glTF" + b"\0" * 40)
    with pytest.raises(PaftaError, match="desteklenmiyor"):
        core.open_vector(bad)


def test_pack():
    r = np.random.default_rng(1)
    w, h = r.integers(3, 90, (2, 400))
    page, x, y = meshmodel.pack(w, h, 256)
    assert (x + w <= 256).all() and (y + h <= 256).all()
    for k in range(page.max() + 1):
        on = page == k
        b = shapely.box(x[on], y[on], (x + w)[on], (y + h)[on])
        assert shapely.union_all(b).area == (w * h)[on].sum()


def test_photos_give_the_true_picture(flight_, tmp_path):  # noqa: F811
    folder, truth, tex = flight_
    layers, s = drone.process(list(folder.glob("*.jpg")), tmp_path, quality="Hızlı önizleme", cloud=False, model3d=True,
                              control=control(tmp_path, truth, [(50, 55), (110, 55), (80, 80), (50, 105), (110, 105)]))
    assert meshmodel.is_model(next(l for l in layers if l.name == "3B model"))
    parts, _, origin = meshmodel.read_glb(tmp_path / "model.glb")
    mid, n, color = painted(parts)
    x, y = mid[:, 0] + origin[0] - E0, mid[:, 1] + origin[1] - N0
    on = (x > 50) & (x < 110) & (y > 55) & (y < 105)
    d = mid[on, 2] + origin[2] - height(x[on], y[on])
    assert on.sum() > 2000 and np.median(np.abs(d)) < .2
    best = max(np.corrcoef(cv2.blur(tex, (3, 3))[np.clip(((SIDE - y[on] + b) * 15).astype(int), 0, 2399), np.clip(((x[on] + a) * 15).astype(int), 0, 2399), 0], color[on, 0])[0, 1]
               for a in np.arange(-.2, .21, .05) for b in np.arange(-.2, .21, .05))
    assert best > .8


@pytest.mark.skipif(not scene3d.usable(), reason="bu makinede OpenGL yok; Linux işinde denenir")
def test_model_in_the_scene(town, win, tmp_path):  # noqa: F811
    path = tmp_path / "bina.glb"
    meshmodel.write_glb(path, meshmodel.build(town, most=8000, textures=1), town.crs, town.origin)
    win.open_paths([str(path)])
    wait(win, lambda: win.layers)
    win.zoom_all()
    s = win.open_scene()
    wait(win, lambda: s.view.img is not None)
    s.scene.tilt = 40
    img = s.scene.image(500, 400).astype(int)
    seen = [(np.abs(img - c).max(-1) < 45).mean() for c in (GREEN, RED, BLUE)]
    assert min(seen) > .004 and seen[0] > .1 and win.errors == []
    assert s.editor.rows() == []
    s.rebuild()
    wait(win)
    assert win.errors == []
