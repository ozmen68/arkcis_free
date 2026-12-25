from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest

from pafta import photos
from pafta.core import PaftaError
from test_tools3d import wait, win  # noqa: F401


def _photo(path, lat=39.92, lon=32.85, way=90.0, size=(64, 48), turn=1, xmp=None, colour=(200, 30, 30)):
    im, exif = Image.new("RGB", size, colour), Image.Exif()
    exif[0x0112] = turn
    exif.get_ifd(0x8769)[0x9003] = "2026:05:01 10:20:30"
    if lat is not None:
        dms = lambda v: (int(v), int(v % 1 * 60), round(v * 60 % 1 * 60, 4))
        gps = exif.get_ifd(0x8825)
        gps.update({1: "N" if lat >= 0 else "S", 2: dms(abs(lat)), 3: "E" if lon >= 0 else "W", 4: dms(abs(lon)), 5: b"\0", 6: 905.5})
        if way is not None:
            gps.update({16: "T", 17: way})
    im.save(path, exif=exif, **({"xmp": xmp} if xmp else {}))
    return path


def test_place_time_and_direction(tmp_path):
    _photo(tmp_path / "çatı.jpg")
    _photo(tmp_path / "güney.jpg", -10.5, 30.25, None)
    _photo(tmp_path / "konumsuz.jpg", None)
    (tmp_path / "bozuk.jpg").write_bytes(b"x")
    layer, left = photos.load([tmp_path], 5254)
    g = layer.gdf.set_index("ad")
    assert sorted(left) == ["bozuk.jpg", "konumsuz.jpg"] and layer.crs.to_epsg() == 5254
    p = layer.gdf.to_crs(4326).set_index("ad").geometry
    assert (p["çatı"].x, p["çatı"].y) == pytest.approx((32.85, 39.92), abs=1e-6) and p["güney"].y == pytest.approx(-10.5, abs=1e-6)
    assert g.loc["çatı", "yön"] == 90 and np.isnan(g.loc["güney", "yön"]) and g.loc["çatı", "yükseklik"] == 905.5 and str(g.loc["çatı", "tarih"]) == "2026-05-01 10:20:30"
    fan = photos.views(layer).gdf
    assert len(fan) == 1 and fan.geometry[0].centroid.x > g.geometry["çatı"].x + 15        # doğuya bakıyor
    with pytest.raises(PaftaError, match="konum"):
        photos.load([tmp_path / "konumsuz.jpg"])


def test_panorama_is_recognised_and_turns_the_right_way(tmp_path):
    xmp = b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:Description GPano:ProjectionType="equirectangular" GPano:PoseHeadingDegrees="350.5"/></x:xmpmeta>'
    r = photos.read(_photo(tmp_path / "a.jpg", size=(400, 200), way=None, xmp=xmp))
    assert r["360"] and r["yön"] == 350.5 and not photos.read(_photo(tmp_path / "b.jpg"))["360"]
    lon, lat = np.meshgrid((np.arange(720) + .5) / 2 - 180, 90 - (np.arange(360) + .5) / 2)
    img = np.dstack([(lon + 180) / 360 * 255, (lat + 90) / 180 * 255, np.zeros_like(lon)]).round().astype("u1")
    for yaw, pitch in ((0, 0), (90, 0), (-60, 30), (10, -45)):
        v = photos.look(img, yaw, pitch, 60, 101, 81)[40, 50].astype(float)
        assert v[0] / 255 * 360 - 180 == pytest.approx(yaw, abs=1.6) and v[1] / 255 * 180 - 90 == pytest.approx(pitch, abs=1.6)
    view = photos.look(img, 0, 0, 60, 101, 81).astype(float)
    assert view[40, 100, 0] / 255 * 360 - 180 == pytest.approx(30, abs=2) and view[0, 50, 1] > view[80, 50, 1]


def test_rotated_phone_picture_stands_up(tmp_path):
    assert photos.picture(_photo(tmp_path / "a.jpg", turn=6)).shape == (64, 48, 3)
    with pytest.raises(PaftaError, match="yerinde yok"):
        photos.picture(tmp_path / "yok.jpg")


def test_window_follows_the_map(tmp_path, win):  # noqa: F811
    from pafta import photoui
    a, b = _photo(tmp_path / "a.jpg"), _photo(tmp_path / "b.jpg", 39.93, 32.86, size=(400, 200), xmp=b'GPano:ProjectionType="equirectangular"')
    photoui.add(win, [str(a), str(b)])
    wait(win, lambda: win.model_windows)
    w = win.model_windows[-1]
    layer = w.layer()
    assert [l.name for l in win.layers] == ["Fotoğraflar", "Bakış yönleri"] or [l.name for l in win.layers] == ["Bakış yönleri", "Fotoğraflar"]
    assert w.view.img is not None and not w.view.round and not win.errors
    layer.selected = np.array([False, True])
    win.canvas.refresh()
    assert w.row == 1 and w.view.round
    w.view.grab()
    QTest.mousePress(w.view, Qt.LeftButton, Qt.NoModifier, QPoint(200, 100))
    QTest.mouseMove(w.view, QPoint(100, 100))
    QTest.mouseRelease(w.view, Qt.LeftButton, Qt.NoModifier, QPoint(100, 100))
    assert w.view.yaw > 0                   # görüntü sola çekilince sağa bakılır
    w.step(1)
    assert w.row == 0 and layer.selected.tolist() == [True, False]
    Path(a).unlink()
    w.show_row(0)
    assert w.view.img is None and "yerinde yok" in w.view.text
    win.layers.remove(layer)
    win.canvas.refresh()
    assert w.view.img is None
    w.close()
