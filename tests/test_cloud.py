import laspy
import numpy as np
import pytest
from pyproj import CRS
from shapely.geometry import Point, box

from pafta import cloud
from pafta.core import PaftaError
from test_raster import X, Y, values, vec


def ground(x, y):
    return 100 + 0.05 * (x - X) + 3 * np.sin((y - Y) / 40)


def write(path, xyz, kind=0, crs=5254, colour=None, point_format=7):
    h = laspy.LasHeader(point_format=point_format, version="1.4")
    h.scales, h.offsets = [.001] * 3, [X, Y, 0]
    if crs:
        h.add_crs(CRS.from_epsg(crs))
    las = laspy.LasData(h)
    las.x, las.y, las.z = np.asarray(xyz, float).T
    las.classification = np.broadcast_to(kind, len(xyz)).astype("uint8")
    las.intensity = np.arange(len(xyz)) % 1000
    if colour is not None:
        las.red, las.green, las.blue = colour
    las.write(str(path))
    return path


@pytest.fixture
def town(tmp_path):
    """Eğimli ve dalgalı zemin, iki bina, ağaçlar ve hatalı alçak noktalar; gerçek sınıflar biliniyor."""
    r = np.random.default_rng(0)
    xy = r.uniform(0, 200, (160_000, 2)) + [X, Y]
    z, kind = ground(*xy.T) + r.normal(0, .03, len(xy)), np.full(len(xy), 2)
    for (a, b, c, d), h in (((40, 40, 70, 55), 9), ((120, 100, 135, 130), 15)):
        roof = (xy[:, 0] > X + a) & (xy[:, 0] < X + c) & (xy[:, 1] > Y + b) & (xy[:, 1] < Y + d)
        z[roof], kind[roof] = ground(X + (a + c) / 2, Y + (b + d) / 2) + h, 6
    for cx, cy in r.uniform(10, 190, (40, 2)):
        d = np.hypot(xy[:, 0] - X - cx, xy[:, 1] - Y - cy)
        tree = (d < 4) & (kind == 2) & (r.random(len(xy)) < .7)
        z[tree] += r.uniform(1.5, 9, tree.sum())
        kind[tree] = 5
    bad = r.choice(np.flatnonzero(kind == 2), 5)
    z[bad] -= 30
    kind[bad] = 1
    return np.column_stack([xy, z]), kind


def test_open_shows_a_sample_but_knows_the_total(tmp_path, town, monkeypatch):
    xyz, kind = town
    monkeypatch.setattr(cloud, "CHUNK", 33_333)
    layer = cloud.open_cloud(write(tmp_path / "a.laz", xyz, kind))
    assert 70_000 < len(layer.gdf) <= 100_000 and "160.000" in layer.name and layer.crs.to_epsg() == 5254
    k = np.arange(0, len(xyz), 2)
    assert layer.gdf["z"].to_numpy() == pytest.approx(xyz[k, 2], abs=.001) and layer.gdf["sınıf"].tolist() == kind[k].tolist()
    s = cloud.summary(tmp_path / "a.laz").set_index("sınıf")
    assert s["nokta"].to_dict() == {i: int((kind == i).sum()) for i in (1, 2, 5, 6)} and s.loc[6, "ad"] == "Bina"


def test_colour_crs_and_broken_files(tmp_path):
    xyz = [[X, Y, 1], [X + 1, Y + 1, 2]]
    s = cloud.sample(write(tmp_path / "c.las", xyz, colour=([65535, 0], [0, 257], [0, 0])))
    assert s["renk"].tolist() == [[255, 0, 0], [0, 1, 0]]
    p = write(tmp_path / "n.las", xyz, crs=None)
    assert cloud.open_cloud(p).crs is None
    assert cloud.set_crs(p, tmp_path / "m.laz", "5254").crs.to_epsg() == 5254
    (tmp_path / "x.las").write_bytes(b"LASF bozuk")
    with pytest.raises(PaftaError, match="açılamadı"):
        cloud.open_cloud(tmp_path / "x.las")


def test_ground_classification(tmp_path, town):
    xyz, kind = town
    src = write(tmp_path / "a.laz", xyz, 0)
    out = cloud.classify(src, tmp_path / "b.laz", plants=True)
    assert out.path.endswith("b.laz")
    got = laspy.read(str(tmp_path / "b.laz"))
    k = np.asarray(got.classification)
    assert (k[kind == 2] == 2).mean() > .98         # zeminin tanınması
    assert (k[kind == 6] == 2).mean() < .01         # bina zemine karışmaz
    assert (k[kind == 5] == 2).mean() < .03
    assert (k[kind == 1] != 2).all()
    assert (np.asarray(got.intensity) == np.arange(len(xyz)) % 1000).all()      # diğer bilgiler korunur
    assert (np.asarray(laspy.read(str(src)).classification) == 0).all()         # kaynak değişmez
    z = values(cloud.model(tmp_path / "b.laz", tmp_path / "dtm.tif", 1, "dtm"))
    c, r = np.meshgrid(np.arange(200) + .5, np.arange(200) + .5)
    error = z[:200, :200] - ground(X + c, Y + 200 - r)
    assert np.nanstd(error) < .12 and np.nanmax(np.abs(error)) < 1.0
    h = values(cloud.model(tmp_path / "b.laz", tmp_path / "h.tif", 1, "height"))
    assert h[200 - 48, 55] == pytest.approx(9, abs=.5) and h[200 - 115, 127] == pytest.approx(15, abs=.5)
    with pytest.raises(PaftaError, match="zaten var"):
        cloud.classify(src, tmp_path / "b.laz")


def test_models_and_buildings(tmp_path, town):
    xyz, kind = town
    src = write(tmp_path / "a.laz", xyz, kind)
    assert values(cloud.model(src, tmp_path / "d.tif", 2, "density")).mean() == pytest.approx(4, rel=.02)
    b = cloud.buildings(src).sort_values("yükseklik")
    assert b["alan_m2"].tolist() == pytest.approx([450, 450], rel=.1) and b["yükseklik"].tolist() == pytest.approx([9, 15], abs=1.2)
    with pytest.raises(PaftaError, match="Zemini ayır"):
        cloud.model(write(tmp_path / "z.laz", xyz, 1), tmp_path / "e.tif", 1, "dtm")


def test_extract(tmp_path, town, monkeypatch):
    monkeypatch.setattr(cloud, "CHUNK", 50_001)
    xyz, kind = town
    src = write(tmp_path / "a.laz", xyz, kind)
    area = vec(box(X, Y, X + 60, Y + 60)).gdf.to_crs(4326)
    cloud.extract(src, tmp_path / "e.laz", "6; 2", vec(*area.geometry, crs=4326))
    want = np.isin(kind, (2, 6)) & (xyz[:, 0] < X + 60) & (xyz[:, 1] < Y + 60)
    assert len(laspy.read(str(tmp_path / "e.laz"))) == pytest.approx(want.sum(), abs=5)
    cloud.extract(src, tmp_path / "t.las", every=7)
    assert len(laspy.read(str(tmp_path / "t.las"))) == len(range(0, len(xyz), 7))
    with pytest.raises(PaftaError, match="uyan nokta yok"):
        cloud.extract(src, tmp_path / "u.laz", "11")
    assert not list(tmp_path.glob(".*")) and not (tmp_path / "u.laz").exists()
    with pytest.raises(PaftaError):
        cloud.extract(src, tmp_path / "u.laz", area=vec(Point(X, Y)))


def test_fill_gaps_is_linear():
    z = np.add.outer(np.arange(30.), 2 * np.arange(30.))
    hole = z.copy()
    hole[5:20, 8:22] = np.nan
    assert cloud.fill_gaps(hole) == pytest.approx(z)
    assert np.isnan(cloud.fill_gaps(hole, 2)[12, 15]) and cloud.fill_gaps(hole, 2)[5, 8] == pytest.approx(z[5, 8])


def test_fast_window_and_gap_filling_are_exact():
    from scipy import ndimage
    r = np.random.default_rng(2)
    z = r.random((40, 55))
    for k in (1, 3, 4, 9):
        for other, eye in ((False, np.eye(2 * k + 1, dtype=bool)), (True, np.eye(2 * k + 1, dtype=bool)[::-1])):
            assert np.array_equal(cloud._diagonal(z, k, np.minimum, other), ndimage.minimum_filter(z, footprint=eye, mode="constant", cval=np.inf))
            assert np.array_equal(cloud._diagonal(z, k, np.maximum, other), ndimage.maximum_filter(z, footprint=eye, mode="constant", cval=-np.inf))
    y, x = np.mgrid[:60, :70]
    plane = 3 + 0.4 * x - 0.7 * y
    holes = r.random(plane.shape) < 0.3
    holes[20:28, 30:41] = True
    holes[[0, -1]] = holes[:, [0, -1]] = False
    assert np.allclose(cloud.fill_gaps(np.where(holes, np.nan, plane)), plane)
