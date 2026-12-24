import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely

from pafta import core, indoor, maritime
from pafta.core import PaftaError
from test_linear import lines
from test_raster import X, Y, dem as make


def pts(xy, **cols):
    return gpd.GeoDataFrame(cols, geometry=shapely.points(np.array(xy, float) + [X, Y]), crs=5254)


def test_soundings_keep_the_shallowest():
    r = np.random.default_rng(0)
    xy, z = r.uniform(0, 1000, (2000, 2)), r.uniform(2, 30, 2000)
    g = maritime.thin(pts(xy, d=z), "d", 100)
    c = shapely.get_coordinates(g.geometry)
    far = np.hypot(*(c[:, None] - c[None]).T)
    assert g["d"].min() == z.min() and far[far > 0].min() > 100 and len(g) < 120
    assert maritime.thin(pts([(0, 0), (1, 0)], d=[-5, -2]), "d", 10, up=True)["d"].tolist() == [-2]


@pytest.fixture
def sea(tmp_path):
    a = np.tile(np.arange(20.0), (10, 1))       # doğuya derinleşen taban, 10 m hücre
    return make(tmp_path, a)


def test_depth_areas_and_clearance(sea):
    g = maritime.areas(sea, "5 10")
    assert g["aralık"].tolist() == ["5 m'den sığ", "5 - 10 m", "10 m'den derin"] and g.area.sum() == pytest.approx(shapely.box(*g.total_bounds).area)
    c = maritime.clearance(sea, 8, 2, tide=1).set_index("durum").area
    assert c["Geçilemez"] / c.sum() == pytest.approx(7 / 20) and c["Riskli"] / c.sum() == pytest.approx(2 / 20)
    with pytest.raises(PaftaError):
        maritime.areas(sea, "a")


def test_track_sections(sea):
    b = maritime.areas(sea, "5").total_bounds
    y = (b[1] + b[3]) / 2
    line = gpd.GeoDataFrame(geometry=[shapely.LineString([(b[0] + 1, y), (b[2] - 1, y)])], crs=sea.crs)
    t = maritime.track(line, sea, 8, 2)
    assert t["durum"].tolist() == ["Geçilemez", "Riskli", "Güvenli"] and t["en_az_açıklık_m"].tolist() == [-8, 0, 2]
    assert t.length.sum() == pytest.approx(line.length[0])


def test_seabed_shapes(tmp_path):
    yy, xx = np.mgrid[:80, :90]
    a = -50 + 20 * np.exp(-((xx - 40)**2 + (yy - 40)**2) / 30.0)
    r = make(tmp_path, a)
    p = maritime.position(r, tmp_path / "p.tif", 3, 10)
    import rasterio
    with rasterio.open(p.raster) as s:
        v = s.read(1)
        assert np.unravel_index(np.argmax(v), v.shape) == (40, 40) and abs(v[5, 5]) < .1
    s = maritime.seabed(r, tmp_path / "s.tif", 5, 20)
    with rasterio.open(s.raster) as f:
        v = f.read(1)
        assert v[40, 40] == 5 and v[2, 2] == 3 and s.raster_classes[4][1].startswith("Sırt")
    q = maritime.roughness(make(tmp_path, xx * 3.0, name="e.tif"), tmp_path / "q.tif")
    with rasterio.open(q.raster) as f:
        assert np.nanmax(f.read(1, masked=True)) < 1e-5     # düz eğim pürüz sayılmaz


def test_rooms_close_doors_and_take_names():
    w = lines([(0, 0), (10, 0), (10, 5), (0, 5), (0, 0)], [(5, 0), (5, 2)], [(5, 3), (5, 5)])
    names = pts([(2, 2), (8, 2)], ad=["101", "102"])
    g = indoor.rooms(w, 1.2, names=names, name_field="ad")
    assert sorted(g["ad"]) == ["101", "102"] and g["alan_m2"].tolist() == [25, 25]
    assert len(indoor.rooms(w, 0)) == 1


def test_route_between_floors():
    ways = lines([(0, 0), (100, 0)], [(0, 0), (100, 0)], [(50, 0), (50, 30)], kat=[0, 1, 1])
    links = pts([(90, 1), (10, 1)], a=[0, 0], b=[1, 1], sn=[10, 60], tür=["asansör", "merdiven"])
    stops = pts([(0, 0), (50, 30)], kat=[0, 1], ad=["Giriş", "Oda"])
    legs, guide, total = indoor.route(ways, "kat", links, "a", "b", "sn", stops, "kat", ["Giriş", "Oda"], 1.0, usable="tür")
    assert legs["kat"].tolist() == ["0", "1"] and legs["uzunluk_m"].tolist() in ([90, 70], [10, 70])
    assert total == pytest.approx(140) and any("katına geç" in t for t in guide["adım"])
    with pytest.raises(PaftaError, match="arasında yol yok"):
        indoor.route(ways, "kat", None, None, None, None, stops, "kat", ["Giriş", "Oda"])
    with pytest.raises(PaftaError, match="koridor yok"):
        indoor.route(ways, "kat", links, "a", "b", "sn", pts([(0, 0), (0, 500)], kat=[0, 1]), "kat", ["a", "b"])
