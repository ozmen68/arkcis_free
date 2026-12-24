import geopandas as gpd
import numpy as np
import pytest
import shapely

from pafta import aviation, topo
from pafta.core import PaftaError
from test_linear import lines
from test_raster import X, Y


def at(lon, lat):
    return gpd.GeoDataFrame(geometry=[shapely.Point(lon, lat)], crs=4326)


def test_known_sheets():
    ankara = at(32.8541, 39.9208)
    assert topo.index(ankara, 100_000)["pafta"].tolist() == ["I29"]
    assert topo.index(at(39.2, 40.9), 100_000)["pafta"].tolist() == ["G42"]
    assert topo.index(ankara, 50_000)["pafta"].tolist() == ["I29-b"]
    assert topo.index(ankara, 25_000)["pafta"].tolist() == ["I29-b2" if 32.8541 > 32.875 else "I29-b1" if 39.9208 > 39.875 else "I29-b4"]
    for scale in topo.SCALES:
        s = topo.index(ankara, scale)
        assert len(s) == 1 and s.geometry[0].buffer(1e-9).contains(ankara.geometry[0])
        again = topo.sheet(s["pafta"][0])
        assert again["ölçek"][0] == scale and again.geometry[0].equals(s.geometry[0])


def test_sheet_sizes_and_names():
    b = topo.sheet("i29a1").total_bounds
    assert np.allclose(b, [32.5, 39.875, 32.625, 40]) and topo.sheet("İ29 A 01")["pafta"][0] == "I29-a-01"
    assert np.allclose(np.ptp(topo.sheet("I29-a-25").total_bounds.reshape(2, 2), axis=0), .05)
    small = topo.sheet("I29-a-01-a-1").to_crs(5254).area[0]
    assert small == pytest.approx(topo.sheet("I29-a-01-a").to_crs(5254).area[0] / 4, rel=.01)
    for bad in ("Q29", "I29-e", "I29-a-26", "x"):
        with pytest.raises(PaftaError):
            topo.sheet(bad)
    with pytest.raises(PaftaError, match="Türkiye"):
        topo.index(at(2, 48), 25_000)


def test_grids():
    a = gpd.GeoDataFrame(geometry=[shapely.box(X + 100, Y + 100, X + 2900, Y + 1900)], crs=5254)
    g = topo.grid(a, 1000, 5254)
    assert len(g) == 7 and set(g["yön"]) == {"Sağa", "Yukarı"} and g["etiket"][0] == str(int(X))
    d = topo.grid(a, 1 / 60, 5254, True)
    assert d.crs.is_geographic and all("°" in t for t in d["etiket"])
    assert topo.dms(32.5, "D") == "32°30'D" and topo.dms(1 / 3600, "K") == "0°00'01\"K"


def test_generalisation():
    r = np.random.default_rng(0)
    y = np.r_[0, r.normal(size=99), 0]
    line = np.column_stack([np.arange(101) + X, y + Y])
    left = shapely.polygons(np.vstack([line, [[X + 100, Y - 50], [X, Y - 50]]]))
    right = shapely.polygons(np.vstack([line, [[X + 100, Y + 50], [X, Y + 50]]]))
    g = topo.coverage(gpd.GeoDataFrame(geometry=[left, right], crs=5254), 3)
    assert shapely.get_num_coordinates(g.geometry[0]) < 60 and g.geometry[0].intersection(g.geometry[1]).area == 0
    assert g.union_all().area == pytest.approx(10000)
    s = topo.smooth(lines([(0, 0), (10, 0), (10, 10)]))
    c = shapely.get_coordinates(s.geometry[0]) - [X, Y]
    assert c[0].tolist() == [0, 0] and c[-1].tolist() == [10, 10] and [10, 0] not in c.tolist()
    b = topo.buildings(gpd.GeoDataFrame(geometry=[shapely.box(X, Y, X + 10, Y + 10), shapely.box(X + 14, Y, X + 24, Y + 10), shapely.box(X + 200, Y, X + 202, Y + 2)], crs=5254), 5, 25)
    assert b["bina_sayısı"].tolist() == [2] and b["alan_m2"][0] == pytest.approx(240, rel=.02)


def test_thinning_keeps_through_roads():
    g = lines([(0, 0), (100, 0)], [(100, 0), (105, 0)], [(105, 0), (300, 0)], [(100, 0), (100, 20)], [(300, 0), (305, 0)], no=range(5))
    out, n = topo.thin(g, 50)
    assert n == 2 and out["no"].tolist() == [0, 1, 2]


@pytest.fixture
def runway():
    g = lines([(0, 0), (3000, 0)])
    return aviation.Runway(g, 100, 110, "Hassas yaklaşma", 4)


def test_surface_heights(runway):
    p = np.array([[-60, 0], [-3060, 0], [-6660, 0], [-15060, 0], [0, 140], [0, 240], [1500, 2000], [1500, 5000], [1500, 6001], [1500, 6000]], float) + [X, Y]
    m = runway.limits(p)
    assert m["Yaklaşma 1"][:4].round(6).tolist() == [100, 160, 250, 250]
    assert m["Geçiş"][4:6].round(3).tolist() == [100, 114.3] and m["İç yatay"][6] == 145
    assert m["Konik"][7] == pytest.approx(195) and np.isnan(m["Konik"][8]) and m["Konik"][9] == pytest.approx(245)
    assert m["Kalkış 1"][0] == 100 and m["Kalkış 1"][1] == 160


def test_drawn_surfaces_match_the_heights(runway):
    s = runway.surfaces()
    assert set(s["yüzey"]) == {"Pist şeridi", "İç yatay", "Konik", "Yaklaşma 1", "Yaklaşma 2", "Geçiş", "Kalkış 1", "Kalkış 2"}
    for name, g in zip(s["yüzey"], s.geometry):
        c = shapely.get_coordinates(g, include_z=True)
        mid = c[:, :2] + (np.array([g.centroid.x, g.centroid.y]) - c[:, :2]) * 1e-6 if g.geom_type == "Polygon" else c[:, :2]
        z = runway.limits(mid)[name].to_numpy()
        ok = np.isfinite(z)
        assert ok.mean() > .4 and np.allclose(z[ok], c[ok, 2], atol=.05), name


def test_obstacles(runway):
    g = gpd.GeoDataFrame({"ad": list("abcd")}, geometry=[shapely.Point(X - 1060, Y), shapely.Point(X - 1060, Y + 5), shapely.box(X + 1400, Y + 100, X + 1500, Y + 300), shapely.Point(X, Y + 50000)], crs=5254)
    out, lost = aviation.check(runway, g, [121, 119, 120, 500])
    assert out["durum"].tolist() == ["Engel", "Uygun", "Engel", "Dışında"] and out["aşma_m"][0] == pytest.approx(1)
    assert out["yüzey"][2] == "Pist şeridi" and lost == 0
