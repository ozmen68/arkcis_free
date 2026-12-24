import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, Point, Polygon, box

from pafta import surface as sf
from pafta.core import PaftaError
from test_raster import X, Y, dem, grid, values, vec


def test_tin_of_a_plane():
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 100, (60, 2))
    p = vec(*[Point(X + a, Y + b) for a, b in xy], z=2 * xy[:, 0] + 5)
    t = sf.tin(p, "z")
    assert t["eğim_derece"].to_numpy() == pytest.approx(np.degrees(np.arctan(2)), abs=1e-6)
    assert t["bakı"].to_numpy() == pytest.approx(270, abs=1e-6)            # doğuya yükselen yamaç batıya bakar
    hull = shapely.convex_hull(shapely.multipoints(shapely.get_coordinates(p.gdf.geometry)))
    assert t.area.sum() == pytest.approx(hull.area) and t["alan_3b_m2"].sum() == pytest.approx(hull.area * np.sqrt(5))
    cut = sf.tin(p, "z", boundary=vec(box(X + 20, Y + 20, X + 60, Y + 60)))
    assert len(cut) < len(t) and sf.tin(p, "z", longest=25).length.max() < 75
    with pytest.raises(PaftaError, match="Z değeri yok"):
        sf.tin(p)
    with pytest.raises(PaftaError, match="doğru üzerinde"):
        sf.tin(vec(*[Point(X + i, Y + i, 1) for i in range(5)]))


def test_breakline_holds_the_ridge():
    corners = vec(*[Point(X + a, Y + b, 0) for a, b in ((0, 0), (100, 0), (0, 100), (100, 100))])
    ridge = vec(LineString([(X + 50, Y, 10), (X + 50, Y + 100, 10)]))
    t = sf.tin(corners, lines=ridge)
    assert (t.volume if hasattr(t, "volume") else (t["ortalama_z"] * t.area).sum()) == pytest.approx(5 * 100 * 100)


def test_tin_raster_from_contours(tmp_path):
    c = vec(*[LineString([(X + 10 * i, Y), (X + 10 * i, Y + 100)]) for i in range(11)], kot=[10.0 * i for i in range(11)])
    z = values(sf.tin_raster(c, tmp_path / "t.tif", 5, "kot"))
    assert z[10] == pytest.approx(np.arange(20) * 5 + 2.5, abs=1e-3)


def test_volume(tmp_path):
    x, y = grid(20, 20)
    a = dem(tmp_path, np.where(x < X + 100, 4.0, 10.0))
    t = sf.volume(a, tmp_path / "v.tif", level=6)
    assert (t["kazı_m3"][0], t["dolgu_m3"][0], t["net_m3"][0]) == pytest.approx((4 * 20000, 2 * 20000, -40000))
    b = dem(tmp_path, np.full((40, 40), 5.0), "b", cell=5)
    zone = vec(box(X, Y, X + 50, Y + 50), box(X + 150, Y, X + 200, Y + 100), ad=["sol", "sağ"])
    t = sf.volume(a, tmp_path / "w.tif", b, areas=zone, field="ad").set_index("alan")
    assert t.loc["sol", "dolgu_m3"] == pytest.approx(2500) and t.loc["sağ", "kazı_m3"] == pytest.approx(5 * 5000)


def test_profile_z_and_measures(tmp_path):
    x, y = grid(30, 30)
    a = dem(tmp_path, x - X, "eğik")
    line = vec(LineString([(X + 20, Y + 50), (X + 220, Y + 50)]))
    p = sf.profile(line, [a], 10)
    assert p["eğik"].to_numpy() == pytest.approx(20 + p["uzaklık_m"].to_numpy(), abs=1e-6) and p["uzaklık_m"].iloc[-1] == pytest.approx(200)
    up = sf.add_z(line, a, 3)
    assert shapely.get_coordinates(up.geometry[0], include_z=True)[:, 2] == pytest.approx([23, 223])
    m = sf.measures(vec(*up.geometry))
    assert m["uzunluk_3b_m"][0] == pytest.approx(200 * np.sqrt(2)) and m["z_en_çok"][0] == pytest.approx(223)
    wall = Polygon([(X, Y, 0), (X + 10, Y, 0), (X + 10, Y, 5), (X, Y, 5)])
    assert sf.measures(vec(wall))["alan_3b_m2"][0] == pytest.approx(50)
    # coğrafi koordinattaki hat da metre verir
    geo = sf.profile(vec(*line.gdf.to_crs(4326).geometry, crs=4326), [a], 10)
    assert geo["uzaklık_m"].iloc[-1] == pytest.approx(200, rel=1e-3)
    with pytest.raises(PaftaError, match="örtüşmüyor"):
        sf.add_z(vec(Point(X - 9999, Y)), a)


def test_sight(tmp_path):
    x, y = grid(11, 40)
    a = dem(tmp_path, np.where((x > X + 200) & (x < X + 210), 20.0, 0.0))
    eye, far = vec(Point(X + 5, Y + 55)), vec(Point(X + 395, Y + 55), Point(X + 105, Y + 55))
    lines, stops = sf.sight(a, eye.gdf, far.gdf, 2)
    assert lines.groupby("hedef")["hedef_görünür"].first().to_dict() == {"1": "hayır", "2": "evet"}
    assert stops["engele_uzaklık_m"][0] == pytest.approx(195, abs=10)
    hidden = lines[(lines["hedef"] == "1") & (lines["durum"] == "görünmez")]
    assert hidden.length.sum() == pytest.approx(185, abs=12)
    # hedef yeterince yüksekse engelin üstünden görünür: benzer üçgen 2 + 18 * 390 / 200
    assert len(sf.sight(a, eye.gdf, far.gdf, 2, 40)) == 1 and len(sf.sight(a, eye.gdf, far.gdf, 2, 30)) == 2


def exact_view(z, r, c, top, cell):
    """Bağımsız yavaş yöntem: her hücreye tek tek görüş hattı."""
    out = np.zeros(z.shape, bool)
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            n = max(abs(i - r), abs(j - c))
            if n == 0:
                out[i, j] = True
                continue
            t = np.arange(1, n) / n
            rr, cc = r + (i - r) * t, c + (j - c) * t
            r0, c0 = np.floor(rr + 1e-9).astype(int), np.floor(cc + 1e-9).astype(int)
            fr, fc = rr - r0, cc - c0
            r1, c1 = np.minimum(r0 + 1, z.shape[0] - 1), np.minimum(c0 + 1, z.shape[1] - 1)
            v = z[r0, c0] * (1 - fr) * (1 - fc) + z[r1, c0] * fr * (1 - fc) + z[r0, c1] * (1 - fr) * fc + z[r1, c1] * fr * fc
            far = np.hypot(i - r, j - c) * cell
            d = far * t
            goal = (z[i, j] - sf._drop(far) - top) / far
            out[i, j] = goal >= ((v - sf._drop(d) - top) / d).max(initial=-np.inf) - 1e-12
    return out


def test_viewshed_matches_the_exact_method(tmp_path):
    from scipy import ndimage
    rng = np.random.default_rng(2)
    z = ndimage.gaussian_filter(rng.normal(0, 1, (90, 110)), 5) * 400
    a = dem(tmp_path, z)
    z = values(a)
    eye = vec(Point(X + 40.5 * 10, Y + (90 - 30.5) * 10))
    got = values(sf.viewshed(a, tmp_path / "v.tif", eye.gdf, 5))
    want = exact_view(z, 30, 40, z[30, 40] + 5, 10)
    assert 0.1 < want.mean() < 0.9 and (got == want).mean() > 0.985
    flat = values(sf.viewshed(dem(tmp_path, np.zeros((50, 50)), "d"), tmp_path / "f.tif", vec(Point(X + 250, Y + 250), Point(X + 100, Y + 100)).gdf, 2))
    assert (flat == 2).all()
    near = values(sf.viewshed(dem(tmp_path, np.zeros((50, 50)), "d"), tmp_path / "g.tif", vec(Point(X + 255, Y + 255)).gdf, 2, reach=100))
    assert near.sum() == pytest.approx(np.pi * 100, rel=.05)
    with pytest.raises(PaftaError, match="yüzeyin üzerinde"):
        sf.viewshed(a, tmp_path / "h.tif", vec(Point(X - 500, Y)).gdf)


def test_curvature_hides_far_flat_ground(tmp_path):
    z = dem(tmp_path, np.zeros((3, 2000)), "uzun", cell=100)
    got = values(sf.viewshed(z, tmp_path / "v.tif", vec(Point(X + 50, Y + 150)).gdf, 1.7))[1]
    limit = np.sqrt(2 * sf.EARTH * 1.7 / (1 - sf.REFRACTION))       # ufuk uzaklığı, yaklaşık 5 km
    assert np.flatnonzero(got).max() * 100 == pytest.approx(limit, abs=200)


def test_sun_position_and_shadow(tmp_path):
    up, way = sf.sun(40, 172, 12)
    assert np.degrees(up) == pytest.approx(73.45, abs=.1) and np.degrees(way) == pytest.approx(180)
    assert np.degrees(sf.sun(40, 80, 6)[1]) == pytest.approx(90, abs=1) and np.degrees(sf.sun(40, 80, 6)[0]) == pytest.approx(0, abs=1)
    z = np.zeros((41, 41))
    z[20, 20] = 100
    dark = sf.shadow(z, 10, 10, np.radians(45), np.pi)      # güneş güneyde 45 derece: gölge kuzeye 100 m
    assert np.flatnonzero(dark[:, 20]).tolist() == list(range(11, 20)) and dark.sum() == 9
    flat = dem(tmp_path, np.zeros((20, 20)), "d")
    hours = values(sf.sunshine(flat, tmp_path / "s.tif", "21.03.2026", "hours", .25))
    assert hours == pytest.approx(12, abs=.6)
    assert 5 < values(sf.sunshine(flat, tmp_path / "k.tif", "21.06.2026", "energy")).mean() < 10
    with pytest.raises(PaftaError, match="gün.ay.yıl"):
        sf.sunshine(flat, tmp_path / "s.tif", "2026 haziran")


def test_layers_must_have_crs(tmp_path):
    with pytest.raises(PaftaError):
        sf.Surface(dem(tmp_path, np.zeros((5, 5)), "y", crs=None))
    assert isinstance(sf.measures(vec(Point(X, Y, 5))), gpd.GeoDataFrame)
