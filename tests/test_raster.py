import geopandas as gpd
import numpy as np
import pytest
import rasterio
import shapely
from rasterio.transform import from_origin
from shapely.geometry import LineString, Point, box

from pafta import core, raster

X, Y, CELL = 500000, 4400000, 10.0


def dem(tmp_path, z, name="z", crs="EPSG:5254", cell=CELL, x=X, top=None, count=1, dtype="float32", nodata=-9999):
    z = np.asarray(z, float)
    path = tmp_path / f"{name}.tif"
    t = from_origin(x, Y + z.shape[-2] * cell if top is None else top, cell, cell)
    with rasterio.open(path, "w", driver="GTiff", width=z.shape[-1], height=z.shape[-2], count=count, dtype=dtype,
                       crs=crs, transform=t, nodata=nodata,
                       **({"photometric": "MINISBLACK", "alpha": "NO"} if count > 3 else {})) as d:
        d.write(np.where(np.isnan(z), nodata if nodata is not None else 0, z).astype(dtype).reshape(count, *z.shape[-2:]))
    layer = core.open_raster(path)
    layer.name = name
    return layer


def values(layer):
    with rasterio.open(layer.raster) as s:
        return s.read(1, masked=True).astype(float).filled(np.nan)


def vec(*geoms, crs=5254, **cols):
    return core.Layer("v", gpd.GeoDataFrame(cols or {"n": range(len(geoms))}, geometry=list(geoms), crs=crs))


def grid(h, w):
    r, c = np.mgrid[0:h, 0:w]
    return X + (c + .5) * CELL, Y + (h - r - .5) * CELL


def test_plane(tmp_path):
    x, y = grid(40, 50)
    z = dem(tmp_path, (x - X) * 0.3 - (y - Y) * 0.4)  # doğuya yükselir, kuzeye alçalır
    assert values(raster.slope(z, tmp_path / "s.tif")) == pytest.approx(np.degrees(np.arctan(0.5)), abs=1e-3)
    assert values(raster.slope(z, tmp_path / "p.tif", "yüzde")) == pytest.approx(50, abs=1e-3)
    assert values(raster.aspect(z, tmp_path / "a.tif")) == pytest.approx(np.degrees(np.arctan2(-.3, .4)) % 360, abs=1e-2)
    assert abs(values(raster.curvature(z, tmp_path / "c.tif"))[1:-1, 1:-1]).max() < 1e-2
    flat = dem(tmp_path, np.full((5, 5), 7.0), "f")
    assert (values(raster.aspect(flat, tmp_path / "fa.tif")) == -1).all()
    assert values(raster.hillshade(flat, tmp_path / "fh.tif")) == pytest.approx(1 + 254 * np.sin(np.pi / 4), abs=1)


def test_blocks_have_no_seams(tmp_path, monkeypatch):
    z = dem(tmp_path, np.random.default_rng(0).normal(0, 5, (90, 70)))
    whole = [values(raster.slope(z, tmp_path / "a.tif")), values(raster.focal(z, tmp_path / "b.tif", "ortalama", 3, True)),
             values(raster.focal(z, tmp_path / "c.tif", "standart sapma", 2))]
    monkeypatch.setattr(raster, "BLOCK", 32)
    parts = [values(raster.slope(z, tmp_path / "d.tif")), values(raster.focal(z, tmp_path / "e.tif", "ortalama", 3, True)),
             values(raster.focal(z, tmp_path / "f.tif", "standart sapma", 2))]
    for a, b in zip(whole, parts):
        assert np.allclose(a, b, atol=1e-4)


def test_geographic_slope_uses_metres(tmp_path):
    z = np.tile(np.arange(20.0) * 100, (20, 1))
    l = dem(tmp_path, z, crs="EPSG:4326", cell=0.001, x=30, top=40.01)
    want = np.degrees(np.arctan(100 / (111320 * np.cos(np.radians(40)) * 0.001)))
    assert values(raster.slope(l, tmp_path / "s.tif")) == pytest.approx(want, abs=0.3)


def test_calculator(tmp_path):
    a = np.arange(12.0).reshape(3, 4)
    a[0, 0] = np.nan
    la, lb = dem(tmp_path, a, "Yük-seklik"), dem(tmp_path, np.full((3, 4), 2.0), "b")
    run = lambda text: values(raster.calculate(text, [la, lb], tmp_path / "o.tif"))
    assert np.allclose(run("[Yük-seklik] * [b] + 1"), a * 2 + 1, equal_nan=True)
    assert np.allclose(run("if([Yük-seklik] > 5 and [b] == 2, 1, 0)"), np.where(np.isnan(a), np.nan, a > 5), equal_nan=True)
    assert run("nvl([Yük-seklik], -1)")[0, 0] == -1 and run("isnull([Yük-seklik])").sum() == 1
    assert np.isnan(run("1 / ([Yük-seklik] - 5)")[1, 1])  # sıfıra bölme boş değer olur
    for bad in ("[yok] + 1", "5", "__import__('os')", "[b].shape", "[b] +", "[b@3]", "open([b])"):
        with pytest.raises(core.PaftaError):
            run(bad)
    with pytest.raises(core.PaftaError, match="üzerine"):
        raster.calculate("[b]*1", [lb], lb.raster)


def test_calculator_aligns_grids(tmp_path):
    x, _ = grid(20, 20)
    fine = dem(tmp_path, x - X, "a")
    coarse = dem(tmp_path, np.tile(np.arange(10) * 20 + 10.0, (10, 1)), "b", cell=20)
    diff = values(raster.calculate("[a] - [b]", [fine, coarse], tmp_path / "o.tif"))
    assert np.nanmax(abs(diff[:, 1:-1])) < 1e-3


def test_contours(tmp_path):
    x, y = grid(101, 101)
    r = np.hypot(x - x.mean(), y - y.mean())
    g = raster.contours(dem(tmp_path, 1000 - r), 100)
    assert set(range(300, 1000, 100)) <= set(g["yükseklik"]) <= set(range(300, 1001, 100))
    ring = g[g["yükseklik"] == 800].geometry.iloc[0]
    assert ring.is_ring and ring.length == pytest.approx(2 * np.pi * 200, rel=0.01)
    assert g[g["yükseklik"] == 500]["ana_eğri"].all()


@pytest.mark.parametrize("circle", [False, True])
def test_median_equals_brute_force(tmp_path, circle):
    a = np.random.default_rng(3).normal(0, 9, (30, 25)).round(2)
    a[5:14, 3:12] = np.nan
    a[20, 20] = np.nan
    got = values(raster.focal(dem(tmp_path, a), tmp_path / "m.tif", "ortanca", 2, circle))
    pad = np.pad(a, 2, constant_values=np.nan)
    yy, xx = np.mgrid[-2:3, -2:3]
    shape = xx**2 + yy**2 <= 4 if circle else np.ones((5, 5), bool)
    want = np.array([[np.nanmedian(w) if np.isfinite(w).any() else np.nan for c in range(25)
                      for w in [pad[r:r + 5, c:c + 5][shape]]] for r in range(30)])
    assert np.allclose(got, want, atol=1e-5, equal_nan=True)


def test_focal_reclass(tmp_path):
    a = np.zeros((5, 5))
    a[2, 2], a[0, 0] = 9, np.nan
    l = dem(tmp_path, a)
    assert values(raster.focal(l, tmp_path / "m.tif"))[1, 1] == pytest.approx(9 / 8)
    assert values(raster.focal(l, tmp_path / "x.tif", "en büyük", 1, True))[1:4, 1:4].sum() == 45
    assert values(raster.focal(l, tmp_path / "md.tif", "ortanca"))[2, 2] == 0
    c = values(raster.reclassify(dem(tmp_path, np.arange(6.0).reshape(1, 6), "r"), tmp_path / "c.tif", "0 - 2 = 10\n2-4=20\n4 - 5 = 30"))
    assert c.tolist() == [[10, 10, 20, 20, 30, 30]]
    assert np.isnan(values(raster.reclassify(l, tmp_path / "n.tif", "* - 5 = yok\n9 = 1,5"))).sum() == 24


def test_zonal_and_sample(tmp_path, monkeypatch):
    l = dem(tmp_path, np.arange(100.0).reshape(10, 10))
    zones = vec(box(X, Y, X + 50, Y + 100), box(X + 1, Y + 1, X + 3, Y + 3), box(0, 0, 1, 1))
    for block in (2048, 3):
        monkeypatch.setattr(raster, "BLOCK", block)
        z = raster.zonal(l, zones)
        left = np.arange(100.0).reshape(10, 10)[:, :5]
        assert z["r_say"].tolist() == [50, 1, 0] and z["r_ort"][0] == left.mean() and z["r_ss"][0] == pytest.approx(left.std())
        assert z["r_top"][0] == left.sum() and z["r_ort"][1] == 90 and np.isnan(z["r_ort"][2])
    s = raster.sample(l, vec(Point(X + 5, Y + 5), Point(0, 0)))
    assert s["değer"][0] == 90 and np.isnan(s["değer"][1])


def test_conversions(tmp_path):
    a = np.array([[1, 1, 2], [1, 2, 2]], float)
    g = raster.polygonize(dem(tmp_path, a))
    assert g["değer"].tolist() == [1, 2] and g.area.tolist() == [300, 300]
    back = raster.rasterize(core.Layer("g", g), tmp_path / "b.tif", "değer", 10)
    assert values(back).tolist() == a.tolist()
    rgb = dem(tmp_path, np.full((3, 10, 10), 100), "rgb", count=3, dtype="uint8", nodata=None)
    cut = raster.clip(rgb, tmp_path / "k.tif", vec(box(X + 20, Y + 20, X + 60, Y + 50)))
    with rasterio.open(cut.raster) as s:
        assert (s.width, s.height, s.count) == (4, 3, 3) and s.read(3).min() == 100
    w = raster.warp(dem(tmp_path, np.full((20, 20), 5.0), "w"), tmp_path / "w2.tif", core.parse_crs(4326))
    assert w.crs.to_epsg() == 4326 and np.nanmean(values(w)) == pytest.approx(5)


def test_black_pixels_stay_opaque(tmp_path):
    img = np.zeros((3, 40, 40))
    img[0] = 255  # saf kırmızı: iki bandı sıfır
    rgb = dem(tmp_path, img, "rgb", count=3, dtype="uint8", nodata=None)
    cut = raster.clip(rgb, tmp_path / "k.tif", vec(Point(X + 200, Y + 200).buffer(100)))
    turned = raster.warp(rgb, tmp_path / "w.tif", core.parse_crs(4326))
    for layer, share in ((cut, np.pi / 4), (turned, 0.95)):
        with rasterio.open(layer.raster) as s:
            m = s.dataset_mask() > 0
            assert s.dtypes[0] == "uint8" and s.nodata is None and share - .06 < m.mean() < share + .06
            assert (s.read(1)[m] == 255).all() and (s.read(2)[m] == 0).all()
    assert not list(tmp_path.glob("*.msk"))


@pytest.mark.parametrize("method", raster.INTERPOLATION)
def test_interpolation(tmp_path, method):
    rng = np.random.default_rng(1)
    xy = np.vstack([rng.random((300, 2)) * 1000, [[0, 0], [0, 1000], [1000, 0], [1000, 1000]]])
    pts = vec(*[Point(X + a, Y + b) for a, b in xy], z=xy[:, 0] * 0.1 + 5)
    out = raster.interpolate(pts, tmp_path / "i.tif", "z", 20, method)
    v = values(out)
    want = (np.arange(v.shape[1]) * 20) * 0.1 + 5
    err = np.nanmean(abs(v - want))
    assert err < {"IDW": 3, "En yakın komşu": 4}.get(method, 0.05) and np.isfinite(v).mean() > 0.9


def test_density(tmp_path):
    v = values(raster.density(vec(Point(X, Y), Point(X + 500, Y)), tmp_path / "d.tif", 10, 200))
    assert v.sum() * 100 / 1e6 == pytest.approx(2, rel=1e-3) and v.min() == 0


def test_distance_and_cost(tmp_path):
    d = values(raster.distance(vec(Point(X + 5, Y + 5)), tmp_path / "d.tif", 10, 50))
    assert d.min() == 0 and d.max() == pytest.approx(np.hypot(50, 50), abs=15)
    cost = np.ones((20, 20))
    cost[:19, 10] = np.nan  # duvar, yalnızca güneyden geçilir
    out, path = raster.cost_distance(dem(tmp_path, cost), vec(Point(X + 5, Y + 195)), tmp_path / "c.tif", vec(Point(X + 195, Y + 195)))
    v = values(out)
    assert v[0, 9] == pytest.approx(90) and v[9, 9] == pytest.approx(90 * 2**.5) and np.isnan(v[0, 10])
    assert path["maliyet"][0] == pytest.approx(v[0, 19]) and path.geometry[0].bounds[1] == Y + 5
    free = values(raster.cost_distance(dem(tmp_path, np.zeros((5, 5)), "s"), vec(Point(X + 5, Y + 5)), tmp_path / "z.tif"))
    assert np.nanmax(free) < 1e-6 and np.isfinite(free).all()


def test_hydrology(tmp_path):
    h, w = 60, 41
    r, c = np.mgrid[0:h, 0:w]
    z = 100 - r + abs(c - 20) * 2.0  # güneye inen V biçimli vadi
    pit = z.copy()
    pit[30:33, 18:23] -= 15  # çukur
    l = dem(tmp_path, pit)
    f = values(raster.fill_sinks(l, tmp_path / "f.tif"))
    assert (f >= pit - 1e-4).all() and (f != pit).any() and np.allclose(f[:25], pit[:25])
    acc = values(raster.flow_accumulation(l, tmp_path / "a.tif"))
    assert acc[-1, 20] == acc.max() and 0.7 * h * w < acc.max() <= h * w
    code = values(raster.flow_direction(dem(tmp_path, z, "z2"), tmp_path / "y.tif"))
    assert (code[5:50, 20] == 4).all() and set(np.unique(code[5:50, 5])) <= {1, 2}
    s = raster.streams(l, 300)
    assert s.geometry.union_all().bounds[1] == Y + 5 and s["derece"].max() >= 1
    ws = raster.watershed(l, vec(Point(X + 205, Y + 5)), 2)
    assert ws["alan_km2"][0] == pytest.approx(acc.max() * 100 / 1e6) and ws.geometry[0].area == pytest.approx(acc.max() * 100)


def test_flow_is_conserved_on_rough_ground(tmp_path):
    from scipy import ndimage
    z = ndimage.gaussian_filter(np.random.default_rng(5).normal(0, 100, (300, 300)), 4).round(1)  # düzlük ve çukur dolu
    z[100:120, 100:120] = np.nan
    to, code, _ = raster._receivers(z, 10, 10)
    ok = np.isfinite(z).ravel()
    acc = raster._accumulate(to, ok)
    assert acc[ok & (to < 0)].sum() == ok.sum()  # bütün su çıkışa ulaşır: döngü ya da kayıp yok
    assert ((code.ravel() > 0) == (to >= 0))[ok].all()
    inner = np.zeros(z.shape, bool)
    inner[1:-1, 1:-1] = True
    inner[99:121, 99:121] = False
    assert (to.reshape(z.shape)[inner] >= 0).all()


def test_strahler(tmp_path):
    down = np.array([2, 2, 4, 4, -1, 4])  # 0,1 -> 2; 2,3,5 -> 4
    assert [f.tolist() for f in raster._order(down, np.ones(6, bool))] == [[0, 1, 3, 5], [2], [4]]


def test_limits(tmp_path):
    with pytest.raises(core.PaftaError, match="milyon"):
        raster.rasterize(vec(box(X, Y, X + 1e6, Y + 1e6)), tmp_path / "x.tif", "n", 1)
    with pytest.raises(core.PaftaError, match="uzantısı"):
        raster.slope(dem(tmp_path, np.zeros((4, 4))), tmp_path / "x.png")
    assert shapely.__version__ and LineString
