"""Su baskını ve arazi biçimi: yanıtı elle bilinen yüzeyler."""
import geopandas as gpd
import numpy as np
import pytest
import rasterio
import shapely
from affine import Affine

from pafta import core, flood, terrain


def surface(path, z, cell=10.0):
    z = np.asarray(z, "float32")
    with rasterio.open(path, "w", driver="GTiff", width=z.shape[1], height=z.shape[0], count=1, dtype="float32", crs="EPSG:32635",
                       transform=Affine(cell, 0, 500000, 0, -cell, 4500000), nodata=-9999) as dst:
        dst.write(np.where(np.isnan(z), -9999, z), 1)
    return core.open_raster(path)


def layer(geoms, **data):
    return core.Layer("yer", gdf=gpd.GeoDataFrame(data or {"ad": range(len(geoms))}, geometry=geoms, crs="EPSG:32635"))


def test_wall_holds_water_until_it_is_topped(tmp_path):
    z = np.full((20, 30), 10.0)
    z[:, 0] = 0                 # deniz
    z[:, 1:10] = 2              # kıyı
    z[:, 10] = 5                # set
    z[:, 11:20] = 1             # setin arkası
    z[:, 20:] = np.nan
    dem = surface(tmp_path / "z.tif", z)
    sea = layer([shapely.box(500000, 4499800, 500009, 4500000)])
    out = flood.rising(dem, str(tmp_path / "su.tif"), sea)
    assert flood.info(out)["tür"] == "kot"
    curve = flood.Curve(out)
    area, volume, mean = curve.at(3)
    assert area == pytest.approx(200 * 100, rel=.01)            # deniz + kıyı; setin arkası kuru
    assert volume == pytest.approx((20 * 3 + 180 * 1) * 100, rel=.02)
    area, volume, _ = curve.at(5.01)
    assert area == pytest.approx(400 * 100, rel=.01)
    houses = layer([shapely.box(500050, 4499900, 500060, 4499910), shapely.box(500150, 4499900, 500160, 4499910), shapely.box(500250, 4499900, 500260, 4499910)],
                   nüfus=[3, 4, 100])
    table = flood.levels(out, 3, 6, 1, houses, "nüfus")
    assert table["etkilenen"].tolist() == [1, 1, 2, 2]
    assert table["toplam_nüfus"].tolist() == [3, 3, 7, 7]
    hit = flood.affected(out, houses, 5.5)
    assert hit["su_düzeyi_m"].tolist() == [2, 5] and hit["derinlik_m"].tolist() == [3.5, 4.5]
    assert flood.extent(out, 3).area.iloc[0] == pytest.approx(20000)
    with rasterio.open(flood.depth(out, str(tmp_path / "d.tif"), 3).raster) as src:
        d = src.read(1, masked=True)
    assert d.max() == 3 and d.count() == 200
    land = flood.Curve(flood.rising(dem, str(tmp_path / "kara.tif"), sea, 0))
    assert land.at(3)[0] == pytest.approx(180 * 100, rel=.01)              # denizin kendisi sayılmaz
    # kaynak verilmezse çukur da sayılır
    assert flood.Curve(flood.rising(dem, str(tmp_path / "k.tif"))).at(3)[0] == pytest.approx(380 * 100, rel=.01)
    with pytest.raises(core.PaftaError):
        flood.Curve(dem)


def test_river_height_follows_the_bed(tmp_path):
    r, c = np.mgrid[0:101, 0:101]
    z = 100 - r * .1 + np.abs(c - 50) * .5          # güneye akan vadi, iki yamaç
    out = flood.river(surface(tmp_path / "z.tif", z), str(tmp_path / "h.tif"), 400)
    with rasterio.open(out.raster) as src:
        h = src.read(1, masked=True)
    assert h[60, 50] == 0
    assert h[60, 60] == pytest.approx(5, abs=1.1)
    assert flood.info(out)["tür"] == "akarsu"


def test_landforms_name_known_shapes(tmp_path):
    r, c = np.mgrid[0:81, 0:81]
    d = np.hypot(r - 40, c - 40)
    def at(z, name, y=40, x=40):
        out = terrain.landforms(surface(tmp_path / f"{name}.tif", z), str(tmp_path / f"{name}_f.tif"), 200)
        with rasterio.open(out.raster) as src:
            return {v: n for v, n, _ in out.raster_classes}[src.read(1)[y, x]]
    assert at(200 - d * 3, "tepe") == "Zirve"
    assert at(d * 3, "cukur") == "Çukur"
    assert at(np.zeros((81, 81)), "duz") == "Düzlük"
    assert at(np.abs(c - 40) * 3., "vadi") == "Vadi"
    assert at(-np.abs(c - 40) * 3., "sirt") == "Sırt"
    assert at(c * 3., "yamac") == "Yamaç"


def test_indices_have_the_expected_values(tmp_path):
    r, c = np.mgrid[0:60, 0:60]
    dem = surface(tmp_path / "z.tif", 100 - r * 1.0)                 # %10 düz yamaç, güneye akar
    def grid(out):
        with rasterio.open(out.raster) as src:
            return src.read(1, masked=True)
    twi = grid(terrain.flow_index(dem, str(tmp_path / "t.tif"), "twi"))
    assert twi[20, 30] == pytest.approx(np.log(21 * 10 / .1), abs=.01)
    ls = grid(terrain.flow_index(dem, str(tmp_path / "l.tif"), "ls", longest=0))
    sin = np.sin(np.arctan(.1)); b = sin / .0896 / (3 * sin ** .8 + .56); m = b / (1 + b)
    # ilk 21 hücrenin ortalaması: 210 m'lik yamacın LS'si (düz yamaçta kapalı formül)
    assert ls[:21, 30].mean() == pytest.approx((210 / 22.13) ** m * (16.8 * sin - .5), rel=.02)
    tri = grid(terrain.ruggedness(dem, str(tmp_path / "r.tif")))
    assert tri[20, 30] == pytest.approx(np.sqrt(6))


def test_divides_run_between_two_valleys(tmp_path):
    r, c = np.mgrid[0:100, 0:120]
    dem = surface(tmp_path / "c.tif", 200 - r * .2 + np.minimum(np.abs(c - 30), np.abs(c - 90)) * 1.0)       # iki vadi, sırt 60. sütunda
    line = terrain.ridges(dem, 1500)
    long = line.geometry.iloc[line.length.argmax()]
    assert abs(long.centroid.x - 500600) < 15 and long.length > 600
    parts = terrain.subbasins(dem, 1500)
    assert len(parts) >= 2 and parts["alan_km2"].sum() == pytest.approx(parts.area.sum() / 1e6, rel=1e-6)
    assert parts.union_all().area == pytest.approx(parts.area.sum(), rel=1e-6)                     # örtüşme yok
