"""Bina bulma ve dik açılı sınır: model yerine, cevabı bilinen yapay çıktı kullanılır."""
import math

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import shapely
from rasterio.transform import from_origin

from pafta import buildings, core, deep, tools, zoo


class Red:
    """Kırmızı pikseli bina sayan sahte model."""
    info = None

    def __init__(self, path):
        pass

    def run(self, x):
        im = x[0] * buildings.STD + buildings.MEAN
        hit = np.where(im[0] > 150, (im[0] - 150) / 25, -4)
        return [np.stack([hit, np.full_like(hit, -9), np.zeros_like(hit)])[None].astype("float32")]


@pytest.fixture
def town(tmp_path, monkeypatch):
    monkeypatch.setattr(deep, "Model", Red)
    monkeypatch.setattr(zoo, "path", lambda key: tmp_path / "m.onnx")
    im = np.full((3, 500, 700), 60, "uint8")
    im[0, 50:90, 60:120] = 250            # 12 x 18 m
    im[0, 200:260, 200:260] = 250         # bitişik iki bina, aralarında zayıf çizgi
    im[0, 200:260, 263:330] = 250
    im[0, 200:260, 260:263] = 165
    im[0, 300:304, 300:304] = 250         # çok küçük
    im[0, 230:270, 560:640] = 250         # parça sınırını aşan bina
    with rasterio.open(tmp_path / "k.tif", "w", driver="GTiff", width=700, height=500, count=3, dtype="uint8", crs="EPSG:32636", transform=from_origin(5e5, 41e5, .3, .3)) as d:
        d.write(im)
    return core.open_raster(tmp_path / "k.tif")


def test_find(town):
    got = tools.execute("image_buildings", {"r": town})[0].gdf
    assert sorted(got.alan_m2.round(-1)) == pytest.approx([220, 290, 320, 360], abs=12)
    one = got[got.intersects(shapely.Point(5e5 + 27, 41e5 - 21))].geometry.iloc[0]
    real = shapely.box(5e5 + 18, 41e5 - 27, 5e5 + 36, 41e5 - 15)
    assert one.intersection(real).area / one.union(real).area > .93 and len(one.exterior.coords) == 5
    assert len(tools.execute("image_buildings", {"r": town, "split": "birleşik bırak"})[0].gdf) == 3
    fence = core.Layer("a", gpd.GeoDataFrame(geometry=[real.buffer(5)], crs=32636))
    assert len(tools.execute("image_buildings", {"r": town, "area": fence})[0].gdf) == 1


def test_find_refuses(town, tmp_path):
    with rasterio.open(tmp_path / "u.tif", "w", driver="GTiff", width=50, height=50, count=3, dtype="uint8", crs="EPSG:32636", transform=from_origin(5e5, 41e5, 10, 10)) as d:
        d.write(np.ones((3, 50, 50), "uint8"))
    with pytest.raises(core.PaftaError, match="hücre"):
        buildings.find(core.open_raster(tmp_path / "u.tif"), "m")
    dark = buildings.find(town, "m", confidence=50, area=core.Layer("a", gpd.GeoDataFrame(geometry=[shapely.box(5e5 + 150, 41e5 - 20, 5e5 + 160, 41e5 - 10)], crs=32636)))
    assert len(dark) == 0 and "alan_m2" in dark


@pytest.mark.parametrize("angle", [0, 17, 45, 80])
def test_square(angle):
    rng = np.random.default_rng(angle)
    real = shapely.Polygon([(0, 0), (20, 0), (20, 8), (12, 8), (12, 14), (0, 14)])
    edge = shapely.get_coordinates(real.exterior.segmentize(.5))[:-1]
    rough = shapely.affinity.rotate(shapely.Polygon(edge + rng.normal(0, .12, edge.shape)), angle, origin=(0, 0))
    out = buildings.square(rough, 1.0)
    real = shapely.affinity.rotate(real, angle, origin=(0, 0))
    assert len(out.exterior.coords) == 7 and out.intersection(real).area / out.union(real).area > .95
    d = np.diff(np.asarray(out.exterior.coords), axis=0)
    way = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 90
    assert np.ptp(np.where(way > 89.9, way - 90, way)) < .01


def test_square_keeps_round_and_attributes():
    tank = shapely.Point(0, 0).buffer(10)
    assert buildings.square(tank, 1.0).intersection(tank).area / tank.area > .9
    ring = shapely.box(0, 0, 30, 30).difference(shapely.box(10, 10, 20, 20))
    gdf = gpd.GeoDataFrame({"ad": ["a", "b"]}, geometry=[ring, shapely.MultiPolygon([shapely.box(50, 0, 60, 10), shapely.box(70, 0, 80, 10)])], crs=32636)
    out = tools.execute("image_square", {"v": core.Layer("b", gdf.to_crs(4326))})[0].gdf
    assert list(out.ad) == ["a", "b"] and out.crs.to_epsg() == 4326
    back = out.to_crs(32636)
    assert back.area.round(0).tolist() == [800, 200] and len(back.geometry.iloc[0].interiors) == 1
    assert math.isfinite(back.total_bounds.sum())


def _picture(path, boxes, cut=None, crs="EPSG:32636"):
    im = np.full((3, 500, 700), 60, "uint8")
    for r0, r1, c0, c1, v in boxes:
        im[0, r0:r1, c0:c1] = v
    if cut:
        im[:, :, cut:] = 0
    with rasterio.open(path, "w", driver="GTiff", width=700, height=500, count=3, dtype="uint8", nodata=0, crs=crs, transform=from_origin(5e5, 41e5, .3, .3)) as d:
        d.write(im)
    return core.open_raster(path)


def test_change_between_two_dates(town, tmp_path):
    stays, gone, grown, faint, edge = (50, 90, 60, 120, 250), (50, 100, 200, 260, 250), (200, 250, 60, 110, 250), (350, 400, 60, 120, 250), (200, 260, 620, 680, 250)
    old = _picture(tmp_path / "a.tif", [stays, gone, grown, faint, edge])
    slide = lambda b, r=6, c=-8: (b[0] + r, b[1] + r, b[2] + c, b[3] + c, b[4])                 # ikinci görüntü 1,8 m güneye, 2,4 m batıya kaymış
    new = _picture(tmp_path / "b.tif", [slide(stays), slide((200, 250, 60, 220, 250)), slide((350, 400, 60, 120, 160)), slide((350, 410, 300, 360, 250))], cut=600)
    got = tools.execute("image_building_change", {"before": old, "after": new, "show": "bütün binalar", "confidence": 70}, None)[0]
    at = lambda r, c: got.gdf[got.gdf.intersects(shapely.Point(5e5 + c * .3, 41e5 - r * .3))]["durum"].tolist()
    assert at(70, 90) == ["aynı"] and at(75, 230) == ["yok olmuş"] and at(225, 80) == ["değişmiş"] and at(386, 322) == ["yeni"] and at(375, 90) == ["denetle"]
    assert at(230, 650) == []                   # sonraki görüntünün kapsamadığı yer için karar verilmez
    r = got.gdf.set_index("durum")
    assert r.loc["değişmiş", "sonra_m2"] > 2.5 * r.loc["değişmiş", "önce_m2"] and np.isnan(r.loc["yeni", "önce_m2"]) and r.loc["yok olmuş", "sonra_%"] < 10
    only = tools.execute("image_building_change", {"before": old, "after": new, "confidence": 70}, None)[0].gdf
    assert "aynı" not in set(only["durum"]) and len(only) == len(got.gdf) - 1
    assert (tools.execute("image_building_change", {"before": old, "after": old, "show": "bütün binalar"}, None)[0].gdf["durum"] == "aynı").all()


def test_change_refuses_other_places(town, tmp_path):
    with rasterio.open(tmp_path / "far.tif", "w", driver="GTiff", width=300, height=300, count=3, dtype="uint8", crs="EPSG:32636", transform=from_origin(6e5, 41e5, .3, .3)) as d:
        d.write(np.full((3, 300, 300), 90, "uint8"))
    with pytest.raises(core.PaftaError, match="aynı yeri"):
        tools.execute("image_building_change", {"before": town, "after": core.open_raster(tmp_path / "far.tif")}, None)
