"""Yazıyla nesne arama: sözlük, parçalama, kareler ve sınır."""
import types

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import shapely
from rasterio.transform import from_origin

from pafta import core, outline, tools, wordfind
from pafta.core import PaftaError
from test_app import wait, win  # noqa: F401

T = from_origin(5e5, 44e5, .5, .5)
POOL = shapely.box(5e5 + 60, 44e5 - 70, 5e5 + 72, 44e5 - 58)            # 12 m'lik mavi havuz


@pytest.fixture
def photo(tmp_path):
    im = np.zeros((3, 300, 400), "uint8") + np.array([90, 130, 80], "uint8")[:, None, None]
    im[:, 116:140, 120:144] = np.array([30, 140, 240], "uint8")[:, None, None]
    with rasterio.open(tmp_path / "g.tif", "w", driver="GTiff", width=400, height=300, count=3, dtype="uint8", crs="EPSG:32635", transform=T) as d:
        d.write(im)
    return core.open_raster(tmp_path / "g.tif")


@pytest.fixture
def brain(monkeypatch):
    """Mavinin payını “swimming pool” sayan sahte model."""
    looked = []

    def vectors(tiles):
        looked.append(len(tiles))
        blue = np.array([(t[..., 2] > 200).mean() for t in tiles])
        return np.column_stack([np.minimum(blue * 4, 1), 1 - np.minimum(blue * 4, 1)]).astype("float32") * .2

    def phrases(names):
        return np.array([[1, 0] if n == "swimming pool" else [0, 1] for n in names], "float32")
    monkeypatch.setattr(wordfind, "_vectors", vectors)
    monkeypatch.setattr(wordfind, "text_vectors", phrases)
    monkeypatch.setattr(wordfind, "_net", lambda part: None)
    monkeypatch.setattr(wordfind.zoo, "ready", lambda key: True)
    wordfind._kept.clear()
    yield looked
    wordfind._kept.clear()


def test_turkish_words_and_plurals():
    assert wordfind.translate("Yüzme havuzları")[0] == "swimming pool" and wordfind.translate("TEKNELER") == ("boat", 10)
    assert wordfind.translate("iskele")[0] == "pier" and wordfind.translate("Tenis Kortu")[0] == "tennis court"
    assert wordfind.translate("red roof") == ("red roof", 0) and wordfind.translate("boat")[1] == 10
    with pytest.raises(PaftaError, match="sözlükte yok"):
        wordfind.translate("çamaşır ipi")


def test_tokens_pick_the_likeliest_split():
    vocab = {"▁": (5, -3.0), "▁a": (6, -2.0), "b": (7, -3.0), "▁ab": (8, -4.0), "c": (9, -3.0), "bc": (10, -3.5)}
    assert wordfind.tokens("AB", vocab)[:3] == [8, 1, 1]                   # -4 < -2-3
    assert wordfind.tokens("a, bc!", vocab)[:4] == [6, 5, 10, 1]
    assert wordfind.tokens("a?z", vocab)[1] == 2 and len(wordfind.tokens("a " * 200, vocab)) == wordfind.LENGTH


def test_squares_mark_the_place(photo, brain):
    g = wordfind.find(photo, "havuz, yüzme havuzu")
    assert set(g["nesne"]) == {"havuz", "yüzme havuzu"} and (g["güven"] >= 65).all()
    one = g[g["nesne"] == "havuz"]
    assert len(one) <= 3 and one.geometry.intersects(POOL).all() and shapely.union_all(one.geometry.values).intersection(POOL).area > .5 * POOL.area
    n = len(brain)
    wordfind.find(photo, "havuz")
    assert len(brain) == n                                                  # aynı kareler bellekten


def test_area_limits_and_messages(photo, brain, tmp_path):
    away = core.Layer("alan", gpd.GeoDataFrame(geometry=[shapely.box(5e5 + 120, 44e5 - 140, 5e5 + 190, 44e5 - 90)], crs=32635))
    with pytest.raises(PaftaError, match="bulunamadı"):
        wordfind.find(photo, "havuz", area=away)
    with pytest.raises(PaftaError, match="Aranacak"):
        wordfind.find(photo, " , ")
    with pytest.raises(PaftaError, match="dışında"):
        wordfind.find(photo, "havuz", area=core.Layer("alan", gpd.GeoDataFrame(geometry=[shapely.box(0, 0, 9, 9)], crs=32635)))
    with rasterio.open(tmp_path / "tek.tif", "w", driver="GTiff", width=50, height=50, count=1, dtype="uint8", crs="EPSG:32635", transform=T) as d:
        d.write(np.ones((1, 50, 50), "uint8"))
    with pytest.raises(PaftaError, match="renkli"):
        wordfind.find(core.open_raster(tmp_path / "tek.tif"), "havuz")


def test_outline_mode_draws_the_object(photo, brain, monkeypatch):
    view = types.SimpleNamespace(parts=lambda points, least, most: [POOL, POOL.buffer(-1), shapely.box(5e5 + 40, 44e5 - 60, 5e5 + 50, 44e5 - 50)])
    monkeypatch.setattr(outline, "View", lambda *a, **k: view)
    g = wordfind.find(photo, "havuz", shape="sınır")
    assert len(g) == 1 and g.geometry.iloc[0].symmetric_difference(POOL).area < 50


def test_tool_adds_a_labelled_layer(photo, brain):
    got = tools.execute("image_words", {"r": photo, "text": "havuz"})[0]
    assert got.name == "Bulunan: havuz" and got.label_field == "nesne" and len(got.gdf)


def test_window_asks_for_the_model(win, photo, monkeypatch):  # noqa: F811
    from pafta import zooui
    asked = []
    win.add_layers([photo])
    monkeypatch.setattr(zooui, "need", lambda host, key, then: asked.append(key))
    monkeypatch.setattr("pafta.zoo.ready", lambda key: False)
    win.run_tool("image_words")
    win.run_tool("3d_cloud_smart")
    assert asked == ["sozcuk", "bulut"]
