"""Tayf kitaplığı: kitaplıktan kurulan, malzemesi bilinen yapay görüntü."""
import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from pafta import core, spectrallib, tools

LAM = np.arange(400, 2500, 10.0)
WHAT = ["Alünit", "Kaolinit", "Kalsit"]


def image(tmp_path, waves=True):
    a = np.empty((len(LAM), 30, 30), "float32")
    rng = np.random.default_rng(1)
    for i, m in enumerate(WHAT):
        t = spectrallib.table(m).drop(columns="geometry").astype(float).dropna()
        v = np.interp(LAM, t.iloc[:, 0], t.iloc[:, 1])
        a[:, :, i * 10:i * 10 + 10] = v[:, None, None] * rng.uniform(.5, 1, (1, 30, 10)) + rng.normal(0, .002, (len(LAM), 30, 10))
    a[:, 25:] = .3
    path = tmp_path / "h.tif"
    with rasterio.open(path, "w", driver="GTiff", width=30, height=30, count=len(LAM), dtype="float32", crs="EPSG:32636", transform=from_origin(0, 300, 10, 10)) as d:
        d.write(a)
        if waves:
            for i, w in enumerate(LAM, 1):
                d.set_band_description(i, f"{w:.1f} nm")
                d.update_tags(i, wavelength=str(w), wavelength_units="Nanometers")
    return core.open_raster(path)


def test_map_finds_the_minerals(tmp_path):
    img = image(tmp_path)
    r, t = tools.execute("image_library_map", {"r": img}, tmp_path / "m.tif")
    names = {int(v): n for v, n, _ in r.raster_classes}
    with rasterio.open(r.raster) as s:
        a = s.read(1)
    for i, m in enumerate(WHAT):
        assert np.mean([names[v] == m for v in a[:25, i * 10:i * 10 + 10].ravel()]) > .9, m
    assert {names[v] for v in np.unique(a[25:])} == {"Tanınamadı"}
    assert set(WHAT) <= set(t.gdf["malzeme"]) and "USGS" in r.attribution


def test_sample_area_and_table(tmp_path):
    img = image(tmp_path)
    v = core.Layer("örnek", gpd.GeoDataFrame({"ad": ["x"]}, geometry=[box(110, 100, 190, 250)], crs="EPSG:32636"))
    got = tools.execute("image_library_match", {"r": img, "v": v, "field": "ad"})[0].gdf
    assert got["malzeme"][0] == "Kaolinit" and got["uyum_%"][0] > 98
    assert len(tools.execute("image_library_table", {"only": "kalsit"})[0].gdf) > 100


def test_clear_messages(tmp_path):
    with pytest.raises(core.PaftaError, match="[Dd]alga boyu"):
        spectrallib.identify(image(tmp_path, waves=False), tmp_path / "x.tif")
    with pytest.raises(core.PaftaError):
        spectrallib.table("olmayan malzeme")
