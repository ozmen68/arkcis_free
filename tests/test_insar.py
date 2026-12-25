"""Zemin hareketi: hareketi bilinen yapay ürünler (HyP3 ve LiCSAR düzeninde)."""
import zipfile

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Point, box

from pafta import core, insar, tools

N, CELL, X0, Y0 = 120, 80.0, 500000.0, 4200000.0
T = from_origin(X0, Y0, CELL, CELL)
YY, XX = np.mgrid[:N, :N]
BOWL = np.exp(-((XX - 60)**2 + (YY - 60)**2) / 200)
NAME = "S1AA_20230101T040000_20230701T040000_VVP181_INT80_G_ueF_{}"


def put(path, a, nodata=0.0, **kw):
    with rasterio.open(path, "w", driver="GTiff", width=N, height=N, count=1, dtype="float32", crs="EPSG:32636", transform=kw.get("t", T), nodata=nodata) as d:
        d.write(a.astype("float32"), 1)


def product(folder, rise, east, right=True, tag="AAAA", corr=None, shift=0.0, los=True):
    """right: uydu batıda (yükselen geçiş, sağa bakar); yerden uyduya vektör batıya eğik."""
    folder.mkdir(exist_ok=True)
    up, turn = np.radians(52.0), np.radians(180 - 10 if right else 10)
    look = np.cos(up) * np.cos(turn) * east + np.sin(up) * rise + shift
    base = folder / NAME.format(tag)
    put(f"{base}_unw_phase.tif", -look * 4 * np.pi / insar.WAVE + 1e-9)
    if los:
        put(f"{base}_los_disp.tif", look + 1e-9)
    put(f"{base}_corr.tif", np.full((N, N), .8) if corr is None else corr)
    put(f"{base}_lv_theta.tif", np.full((N, N), up))
    put(f"{base}_lv_phi.tif", np.full((N, N), turn))
    return f"{base}_unw_phase.tif"


def read(path, band=1):
    with rasterio.open(path) as s:
        return s.read(band, masked=True).filled(np.nan)


def test_sinking_is_negative_and_measured(tmp_path):
    corr = np.full((N, N), .8)
    corr[:10] = .1
    f = product(tmp_path / "a", -.12 * BOWL, 0, corr=corr)
    layer = insar.open_product(f, tmp_path / "d.tif", insar.VALUES[1])
    a = read(tmp_path / "d.tif")
    assert a[60, 60] == pytest.approx(-12, abs=.02) and abs(a[110, 110]) < .01
    assert np.isnan(a[:10]).all() and np.isfinite(a[10:]).all()
    (lo, hi), = layer.stretch[1]
    assert lo == -hi and layer.raster_ramp == "Kırmızı-Mavi" and "HyP3" in layer.attribution      # sıfır rengin ortasında
    phase = tmp_path / "faz"
    g = product(phase, -.12 * BOWL, 0, los=False)
    insar.open_product(g, tmp_path / "p.tif", insar.VALUES[0], 0)
    insar.open_product(f, tmp_path / "l.tif", insar.VALUES[0], 0)
    assert np.allclose(read(tmp_path / "p.tif"), read(tmp_path / "l.tif"), atol=1e-3)
    insar.open_product(f, tmp_path / "w.tif", insar.VALUES[2])
    w = read(tmp_path / "w.tif")
    assert np.nanmin(w) >= 0 and np.nanmax(w) <= 1


def test_zip_and_tilt_and_still_place(tmp_path):
    ramp = .03 + .05 * XX / N - .02 * YY / N
    f = product(tmp_path / "a", -.1 * BOWL, 0, shift=ramp)
    with zipfile.ZipFile(tmp_path / (NAME.format("AAAA") + ".zip"), "w") as z:
        for p in (tmp_path / "a").glob("*.tif"):
            z.write(p, f"{NAME.format('AAAA')}/{p.name}")
    insar.open_product(tmp_path / (NAME.format("AAAA") + ".zip"), tmp_path / "z.tif", insar.VALUES[0], flat=True)
    a = read(tmp_path / "z.tif")
    assert abs(a[5, 5]) < .3 and abs(a[5, 115]) < .3 and abs(a[115, 5]) < .3
    assert a[60, 60] == pytest.approx(-10 * np.sin(np.radians(52)), abs=.3)
    still = core.Layer("kaya", gpd.GeoDataFrame(geometry=[Point(X0 + 5 * CELL, Y0 - 5 * CELL)], crs="EPSG:32636").to_crs(4326))
    insar.open_product(f, tmp_path / "s.tif", insar.VALUES[0], still=still)
    assert abs(read(tmp_path / "s.tif")[5, 5]) < .1


def test_two_directions_give_vertical_and_east(tmp_path):
    rise, east = -.08 * BOWL, .05 * np.roll(BOWL, 20, 1)
    up, down = product(tmp_path / "u", rise, east), product(tmp_path / "d", rise, east, right=False, tag="BBBB")
    insar.split(up, down, tmp_path / "s.tif")
    assert np.allclose(read(tmp_path / "s.tif", 1), rise * 100, atol=.02) and np.allclose(read(tmp_path / "s.tif", 2), east * 100, atol=.02)
    with pytest.raises(core.PaftaError, match="aynı yönden"):
        insar.split(up, product(tmp_path / "e", rise, east, tag="CCCC"), tmp_path / "x.tif")


def test_licsar_layout(tmp_path):
    d = tmp_path / "l"
    d.mkdir()
    put(d / "20230101_20230113.geo.unw.tif", -(-.05 * BOWL * .8) * 4 * np.pi / insar.WAVE + 1e-9)
    put(d / "20230101_20230113.geo.cc.tif", np.full((N, N), 200.0))
    for k, v in (("E", -.59), ("N", -.1), ("U", .8)):
        put(d / f"021D_05266_252525.geo.{k}.tif", np.full((N, N), v))
    layer = insar.open_product(d / "20230101_20230113.geo.unw.tif", tmp_path / "v.tif", insar.VALUES[1])
    assert read(tmp_path / "v.tif")[60, 60] == pytest.approx(-5, abs=.02) and "LiCSAR" in layer.attribution


def test_places_and_zones_from_the_tool_box(tmp_path):
    f = product(tmp_path / "a", -.12 * BOWL, 0)
    r = tools.execute("image_insar_open", {"file": f, "value": insar.VALUES[1]}, tmp_path / "m.tif")[0]
    assert r.stretch[1][0][0] == -r.stretch[1][0][1]
    at = lambda c, y: (X0 + c * CELL, Y0 - y * CELL)
    homes = core.Layer("yerler", gpd.GeoDataFrame({"ad": ["çukur", "sağlam", "nokta", "dışarı"]}, geometry=[
        box(*at(58, 63), *at(63, 58)), box(*at(5, 15), *at(15, 5)), Point(*at(60.5, 60.5)), box(0, 0, 10, 10)], crs="EPSG:32636"))
    t = tools.execute("image_insar_places", {"r": r, "v": homes, "field": "ad"})[0].gdf.set_index("yer")
    assert list(t.index) == ["çukur", "sağlam", "nokta"]
    assert t.loc["çukur", "ortalama_cm"] < -11 and abs(t.loc["sağlam", "ortalama_cm"]) < .1 and t.loc["nokta", "ortanca_cm"] < -11.5
    assert t.loc["çukur", "yıllık_cm"] == pytest.approx(t.loc["çukur", "ortalama_cm"] * 365.25 / 181, abs=.1)
    z = tools.execute("image_insar_zones", {"r": r, "limit": 6})[0].gdf
    assert len(z) == 1 and z["tür"][0].startswith("çökme")
    assert z["alan_ha"][0] == pytest.approx((BOWL >= .5).sum() * CELL**2 / 1e4, rel=.1)


def test_clear_messages(tmp_path):
    put(tmp_path / "bos.tif", np.ones((N, N)))
    with pytest.raises(core.PaftaError, match="HyP3"):
        insar.Product(tmp_path / "bos.tif")
    f = product(tmp_path / "a", -.1 * BOWL, 0)
    with pytest.raises(core.PaftaError, match="hiç piksel"):
        insar.open_product(f, tmp_path / "o.tif", least=.95)
