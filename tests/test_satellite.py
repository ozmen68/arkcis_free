"""Uydu hazırlama, keskinleştirme, radar, değişim ve hiperspektral araçları: doğrusu bilinen yapay veriyle."""
import xml.etree.ElementTree as ET
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import shapely
from rasterio.control import GroundControlPoint
from rasterio.transform import from_origin
from scipy import ndimage

from pafta import changes, core, heights, sar, satellite, spectra, tools
from pafta.core import PaftaError

T = from_origin(5e5, 44e5, 30, 30)


def save(path, a, t=T, dtype="float32", nodata=None, names=(), crs="EPSG:32635", **tags):
    a = a if a.ndim == 3 else a[None]
    with rasterio.open(path, "w", driver="GTiff", width=a.shape[2], height=a.shape[1], count=len(a), dtype=dtype, crs=crs, transform=t, nodata=nodata) as d:
        d.write(a.astype(dtype))
        for i, n in enumerate(names, 1):
            d.set_band_description(i, n)
        for i, v in enumerate(tags.get("waves", ()), 1):
            d.update_tags(i, wavelength=str(v))
    return core.open_raster(path)


def read(layer, band=None):
    with rasterio.open(layer.raster) as d:
        a = d.read(band, masked=True)
        return a.astype("float64").filled(np.nan) if a.dtype.kind == "f" else a.filled(0)


def boxes(rows, field="ad", crs=32635):
    """rows: (ad, sütun0, satır0, sütun1, satır1)"""
    g = [shapely.box(T.c + c0 * 30, T.f - r1 * 30, T.c + c1 * 30, T.f - r0 * 30) for _, c0, r0, c1, r1 in rows]
    return core.Layer("örnek", gpd.GeoDataFrame({field: [r[0] for r in rows]}, geometry=g, crs=crs))


# --- uydu
MTL = """GROUP = LANDSAT_METADATA_FILE
  SPACECRAFT_ID = "LANDSAT_8"
  PROCESSING_LEVEL = "{level}"
  SUN_ELEVATION = 30.0
{files}
  FILE_NAME_QUALITY_L1_PIXEL = "x_QA_PIXEL.TIF"
  K1_CONSTANT_BAND_10 = 774.8853
  K2_CONSTANT_BAND_10 = 1321.0789
  RADIANCE_MULT_BAND_10 = 3.3420E-04
  RADIANCE_ADD_BAND_10 = 0.10000
{coef}
END_GROUP = LANDSAT_METADATA_FILE
END
"""


@pytest.fixture
def landsat(tmp_path):
    """Yüzey yansıması bilinen sahne: her banda pus eklenir, güneş 30 derecededir."""
    r = np.random.default_rng(0)
    d = tmp_path / "sahne"
    d.mkdir()
    real = {b: r.uniform(.05, .4, (80, 80)) for b in range(2, 8)}
    haze = {2: .08, 3: .05, 4: .03, 5: .01, 6: 0, 7: 0}
    for b, a in real.items():
        a[:4, :4] = .01                                    # karanlık nesne
        dn = ((a + haze[b]) * .5 + .1) / 2e-5              # sin(30) = 0.5
        save(d / f"x_B{b}.TIF", np.round(dn), dtype="uint16")
    light = 774.8853 / (np.exp(1321.0789 / 300) - 1)       # 300 K
    save(d / "x_B10.TIF", np.full((80, 80), round((light - .1) / 3.342e-4)), dtype="uint16")
    qa = np.full((80, 80), 21824)
    qa[40:50, 40:50] |= 1 << 3
    save(d / "x_QA_PIXEL.TIF", qa, dtype="uint16")
    files = "\n".join(f'  FILE_NAME_BAND_{b} = "x_B{b}.TIF"' for b in [*real, 10])
    coef = "\n".join(f"  REFLECTANCE_MULT_BAND_{b} = 2.0000E-05\n  REFLECTANCE_ADD_BAND_{b} = -0.100000" for b in real)
    (d / "x_MTL.txt").write_text(MTL.format(level="L1TP", files=files, coef=coef))
    return d / "x_MTL.txt", real


def test_dark_object_recovers_surface(landsat, tmp_path):
    meta, real = landsat
    out = tools.execute("image_reflectance", {"scene": str(meta)}, str(tmp_path / "y.tif"))[0]
    got = read(out)
    assert got.shape == (6, 80, 80) and np.isnan(got[0, 45, 45]) and out.raster_stretch()[0] == [3, 2, 1]
    for i, b in enumerate(real):
        ok = np.isfinite(got[i])
        assert np.abs(got[i] - real[b])[ok].max() < .002          # pus bütün bantlarda geri alınır
    raw = read(satellite.reflectance(meta, tmp_path / "t.tif", satellite.METHODS[2], mask=False))
    assert np.nanmean(raw[0] - real[2]) == pytest.approx(.08, abs=.001) and np.isfinite(raw[0, 45, 45])
    cost = read(satellite.reflectance(meta, tmp_path / "c.tif", satellite.METHODS[1], mask=False))
    assert np.nanmean(cost[0]) == pytest.approx(real[2].mean() * 2, rel=.01)      # geçirgenlik cos(60) = 0.5
    part = satellite.reflectance(meta, tmp_path / "p.tif", mask=False, area=boxes([("a", 10, 20, 30, 50)]))
    assert np.allclose(read(part), read(satellite.reflectance(meta, tmp_path / "f.tif", mask=False))[:, 20:50, 10:30], atol=1e-6)
    with pytest.raises(PaftaError, match="dışında"):
        satellite.reflectance(meta, tmp_path / "q.tif", area=boxes([("a", 900, 900, 910, 910)]))


def test_temperature(landsat, tmp_path):
    got = read(tools.execute("image_heat", {"scene": str(landsat[0])}, str(tmp_path / "s.tif"))[0], 1)
    # 300 K (26.85 °C) ışınım sıcaklığı; T²·λ/14388·(-ln ε): su (0.991) 0.62, çıplak toprak (0.966) 2.37 derece ekler
    assert np.isnan(got[45, 45]) and np.nanmin(got) == pytest.approx(27.47, abs=.05) and np.nanmax(got) == pytest.approx(29.22, abs=.05)


def test_landsat_level2_and_bad_files(landsat, tmp_path):
    meta, _ = landsat
    text = meta.read_text().replace("L1TP", "L2SP")
    text = text.replace("END_GROUP = LANDSAT", "GROUP = LEVEL2_SURFACE_REFLECTANCE_PARAMETERS\n" + "\n".join(
        f"REFLECTANCE_MULT_BAND_{b} = 2.75e-05\nREFLECTANCE_ADD_BAND_{b} = -0.2" for b in range(2, 8)) + "\nEND_GROUP = LEVEL2_SURFACE_REFLECTANCE_PARAMETERS\nEND_GROUP = LANDSAT")
    two = meta.with_name("y_MTL.txt")
    two.write_text(text)
    s = satellite.read_scene(two)
    assert s.level == 2 and s.bands["red"][1:] == (2.75e-5, -.2)
    with pytest.raises(PaftaError, match="değil"):
        (tmp_path / "a.txt").write_text("bos")
        satellite.read_scene(tmp_path / "a.txt")
    alone = tmp_path / "tek"
    alone.mkdir()
    (alone / "x_MTL.txt").write_text(meta.read_text())
    with pytest.raises(PaftaError, match="bantları bulunamadı"):
        satellite.read_scene(alone / "x_MTL.txt")


def test_sentinel2(tmp_path):
    d = tmp_path / "S2A_X.SAFE"
    (d / "GRANULE" / "A" / "IMG_DATA").mkdir(parents=True)
    for i, b in enumerate(("B02", "B03", "B04", "B08", "B11")):
        n = 20 if b == "B11" else 40
        save(d / "GRANULE" / "A" / "IMG_DATA" / f"T35_{b}{'_20m' if b == 'B11' else '_10m'}.tif", np.full((n, n), 2000 + 100 * i), from_origin(5e5, 44e5, 400 / n, 400 / n), "uint16")
    scl = np.full((20, 20), 4)
    scl[:5] = 9
    save(d / "GRANULE" / "A" / "IMG_DATA" / "T35_SCL_20m.tif", scl, from_origin(5e5, 44e5, 20, 20), "uint8")
    shifts = "".join(f'<BOA_ADD_OFFSET band_id="{i}">-1000</BOA_ADD_OFFSET>' for i in range(13))
    (d / "MTD_MSIL2A.xml").write_text(f'<a xmlns:n="u"><n:b><BOA_QUANTIFICATION_VALUE unit="none">10000</BOA_QUANTIFICATION_VALUE>{shifts}</n:b></a>')
    got = read(satellite.reflectance(d / "MTD_MSIL2A.xml", tmp_path / "s.tif"))
    assert got.shape == (5, 40, 40) and np.isnan(got[:, :9]).all()
    assert np.allclose(got[:, 20, 20], [.1, .11, .12, .13, .14], atol=1e-6)


# --- keskinleştirme
@pytest.fixture
def pair(tmp_path):
    """Gerçeği bilinen ayrıntılı renkli görüntü; kaba renkli ve ayrıntılı tek bant ondan üretilir."""
    r = np.random.default_rng(1)
    base = ndimage.zoom(r.uniform(300, 1500, (20, 20)), 16, order=0) + ndimage.gaussian_filter(r.normal(0, 900, (320, 320)), 1.2)
    other = ndimage.gaussian_filter(r.uniform(-400, 400, (320, 320)), 14) * 6
    real = np.stack([base * .6 + 200, base * .9 + other + 300, base * 1.1 - other + 250, base * .4 + other * 2 + 900])
    fine, rough = from_origin(5e5, 44e5, 7.5, 7.5), T
    pan = np.tensordot([.1, .35, .4, .15], real, 1)
    small = real.reshape(4, 80, 4, 80, 4).mean((2, 4))
    return save(tmp_path / "ms.tif", small, rough), save(tmp_path / "pan.tif", pan, fine), real


@pytest.mark.parametrize("method", satellite.SHARPEN)
def test_sharpen_adds_true_detail(pair, tmp_path, method):
    ms, pan, real = pair
    out = tools.execute("image_sharpen", {"r": ms, "pan": pan, "method": method}, str(tmp_path / "s.tif"))[0]
    got = read(out)
    cut = (slice(None), slice(16, -16), slice(16, -16))
    plain = ndimage.zoom(read(ms), (1, 4, 4), order=3, mode="nearest", grid_mode=True)
    error = lambda a: np.sqrt(((a - real)[cut]**2).mean())
    assert error(got) < error(plain) * (.45 if method == satellite.SHARPEN[0] else .9)
    table = tools.execute("image_sharpen_check", {"r": ms, "sharp": out})[0].gdf
    assert table["korelasyon"].iloc[-1] > .9 and 0 <= table["ERGAS"].iloc[-1] < 10


def test_sharpen_refuses_wrong_order(pair, tmp_path):
    ms, pan, _ = pair
    with pytest.raises(PaftaError, match="tek bantlı"):
        satellite.sharpen(pan, ms, tmp_path / "s.tif")


# --- radar
def speckle(shape, looks, seed=0):
    return np.random.default_rng(seed).gamma(looks, 1 / looks, shape)


@pytest.fixture
def radar(tmp_path):
    real = np.full((300, 300), .1)
    real[:, 150:] = .02
    real[100:200, 40:110] = .003          # göl
    return save(tmp_path / "r.tif", np.stack([real * speckle(real.shape, 4), real * .2 * speckle(real.shape, 4, 1)]), names=("VV", "VH")), real


@pytest.mark.parametrize("kind", sar.FILTERS)
def test_speckle_filters(radar, tmp_path, kind):
    layer, real = radar
    got = read(sar.despeckle(layer, tmp_path / "f.tif", kind, 7, 4), 1)
    raw = read(layer, 1)
    flat = (slice(20, 90), slice(20, 140))
    assert got[flat].mean() == pytest.approx(.1, rel=.03)                         # ortalama korunur
    assert got[flat].std() < raw[flat].std() * (.62 if kind in ("Frost", sar.FILTERS[1]) else .55)
    if kind == sar.FILTERS[1]:       # kenarı düz ortalamadan iyi korur
        mean = read(sar.despeckle(layer, tmp_path / "m.tif", "ortalama", 7, 4), 1)
        edge = (slice(20, 90), slice(147, 153))
        assert np.abs(got - real)[edge].mean() < np.abs(mean - real)[edge].mean() * .8


def test_looks_db_composite_water(radar, tmp_path):
    layer, real = radar
    with rasterio.open(layer.raster) as d:
        assert sar.looks_of(d) == pytest.approx(4, rel=.25)
    db = tools.execute("image_db", {"r": layer}, str(tmp_path / "d.tif"))[0]
    back = sar.decibel(db, tmp_path / "b.tif", True)
    assert np.allclose(read(back), read(layer), rtol=1e-4) and read(db, 1)[0, 0] == pytest.approx(10 * np.log10(read(layer, 1)[0, 0]), abs=1e-4)
    with pytest.raises(PaftaError, match="zaten"):
        sar.decibel(db, tmp_path / "x.tif")
    mix = read(sar.composite(layer, tmp_path / "m.tif"))
    a, b = read(layer)
    assert np.allclose(mix[3], 4 * b / (a + b), rtol=1e-4) and np.allclose(mix[2], mix[0] - mix[1], atol=1e-4)
    for source in (layer, db):
        w = read(sar.water(source, tmp_path / "w.tif"), 1) == 2
        lake = real == .003
        assert (w & lake).sum() / (w | lake).sum() > .93


def test_temporal_filter(tmp_path):
    real = np.where(np.indices((200, 200)).sum(0) % 60 < 30, .1, .03)
    many = [save(tmp_path / f"t{i}.tif", real * (1 + i * .5) * speckle(real.shape, 4, i)) for i in range(5)]
    got = read(sar.temporal(many, tmp_path / "o.tif", 7))
    error = lambda a, i: (np.abs(a - real * (1 + i * .5)) / (real * (1 + i * .5))).mean()
    assert all(error(got[i], i) < error(read(many[i], 1), i) * .7 for i in range(5))


def test_sentinel1(tmp_path):
    """Kalibrasyon, gürültü ve konum: eğik bir şeritteki parlak kare doğru yere ve doğru değere oturur."""
    root = tmp_path / "S1A_X.SAFE"
    (root / "measurement").mkdir(parents=True)
    (root / "annotation" / "calibration").mkdir(parents=True)
    (root / "manifest.safe").write_text("<x/>")
    h, w = 600, 800
    place = lambda r, c: (29 + (c * 10 + r * 1.5) / 85000, 41 - (r * 10 - c * 1.5) / 111000)        # döndürülmüş görüntü
    gcps = [GroundControlPoint(float(r), float(c), *place(r, c), 0) for r in np.linspace(0, h - 1, 5) for c in np.linspace(0, w - 1, 6)]
    for pol, sigma in (("vv", .1), ("vh", .02)):
        a = np.linspace(400, 600, w)                                    # menzil boyunca değişen katsayı
        power = np.full((h, w), sigma)
        power[250:350, 300:500] = 5 * sigma
        dn = np.sqrt(power * a**2 + 900)                                 # 900: ısıl gürültü
        stem = f"s1a-iw-grd-{pol}-x-001"
        with rasterio.open(root / "measurement" / f"{stem}.tiff", "w", driver="GTiff", width=w, height=h, count=1, dtype="uint16", gcps=gcps, crs="EPSG:4326") as d:
            d.write(np.round(dn).astype("uint16"), 1)
        pixel = np.arange(0, w + 39, 40)
        rows = lambda tag, value, v: "".join(f"<{tag}><line>{l}</line><pixel>{' '.join(map(str, pixel))}</pixel><{value}>{' '.join(f'{q:.6f}' for q in v)}</{value}></{tag}>" for l in (0, 300, 600))
        line = np.interp(pixel, np.arange(w), a)
        line[pixel >= w] = 400 + 200 * pixel[pixel >= w] / (w - 1)
        (root / "annotation" / "calibration" / f"calibration-{stem}.xml").write_text(f"<c>{rows('calibrationVector', 'sigmaNought', line)}</c>")
        (root / "annotation" / "calibration" / f"noise-{stem}.xml").write_text(f"<c>{rows('noiseRangeVector', 'noiseRangeLut', np.full(len(pixel), 900.0))}</c>")
        (root / "annotation" / f"{stem}.xml").write_text("<p><i><rangePixelSpacing>10.0</rangePixelSpacing></i></p>")
    out = tools.execute("image_s1", {"scene": str(root / "manifest.safe"), "cell": 20, "relief": sar.RELIEF[2]}, str(tmp_path / "s.tif"))[0]
    from pyproj import Transformer
    with rasterio.open(out.raster) as d:
        assert d.descriptions == ("VV", "VH") and d.crs.to_epsg() == 32635
        to = Transformer.from_crs(4326, 32635, always_xy=True)
        at = lambda r, c: [v for v in next(d.sample([to.transform(*place(r, c))]))]
        assert at(300, 400) == pytest.approx([.5, .1], rel=.03) and at(100, 100) == pytest.approx([.1, .02], rel=.05) and at(500, 700) == pytest.approx([.1, .02], rel=.05)
        assert at(255, 305)[0] > .3 and at(243, 305)[0] < .2 and at(255, 292)[0] < .2        # kenar bir hücre içinde
    with pytest.raises(PaftaError, match="bulunamadı"):
        (tmp_path / "bos.safe").write_text("")
        sar.sentinel1(tmp_path / "bos.safe", tmp_path / "z.tif")


# --- değişim
@pytest.fixture
def dates(tmp_path):
    """İkinci tarih başka ışık ve pusla çekilmiş; yalnızca bir kare gerçekten değişmiş."""
    r = np.random.default_rng(3)
    kinds = np.array([[.05, .08, .06, .4], [.1, .12, .15, .25], [.2, .22, .25, .3], [.03, .04, .03, .02]])
    land = kinds[ndimage.zoom(r.integers(0, 4, (15, 15)), 14, order=0)].transpose(2, 0, 1)
    after = land.copy()
    hit = np.zeros(land.shape[1:], bool)
    hit[60:100, 120:150] = True
    after[:, hit] = np.array([.3, .1, .35, .1])[:, None]
    noisy = lambda a, k: a * k + r.normal(0, .004, a.shape)
    return save(tmp_path / "a.tif", noisy(land, 1)), save(tmp_path / "b.tif", noisy(after, 1.6) + .07), hit, land


@pytest.mark.parametrize("method, strict", [(changes.METHODS[0], 99.9), (changes.METHODS[1], 99.9), (changes.METHODS[1], 0)])
def test_change_ignores_light(dates, tmp_path, method, strict):
    a, b, hit, _ = dates
    main, force = tools.execute("image_change_multi", {"r": a, "after": b, "method": method, "strict": strict}, str(tmp_path / "c.tif"))
    got = read(main, 1) == 2
    assert (got & hit).sum() / (got | hit).sum() > .95
    f = read(force, 1)
    assert np.nanmedian(f[hit]) > 5 * np.nanmedian(f[~hit]) and (tmp_path / "c_siddet.tif").is_file()
    assert not list(tmp_path.glob(".*"))


def test_equalize(dates, tmp_path):
    a, b, hit, land = dates
    got = read(changes.equalize(a, b, tmp_path / "e.tif"))
    assert np.abs((got - land)[:, ~hit]).mean() < .005


def test_radar_change(radar, tmp_path):
    _, real = radar
    after = real.copy()
    after[220:280, 40:100] = .01          # su bastı
    after[20:70, 180:260] = .15           # yeni yapı
    a, b = save(tmp_path / "1.tif", real * speckle(real.shape, 12, 5)), save(tmp_path / "2.tif", after * speckle(real.shape, 12, 6) * 1.3)
    got = read(tools.execute("image_change_multi", {"r": a, "after": b, "method": changes.METHODS[2], "strict": 99.9, "least": 60}, str(tmp_path / "c.tif"))[0], 1)
    low, high = np.zeros_like(real, bool), np.zeros_like(real, bool)
    low[220:280, 40:100], high[20:70, 180:260] = True, True
    for code, want in ((2, low), (3, high)):
        assert ((got == code) & want).sum() / ((got == code) | want).sum() > .85


def test_trend(tmp_path):
    r = np.random.default_rng(0)
    up = np.zeros((40, 40))
    up[:, :20] = .05
    many = [save(tmp_path / f"{i}.tif", .3 + up * i + r.normal(0, .02, up.shape)) for i in range(8)]
    many[3] = save(tmp_path / "3b.tif", read(many[3], 1) + (np.indices(up.shape)[0] == 5) * 9.0)      # tek tarihte bozuk satır eğimi bozmaz
    s, p, only = read(tools.execute("image_trend", {"list": many}, str(tmp_path / "t.tif"))[0])
    assert np.abs(s[:, :20] - .05).max() < .02 and (only[:, :20] > 0).mean() > .95 and (only[:, 20:] != 0).mean() < .1
    import scipy.stats as st
    v = [read(m, 1)[0, 0] for m in many]
    assert s[0, 0] == pytest.approx(st.theilslopes(v).slope, abs=1e-6)
    with pytest.raises(PaftaError, match="4 ile"):
        changes.trend(many[:3], tmp_path / "x.tif")


# --- hiperspektral
WAVES = np.linspace(450, 2400, 40)
PURE = np.stack([.1 + .4 * (WAVES > 720) * np.exp(-((WAVES - 900) / 700)**2), .3 + .1 * np.sin(WAVES / 300), .5 - .3 * np.exp(-((WAVES - 2200) / 60)**2), .06 * np.exp(-WAVES / 900) + .02])


@pytest.fixture
def cube(tmp_path):
    """Üç malzemenin bilinen karışımları; saf köşeler ve gizli bir hedef içerir."""
    r = np.random.default_rng(4)
    f = r.dirichlet([1, 1, 1], (60, 60)).transpose(2, 0, 1)
    for i in range(3):
        f[:, :12, i * 20:i * 20 + 12] = np.eye(3)[i][:, None, None]
    x = np.tensordot(PURE[:3].T, f, 1) + r.normal(0, .002, (40, 60, 60))
    return save(tmp_path / "k.tif", x, waves=WAVES), f, boxes([("bitki", 0, 0, 12, 12), ("toprak", 20, 0, 32, 12), ("kil", 40, 0, 52, 12)])


def test_unmixing(cube, tmp_path):
    layer, f, marks = cube
    out, table = tools.execute("image_unmix", {"r": layer, "v": marks, "field": "ad"}, str(tmp_path / "u.tif"))
    got = read(out)
    assert np.abs(got[[0, 2, 1]] - f).max() < .05 and np.allclose(got[:3].sum(0), 1, atol=1e-5)       # sınıflar ada göre sıralı: bitki, kil, toprak
    assert table.gdf["dalga_boyu_nm"].iloc[0] == 450
    out, _ = spectra.unmix(layer, tmp_path / "v.tif", count=3)          # saf malzemeleri kendisi bulur
    got = read(out)[:3]
    best = [max(np.corrcoef(g.ravel(), w.ravel())[0, 1] for g in got) for w in f]
    assert min(best) > .98


def test_fractions_never_negative():
    r = np.random.default_rng(0)
    v = r.uniform(0, .6, (40, 500))
    f = spectra._fractions(v, PURE)
    assert f.min() >= 0 and np.allclose(f.sum(0), 1)
    from scipy.optimize import nnls
    big = 1e3 * PURE.max()
    for k in range(0, 500, 50):
        want = nnls(np.vstack([PURE.T, np.full(4, big)]), np.r_[v[:, k], big])[0]
        a, b = (np.linalg.norm(PURE.T @ g - v[:, k]) for g in (f[:, k], want))
        assert a <= b * 1.02


@pytest.mark.parametrize("method", spectra.MATCH)
def test_spectral_match_ignores_shade(cube, tmp_path, method):
    layer, f, marks = cube
    pure = f.max(0) > .9
    dark = save(tmp_path / "g.tif", read(layer) * np.linspace(.3, 1, 60), waves=WAVES)
    got = read(spectra.match(dark, tmp_path / "m.tif", marks, "ad", method), 1)
    want = np.array([1, 3, 2])[f.argmax(0)]
    assert (got == want)[pure].mean() > .99


def test_target_anomaly_mnf_continuum(cube, tmp_path):
    layer, f, marks = cube
    x = read(layer)
    odd = .2 + .15 * np.sin(WAVES / 90)
    x[:, 30, 40] = .5 * x[:, 30, 40] + .5 * odd
    x[:, 50:52, 50:52] = odd[:, None, None]
    hidden = save(tmp_path / "h.tif", x, waves=WAVES)
    target = boxes([("boya", 50, 50, 52, 52)])
    for method in spectra.SEEK:
        got = read(spectra.seek(hidden, tmp_path / "s.tif", target, "ad", method), 1)
        got[50:52, 50:52] = -9
        assert np.unravel_index(got.argmax(), got.shape) == (30, 40)
    assert read(spectra.seek(hidden, tmp_path / "s.tif", target, "ad", spectra.SEEK[1]), 1)[30, 40] == pytest.approx(.5, abs=.1)
    rx = read(spectra.anomaly(hidden, tmp_path / "a.tif"), 1)
    assert rx[30, 40] > np.percentile(rx, 99.8)
    smooth = np.stack([ndimage.gaussian_filter(np.random.default_rng(i).normal(0, 1, (60, 60)), 4) for i in range(3)])
    y = np.tensordot(PURE[:3].T, smooth, 1) + np.random.default_rng(9).normal(0, .005, (40, 60, 60)) * np.linspace(1, 6, 40)[:, None, None]
    with rasterio.open(spectra.mnf(save(tmp_path / "n.tif", y), tmp_path / "mnf.tif", 6).raster) as d:
        level = [float(t.split("gürültü ")[1].rstrip(")")) for t in d.descriptions]
    assert level[2] > 5 * level[3]              # üç gerçek kaynak, sonrası gürültü
    c = read(spectra.continuum(layer, tmp_path / "c.tif"))
    clay = c[:, 5, 45]
    assert c.max() <= 1 + 1e-6 and WAVES[clay.argmin()] == pytest.approx(2200, abs=60) and clay.min() < .6
    from scipy.spatial import ConvexHull
    v = x[:, 20, 20]
    hull = ConvexHull(np.column_stack([np.r_[WAVES[0], WAVES, WAVES[-1]], np.r_[-1, v, -1]]))
    top = sorted(i - 1 for i in hull.vertices if 0 < i < 41)
    assert np.allclose(spectra._hull(v[:, None], WAVES)[:, 0], np.interp(WAVES, WAVES[top], v[top]))


def test_spectrum_table(cube):
    t = tools.execute("image_spectrum", {"r": cube[0], "v": cube[2], "field": "ad"})[0].gdf
    assert list(t.columns[:2]) == ["bant", "dalga_boyu_nm"] and np.abs(t["kil"] - PURE[2]).max() < .002


# --- arazi düzeltmesi
ORBIT = Path(__file__).with_name("data") / "s1_yorunge.xml"


def test_orbit_matches_esa_points():
    """Ürünün içindeki ESA konum noktalarıyla karşılaştırma"""
    o = sar.Orbit(ORBIT)
    p = np.array([[float(g.findtext(k)) for k in ("line", "pixel", "latitude", "longitude", "height")] for g in ET.parse(ORBIT).getroot().iter("geolocationGridPoint")])
    row, col, _, _ = o.seen(p[:, 3], p[:, 2], p[:, 4])
    assert len(p) == 30 and np.abs(row - p[:, 0]).max() < .3 and np.abs(col - p[:, 1]).max() < .5
    assert heights.geoid([28.98, 0, 180], [41, 0, 0]) == pytest.approx([37.4, 17.2, 21.2], abs=.3)


def _hill(tmp_path, shape):
    t = from_origin(660000, 4515000, 30, 30)
    return save(tmp_path / "dem.tif", shape(*np.meshgrid(np.arange(700) * 30.0, np.arange(700) * 30.0)), t)


def test_relief_puts_mountain_top_in_place(tmp_path):
    """Yaylanın üstündeki parlak kare, düzeltmeyle haritadaki gerçek yerine döner."""
    from pyproj import Transformer
    dem = _hill(tmp_path, lambda x, y: 900 * np.clip((x - 4000) / 4000, 0, 1) * np.clip((17000 - x) / 4000, 0, 1))
    o, to = sar.Orbit(ORBIT), Transformer.from_crs(32635, 4326, always_xy=True)
    root = tmp_path / "S.SAFE"
    (root / "measurement").mkdir(parents=True)
    (root / "annotation" / "calibration").mkdir(parents=True)
    (root / "manifest.safe").write_text("<x/>")
    (root / "annotation" / "iw-vv.xml").write_bytes(ORBIT.read_bytes())
    gcps = [GroundControlPoint(*(float(g.findtext(k)) for k in ("line", "pixel", "longitude", "latitude", "height"))) for g in ET.parse(ORBIT).getroot().iter("geolocationGridPoint")]
    x, y = np.meshgrid(np.arange(670000, 670400, 5.0), np.arange(4505000, 4505400, 5.0))
    lon, lat = to.transform(x.ravel(), y.ravel())
    r, c, _, _ = o.seen(lon, lat, 900 + heights.geoid(lon, lat))
    r0, c0 = int(r.mean()) - 1000, int(c.mean()) - 1000
    a = np.full((2000, 2000), 100, "uint16")
    a[np.round(r - r0).astype(int), np.round(c - c0).astype(int)] = 1000
    with rasterio.open(root / "measurement" / "iw-vv.tiff", "w", driver="GTiff", width=26640, height=16678, count=1, dtype="uint16", gcps=gcps, crs="EPSG:4326", tiled=True, compress="deflate", sparse_ok=True) as d:
        d.write(a, 1, window=((r0, r0 + 2000), (c0, c0 + 2000)))
    pixel = "0 26640"
    for kind in ("calibration", "noise"):
        rows = "".join(f"<v><line>{l}</line><pixel>{pixel}</pixel><g>1 1</g></v>".replace("<v>", "<calibrationVector>").replace("</v>", "</calibrationVector>").replace("<g>", "<gamma>").replace("</g>", "</gamma>") for l in (0, 16678))
        if kind == "calibration":
            (root / "annotation" / "calibration" / "calibration-iw-vv.xml").write_text(f"<c>{rows}</c>")
    area = core.Layer("a", gpd.GeoDataFrame(geometry=[shapely.box(668000, 4503500, 672000, 4506500)], crs=32635))

    def centre(relief):
        a = sar.sentinel1(root / "manifest.safe", tmp_path / "o.tif", "gamma0 (bakış açısına dik)", 20, area, relief=relief, dem=dem)
        with rasterio.open(a.raster) as d:
            b = d.read(1)
            rr, cc = np.nonzero(b > 3e5)
            return np.array(d.transform * (cc.mean() + .5, rr.mean() + .5)), np.median(b[b > 0])
    for relief in sar.RELIEF[:2]:
        (px, py), level = centre(relief)
        assert abs(px - 670200) < 15 and abs(py - 4505200) < 15 and level == pytest.approx(1e4, rel=.03)
    assert abs(centre(sar.RELIEF[2])[0][0] - 670200) > 500


@pytest.mark.parametrize("tilt", [-.35, 0, .2, .35])
def test_slope_brightness_matches_geometry(tmp_path, tilt):
    """Düz eğik yamaçta oran, yüzeyin bakış yönüne izdüşümünden elle bulunan değere eşit."""
    dem = _hill(tmp_path, lambda x, y: 3000 + tilt * (x - 10500))
    o, crs = sar.Orbit(ORBIT), rasterio.CRS.from_epsg(32635)
    t = from_origin(668000, 4507000, 20, 20)
    land = sar.Relief(o, crs, t, 200, 200, dem, 2, lambda t: None)
    land.shade(lambda t: None)
    window = rasterio.windows.Window(50, 50, 100, 100)
    r, c, _ = land.at(window)
    got = land.factor(r, c).mean()
    where = lambda x, y, z: np.array(land_at(land, x, y, z))
    def jac(sx):
        z = 3000 + 37
        f = lambda dx, dy: where(670000 + dx, 4505000 + dy, z + sx * dx)
        return abs(np.linalg.det(np.column_stack([(f(20, 0) - f(-20, 0)) / 40, (f(0, 20) - f(0, -20)) / 40])))
    e, n, u = (v[3, 3] for v in land.look)
    assert got == pytest.approx((u - tilt * e) / u * jac(0) / jac(tilt), rel=.03)


def land_at(land, x, y, z):
    from pyproj import Transformer
    lon, lat = Transformer.from_crs(32635, 4326, always_xy=True).transform(x, y)
    r, c, _, _ = sar.Orbit(ORBIT).seen(np.array([lon]), np.array([lat]), np.array([z]))
    return r[0], c[0]


def test_download_names_and_offline(monkeypatch, tmp_path):
    assert heights.tile(41, 28).endswith("Copernicus_DSM_COG_10_N41_00_E028_00_DEM.tif") and "S01_00_W003" in heights.tile(-1, -3)
    monkeypatch.setattr(heights, "SOURCE", str(tmp_path / "yok"))
    with pytest.raises(PaftaError, match="indirilemedi"):
        heights.fetch(boxes([("a", 0, 0, 20, 20)]), tmp_path / "d.tif")
