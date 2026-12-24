"""Uydu görüntüsü hazırlama: yansıma, atmosferik düzeltme, bulut maskesi ve yüzey sıcaklığı (Landsat 4-9, Sentinel-2)."""
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from scipy import ndimage

from .core import PaftaError
from .imagery import _crs, _image
from .raster import NODATA, _finish, _masked, _open, _profile, _target, _windows

METHODS = ("karanlık nesne (DOS1)", "karanlık nesne + geçirgenlik (COST)", "yalnızca atmosfer üstü yansıma")
LANDSAT = {8: {2: "blue", 3: "green", 4: "red", 5: "nir", 6: "swir", 7: "swir2"}, 7: {1: "blue", 2: "green", 3: "red", 4: "nir", 5: "swir", 7: "swir2"}}
NAMES = {"blue": "Mavi", "green": "Yeşil", "red": "Kırmızı", "nir": "Yakın kızılötesi", "swir": "Kısa dalga kızılötesi 1", "swir2": "Kısa dalga kızılötesi 2"}
SENTINEL = {"B02": "blue", "B03": "green", "B04": "red", "B08": "nir", "B11": "swir", "B12": "swir2"}


@dataclass
class Scene:
    """Bir uydu sahnesi: bant dosyaları ve metaverideki katsayılar."""
    name: str
    sensor: str
    level: int                                   # 1: atmosfer düzeltmesi yapılmamış, 2: yüzey yansıması
    bands: dict = field(default_factory=dict)    # ad -> (dosya, çarpan, eklenen)
    sun: float = 90.0                            # güneş yüksekliği (derece)
    thermal: dict | None = None
    quality: tuple | None = None                 # (dosya, "qa" ya da "scl")


def _pick(folder, stem):
    """Bant dosyasını, harf büyüklüğüne bakmadan bulur."""
    for p in folder.iterdir():
        if p.name.upper() == stem.upper():
            return p
    return None


def read_scene(path):
    """Landsat `*_MTL.txt` ya da Sentinel-2 `MTD_MSIL1C.xml` / `MTD_MSIL2A.xml` dosyasını okur."""
    path = Path(str(path).strip().strip('"'))
    if not path.is_file():
        raise PaftaError(f"Metaveri dosyası yok: {path}")
    if path.suffix.lower() == ".xml":
        return _sentinel(path)
    return _landsat(path)


def _landsat(path):
    text = path.read_text("utf-8", errors="replace")
    v = {k: x.strip().strip('"') for k, x in re.findall(r"^\s*(\w+)\s*=\s*(.+?)\s*$", text, re.M)}
    if "SPACECRAFT_ID" not in v:
        raise PaftaError("Bu dosya Landsat metaverisi değil. Sahne klasöründeki adı “_MTL.txt” ile biten dosyayı seç.")
    number = int(re.sub(r"\D", "", v["SPACECRAFT_ID"]) or 0)
    if number < 4:
        raise PaftaError("Landsat 4 ve sonrası desteklenir.")
    level = 2 if v.get("PROCESSING_LEVEL", v.get("DATA_TYPE", "")).startswith("L2") else 1
    s = Scene(v.get("LANDSAT_PRODUCT_ID", path.stem.removesuffix("_MTL")), f"Landsat {number}", level, sun=float(v["SUN_ELEVATION"]))
    use = LANDSAT[8 if number >= 8 else 7]

    def coefficient(kind, band):
        # 2. düzey dosyada iki takım katsayı bulunur; yüzey ürününki bu bölümdedir
        block = re.search(r"GROUP = LEVEL2_SURFACE_REFLECTANCE_PARAMETERS(.*?)END_GROUP", text, re.S) if level == 2 and "REFLECTANCE" in kind else None
        got = re.search(rf"{kind}_BAND_{band}\s*=\s*(\S+)", block.group(1)) if block else None
        return float(got.group(1) if got else v[f"{kind}_BAND_{band}"])

    def file(band):
        name = v.get(f"FILE_NAME_BAND_{band}")
        return name and _pick(path.parent, name)
    for band, key in use.items():
        f = file(band)
        if f and f"REFLECTANCE_MULT_BAND_{band}" in v:
            s.bands[key] = f, coefficient("REFLECTANCE_MULT", band), coefficient("REFLECTANCE_ADD", band)
    heat = {4: "6", 5: "6", 7: "6_VCID_1"}.get(number, "10")
    if level == 1:
        f = file(heat)
        const = heat if f"K1_CONSTANT_BAND_{heat}" in v else heat.split("_")[0]
        if f and f"K1_CONSTANT_BAND_{const}" in v:
            s.thermal = {"file": f, "mult": float(v[f"RADIANCE_MULT_BAND_{heat}"]), "add": float(v[f"RADIANCE_ADD_BAND_{heat}"]),
                         "k1": float(v[f"K1_CONSTANT_BAND_{const}"]), "k2": float(v[f"K2_CONSTANT_BAND_{const}"]), "wave": 10.895 if number >= 8 else 11.45}
    else:
        got = re.search(r"FILE_NAME_BAND_ST_B(?:6|10)\s*=\s*\"(.+?)\"", text)
        f = got and _pick(path.parent, got.group(1))
        if f:
            band = "10" if number >= 8 else "6"
            s.thermal = {"file": f, "kelvin": (float(v.get(f"TEMPERATURE_MULT_BAND_ST_B{band}", .00341802)), float(v.get(f"TEMPERATURE_ADD_BAND_ST_B{band}", 149.0)))}
    q = v.get("FILE_NAME_QUALITY_L1_PIXEL") or v.get("FILE_NAME_BAND_QUALITY")
    q = q and _pick(path.parent, q)
    if q:
        s.quality = q, "qa" if "QA_PIXEL" in q.name.upper() else "bqa"
    return _some(s, path)


def _sentinel(path):
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        raise PaftaError(f"Metaveri okunamadı: {exc}") from exc
    get = lambda tag: [e for e in root.iter() if e.tag.split("}")[-1] == tag]
    level = 2 if get("BOA_QUANTIFICATION_VALUE") else 1
    scale = get("BOA_QUANTIFICATION_VALUE") or get("QUANTIFICATION_VALUE")
    if not scale:
        raise PaftaError("Bu dosya Sentinel-2 metaverisi değil. .SAFE klasöründeki MTD_MSIL1C.xml ya da MTD_MSIL2A.xml dosyasını seç.")
    scale = float(scale[0].text)
    # 04.00 sürümünden beri değerlere -1000 kayması uygulanır; bant sırası B1, B2, ... B8, B8A, B9, ...
    order = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12"]
    shift = {order[int(e.get("band_id"))]: float(e.text) for e in get("RADIO_ADD_OFFSET") + get("BOA_ADD_OFFSET")}
    s = Scene(path.parent.name.removesuffix(".SAFE"), "Sentinel-2", level)
    files = [p for p in path.parent.rglob("*") if p.suffix.lower() in (".jp2", ".tif") and "QI_DATA" not in p.parts]
    for band, key in SENTINEL.items():
        found = sorted((p for p in files if re.search(rf"_{band}(_\d0m)?$", p.stem)), key=lambda p: p.stat().st_size, reverse=True)   # en ayrıntılısı en büyük dosyadır
        if found:
            s.bands[key] = found[0], 1 / scale, shift.get(band, 0.0) / scale
    scl = [p for p in files if re.search(r"_SCL(_\d0m)?$", p.stem)]
    if scl:
        s.quality = max(scl, key=lambda p: p.stat().st_size), "scl"
    for tile in path.parent.rglob("MTD_TL.xml"):
        z = [e for e in ET.parse(tile).getroot().iter() if e.tag.endswith("Mean_Sun_Angle")]
        if z:
            s.sun = 90 - float(next(e.text for e in z[0] if e.tag.endswith("ZENITH_ANGLE")))
            break
    return _some(s, path)


def _some(s, path):
    if len(s.bands) < 2:
        raise PaftaError(f"{path.parent} klasöründe görüntü bantları bulunamadı. Metaveri dosyası, indirilen bütün bant dosyalarıyla aynı klasörde durmalı.")
    return s


def _aligned(src, like, method):
    return WarpedVRT(src, crs=like.crs, transform=like.transform, width=like.width, height=like.height, resampling=method, nodata=src.nodata if src.nodata is not None else 0)


def cloud(data, kind, shadow=True, snow=False):
    """Kalite bandından bulut (ve gölge, kar) olan yerler."""
    data = data.astype("int64")
    if kind == "scl":
        bad = np.isin(data, [8, 9, 10] + [3] * shadow + [11] * snow)
        return bad | np.isin(data, [0, 1])
    if kind == "bqa":      # eski (Collection 1) kalite bandı
        out = (data & 1 << 4) > 0
        for bit, on in ((7, shadow), (9, snow)):
            if on:
                out |= (data >> bit & 3) == 3
        return out | ((data & 1) > 0)
    bits = [1, 2, 3] + [4] * shadow + [5] * snow
    return ((data & sum(1 << b for b in bits)) > 0) | ((data & 1) > 0)


def _dark(count, low, high):
    """Karanlık nesnenin değeri: en az on binde biri kadar pikselin bulunduğu en düşük değer."""
    total = count.sum()
    if not total:
        raise PaftaError("Görüntüde dolu piksel yok.")
    at = int(np.searchsorted(np.cumsum(count), max(1, total * 1e-4)))
    return low + (at + .5) * (high - low) / len(count)


def reflectance(path_in, path, method=METHODS[0], mask=True, area=None, report=lambda t: None):
    """Sahnenin görünür ve kızılötesi bantlarını tek dosyada, 0-1 yüzey yansıması olarak yazar."""
    s, path = read_scene(path_in), _target(path)
    keys = [k for k in NAMES if k in s.bands]
    opened = [rasterio.open(s.bands[k][0]) for k in keys]
    extra = []
    try:
        like = min(opened, key=lambda d: d.transform.a)

        t, w, h = like.transform, like.width, like.height
        x0, y0 = 0, 0
        if area is not None:
            import shapely
            box = area.gdf.to_crs(like.crs).total_bounds
            if not shapely.box(*box).intersects(shapely.box(*like.bounds)):
                raise PaftaError("Çalışma alanı sahnenin dışında.")
            (c0, r0), (c1, r1) = ~t @ (box[0], box[3]), ~t @ (box[2], box[1])
            x0, y0 = max(0, int(c0)), max(0, int(r0))
            w, h = min(w, int(np.ceil(c1))) - x0, min(h, int(np.ceil(r1))) - y0
            t = t @ Affine.translation(x0, y0)

        def view(src, how):
            v = WarpedVRT(src, crs=like.crs, transform=t, width=w, height=h, resampling=how, nodata=0)
            extra.append(v)
            return v
        views = [view(d, Resampling.bilinear if d.transform.a > like.transform.a else Resampling.nearest) for d in opened]
        flag = None
        if mask and s.quality:
            q = rasterio.open(s.quality[0])
            extra.append(q)
            flag = view(q, Resampling.nearest)
        sun = np.sin(np.radians(s.sun)) if s.sensor.startswith("Landsat") and s.level == 1 else 1.0
        gain = [(m / sun, a / sun) for _, m, a in (s.bands[k] for k in keys)]
        fix = s.level == 1 and method != METHODS[2]
        haze = np.zeros(len(keys))
        if fix:      # karanlık nesne, kesilen alandan değil sahnenin tamamından bulunur
            for i, d in enumerate(opened):
                report(f"Karanlık nesne aranıyor: {NAMES[keys[i]]}")
                k = max(1, max(d.width, d.height) / 2500)
                some = d.read(1, out_shape=(int(d.height / k), int(d.width / k)), resampling=Resampling.nearest)
                some = some[some > 0]
                if not some.size:
                    raise PaftaError("Görüntüde dolu piksel yok.")
                count, edge = np.histogram(some, 65536, (0, 65536))
                haze[i] = max(0.0, _dark(count, 0, 65536) * gain[i][0] + gain[i][1] - .01)
        through = max(np.cos(np.radians(90 - s.sun)), .2) if fix and method == METHODS[1] else 1.0
        with rasterio.open(path, "w", **_profile(w, h, t, _crs(like), count=len(keys))) as dst:
            blocks = list(_windows(w, h))
            for n, (out, _, _) in enumerate(blocks, 1):
                raw = np.stack([v.read(1, window=out) for v in views])
                ok = (raw > 0).all(0)
                if flag is not None:
                    ok &= ~cloud(flag.read(1, window=out), s.quality[1])
                res = np.stack([(b * m + a - z) / (through if k in ("blue", "green", "red", "nir") else 1.0)
                                for b, (m, a), z, k in zip(raw.astype("float64"), gain, haze, keys)])
                dst.write(np.where(ok, np.clip(res, 0, 1.6), NODATA).astype("float32"), window=out)
                if n % 8 == 0 or n == len(blocks):
                    report(f"Yansıma hesaplanıyor: %{100 * n / len(blocks):.0f}")
            for i, k in enumerate(keys, 1):
                dst.set_band_description(i, NAMES[k])
            dst.update_tags(PAFTA_UYDU=f"{s.sensor}; güneş yüksekliği {s.sun:.1f}; {'yüzey yansıması ürünü' if s.level == 2 else method}")
    finally:
        for v in reversed(extra):
            v.close()
        for d in opened:
            d.close()
    layer = _finish(path)
    layer.name = s.name
    return layer


def dark_object(layer, path, gain=1.0, offset=0.0, sun=90.0):
    """Metaverisi olmayan görüntü: değerleri yansımaya çevirir ve her banttan pus payını çıkarır."""
    path = _target(path, layer)
    if not 0 < sun <= 90:
        raise PaftaError("Güneş yüksekliği 0 ile 90 derece arasında olmalı.")
    with _open(layer) as src:
        k = max(1, max(src.width, src.height) / 2500)
        some = src.read(masked=True, out_shape=(src.count, max(1, int(src.height / k)), max(1, int(src.width / k)))).astype("float64")
        ok = ~np.ma.getmaskarray(some).any(0)
        if not ok.any():
            raise PaftaError("Görüntüde dolu piksel yok.")
        up = np.sin(np.radians(sun))
        haze = np.array([max(0.0, (np.quantile(b[ok], 1e-4) * gain + offset) / up - .01) for b in some.data])
        with rasterio.open(path, "w", **_profile(src.width, src.height, src.transform, _crs(src), count=src.count)) as dst:
            for out, _, _ in _windows(src.width, src.height):
                x, good = _image(src, out)
                res = (x * gain + offset) / up - haze[:, None, None]
                dst.write(np.where(good, np.maximum(res, 0), NODATA).astype("float32"), window=out)
            for i, d in enumerate(src.descriptions, 1):
                if d:
                    dst.set_band_description(i, d)
    return _finish(path)


def temperature(path_in, path, mask=True, report=lambda t: None):
    """Landsat yüzey sıcaklığı (°C). 1. düzeyde ışınım sıcaklığı, NDVI'dan bulunan yayma gücüyle düzeltilir."""
    s, path = read_scene(path_in), _target(path)
    if not s.thermal:
        raise PaftaError("Bu sahnede ısıl bant yok ya da dosyası klasörde değil. Landsat 1. düzeyde B10 (eski uydularda B6) gerekir.")
    h = s.thermal
    with rasterio.open(h["file"]) as heat, rasterio.open(s.bands["red"][0]) as red, rasterio.open(s.bands["nir"][0]) as nir:
        r, n = _aligned(red, heat, Resampling.average), _aligned(nir, heat, Resampling.average)
        q = rasterio.open(s.quality[0]) if mask and s.quality else None
        flag = _aligned(q, heat, Resampling.nearest) if q else None
        sun = np.sin(np.radians(s.sun)) if s.level == 1 else 1.0
        with rasterio.open(path, "w", **_profile(heat.width, heat.height, heat.transform, _crs(heat))) as dst:
            for out, _, _ in _windows(heat.width, heat.height):
                raw = heat.read(1, window=out).astype("float64")
                ok = raw > 0
                if "kelvin" in h:
                    res = raw * h["kelvin"][0] + h["kelvin"][1]
                else:
                    light = raw * h["mult"] + h["add"]
                    res = h["k2"] / np.log(h["k1"] / np.maximum(light, 1e-6) + 1)
                    a, b = ((v.read(1, window=out) * s.bands[k][1] + s.bands[k][2]) / sun for v, k in ((r, "red"), (n, "nir")))
                    ndvi = np.divide(b - a, b + a, out=np.zeros_like(a), where=np.abs(a + b) > 1e-9)
                    green = np.clip((ndvi - .2) / .3, 0, 1)**2
                    emit = np.where(ndvi < 0, .991, np.where(ndvi < .2, .966, np.where(ndvi > .5, .973, .973 * green + .966 * (1 - green) + .005)))
                    res = res / (1 + h["wave"] * res / 14388 * np.log(emit))
                if flag is not None:
                    ok &= ~cloud(flag.read(1, window=out), s.quality[1])
                dst.write(np.where(ok, res - 273.15, NODATA).astype("float32"), 1, window=out)
            dst.set_band_description(1, "Yüzey sıcaklığı (°C)")
        for v in (flag, q, r, n):
            if v is not None:
                v.close()
    layer = _finish(path)
    layer.name = f"{s.name} - sıcaklık"
    return layer


# --- keskinleştirme --------------------------------------------------------------------------------------
SHARPEN = ("Gram-Schmidt (uyarlamalı)", "Gram-Schmidt", "Brovey", "temel bileşen (PCA)", "IHS (parlaklık)", "yüksek geçiren süzgeç (HPF)")


def _pair(multi, pan):
    ms, p = _open(multi), _open(pan)
    why = None
    if p.count != 1:
        why = "Pankromatik görüntü tek bantlı olmalı."
    elif ms.count < 2:
        why = "Renkli görüntü en az iki bantlı olmalı."
    elif ms.crs is None or p.crs is None:
        why = "İki görüntünün de koordinat sistemi tanımlı olmalı."
    elif ms.crs == p.crs and p.transform.a >= ms.transform.a:
        why = "Pankromatik görüntü renkli görüntüden daha ayrıntılı olmalı."
    if why:
        ms.close()
        p.close()
        raise PaftaError(why)
    return ms, p


def sharpen(multi, pan, path, method=SHARPEN[0]):
    """Renkli görüntüye pankromatik görüntünün ayrıntısını ekler: sonuç = renkli + g·(pan - sentetik pan)."""
    path = _target(path, multi, pan)
    ms, p = _pair(multi, pan)
    with ms, p:
        dtype, n = ms.dtypes[0], ms.count
        ratio = ms.transform.a / p.transform.a if ms.crs == p.crs else 4.0
        # katsayılar renkli görüntünün hücresinde, pan ortalanarak bulunur
        k = max(1.0, np.sqrt(ms.width * ms.height / 1.5e6))
        w, h = max(1, round(ms.width / k)), max(1, round(ms.height / k))
        t = ms.transform @ Affine.scale(ms.width / w, ms.height / h)
        with WarpedVRT(ms, transform=t, width=w, height=h, resampling=Resampling.average, add_alpha=ms.nodata is None) as a, \
                WarpedVRT(p, crs=ms.crs, transform=t, width=w, height=h, resampling=Resampling.average, add_alpha=p.nodata is None) as b:
            x, y = a.read(range(1, n + 1)).astype("float64"), b.read(1).astype("float64")
            ok = (a.dataset_mask() > 0) & (b.dataset_mask() > 0) & np.isfinite(x).all(0) & np.isfinite(y)
        if ok.sum() < 20:
            raise PaftaError("Renkli ve pankromatik görüntü örtüşmüyor.")
        x, y = x[:, ok].T, y[ok]
        mean, pm, ps = x.mean(0), y.mean(), max(y.std(), 1e-9)
        cov = np.cov(x.T)
        weight = np.full(n, 1 / n)
        if method == SHARPEN[0]:
            weight = np.linalg.lstsq(x - mean, y - pm, rcond=None)[0]
        elif method == SHARPEN[3]:
            val, vec = np.linalg.eigh(cov)
            weight = vec[:, -1] * np.sign(vec[:, -1].sum() or 1)
        synth = (x - mean) @ weight
        spread = max(synth.std(), 1e-9)
        if method in (SHARPEN[0], SHARPEN[1]):
            gain = cov @ weight / spread**2
        elif method == SHARPEN[3]:
            gain = weight
        elif method == SHARPEN[5]:
            gain = np.array([np.cov(x[:, i], y)[0, 1] for i in range(n)]) / ps**2
        else:
            gain = np.ones(n)
        base = mean @ weight
        pad = int(np.ceil(ratio * 3)) if method == SHARPEN[5] else 0
        limits = (np.iinfo(dtype).min, np.iinfo(dtype).max) if "int" in dtype else None
        with _masked(), WarpedVRT(ms, crs=p.crs, transform=p.transform, width=p.width, height=p.height, resampling=Resampling.cubic, add_alpha=ms.nodata is None) as v, \
                rasterio.open(path, "w", **_profile(p.width, p.height, p.transform, _crs(p), dtype, ms.nodata, n)) as dst:
            for out, read, cut in _windows(p.width, p.height, pad):
                data = v.read(range(1, n + 1), window=out).astype("float64")
                fine = p.read(1, window=read, masked=True).astype("float64")
                good = (v.dataset_mask(window=out) > 0) & ~np.ma.getmaskarray(fine)[cut]
                f = fine.filled(pm)
                if method == SHARPEN[5]:
                    detail = (f - ndimage.gaussian_filter(f, ratio * .6, mode="nearest", truncate=4))[cut]
                    res = data + gain[:, None, None] * detail
                else:
                    f = f[cut]
                    i = np.tensordot(weight, data, 1) - base
                    if method == SHARPEN[2]:
                        i = i + base
                        want = (f - pm) / ps * spread + base
                        res = data * np.divide(want, i, out=np.ones_like(i), where=i > 1e-9)
                    else:
                        want = f - pm if method == SHARPEN[0] else (f - pm) / ps * spread
                        res = data + gain[:, None, None] * (want - i)
                if limits:
                    res = np.clip(np.round(res), *limits)
                    if ms.nodata is not None:          # gerçek değer boş değere eşitlenmesin
                        res = np.where(res == ms.nodata, ms.nodata + (1 if ms.nodata < limits[1] else -1), res)
                dst.write(np.where(good, res, 0 if ms.nodata is None else ms.nodata).astype(dtype), window=out)
                if ms.nodata is None:
                    dst.write_mask(good, window=out)
            for i, d in enumerate(ms.descriptions, 1):
                if d:
                    dst.set_band_description(i, d)
    return _finish(path)


def sharpen_quality(multi, sharp):
    """Keskinleştirilmiş görüntüyü eski hücresine indirip aslıyla karşılaştırır: renk ne kadar korunmuş?"""
    import geopandas as gpd
    with _open(multi) as ms, _open(sharp) as s:
        if ms.count != s.count:
            raise PaftaError("İki görüntünün bant sayısı aynı olmalı.")
        if s.transform.a >= ms.transform.a and ms.crs == s.crs:
            raise PaftaError("Önce renkli (eski), sonra keskinleştirilmiş görüntüyü seç.")
        n, ratio = ms.count, s.transform.a / ms.transform.a
        sums = np.zeros((n, 6))
        angle, count = 0.0, 0
        with WarpedVRT(s, crs=ms.crs, transform=ms.transform, width=ms.width, height=ms.height, resampling=Resampling.average, add_alpha=s.nodata is None) as v:
            for out, _, _ in _windows(ms.width, ms.height):
                a, oa = _image(ms, out)
                b = v.read(range(1, n + 1), window=out).astype("float64")
                ok = oa & (v.dataset_mask(window=out) > 0)
                x, y = a[:, ok].astype("float64"), b[:, ok]
                sums += np.stack([x.sum(1), y.sum(1), (x * x).sum(1), (y * y).sum(1), (x * y).sum(1), ((x - y)**2).sum(1)], 1)
                length = np.sqrt((x * x).sum(0) * (y * y).sum(0))
                use = length > 0
                angle += np.degrees(np.arccos(np.clip((x * y).sum(0)[use] / length[use], -1, 1))).sum()
                count += int(use.sum())
        if not count:
            raise PaftaError("Görüntüler örtüşmüyor.")
        m = sums / count
        rmse = np.sqrt(m[:, 5])
        corr = (m[:, 4] - m[:, 0] * m[:, 1]) / np.sqrt(np.maximum((m[:, 2] - m[:, 0]**2) * (m[:, 3] - m[:, 1]**2), 1e-30))
        ergas = 100 * ratio * np.sqrt(np.mean((rmse / np.maximum(np.abs(m[:, 0]), 1e-12))**2))
        names = [d or f"Bant {i}" for i, d in enumerate(ms.descriptions, 1)]
    rows = {"bant": [*names, "Bütün görüntü"], "ortalama_fark": [*np.round(m[:, 1] - m[:, 0], 5), np.nan], "RMSE": [*np.round(rmse, 5), np.nan],
            "korelasyon": [*np.round(corr, 4), round(float(corr.mean()), 4)], "ERGAS": [np.nan] * n + [round(float(ergas), 3)], "renk_açısı_derece": [np.nan] * n + [round(angle / count, 3)]}
    return gpd.GeoDataFrame(rows, geometry=[None] * (n + 1))
