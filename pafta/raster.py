"""Raster ve arazi analizi.

Komşuluk ve hücre işlemleri parça parça yürür; büyük rasterler belleğe sığmak zorunda değildir.
Hidroloji, maliyet ve uzaklık bütün yüzeyi birlikte gerektirir, bu yüzden hücre sayısı sınırlıdır.
"""
import ast
import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from pyproj import CRS, Geod
from rasterio import features
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import calculate_default_transform, reproject
from rasterio.windows import Window
from scipy import ndimage, sparse
from scipy.sparse import csgraph

from .core import Layer, PaftaError, open_raster

NODATA = -9999.0
BLOCK = 2048
MAX_CELLS = 40_000_000


# --- okuma ve yazma --------------------------------------------------------------
def _open(layer):
    if layer.online or not layer.raster:
        raise PaftaError("Bu araç bilgisayardaki bir raster katman ister.")
    src = rasterio.open(layer.raster)
    t = src.transform
    if t.b or t.d or t.a <= 0 or t.e >= 0:
        src.close()
        raise PaftaError(f"{layer.name} döndürülmüş ya da konumsuz. Önce “Raster dönüştür” ile düzenle.")
    return src


def _read(src, band=1, window=None):
    return src.read(band, window=window, masked=True, boundless=False).astype("float64").filled(np.nan)


def _whole(layer, band=1):
    with _open(layer) as src:
        _limit(src.width, src.height)
        return _read(src, band), src.transform, CRS.from_user_input(src.crs) if src.crs else None


def _limit(width, height):
    if width * height > MAX_CELLS:
        raise PaftaError(f"Bu araç en çok {MAX_CELLS // 10**6} milyon hücreyle çalışır; istenen {width * height / 1e6:.0f} milyon. "
                         "Rasteri kes ya da hücre boyutunu büyüt.")


def _profile(width, height, transform, crs, dtype="float32", nodata=NODATA, count=1):
    return {"driver": "GTiff", "width": width, "height": height, "count": count, "dtype": dtype, "nodata": nodata,
            "transform": transform, "crs": crs.to_wkt() if crs is not None else None, "tiled": True, "blockxsize": 256,
            "blockysize": 256, "compress": "deflate", "predictor": 2 if "int" in dtype else 3, "BIGTIFF": "IF_SAFER",
            # dördüncü bant (çoğu zaman kızılötesi) saydamlık sanılmasın
            **({"photometric": "MINISBLACK", "alpha": "NO"} if count > 3 else {})}


def _masked():
    """Saydamlık maskesi .tif içinde kalsın, ayrı .msk dosyası oluşmasın."""
    return rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True)


def _target(path, *sources):
    path = Path(path)
    if path.suffix.lower() not in (".tif", ".tiff"):
        raise PaftaError("Çıktı dosyasının uzantısı .tif olmalı.")
    for s in sources:
        if s is not None and s.raster and Path(s.raster).resolve() == path.resolve():
            raise PaftaError("Çıktı, girdi rasterinin üzerine yazılamaz. Başka bir ad seç.")
    return str(path)


def _pack(arr, dtype, nodata):
    return np.where(np.isfinite(arr), arr, nodata).astype(dtype)


def _finish(path):
    with _masked(), rasterio.open(path, "r+") as dst:
        levels = [2**i for i in range(1, 8) if min(dst.width, dst.height) / 2**i >= 128]
        if levels:
            dst.build_overviews(levels, Resampling.nearest if "int" in dst.dtypes[0] else Resampling.average)
    layer = open_raster(path)
    return layer


def _write(path, arr, transform, crs, dtype="float32", nodata=NODATA):
    with rasterio.open(path, "w", **_profile(arr.shape[1], arr.shape[0], transform, crs, dtype, nodata)) as dst:
        dst.write(_pack(arr, dtype, nodata), 1)
    return _finish(path)


def _windows(width, height, pad=0):
    """(yazılacak pencere, komşularıyla okunacak pencere, okunan içinde yazılacak dilim)"""
    for y in range(0, height, BLOCK):
        for x in range(0, width, BLOCK):
            w, h = min(BLOCK, width - x), min(BLOCK, height - y)
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(width, x + w + pad), min(height, y + h + pad)
            yield Window(x, y, w, h), Window(x0, y0, x1 - x0, y1 - y0), (slice(y - y0, y - y0 + h), slice(x - x0, x - x0 + w))


def _by_block(layer, path, fn, pad=0, dtype="float32", nodata=NODATA):
    """`fn(dizi, okunan pencere, kaynak)` işlevini parça parça uygular."""
    path = _target(path, layer)
    with _open(layer) as src:
        crs = CRS.from_user_input(src.crs) if src.crs else None
        with rasterio.open(path, "w", **_profile(src.width, src.height, src.transform, crs, dtype, nodata)) as dst:
            for out, read, cut in _windows(src.width, src.height, pad):
                dst.write(_pack(fn(_read(src, window=read), read, src)[cut], dtype, nodata), 1, window=out)
    return _finish(path)


# --- raster hesaplama ---------------------------------------------------------------
_FUNCS = {"abs": np.abs, "sqrt": np.sqrt, "exp": np.exp, "ln": np.log, "log10": np.log10, "sin": np.sin, "cos": np.cos,
          "tan": np.tan, "atan": np.arctan, "round": np.round, "floor": np.floor, "ceil": np.ceil,
          "min": np.fmin, "max": np.fmax, "if": lambda c, a, b: np.where(np.isnan(c), np.nan, np.where(c != 0, a, b)),
          "isnull": lambda a: np.isnan(a).astype(float), "nvl": lambda a, b: np.where(np.isnan(a), b, a)}
_ARITY = {"min": 2, "max": 2, "if": 3, "nvl": 2}
_OPS = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide, ast.Pow: np.power,
        ast.Mod: np.mod, ast.FloorDiv: np.floor_divide}
_CMP = {ast.Lt: np.less, ast.LtE: np.less_equal, ast.Gt: np.greater, ast.GtE: np.greater_equal, ast.Eq: np.equal,
        ast.NotEq: np.not_equal}


def _parse(text, layers):
    """[Katman] ve [Katman@2] başvurularını ayırır, ifadenin yalnızca izin verilen öğeleri içerdiğini denetler."""
    refs = {}

    def swap(m):
        name, _, band = m[1].rpartition("@") if re.search(r"@\d+$", m[1]) else (m[1], "", "1")
        layer = next((l for l in layers if l.name == name and l.raster and not l.online), None)
        if layer is None:
            raise PaftaError(f"“{name}” adında bir raster katman yok.")
        key = f"_r{len(refs)}"
        refs[key] = (layer, int(band))
        return key
    code = re.sub(r"\bif\s*\(", "_if(", re.sub(r"\[([^\]]+)\]", swap, text.strip()))
    if not refs:
        raise PaftaError("İfadede en az bir raster olmalı. Örnek: [Yükseklik] * 2")
    try:
        tree = ast.parse(code, mode="eval").body
    except SyntaxError as exc:
        raise PaftaError(f"İfade anlaşılamadı: {text}") from exc

    def ok(n):
        if isinstance(n, ast.Constant):
            good = isinstance(n.value, (int, float)) and not isinstance(n.value, bool)
        elif isinstance(n, ast.Name):
            good = n.id in refs
        elif isinstance(n, ast.BinOp):
            good = type(n.op) in _OPS or isinstance(n.op, (ast.BitAnd, ast.BitOr))
        elif isinstance(n, ast.UnaryOp):
            good = isinstance(n.op, (ast.USub, ast.UAdd, ast.Not, ast.Invert))
        elif isinstance(n, ast.BoolOp):
            good = True
        elif isinstance(n, ast.Compare):
            good = len(n.ops) == 1 and type(n.ops[0]) in _CMP
        elif isinstance(n, ast.Call):
            name = n.func.id.removeprefix("_") if isinstance(n.func, ast.Name) else ""
            good = name in _FUNCS and not n.keywords and len(n.args) == _ARITY.get(name, 1)
            if good:
                return all(ok(a) for a in n.args)
        else:
            good = False
        if not good:
            raise PaftaError("İfadede desteklenmeyen bir öğe var. İşlevler: " + ", ".join(sorted(_FUNCS)))
        return all(ok(c) for c in ast.iter_child_nodes(n) if isinstance(c, ast.expr))
    ok(tree)
    return tree, refs


def _truth(a, b, op):
    out = op(np.asarray(a) != 0, np.asarray(b) != 0).astype(float)
    return np.where(np.isnan(a) | np.isnan(b), np.nan, out)


def _eval(n, data):
    if isinstance(n, ast.Constant):
        return float(n.value)
    if isinstance(n, ast.Name):
        return data[n.id]
    if isinstance(n, ast.BinOp):
        a, b = _eval(n.left, data), _eval(n.right, data)
        if isinstance(n.op, (ast.BitAnd, ast.BitOr)):
            return _truth(a, b, np.logical_and if isinstance(n.op, ast.BitAnd) else np.logical_or)
        return _OPS[type(n.op)](a, b)
    if isinstance(n, ast.UnaryOp):
        a = _eval(n.operand, data)
        if isinstance(n.op, (ast.Not, ast.Invert)):
            return np.where(np.isnan(a), np.nan, (np.asarray(a) == 0).astype(float))
        return -a if isinstance(n.op, ast.USub) else a
    if isinstance(n, ast.BoolOp):
        out = _eval(n.values[0], data)
        for v in n.values[1:]:
            out = _truth(out, _eval(v, data), np.logical_and if isinstance(n.op, ast.And) else np.logical_or)
        return out
    if isinstance(n, ast.Compare):
        a, b = _eval(n.left, data), _eval(n.comparators[0], data)
        return np.where(np.isnan(a) | np.isnan(b), np.nan, _CMP[type(n.ops[0])](a, b).astype(float))
    return _FUNCS[n.func.id.removeprefix("_")](*(_eval(a, data) for a in n.args))


def calculate(text, layers, path):
    """Raster hesaplama. Farklı ızgaralar ilk rasterin ızgarasına bilineer örneklenir."""
    tree, refs = _parse(text, layers)
    path = _target(path, *(l for l, _ in refs.values()))
    from rasterio.vrt import WarpedVRT
    opened, views = [], {}
    try:
        base = _open(next(iter(refs.values()))[0])
        opened.append(base)
        for key, (layer, band) in refs.items():
            src = _open(layer)
            opened.append(src)
            if band < 1 or band > src.count:
                raise PaftaError(f"{layer.name} rasterinde {band}. bant yok ({src.count} bant var).")
            same = (src.width, src.height) == (base.width, base.height) and src.transform.almost_equals(base.transform, 1e-9) \
                and src.crs == base.crs
            if not same:
                if (src.crs is None) != (base.crs is None):
                    raise PaftaError(f"{layer.name} rasterinin koordinat sistemi tanımsız.")
                src = WarpedVRT(src, crs=base.crs, transform=base.transform, width=base.width, height=base.height,
                                resampling=Resampling.bilinear, dtype="float64", nodata=np.nan,
                                src_nodata=src.nodata, add_alpha=False)
                opened.append(src)
            views[key] = (src, band)
        crs = CRS.from_user_input(base.crs) if base.crs else None
        with rasterio.open(path, "w", **_profile(base.width, base.height, base.transform, crs)) as dst, \
                np.errstate(all="ignore"):
            for out, _, _ in _windows(base.width, base.height):
                data = {k: _read(s, b, out) for k, (s, b) in views.items()}
                result = np.broadcast_to(np.asarray(_eval(tree, data), float), (int(out.height), int(out.width)))
                dst.write(_pack(result, "float32", NODATA), 1, window=out)
    finally:
        for s in reversed(opened):
            s.close()
    return _finish(path)


# --- arazi -----------------------------------------------------------------------------
def _cell_metres(src, window):
    """Satır başına hücre genişliği ve yüksekliği (m). Coğrafi koordinatta enleme göre değişir."""
    t = src.transform
    rows = np.arange(window.row_off, window.row_off + window.height)
    crs = CRS.from_user_input(src.crs) if src.crs else None
    if crs is None or not crs.is_geographic:
        f = crs.axis_info[0].unit_conversion_factor if crs is not None and crs.axis_info else 1.0
        return np.full(len(rows), t.a * f), np.full(len(rows), -t.e * f)
    lat = np.clip(t.f + (rows + 0.5) * t.e, -89.9, 89.9)
    geod = crs.get_geod() or Geod(ellps="WGS84")
    zero = np.zeros(len(rows))
    dx = geod.inv(zero, lat, zero + t.a, lat)[2]
    dy = geod.inv(zero, np.clip(lat + t.e / 2, -90, 90), zero, np.clip(lat - t.e / 2, -90, 90))[2]
    return dx, dy


def _gradient(z, dx, dy):
    """Horn yöntemi: 3x3 komşuluktan doğu ve kuzey yönünde eğim. Eksik komşu, merkez değerle doldurulur."""
    pad = np.pad(z, 1, constant_values=np.nan)
    n = {}
    for i, j in ((0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (-1, 1), (1, -1), (1, 1)):
        v = pad[1 + i:pad.shape[0] - 1 + i, 1 + j:pad.shape[1] - 1 + j]
        opposite = pad[1 - i:pad.shape[0] - 1 - i, 1 - j:pad.shape[1] - 1 - j]
        # kenarda karşı komşudan, köşede yan komşulardan uzat: düz yamaçta sonuç kenarda da doğru kalır
        last = n[i, 0] + n[0, j] - z if i and j else z
        n[i, j] = np.where(np.isnan(v), np.where(np.isnan(opposite), last, 2 * z - opposite), v)
    east = ((n[-1, 1] + 2 * n[0, 1] + n[1, 1]) - (n[-1, -1] + 2 * n[0, -1] + n[1, -1])) / (8 * dx[:, None])
    north = ((n[-1, -1] + 2 * n[-1, 0] + n[-1, 1]) - (n[1, -1] + 2 * n[1, 0] + n[1, 1])) / (8 * dy[:, None])
    return east, north


def slope(layer, path, unit="derece", z=1.0):
    def fn(a, w, src):
        e, n = _gradient(a * z, *_cell_metres(src, w))
        g = np.hypot(e, n)
        return np.degrees(np.arctan(g)) if unit == "derece" else g * 100
    return _by_block(layer, path, fn, 1)


def aspect(layer, path):
    """Yamacın baktığı yön: kuzey 0, doğu 90. Düz hücreler -1."""
    def fn(a, w, src):
        e, n = _gradient(a, *_cell_metres(src, w))
        out = np.degrees(np.arctan2(-e, -n)) % 360
        return np.where(np.isnan(a), np.nan, np.where(np.hypot(e, n) < 1e-12, -1, out))
    return _by_block(layer, path, fn, 1)


def hillshade(layer, path, azimuth=315.0, altitude=45.0, z=1.0, multi=False):
    def fn(a, w, src):
        e, n = _gradient(a * z, *_cell_metres(src, w))
        alt = np.radians(altitude)
        angles = [(225, .25), (270, .25), (315, .25), (360, .25)] if multi else [(azimuth, 1.0)]
        total = 0
        for az, weight in angles:
            az = np.radians(az)
            lit = (np.sin(alt) - np.cos(alt) * (e * np.sin(az) + n * np.cos(az))) / np.sqrt(1 + e**2 + n**2)
            total = total + weight * np.clip(lit, 0, 1)
        return 1 + total * 254
    return _by_block(layer, path, fn, 1, "uint8", 0)


def curvature(layer, path):
    """Yüzey eğriliği (1/100 z birimi). Artı değer dışbükey, eksi değer içbükey."""
    def fn(a, w, src):
        dx, dy = _cell_metres(src, w)
        p = np.pad(a, 1, mode="edge")
        p = np.where(np.isnan(p), np.pad(np.where(np.isnan(a), 0, a), 1, mode="edge"), p)
        d = (p[1:-1, :-2] + p[1:-1, 2:] - 2 * a) / dx[:, None]**2 + (p[:-2, 1:-1] + p[2:, 1:-1] - 2 * a) / dy[:, None]**2
        return -100 * d
    return _by_block(layer, path, fn, 1)


def contours(layer, interval, base=0.0, smooth=0.0):
    """Eşyükselti eğrileri. `smooth` hücre cinsinden yumuşatma yarıçapıdır."""
    import contourpy
    if interval <= 0:
        raise PaftaError("Eşyükselti aralığı sıfırdan büyük olmalı.")
    z, t, crs = _whole(layer)
    if not np.isfinite(z).any():
        raise PaftaError("Rasterde değer yok.")
    if smooth > 0:
        z = _blur(z, smooth)
    lo, hi = np.nanmin(z), np.nanmax(z)
    levels = base + np.arange(np.ceil((lo - base) / interval), np.floor((hi - base) / interval) + 1) * interval
    if len(levels) > 2000:
        raise PaftaError(f"Bu aralıkla {len(levels)} düzey oluşuyor. Aralığı büyüt.")
    x = t.c + (np.arange(z.shape[1]) + 0.5) * t.a
    y = t.f + (np.arange(z.shape[0]) + 0.5) * t.e
    gen = contourpy.contour_generator(x, y, np.ma.masked_invalid(z), name="serial", corner_mask=True)
    geoms, values = [], []
    for v in levels:
        for line in gen.lines(float(v)):
            if len(line) > 1 and not (line == line[0]).all():
                geoms.append(shapely.LineString(line))
                values.append(float(round(v, 9)))
    if not geoms:
        raise PaftaError("Bu aralıkta eğri oluşmadı. Daha küçük bir aralık dene.")
    major = [bool(abs(round((v - base) / interval)) % 5 == 0) for v in values]
    return gpd.GeoDataFrame({"yükseklik": values, "ana_eğri": major}, geometry=geoms, crs=crs)


def _blur(z, sigma):
    ok = np.isfinite(z)
    total = ndimage.gaussian_filter(np.where(ok, z, 0), sigma)
    weight = ndimage.gaussian_filter(ok.astype(float), sigma)
    with np.errstate(all="ignore"):
        return np.where(ok, total / weight, np.nan)


# --- komşuluk, sınıflama, bölge -------------------------------------------------------------
def focal(layer, path, stat="ortalama", radius=1, circle=False):
    """Hareketli pencere istatistiği; eksik hücreler hesaba katılmaz."""
    r = int(radius)
    if not 1 <= r <= 100:
        raise PaftaError("Yarıçap 1 ile 100 hücre arasında olmalı.")
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    shape = xx**2 + yy**2 <= r * r if circle else np.ones((2 * r + 1, 2 * r + 1), bool)

    def fn(a, _w, _s):
        ok = np.isfinite(a)
        if stat in ("en büyük", "en küçük", "aralık"):
            hi = ndimage.maximum_filter(np.where(ok, a, -np.inf), footprint=shape, mode="constant", cval=-np.inf)
            lo = ndimage.minimum_filter(np.where(ok, a, np.inf), footprint=shape, mode="constant", cval=np.inf)
            return {"en büyük": hi, "en küçük": lo, "aralık": hi - lo}[stat]
        if stat == "ortanca":
            return _median(a, ok, shape)
        shift = np.nanmean(a) if ok.any() else 0.0  # büyük değerlerde yuvarlama hatasını azaltır
        v = np.where(ok, a - shift, 0)

        def add(m):
            if circle:
                return ndimage.convolve(m, shape.astype(float), mode="constant")
            return ndimage.uniform_filter(m, 2 * r + 1, mode="constant") * shape.size
        n = np.round(add(ok.astype(float)))
        with np.errstate(all="ignore"):
            s = add(v)
            if stat == "toplam":
                return np.where(n > 0, s + n * shift, np.nan)
            mean = np.where(n > 0, s / n, np.nan)
            return mean + shift if stat == "ortalama" else np.sqrt(np.maximum(add(v * v) / n - mean**2, 0))
    return _by_block(layer, path, fn, r)


def _median(a, ok, shape):
    """Penceresi tam dolu hücreler hızlı süzgeçle, boş hücreye ya da kenara değenler tek tek hesaplanır."""
    r = shape.shape[0] // 2
    out = ndimage.median_filter(np.where(ok, a, 0), footprint=shape)
    around = np.round(ndimage.convolve(ok.astype("int32"), shape.astype("int32"), mode="constant"))
    out[around == 0] = np.nan
    rows, cols = np.nonzero((around > 0) & (around < shape.sum()))
    if len(rows):
        pad = np.pad(np.where(ok, a, np.nan), r, constant_values=np.nan)
        dy, dx = np.nonzero(shape)
        step = max(1, 4_000_000 // len(dy))
        for i in range(0, len(rows), step):
            y, x = rows[i:i + step, None], cols[i:i + step, None]
            out[y[:, 0], x[:, 0]] = np.nanmedian(pad[y + dy, x + dx], axis=1)
    return out


FOCAL = ("ortalama", "en büyük", "en küçük", "aralık", "toplam", "standart sapma", "ortanca")


def reclassify(layer, path, text):
    """Her satır `alt - üst = yeni` ya da `değer = yeni`. Alt dahil, üst hariç; son aralıkta üst de dahildir."""
    rules = []
    num = r"\s*(-?[\d.,]+|\*)\s*"
    to = lambda s, star: star if s == "*" else float(s.replace(",", "."))
    for line in filter(None, map(str.strip, text.splitlines())):
        m = re.fullmatch(rf"{num}(?:(?:-|–|\.\.){num})?=\s*(-?[\d.,]+|yok)\s*", line)
        if not m:
            raise PaftaError(f"Satır anlaşılamadı: {line}. Örnek: 0 - 10 = 1")
        new = np.nan if m[3] == "yok" else to(m[3], 0)
        rules.append((to(m[1], -np.inf), to(m[2], np.inf), new) if m[2] else (to(m[1], 0), None, new))
    if not rules:
        raise PaftaError("En az bir kural yaz.")
    top = max((r[1] for r in rules if r[1] is not None), default=None)

    def fn(a, _w, _s):
        out = np.full(a.shape, np.nan)
        for lo, hi, new in reversed(rules):
            out[a == lo if hi is None else (a >= lo) & ((a < hi) | ((a == hi) & (hi == top)))] = new
        return out
    return _by_block(layer, path, fn)


def zonal(layer, zones, prefix="r"):
    """Her alan için sayı, ortalama, en küçük, en büyük, toplam, standart sapma. Hücre merkezi esastır;
    hücreden küçük alanlar üzerine düştükleri hücrenin değerini alır."""
    gdf = zones.subset().copy()
    with _open(layer) as src:
        crs = CRS.from_user_input(src.crs) if src.crs else None
        if (crs is None) != (gdf.crs is None):
            raise PaftaError("Katmanlardan birinin koordinat sistemi tanımsız. Önce onu tanımla.")
        geoms = (gdf.geometry.to_crs(crs) if crs is not None else gdf.geometry).to_numpy(object)
        rows, t = [], src.transform
        whole = Window(0, 0, src.width, src.height)
        for g in geoms:
            row = {k: np.nan for k in ("ort", "enk", "enb", "top", "ss")} | {"say": 0}
            rows.append(row)
            if g is None or g.is_empty:
                continue
            x0, y0, x1, y1 = g.bounds
            c0, c1 = np.floor((x0 - t.c) / t.a), np.floor((x1 - t.c) / t.a) + 1
            r0, r1 = np.floor((y1 - t.f) / t.e), np.floor((y0 - t.f) / t.e) + 1
            c0, r0, c1, r1 = max(c0, 0), max(r0, 0), min(c1, src.width), min(r1, src.height)
            if c1 <= c0 or r1 <= r0:
                continue
            n, mean, m2, lo, hi = 0, 0.0, 0.0, np.inf, -np.inf
            for top in range(int(r0), int(r1), BLOCK):
                w = Window(int(c0), top, int(c1 - c0), min(BLOCK, int(r1) - top)).intersection(whole)
                a = _read(src, window=w)
                inside = features.geometry_mask([g], a.shape, src.window_transform(w), invert=True, all_touched=False)
                if not inside.any() and (c1 - c0) * (r1 - r0) <= 9:
                    inside = features.geometry_mask([g.representative_point()], a.shape, src.window_transform(w), invert=True)
                v = a[inside & np.isfinite(a)]
                if len(v):  # parçaların ortalama ve sapmasını birleştir (Welford)
                    k, mk = len(v), v.mean()
                    d = mk - mean
                    m2 += ((v - mk)**2).sum() + d * d * n * k / (n + k)
                    mean += d * k / (n + k)
                    n, lo, hi = n + k, min(lo, v.min()), max(hi, v.max())
            if n:
                row.update(say=n, ort=mean, enk=lo, enb=hi, top=mean * n, ss=np.sqrt(m2 / n))
    for k in ("say", "ort", "enk", "enb", "top", "ss"):
        gdf[f"{prefix}_{k}"] = pd.array([r[k] for r in rows], "Int64") if k == "say" else [r[k] for r in rows]
    return gdf.reset_index(drop=True)


def sample(layer, points):
    """Noktalara raster değerlerini ekler."""
    gdf = points.subset().copy()
    with _open(layer) as src:
        crs = CRS.from_user_input(src.crs) if src.crs else None
        geo = gdf.geometry.to_crs(crs) if crs is not None and gdf.crs is not None else gdf.geometry
        for b in range(1, src.count + 1):
            ok = [g is not None and not g.is_empty for g in geo]
            xy = [(g.representative_point().x, g.representative_point().y) for g, o in zip(geo, ok) if o]
            values = np.full(len(geo), np.nan)
            values[ok] = [np.nan if v.mask.any() else float(v[0]) for v in src.sample(xy, indexes=b, masked=True)]
            gdf["değer" if src.count == 1 else f"bant_{b}"] = values
    return gdf.reset_index(drop=True)


# --- dönüştürme --------------------------------------------------------------------------------
def polygonize(layer, merge=True):
    a, t, crs = _whole(layer)
    ok = np.isfinite(a)
    values, codes = np.unique(a[ok], return_inverse=True)
    if len(values) > 5000:
        raise PaftaError(f"Rasterde {len(values)} farklı değer var. Önce “Yeniden sınıfla” ile azalt.")
    grid = np.zeros(a.shape, "int32")
    grid[ok] = codes + 1
    parts = [(shapely.geometry.shape(g), int(v)) for g, v in features.shapes(grid, mask=ok, transform=t)]
    out = gpd.GeoDataFrame({"değer": [float(values[v - 1]) for _, v in parts]}, geometry=[g for g, _ in parts], crs=crs)
    return out.dissolve("değer", as_index=False)[["değer", "geometry"]] if merge else out


def _grid(bounds, cell):
    if cell <= 0:
        raise PaftaError("Hücre boyutu sıfırdan büyük olmalı.")
    x0, y0, x1, y1 = bounds
    w, h = max(1, int(np.ceil((x1 - x0) / cell - 1e-9))), max(1, int(np.ceil((y1 - y0) / cell - 1e-9)))
    _limit(w, h)
    return from_origin(x0, y1, cell, cell), w, h


def _values(layer, field):
    gdf = layer.subset()
    v = pd.to_numeric(gdf[field], errors="coerce").to_numpy("float64", na_value=np.nan)
    ok = np.isfinite(v) & gdf.geometry.notna().to_numpy() & ~gdf.geometry.is_empty.to_numpy()
    if not ok.any():
        raise PaftaError(f"“{field}” alanında sayı yok.")
    return gdf[ok], v[ok]


def rasterize(layer, path, field, cell):
    gdf, v = _values(layer, field)
    t, w, h = _grid(gdf.total_bounds, cell)
    arr = features.rasterize(zip(gdf.geometry, v), (h, w), fill=np.nan, transform=t, dtype="float64")
    return _write(_target(path), arr, t, gdf.crs)


def clip(layer, path, mask):
    """Rasteri alan katmanının sınırına göre keser; bantlar ve veri türü korunur."""
    path = _target(path, layer)
    with _open(layer) as src:
        geo = mask.subset().geometry.dropna()
        if src.crs and geo.crs is not None:
            geo = geo.to_crs(CRS.from_user_input(src.crs))
        t, (x0, y0, x1, y1) = src.transform, geo.total_bounds
        c0, r0 = max(0, int(np.floor((x0 - t.c) / t.a + 1e-9))), max(0, int(np.floor((y1 - t.f) / t.e + 1e-9)))
        c1, r1 = min(src.width, int(np.ceil((x1 - t.c) / t.a - 1e-9))), min(src.height, int(np.ceil((y0 - t.f) / t.e - 1e-9)))
        if c1 <= c0 or r1 <= r0:
            raise PaftaError("Raster ile sınır örtüşmüyor.")
        area = Window(c0, r0, c1 - c0, r1 - r0)
        dtype, nodata = src.dtypes[0], src.nodata  # boş değeri olmayan görüntüde sınır dışı maskeyle saydam olur
        profile = _profile(c1 - c0, r1 - r0, src.window_transform(area),
                           CRS.from_user_input(src.crs) if src.crs else None, dtype, nodata, src.count)
        with _masked(), rasterio.open(path, "w", **profile) as dst:
            dst.colorinterp = src.colorinterp
            for out, _, _ in _windows(c1 - c0, r1 - r0):
                w = Window(out.col_off + c0, out.row_off + r0, out.width, out.height)
                data = src.read(window=w, masked=True)
                outside = features.geometry_mask(geo, data.shape[1:], src.window_transform(w))
                gone = np.ma.getmaskarray(data) | outside
                dst.write(np.where(gone, 0 if nodata is None else nodata, data.data).astype(dtype), window=out)
                if nodata is None:
                    dst.write_mask(~gone.any(axis=0), window=out)
    return _finish(path)


METHODS = {"en yakın (sınıflı veri)": Resampling.nearest, "bilineer (yükseklik)": Resampling.bilinear,
           "kübik (görüntü)": Resampling.cubic, "ortalama (küçültme)": Resampling.average}


def warp(layer, path, crs=None, cell=0.0, method="bilineer (yükseklik)"):
    """Koordinat sistemini ve hücre boyutunu değiştirir."""
    path = _target(path, layer)
    if layer.online or not layer.raster:
        raise PaftaError("Bu araç bilgisayardaki bir raster katman ister.")
    with rasterio.open(layer.raster) as src:
        if src.crs is None:
            raise PaftaError("Rasterin koordinat sistemi tanımsız.")
        dst_crs = rasterio.crs.CRS.from_wkt(crs.to_wkt()) if crs is not None else src.crs
        t, w, h = calculate_default_transform(src.crs, dst_crs, src.width, src.height, *src.bounds,
                                              resolution=cell if cell > 0 else None)
        nodata = src.nodata if src.nodata is not None or "int" in src.dtypes[0] else NODATA
        with _masked(), rasterio.open(path, "w", **_profile(w, h, t, CRS.from_user_input(dst_crs), src.dtypes[0], nodata, src.count)) as dst:
            for b in range(1, src.count + 1):
                reproject(rasterio.band(src, b), rasterio.band(dst, b), src_nodata=src.nodata, dst_nodata=nodata,
                          resampling=METHODS[method], num_threads=2)
            dst.colorinterp = src.colorinterp
            if nodata is None:  # siyah pikseller boş sayılmasın diye sınır ayrı maskede tutulur
                with rasterio.MemoryFile() as mem, mem.open(driver="GTiff", width=w, height=h, count=1, dtype="uint8",
                                                            transform=t, crs=dst_crs, compress="deflate") as shape:
                    with rasterio.MemoryFile() as mem2, mem2.open(driver="GTiff", width=src.width, height=src.height, count=1,
                                                                  dtype="uint8", transform=src.transform, crs=src.crs,
                                                                  compress="deflate") as inside:
                        for out, _, _ in _windows(src.width, src.height):
                            inside.write((src.dataset_mask(window=out) > 0).astype("uint8"), 1, window=out)
                        reproject(rasterio.band(inside, 1), rasterio.band(shape, 1), resampling=Resampling.nearest)
                    for out, _, _ in _windows(w, h):
                        dst.write_mask(shape.read(1, window=out) > 0, window=out)
    return _finish(path)


# --- enterpolasyon ve yoğunluk ---------------------------------------------------------------------
INTERPOLATION = ("IDW", "TIN (doğrusal)", "Spline (ince levha)", "En yakın komşu")


def interpolate(layer, path, field, cell, method="IDW", power=2.0, neighbours=12):
    from scipy.interpolate import LinearNDInterpolator, RBFInterpolator
    from scipy.spatial import cKDTree
    gdf, v = _values(layer, field)
    pts = shapely.get_coordinates(shapely.point_on_surface(gdf.geometry.to_numpy(object)))
    pts, where = np.unique(pts, axis=0, return_inverse=True)
    v = np.bincount(where.ravel(), v) / np.bincount(where.ravel())  # aynı yerdeki noktaların ortalaması
    if len(pts) < 3:
        raise PaftaError("Enterpolasyon için en az üç farklı nokta gerekir.")
    t, w, h = _grid(gdf.total_bounds + np.array([-cell, -cell, cell, cell]) / 2, cell)
    path = _target(path)
    x = t.c + (np.arange(w) + 0.5) * cell
    mid = pts.mean(0)
    k = min(int(neighbours), len(pts))
    if method == "TIN (doğrusal)":
        fn = LinearNDInterpolator(pts - mid, v)
    elif method == "Spline (ince levha)":
        fn = RBFInterpolator((pts - mid) / cell, v, neighbors=min(max(k, 20), len(pts)) if len(pts) > 200 else None)
    else:
        tree = cKDTree(pts)

    def rows(y):
        q = np.column_stack((np.tile(x, len(y)), np.repeat(y, w)))
        if method == "TIN (doğrusal)":
            return fn(q - mid)
        if method == "Spline (ince levha)":
            return fn((q - mid) / cell)
        d, i = tree.query(q, k=1 if method != "IDW" else k, workers=-1)
        if method != "IDW" or k == 1:
            return v[i].reshape(-1)
        with np.errstate(all="ignore"):
            weight = 1 / d**power
            out = (weight * v[i]).sum(1) / weight.sum(1)
        return np.where(d[:, 0] < 1e-9, v[i[:, 0]], out)
    with rasterio.open(path, "w", **_profile(w, h, t, gdf.crs)) as dst:
        step = max(1, 400_000 // w)
        for r in range(0, h, step):
            n = min(step, h - r)
            y = t.f - (np.arange(r, r + n) + 0.5) * cell
            dst.write(_pack(rows(y).reshape(n, w), "float32", NODATA), 1, window=Window(0, r, w, n))
    return _finish(path)


def density(layer, path, cell, radius, field=None):
    """Çekirdek yoğunluğu (km² başına). Yüzeyin toplamı nokta sayısına eşittir."""
    from scipy.signal import fftconvolve
    gdf = layer.subset()
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]
    if gdf.crs is not None and gdf.crs.is_geographic:
        raise PaftaError("Yoğunluk için katmanı önce metre birimli bir sisteme dönüştür (ör. 5254).")
    if radius < cell:
        raise PaftaError("Arama yarıçapı hücre boyutundan küçük olamaz.")
    weight = pd.to_numeric(gdf[field], errors="coerce").fillna(0).to_numpy("float64") if field else np.ones(len(gdf))
    pts = shapely.get_coordinates(shapely.point_on_surface(gdf.geometry.to_numpy(object)))
    if not len(pts):
        raise PaftaError("Katmanda nesne yok.")
    b = np.r_[pts.min(0) - radius, pts.max(0) + radius]
    t, w, h = _grid(b, cell)
    col = np.clip(((pts[:, 0] - t.c) / cell).astype(int), 0, w - 1)
    row = np.clip(((t.f - pts[:, 1]) / cell).astype(int), 0, h - 1)
    grid = np.zeros((h, w))
    np.add.at(grid, (row, col), weight)
    r = int(np.ceil(radius / cell))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1] * cell
    kernel = np.maximum(1 - (xx**2 + yy**2) / radius**2, 0)**2  # kuartik
    out = fftconvolve(grid, kernel / kernel.sum(), mode="same") / (cell * cell / 1e6)
    out = np.where(np.abs(out) < 1e-9 * max(out.max(), 1e-300), 0, out)
    return _write(_target(path), out, t, gdf.crs)


# --- uzaklık ve maliyet --------------------------------------------------------------------------------
def distance(layer, path, cell, margin=0.0):
    """En yakın nesneye düz uzaklık."""
    geo = layer.subset().geometry.dropna()
    b = geo.total_bounds + np.array([-1, -1, 1, 1]) * max(margin, cell)
    t, w, h = _grid(b, cell)
    hit = features.rasterize(geo, (h, w), transform=t, all_touched=True, dtype="uint8")
    return _write(_target(path), ndimage.distance_transform_edt(hit == 0) * cell, t, geo.crs)


_EIGHT = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]  # doğudan saat yönünde


def _shift(shape, dy, dx):
    """(kaynak dilimi, komşu dilimi)"""
    h, w = shape
    a = (slice(max(0, -dy), h - max(0, dy)), slice(max(0, -dx), w - max(0, dx)))
    b = (slice(max(0, dy), h + min(0, dy)), slice(max(0, dx), w + min(0, dx)))
    return a, b


def _cost_graph(cost, dx, dy):
    ids = np.arange(cost.size).reshape(cost.shape)
    i, j, w = [], [], []
    for sy, sx in _EIGHT[:4]:
        a, b = _shift(cost.shape, sy, sx)
        c = (cost[a] + cost[b]) / 2 * np.hypot(sy * dy, sx * dx)
        ok = np.isfinite(c)
        i.append(ids[a][ok])
        j.append(ids[b][ok])
        w.append(c[ok])
    return sparse.csr_matrix((np.concatenate(w), (np.concatenate(i), np.concatenate(j))), shape=(cost.size,) * 2)


def _cells(layer, t, shape, crs):
    geo = layer.subset().geometry.dropna()
    if crs is not None and geo.crs is not None:
        geo = geo.to_crs(crs)
    hit = features.rasterize(geo, shape, transform=t, all_touched=True, dtype="uint8") if len(geo) else np.zeros(shape, "uint8")
    return np.flatnonzero(hit)


def cost_distance(cost, sources, path, targets=None):
    """Birikimli maliyet yüzeyi; `targets` verilirse en ucuz yolları da (GeoDataFrame) döndürür."""
    a, t, crs = _whole(cost)
    if a.size > MAX_CELLS // 4:
        raise PaftaError(f"Maliyet uzaklığı en çok {MAX_CELLS // 4 // 10**6} milyon hücreyle çalışır. Rasteri kes ya da hücre boyutunu büyüt.")
    if np.nanmin(a) < 0:
        raise PaftaError("Maliyet rasterinde eksi değer olamaz.")
    start = _cells(sources, t, a.shape, crs)
    start = start[np.isfinite(a.ravel()[start])]
    if not len(start):
        raise PaftaError("Başlangıç nesneleri maliyet rasterinin dışında ya da boş hücrede.")
    # sıfır maliyetli kenarlar seyrek matriste kaybolmasın
    graph = _cost_graph(np.where(a == 0, 1e-12, a), t.a, -t.e)
    dist, before, _ = csgraph.dijkstra(graph, directed=False, indices=start, min_only=True, return_predecessors=True)
    out = _write(_target(path, cost), np.where(np.isfinite(dist), dist, np.nan).reshape(a.shape), t, crs)
    if targets is None:
        return out
    gdf = targets.subset()
    geo = gdf.geometry.to_crs(crs) if crs is not None and gdf.crs is not None else gdf.geometry
    lines, costs, keep = [], [], []
    for n, g in enumerate(geo):
        if g is None or g.is_empty:
            continue
        p = g.representative_point()
        c, r = int((p.x - t.c) // t.a), int((p.y - t.f) // t.e)
        if not (0 <= r < a.shape[0] and 0 <= c < a.shape[1]) or not np.isfinite(dist[r * a.shape[1] + c]):
            continue
        k, chain = r * a.shape[1] + c, []
        while k >= 0:
            chain.append(k)
            k = before[k]
        rr, cc = np.divmod(np.array(chain), a.shape[1])
        xy = np.column_stack((t.c + (cc + 0.5) * t.a, t.f + (rr + 0.5) * t.e))
        lines.append(shapely.LineString(xy if len(xy) > 1 else np.repeat(xy, 2, 0)))
        costs.append(float(dist[chain[0]]))
        keep.append(n)
    if not lines:
        raise PaftaError("Hedeflerin hiçbirine ulaşılamıyor.")
    data = gdf.iloc[keep].drop(columns=gdf.geometry.name).reset_index(drop=True)
    data["maliyet"] = costs
    return out, gpd.GeoDataFrame(data, geometry=lines, crs=crs)


# --- hidroloji --------------------------------------------------------------------------------------------
def _fill(z):
    """Kapalı çukurları taşma düzeyine kadar doldurur; kenar ve boş hücreler çıkıştır."""
    from skimage.morphology import reconstruction
    ok = np.isfinite(z)
    top = np.nanmax(z)
    mask = np.where(ok, z, np.nanmin(z) - 1)
    edge = ~ndimage.binary_erosion(ok, np.ones((3, 3)), border_value=0)
    seed = np.where(edge | ~ok, mask, top)
    return np.where(ok, reconstruction(seed, mask, method="erosion", footprint=np.ones((3, 3))), np.nan)


def _receivers(z, dx, dy):
    """Her hücrenin suyu verdiği hücre (en dik iniş). Düzlüklerde en yakın çıkışa yönelir; çıkışta -1.

    (alıcı, yön kodu) döndürür; kodlar 1 doğu, 2 güneydoğu, 4 güney … 128 kuzeydoğu."""
    filled = _fill(z)
    ok, ids = np.isfinite(filled), np.arange(z.size).reshape(z.shape)
    best, to = np.zeros(z.shape), np.full(z.shape, -1)
    code = np.zeros(z.shape, "int32")
    for n, (sy, sx) in enumerate(_EIGHT):
        a, b = _shift(z.shape, sy, sx)
        drop = np.full(z.shape, -np.inf)
        drop[a] = np.where(ok[a] & ok[b], (filled[a] - filled[b]) / np.hypot(sy * dy, sx * dx), -np.inf)
        better = drop > best + 1e-15
        best[better], code[better] = drop[better], 1 << n
        other = np.full(z.shape, -1)
        other[a] = ids[b]
        to[better] = other[better]
    flat = ok & (to < 0)
    if flat.any():
        edge = ok & ~ndimage.binary_erosion(ok, np.ones((3, 3)), border_value=0)
        i, j, w = [], [], []
        for sy, sx in _EIGHT[:4]:
            a, b = _shift(z.shape, sy, sx)
            link = ok[a] & ok[b] & (filled[a] == filled[b]) & (flat[a] | flat[b])
            i.append(ids[a][link])
            j.append(ids[b][link])
            w.append(np.full(int(link.sum()), np.hypot(sy, sx)))
        graph = sparse.csr_matrix((np.concatenate(w), (np.concatenate(i), np.concatenate(j))), shape=(z.size,) * 2)
        exits = np.flatnonzero((ok & ~flat) | (flat & edge))
        _, before, _ = csgraph.dijkstra(graph, directed=False, indices=exits, min_only=True, return_predecessors=True)
        cells = np.flatnonzero(flat & ~edge)
        to.ravel()[cells] = np.where(before[cells] >= 0, before[cells], -1)
        step = to.ravel()[cells] - cells
        for n, (sy, sx) in enumerate(_EIGHT):
            code.ravel()[cells[step == sy * z.shape[1] + sx]] = 1 << n
    return to.ravel(), code, filled


def _order(to, valid):
    """Kaynaktan çıkışa sıralı düzeyler; her düzey bir öncekilerden sonra işlenebilir."""
    waiting = np.bincount(to[valid & (to >= 0)], minlength=len(to))
    front = np.flatnonzero(valid & (waiting == 0))
    while len(front):
        yield front
        nxt = to[front]
        nxt = nxt[nxt >= 0]
        np.subtract.at(waiting, nxt, 1)
        nxt = np.unique(nxt)
        front = nxt[waiting[nxt] == 0]


def _accumulate(to, valid, weight=None):
    total = np.where(valid, 1.0 if weight is None else weight, 0.0)
    for front in _order(to, valid):
        send = front[to[front] >= 0]
        np.add.at(total, to[send], total[send])
    return total


def _terrain(layer):
    z, t, crs = _whole(layer)
    if z.shape[0] < 3 or z.shape[1] < 3 or not np.isfinite(z).any():
        raise PaftaError("Yükseklik rasteri çok küçük ya da boş.")
    with _open(layer) as src:
        dx, dy = _cell_metres(src, Window(0, src.height // 2, 1, 1))
    return z, t, crs, float(dx[0]), float(dy[0])


def fill_sinks(layer, path):
    z, t, crs = _whole(layer)
    return _write(_target(path, layer), _fill(z), t, crs)


def flow_direction(layer, path):
    z, t, crs, dx, dy = _terrain(layer)
    _, code, _ = _receivers(z, dx, dy)
    return _write(_target(path, layer), np.where(np.isfinite(z), code, np.nan), t, crs, "int32", -1)


def flow_accumulation(layer, path):
    """Her hücreye akan hücre sayısı (kendisi dahil)."""
    z, t, crs, dx, dy = _terrain(layer)
    to, _, _ = _receivers(z, dx, dy)
    ok = np.isfinite(z)
    return _write(_target(path, layer), np.where(ok, _accumulate(to, ok.ravel()).reshape(z.shape), np.nan), t, crs)


def streams(layer, cells=1000):
    """Birikim eşiğini aşan akarsu ağı; Strahler derecesi ve hücre sayısıyla."""
    z, t, crs, dx, dy = _terrain(layer)
    to, _, _ = _receivers(z, dx, dy)
    ok = np.isfinite(z).ravel()
    acc = _accumulate(to, ok)
    on = ok & (acc >= max(2, cells))
    if not on.any():
        raise PaftaError(f"Bu eşikte akarsu oluşmadı. En yüksek birikim {int(acc.max())} hücre.")
    down = np.where(on, to, -1)
    down[(down >= 0) & ~on[down]] = -1
    order, first, count = np.zeros(len(to), int), np.zeros(len(to), int), np.zeros(len(to), int)
    for front in _order(down, on):
        order[front] = np.where(first[front] == 0, 1, first[front] + (count[front] > 1))
        for c in front[down[front] >= 0]:
            d, o = down[c], order[c]
            if o > first[d]:
                first[d], count[d] = o, 1
            elif o == first[d]:
                count[d] += 1
    feeds = np.bincount(down[on & (down >= 0)], minlength=len(to))
    lines, ranks, sizes = [], [], []
    for c in np.flatnonzero(on & (feeds != 1)):  # kaynaklar ve birleşimler
        chain = [c]
        while down[chain[-1]] >= 0:
            chain.append(down[chain[-1]])
            if feeds[chain[-1]] != 1:
                break
        if len(chain) > 1:
            r, k = np.divmod(np.array(chain), z.shape[1])
            lines.append(shapely.LineString(np.column_stack((t.c + (k + .5) * t.a, t.f + (r + .5) * t.e))))
            ranks.append(int(order[c]))
            sizes.append(int(acc[chain[-2]]))
    if not lines:
        raise PaftaError("Bu eşikte çizgi oluşmadı. Eşiği düşür.")
    return gpd.GeoDataFrame({"derece": ranks, "birikim": sizes}, geometry=lines, crs=crs)


def watershed(layer, points, snap=3):
    """Çıkış noktalarının su toplama havzaları. Nokta, `snap` hücre içindeki en yüksek birikime çekilir."""
    z, t, crs, dx, dy = _terrain(layer)
    to, _, _ = _receivers(z, dx, dy)
    ok = np.isfinite(z)
    acc = _accumulate(to, ok.ravel()).reshape(z.shape)
    gdf = points.subset().copy()
    geo = gdf.geometry.to_crs(crs) if crs is not None and gdf.crs is not None else gdf.geometry
    label, rows = np.zeros(z.size, "int32"), []
    for n, g in enumerate(geo):
        if g is None or g.is_empty:
            continue
        p = g.representative_point()
        c, r = int((p.x - t.c) // t.a), int((p.y - t.f) // t.e)
        if not (0 <= r < z.shape[0] and 0 <= c < z.shape[1]):
            continue
        r0, c0 = max(0, r - int(snap)), max(0, c - int(snap))
        part = np.where(ok, acc, -1)[r0:r + int(snap) + 1, c0:c + int(snap) + 1]
        i, j = np.unravel_index(np.argmax(part), part.shape)
        if part[i, j] > 0:
            label[(r0 + i) * z.shape[1] + c0 + j] = n + 1
            rows.append(n)
    if not rows:
        raise PaftaError("Çıkış noktaları yükseklik rasterinin dışında.")
    # çıkıştan kaynağa: her hücre, alıcısının havzasına girer
    for front in reversed(list(_order(to, ok.ravel()))):
        mine = front[(label[front] == 0) & (to[front] >= 0)]
        label[mine] = label[to[mine]]
    label = label.reshape(z.shape)
    out = [(int(v) - 1, shapely.geometry.shape(g)) for g, v in features.shapes(label, mask=label > 0, transform=t, connectivity=8)]
    merged = gpd.GeoDataFrame({"n": [n for n, _ in out]}, geometry=[g for _, g in out], crs=crs).dissolve("n")
    data = gdf.iloc[merged.index].drop(columns=gdf.geometry.name).reset_index(drop=True)
    data["alan_km2"] = [float((label == n + 1).sum()) * dx * dy / 1e6 for n in merged.index]
    return gpd.GeoDataFrame(data, geometry=merged.geometry.make_valid().to_numpy(), crs=crs)


def as_layer(result, name):
    if isinstance(result, Layer):
        result.name = name
        return result
    return Layer(name, result)
