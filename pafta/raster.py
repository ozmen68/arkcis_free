"""Raster ve arazi analizi.

Komşuluk ve hücre işlemleri parça parça yürür; büyük rasterler belleğe sığmak zorunda değildir.
Hidroloji, maliyet ve uzaklık bütün yüzeyi birlikte gerektirir: diziler belleğe sığmazsa geçici dosyada tutulur (Scratch).
"""
import ast
import json
import os
import re
import shutil
import tempfile
import threading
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
from scipy import ndimage

from .core import Layer, PaftaError, open_raster

NODATA = -9999.0
BLOCK = 2048
MAX_CELLS = 40_000_000       # bütünü bellekte işlenen araçlar
BIG_CELLS = 2_000_000_000    # parça parça ya da geçici dosyayla işlenenler


_PARALLEL = threading.Lock()       # Numba'nın paralel döngüleri aynı anda iki iş parçacığından çağrılamaz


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


def _limit(width, height, most=None):
    most = most or MAX_CELLS
    if width * height > most:
        raise PaftaError(f"Bu araç en çok {most // 10**6} milyon hücreyle çalışır; istenen {width * height / 1e6:.0f} milyon. "
                         "Rasteri kes ya da hücre boyutunu büyüt.")


def _free_memory():
    """Kullanılabilir bellek (bayt)."""
    try:
        if os.name == "nt":
            import ctypes
            state = (ctypes.c_ulonglong * 8)()
            ctypes.cast(state, ctypes.POINTER(ctypes.c_ulong))[0] = 64
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state))
            return int(state[2]) or 2**31
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, AttributeError):
        return 2**31


class Scratch:
    """Büyük çalışma dizileri. Boş belleğin yarısını aşanlar geçici klasörde dosya olarak tutulur."""

    def __enter__(self):
        self.left, self.folder, self.count = _free_memory() // 2, None, 0
        return self

    def array(self, size, dtype):
        need = int(size) * np.dtype(dtype).itemsize
        if need <= self.left:
            self.left -= need
            return np.zeros(size, dtype)
        if self.folder is None:
            self.folder = tempfile.TemporaryDirectory(prefix="pafta_raster_", ignore_cleanup_errors=True)
        free = shutil.disk_usage(self.folder.name).free
        if need > free - 2**30:
            raise PaftaError(f"Bu hesap için geçici klasörde {need / 2**30:.1f} GB daha yer gerekir; {free / 2**30:.1f} GB boş. "
                             "Diskte yer aç ya da rasteri kes.")
        self.count += 1
        return np.asarray(np.memmap(Path(self.folder.name) / f"{self.count}.bin", dtype, "w+", shape=size))

    def __exit__(self, *_):
        if self.folder:
            self.folder.cleanup()


def _load(layer, tmp, band=1):
    """Bütün yüzey düz dizi olarak: (z, satır, sütun, dönüşüm, sistem)"""
    with _open(layer) as src:
        _limit(src.width, src.height, BIG_CELLS)
        h, w = src.height, src.width
        z = tmp.array(h * w, "float64" if src.dtypes[band - 1] in ("float64", "int32", "uint32", "int64", "uint64") else "float32")
        grid = z.reshape(h, w)
        for out, _, _ in _windows(w, h):
            grid[out.toslices()] = src.read(band, window=out, masked=True).astype(z.dtype).filled(np.nan)
        return z, h, w, src.transform, CRS.from_user_input(src.crs) if src.crs else None


def _save(path, grid, transform, crs, dtype="float32", nodata=NODATA, fn=lambda a, at: a):
    """Büyük diziyi parça parça yazar; `fn(parça, dilimler)` her parçaya uygulanır."""
    h, w = grid.shape
    with rasterio.open(path, "w", **_profile(w, h, transform, crs, dtype, nodata)) as dst:
        for out, _, _ in _windows(w, h):
            at = out.toslices()
            dst.write(_pack(fn(grid[at], at), dtype, nodata), 1, window=out)
    return _finish(path)


def _burn(geo, shape, transform):
    """Geometrilerin değdiği hücreler, parça parça: (pencere, uint8 dizi). Boş parçalar atlanır."""
    geo = np.asarray(geo, object)
    geo = geo[~(shapely.is_missing(geo) | shapely.is_empty(geo))]
    tree = shapely.STRtree(geo)
    for out, _, _ in _windows(shape[1], shape[0]):
        t = rasterio.windows.transform(out, transform)
        b = rasterio.windows.bounds(out, transform)
        near = tree.query(shapely.box(*b))
        if len(near):
            yield out, features.rasterize(geo[np.sort(near)], (out.height, out.width), transform=t, all_touched=True, dtype="uint8")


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


def _classed(path, classes):
    """Sınıf adlarını ve renklerini dosyaya yazar, katmanı açar. classes: (değer, ad, renk)"""
    with rasterio.open(path, "r+") as dst:
        dst.update_tags(1, PAFTA_SINIFLAR=json.dumps([list(c) for c in classes], ensure_ascii=False))
    return _finish(path)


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
    """Eşyükselti eğrileri. `smooth` hücre cinsinden yumuşatma yarıçapıdır.

    Raster parça parça işlenir; parça sınırında kesilen eğriler sonra uç uca eklenir."""
    import contourpy
    if interval <= 0:
        raise PaftaError("Eşyükselti aralığı sıfırdan büyük olmalı.")
    pad = int(np.ceil(4 * smooth)) + 1
    whole, open_, lowest, highest = {}, {}, np.inf, -np.inf
    with _open(layer) as src:
        t, crs = src.transform, CRS.from_user_input(src.crs) if src.crs else None
        for out, read, _ in _windows(src.width, src.height, pad):
            z = _read(src, window=read)
            if not np.isfinite(z).any():
                continue
            if smooth > 0:
                z = _blur(z, smooth)
            # komşu parçayla ortak bir satır ve sütun
            r, c = out.row_off - read.row_off, out.col_off - read.col_off
            z = z[r:r + out.height + 1, c:c + out.width + 1]
            if min(z.shape) < 2 or not np.isfinite(z).any():
                continue
            lo, hi = np.nanmin(z), np.nanmax(z)
            lowest, highest = min(lowest, lo), max(highest, hi)
            if (highest - lowest) / interval > 2001:
                raise PaftaError(f"Bu aralıkla {(highest - lowest) / interval:.0f} düzey oluşuyor. Aralığı büyüt.")
            gen = contourpy.contour_generator(np.arange(z.shape[1]) + float(out.col_off), np.arange(z.shape[0]) + float(out.row_off),
                                              np.ma.masked_invalid(z), name="serial", corner_mask=True)
            for n in range(int(np.ceil((lo - base) / interval)), int(np.floor((hi - base) / interval)) + 1):
                for line in gen.lines(float(base + n * interval)):
                    line = np.round(line, 7)        # iki parçadaki ortak uç aynı olsun
                    if len(line) > 1 and not (line == line[0]).all():
                        closed = (line[0] == line[-1]).all()
                        (whole if closed else open_).setdefault(n, []).append(shapely.LineString(line))
        many = src.width > BLOCK or src.height > BLOCK
    if lowest > highest:
        raise PaftaError("Rasterde değer yok.")
    geoms, steps = [], []
    for n in sorted(whole.keys() | open_.keys()):
        lines = open_.get(n, [])
        if many and lines:
            lines = list(shapely.get_parts(shapely.line_merge(shapely.multilinestrings(lines))))
        lines = whole.get(n, []) + lines
        geoms += lines
        steps += [n] * len(lines)
    if not geoms:
        raise PaftaError("Bu aralıkta eğri oluşmadı. Daha küçük bir aralık dene.")
    geoms = shapely.transform(np.array(geoms, object), lambda p: np.column_stack((t.c + (p[:, 0] + 0.5) * t.a, t.f + (p[:, 1] + 0.5) * t.e)))
    return gpd.GeoDataFrame({"yükseklik": [float(round(base + n * interval, 9)) for n in steps], "ana_eğri": [n % 5 == 0 for n in steps]},
                            geometry=geoms, crs=crs)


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
    with Scratch() as tmp, _open(layer) as src:
        h, w, t = src.height, src.width, src.transform
        crs = CRS.from_user_input(src.crs) if src.crs else None
        _limit(w, h, BIG_CELLS)
        values = np.empty(0)
        for out, _, _ in _windows(w, h):
            a = _read(src, window=out)
            values = np.union1d(values, a[np.isfinite(a)])
            if len(values) > 5000:
                raise PaftaError(f"Rasterde {len(values)} ya da daha çok farklı değer var. Önce “Yeniden sınıfla” ile azalt.")
        grid = tmp.array(h * w, "int32").reshape(h, w)
        for out, _, _ in _windows(w, h):
            a = _read(src, window=out)
            ok = np.isfinite(a)
            grid[out.toslices()] = np.where(ok, np.searchsorted(values, np.where(ok, a, values[0] if len(values) else 0)) + 1, 0)
        parts = [(shapely.geometry.shape(g), int(v)) for g, v in features.shapes(grid, mask=grid > 0, transform=t)]
        del grid
    out = gpd.GeoDataFrame({"değer": [float(values[v - 1]) for _, v in parts]}, geometry=[g for g, _ in parts], crs=crs)
    return out.dissolve("değer", as_index=False)[["değer", "geometry"]] if merge else out


def _grid(bounds, cell, most=None):
    if cell <= 0:
        raise PaftaError("Hücre boyutu sıfırdan büyük olmalı.")
    x0, y0, x1, y1 = bounds
    w, h = max(1, int(np.ceil((x1 - x0) / cell - 1e-9))), max(1, int(np.ceil((y1 - y0) / cell - 1e-9)))
    _limit(w, h, most)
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
    t, w, h = _grid(gdf.total_bounds, cell, BIG_CELLS)
    path, geo = _target(path), gdf.geometry.to_numpy(object)
    tree = shapely.STRtree(geo)
    with rasterio.open(path, "w", **_profile(w, h, t, gdf.crs)) as dst:
        for out, _, _ in _windows(w, h):
            near = np.sort(tree.query(shapely.box(*rasterio.windows.bounds(out, t))))
            if len(near):
                part = features.rasterize(zip(geo[near], v[near]), (out.height, out.width), fill=np.nan,
                                          transform=rasterio.windows.transform(out, t), dtype="float64")
            else:
                part = np.full((out.height, out.width), np.nan)
            dst.write(_pack(part, "float32", NODATA), 1, window=out)
    return _finish(path)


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
    t, w, h = _grid(gdf.total_bounds + np.array([-cell, -cell, cell, cell]) / 2, cell, BIG_CELLS)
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
    t, w, h = _grid(b, cell, BIG_CELLS)
    col = np.clip(((pts[:, 0] - t.c) / cell).astype(int), 0, w - 1)
    row = np.clip(((t.f - pts[:, 1]) / cell).astype(int), 0, h - 1)
    r = int(np.ceil(radius / cell))
    if r > 5000:
        raise PaftaError("Arama yarıçapı en çok 5000 hücre olabilir. Hücre boyutunu büyüt.")
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1] * cell
    kernel = np.maximum(1 - (xx**2 + yy**2) / radius**2, 0)**2  # kuartik
    kernel /= kernel.sum() * (cell * cell / 1e6)
    path = _target(path)
    with rasterio.open(path, "w", **_profile(w, h, t, gdf.crs)) as dst:
        for out, read, cut in _windows(w, h, r):
            y, x = row - read.row_off, col - read.col_off
            near = (y >= 0) & (x >= 0) & (y < read.height) & (x < read.width)
            part = np.zeros((out.height, out.width))
            if near.any():
                grid = np.zeros((read.height, read.width))
                np.add.at(grid, (y[near], x[near]), weight[near])
                part = fftconvolve(grid, kernel, mode="same")[cut]
                part[np.abs(part) < 1e-9 * np.abs(grid).max() * kernel.max()] = 0
            dst.write(_pack(part, "float32", NODATA), 1, window=out)
    return _finish(path)


# --- uzaklık ve maliyet --------------------------------------------------------------------------------
def distance(layer, path, cell, margin=0.0):
    """En yakın nesneye düz uzaklık."""
    from . import kernels
    geo = layer.subset().geometry.dropna()
    b = geo.total_bounds + np.array([-1, -1, 1, 1]) * max(margin, cell)
    t, w, h = _grid(b, cell, BIG_CELLS)
    path = _target(path)
    with Scratch() as tmp:
        hit = tmp.array(h * w, "uint8").reshape(h, w)
        for out, part in _burn(geo, (h, w), t):
            hit[out.toslices()] = part
        gap = tmp.array(h * w, "int32").reshape(h, w)
        kernels.columns(hit, gap)
        del hit
        out = tmp.array(h * w, "float32").reshape(h, w)
        with _PARALLEL:
            kernels.rows(gap, out)
        del gap
        return _save(path, out, t, geo.crs, fn=lambda a, _: a * cell)


def _cells(layer, t, shape, crs):
    geo = layer.subset().geometry.dropna()
    if crs is not None and geo.crs is not None:
        geo = geo.to_crs(crs)
    found = [np.empty(0, "int64")]
    for out, part in _burn(geo, shape, t):
        r, c = np.nonzero(part)
        found.append((r + out.row_off).astype("int64") * shape[1] + c + out.col_off)
    return np.sort(np.concatenate(found))


def _centres(cells, w, t):
    r, c = np.divmod(cells, w)
    return np.column_stack((t.c + (c + 0.5) * t.a, t.f + (r + 0.5) * t.e))


def cost_distance(cost, sources, path, targets=None):
    """Birikimli maliyet yüzeyi; `targets` verilirse en ucuz yolları da (GeoDataFrame) döndürür."""
    from . import kernels
    path = _target(path, cost)
    with Scratch() as tmp:
        a, h, w, t, crs = _load(cost, tmp)
        if np.nanmin(a) < 0:
            raise PaftaError("Maliyet rasterinde eksi değer olamaz.")
        start = _cells(sources, t, (h, w), crs)
        start = start[np.isfinite(a[start])]
        if not len(start):
            raise PaftaError("Başlangıç nesneleri maliyet rasterinin dışında ya da boş hücrede.")
        dist, code = tmp.array(h * w, "float64"), tmp.array(h * w, "uint8")
        dist[:] = np.inf
        kernels.spread(a, h, w, t.a, -t.e, start, dist, code)
        del a
        out = _save(path, dist.reshape(h, w), t, crs)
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
            if not (0 <= r < h and 0 <= c < w) or not np.isfinite(dist[r * w + c]):
                continue
            xy = _centres(kernels.trace(code, w, r * w + c), w, t)
            lines.append(shapely.LineString(xy if len(xy) > 1 else np.repeat(xy, 2, 0)))
            costs.append(float(dist[r * w + c]))
            keep.append(n)
    if not lines:
        raise PaftaError("Hedeflerin hiçbirine ulaşılamıyor.")
    data = gdf.iloc[keep].drop(columns=gdf.geometry.name).reset_index(drop=True)
    data["maliyet"] = costs
    return out, gpd.GeoDataFrame(data, geometry=lines, crs=crs)


# --- hidroloji --------------------------------------------------------------------------------------------
class Flow:
    """Çukurları doldurulmuş yüzey, akış yönü ve istenirse birikim."""

    def __init__(self, layer, tmp, count=True, sea=None):
        from . import kernels
        with _open(layer) as src:
            if src.height < 3 or src.width < 3:
                raise PaftaError("Yükseklik rasteri çok küçük ya da boş.")
            dx, dy = _cell_metres(src, Window(0, src.height // 2, 1, 1))
        self.dx, self.dy = float(dx[0]), float(dy[0])
        self.z, self.h, self.w, self.t, self.crs = _load(layer, tmp)
        n = self.h * self.w
        if sea is not None:     # deniz boş sayılır: akarsular kıyıda biter, düz su yüzeyinde uydurma çizgi oluşmaz
            for r in range(0, n, self.w * 256):
                part = self.z[r:r + self.w * 256]
                part[part <= sea] = np.nan
        work = tmp.array(n, "uint8")
        kernels.fill(self.z, self.h, self.w, work)
        self.code = tmp.array(n, "uint8")
        kernels.directions(self.z, self.h, self.w, self.dx, self.dy, self.code)
        if count:
            self.acc = tmp.array(n, "uint32")
            kernels.accumulate(self.z, self.code, self.h, self.w, self.acc, work)
            if not self.acc.any():
                raise PaftaError("Yükseklik rasteri çok küçük ya da boş.")

    def save(self, path, a, dtype, nodata, fn):
        """`fn(parça)` sonucu; yüksekliği boş olan yerler boş kalır."""
        z = self.z.reshape(self.h, self.w)
        return _save(path, a.reshape(self.h, self.w), self.t, self.crs, dtype, nodata, lambda p, at: np.where(np.isnan(z[at]), np.nan, fn(p)))


def fill_sinks(layer, path):
    from . import kernels
    path = _target(path, layer)
    with Scratch() as tmp:
        z, h, w, t, crs = _load(layer, tmp)
        kernels.fill(z, h, w, tmp.array(h * w, "uint8"))
        return _save(path, z.reshape(h, w), t, crs)


def flow_direction(layer, path):
    """Kodlar: 1 doğu, 2 güneydoğu, 4 güney … 128 kuzeydoğu; 0 çıkış."""
    path = _target(path, layer)
    with Scratch() as tmp:
        f = Flow(layer, tmp, False)
        return f.save(path, f.code, "int32", -1, lambda c: np.where(c > 0, 1 << (np.maximum(c, 1).astype(int) - 1), 0))


def flow_accumulation(layer, path, sea=None):
    """Her hücreye akan hücre sayısı (kendisi dahil)."""
    path = _target(path, layer)
    with Scratch() as tmp:
        f = Flow(layer, tmp, sea=sea)
        # 32 bit ondalık sayı 16,7 milyondan sonra birer birer sayamaz
        return f.save(path, f.acc, "float64" if f.acc.max() > 2**24 else "float32", NODATA, lambda a: a)


def streams(layer, cells=1000, sea=None):
    """Birikim eşiğini aşan akarsu ağı; Strahler derecesi ve hücre sayısıyla."""
    from . import kernels
    with Scratch() as tmp:
        f = Flow(layer, tmp, sea=sea)
        most, on = int(f.acc.max()), np.flatnonzero(f.acc >= max(2, cells))
        if not len(on):
            raise PaftaError(f"Bu eşikte akarsu oluşmadı. En yüksek birikim {most} hücre.")
        code, acc, w, t, crs = f.code[on].astype(int), f.acc[on].astype("int64"), f.w, f.t, f.crs
        del f
    # birikim aşağıya doğru azalmaz: aşağıdaki hücre de akarsudur
    down = np.where(code > 0, np.searchsorted(on, on + kernels.DY[code] * w + kernels.DX[code]), -1)
    order, feeds = kernels.strahler(down)
    chain, first = kernels.reaches(down, feeds)
    if not len(first):
        raise PaftaError("Bu eşikte çizgi oluşmadı. Eşiği düşür.")
    last = np.r_[first[1:], len(chain)]
    lines = shapely.linestrings(_centres(on[chain], w, t), indices=np.repeat(np.arange(len(first)), last - first))
    return gpd.GeoDataFrame({"derece": order[chain[first]], "birikim": acc[chain[last - 2]]}, geometry=lines, crs=crs)


def watershed(layer, points, snap=3, sea=None):
    """Çıkış noktalarının su toplama havzaları. Nokta, `snap` hücre içindeki en yüksek birikime çekilir."""
    from . import kernels
    gdf = points.subset().copy()
    with Scratch() as tmp:
        f = Flow(layer, tmp, sea=sea)
        h, w, t, crs = f.h, f.w, f.t, f.crs
        geo = gdf.geometry.to_crs(crs) if crs is not None and gdf.crs is not None else gdf.geometry
        acc, starts = f.acc.reshape(h, w), {}
        for n, g in enumerate(geo):
            if g is None or g.is_empty:
                continue
            p = g.representative_point()
            c, r = int((p.x - t.c) // t.a), int((p.y - t.f) // t.e)
            if not (0 <= r < h and 0 <= c < w):
                continue
            r0, c0 = max(0, r - int(snap)), max(0, c - int(snap))
            part = acc[r0:r + int(snap) + 1, c0:c + int(snap) + 1]
            i, j = np.unravel_index(np.argmax(part), part.shape)
            if part[i, j] > 0:
                starts[(r0 + i) * w + c0 + j] = n + 1
        if not starts:
            raise PaftaError("Çıkış noktaları yükseklik rasterinin dışında.")
        del acc, f.acc
        label = tmp.array(h * w, "int32")
        for i, n in starts.items():
            label[i] = n
        kernels.basins(f.code, h, w, label)
        area = f.dx * f.dy / 1e6
        label = label.reshape(h, w)
        size = np.zeros(len(gdf) + 1, "int64")
        for out, _, _ in _windows(w, h):
            size += np.bincount(label[out.toslices()].ravel(), minlength=len(size))
        out = [(int(v) - 1, shapely.geometry.shape(g)) for g, v in features.shapes(label, mask=label > 0, transform=t, connectivity=8)]
        del label, f
    merged = gpd.GeoDataFrame({"n": [n for n, _ in out]}, geometry=[g for _, g in out], crs=crs).dissolve("n")
    data = gdf.iloc[merged.index].drop(columns=gdf.geometry.name).reset_index(drop=True)
    data["alan_km2"] = size[merged.index.to_numpy() + 1] * area
    return gpd.GeoDataFrame(data, geometry=merged.geometry.make_valid().to_numpy(), crs=crs)


def as_layer(result, name):
    if isinstance(result, Layer):
        result.name = name
        return result
    return Layer(name, result)
