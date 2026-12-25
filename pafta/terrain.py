"""Arazi biçimi haritaları: ıslaklık indeksi, akarsu gücü, eğim uzunluğu, engebelilik, yer şekilleri, sırt çizgileri."""
import geopandas as gpd
import numpy as np
import shapely
from rasterio import features
from rasterio.windows import Window
from scipy import ndimage

from . import kernels, raster
from .core import PaftaError

FLOW = {"Topoğrafik ıslaklık (TWI)": "twi", "Akarsu aşındırma gücü (SPI)": "spi", "Eğim uzunluğu ve dikliği (LS)": "ls"}
ROUGH = {"Engebelilik (TRI, Riley)": "tri", "Ortalama komşu farkı (TRI, Wilson)": "wilson", "Pürüzlülük (en yüksek - en alçak)": "range"}
FORMS = [(1, "Düzlük", "#dcdcdc"), (2, "Zirve", "#380000"), (3, "Sırt", "#c80000"), (4, "Omuz", "#ff5014"), (5, "Burun", "#fad23c"),
         (6, "Yamaç", "#ffff3c"), (7, "Oyuntu", "#b4e614"), (8, "Yamaç eteği", "#3cfa96"), (9, "Vadi", "#0000ff"), (10, "Çukur", "#000038")]
# satır: alçak yön sayısı, sütun: yüksek yön sayısı (Jasiewicz ve Stepinski, 2013)
_FORM = np.array([[1, 1, 1, 8, 8, 9, 9, 9, 10], [1, 1, 8, 8, 8, 9, 9, 9, 0], [1, 4, 6, 6, 7, 7, 9, 0, 0], [4, 4, 6, 6, 6, 7, 0, 0, 0], [4, 4, 5, 6, 6, 0, 0, 0, 0],
                  [3, 3, 5, 5, 0, 0, 0, 0, 0], [3, 3, 3, 0, 0, 0, 0, 0, 0], [3, 3, 0, 0, 0, 0, 0, 0, 0], [2, 0, 0, 0, 0, 0, 0, 0, 0]], "uint8")


def flow_index(layer, path, kind="twi", sea=None, longest=120.0):
    """Su birikimi ve eğimden türeyen indeksler. LS: Desmet ve Govers (1996) ile McCool'un eğim katsayısı, RUSLE'deki LS çarpanıdır.

    longest: LS'de bir hücreye su veren yamacın en çok kaç metresi sayılsın (0: sınırsız)."""
    path = raster._target(path, layer)
    with raster.Scratch() as tmp:
        f = raster.Flow(layer, tmp, sea=sea)
        acc = f.acc.reshape(f.h, f.w)
        area, width = f.dx * f.dy, (f.dx + f.dy) / 2
        crs, t, h, w = f.crs, f.t, f.h, f.w
        keep = f.z.reshape(h, w)
        with raster._open(layer) as src, raster.rasterio.open(path, "w", **raster._profile(w, h, t, crs)) as dst:
            for out, read, cut in raster._windows(w, h, 1):
                z = raster._read(src, window=read)
                gx, gy = raster._gradient(z, *raster._cell_metres(src, read))
                slope = np.hypot(gx, gy)[cut].astype("float64")
                a = acc[out.toslices()].astype("float64")
                if kind == "twi":
                    v = np.log(a * area / width / np.maximum(slope, 1e-3))
                elif kind == "spi":
                    v = np.log1p(a * area / width * slope)
                else:
                    v = _ls(a, area, slope, gx[cut], gy[cut], width, longest)
                v[np.isnan(keep[out.toslices()]) | np.isnan(slope)] = np.nan
                dst.write(raster._pack(v, "float32", raster.NODATA), 1, window=out)
        return raster._finish(path)


def _ls(cells, area, slope, gx, gy, width, longest):
    angle = np.arctan(slope)
    sin = np.sin(angle)
    beta = sin / .0896 / (3 * sin ** .8 + .56)
    m = beta / (1 + beta)
    into = (cells - 1) * area                                      # hücrenin üstünden gelen alan
    if longest > 0:
        into = np.minimum(into, longest * width)
    size = np.hypot(gx, gy)
    x = np.where(size > 0, (np.abs(gx) + np.abs(gy)) / np.where(size > 0, size, 1), 1)
    length = ((into + area) ** (m + 1) - into ** (m + 1)) / (width ** (m + 2) * x ** m * 22.13 ** m)
    steep = np.where(slope < .09, 10.8 * sin + .03, 16.8 * sin - .5)
    return length * steep


def ruggedness(layer, path, kind="tri"):
    def fn(z, _window, _src):
        p = np.pad(z, 1, constant_values=np.nan)
        h, w = z.shape
        near = np.stack([p[1 + j:1 + j + h, 1 + i:1 + i + w] for j in (-1, 0, 1) for i in (-1, 0, 1) if (i, j) != (0, 0)])
        d = np.where(np.isnan(near), 0, near - z)
        if kind == "tri":
            return np.sqrt((d ** 2).sum(0)) + 0 * z
        if kind == "wilson":
            return np.abs(d).sum(0) / np.maximum(1, (~np.isnan(near)).sum(0)) + 0 * z
        return np.maximum(d.max(0), 0) - np.minimum(d.min(0), 0) + 0 * z
    return raster._by_block(layer, path, fn, 1)


def landforms(layer, path, reach=300.0, flat=1.0, skip=0.0):
    """On yer şekli (geomorfon). reach: bakış uzaklığı (m), flat: düz sayılan açı (derece), skip: yakındaki pürüzü yok say (m)."""
    if reach <= 0 or not 0 <= flat < 45 or skip >= reach:
        raise PaftaError("Bakış uzaklığı sıfırdan büyük, düzlük açısı 0 ile 45 arasında olmalı.")
    with raster._open(layer) as src:
        dx, dy = raster._cell_metres(src, Window(0, src.height // 2, 1, 1))
    dx, dy = float(dx[0]), float(dy[0])
    pad = int(np.ceil(reach / min(dx, dy)))
    if pad < 2:
        raise PaftaError(f"Bakış uzaklığı en az iki hücre ({2 * min(dx, dy):.0f} m) olmalı.")
    if pad > 500:
        raise PaftaError(f"Bakış uzaklığı en çok 500 hücre ({500 * min(dx, dy):.0f} m) olabilir.")

    def fn(z, _window, _src):
        out = np.empty(z.shape, "uint8")
        kernels.geomorphons(z.astype("float64"), dx, dy, float(reach), float(skip), float(np.radians(flat)), out)
        form = np.zeros(z.shape, "float32")
        ok = out != 255
        form[ok] = _FORM[out[ok] % 16, out[ok] // 16]
        form[form == 0] = np.nan
        return form
    result = raster._by_block(layer, path, fn, pad, "uint8", 0)
    return raster._classed(result.raster, FORMS)


def _links(f, cells):
    """Akarsu parçalarının havzaları: hücre etiketleri (0: akarsuya varmayan yer), parça dereceleri ve akarsu hücreleri."""
    on = np.flatnonzero(f.acc >= max(2, cells))
    if not len(on):
        raise PaftaError(f"Bu eşikte akarsu oluşmadı. En yüksek birikim {int(f.acc.max())} hücre.")
    code = f.code[on].astype(int)
    down = np.where(code > 0, np.searchsorted(on, on + kernels.DY[code] * f.w + kernels.DX[code]), -1)
    order, feeds = kernels.strahler(down)
    chain, first = kernels.reaches(down, feeds)
    last = np.r_[first[1:], len(chain)]
    link = np.zeros(len(on), "int32")
    for i, (a, b) in enumerate(zip(first, last), 1):
        link[chain[a:b - 1]] = i                    # son hücre bir sonraki parçanındır
    link[chain[last[link[chain[last - 1]] == 0] - 1]] = np.flatnonzero(link[chain[last - 1]] == 0) + 1
    return on, link, order[chain[first]] if len(first) else np.empty(0, int)


def _labels(f, tmp, cells):
    on, link, order = _links(f, cells)
    if not len(order):
        raise PaftaError("Bu eşikte havza oluşmadı. Eşiği düşür.")
    del f.acc
    label = tmp.array(f.h * f.w, "int32")
    label[on] = link
    kernels.basins(f.code, f.h, f.w, label)
    return on, label, order


def subbasins(layer, cells=1000, sea=None):
    """Akarsu ağının her parçasına su gönderen alan."""
    with raster.Scratch() as tmp:
        f = raster.Flow(layer, tmp, sea=sea)
        _, label, order = _labels(f, tmp, cells)
        grid = label.reshape(f.h, f.w)
        got = [(int(v) - 1, shapely.geometry.shape(g)) for g, v in features.shapes(grid, mask=grid > 0, transform=f.t, connectivity=8)]
        count, crs, area = np.bincount(label[label > 0] - 1, minlength=len(order)), f.crs, f.dx * f.dy / 1e6
        del label, grid, f
    out = gpd.GeoDataFrame({"n": [n for n, _ in got]}, geometry=[g for _, g in got], crs=crs).dissolve("n")
    k = out.index.to_numpy()
    return gpd.GeoDataFrame({"derece": order[k], "alan_km2": count[k] * area}, geometry=out.geometry.make_valid().to_numpy(), crs=crs)


def ridges(layer, cells=1000, sea=None):
    """Sırt (su bölümü) çizgileri: komşu alt havzaların ortak sınırı. Dere yataklarına inen uçlar kesilir."""
    with raster.Scratch() as tmp:
        f = raster.Flow(layer, tmp, sea=sea)
        on, label, _ = _labels(f, tmp, cells)
        h, w, t, crs = f.h, f.w, f.t, f.crs
        near = np.zeros((h, w), bool)
        near.ravel()[on] = True
        near = ndimage.binary_dilation(near, iterations=2)
        skip = near | np.isnan(f.z.reshape(h, w))
        grid = label.reshape(h, w)
        r, c = np.nonzero((grid[:, 1:] != grid[:, :-1]) & ~skip[:, 1:] & ~skip[:, :-1])
        y, x = np.nonzero((grid[1:] != grid[:-1]) & ~skip[1:] & ~skip[:-1])
        ends = np.concatenate([np.column_stack([c + 1, r, c + 1, r + 1]), np.column_stack([x, y + 1, x + 1, y + 1])]).astype("float64")
        del label, grid, f
    if not len(ends):
        raise PaftaError("Bu eşikte sırt çizgisi oluşmadı. Eşiği düşür.")
    if len(ends) > 5_000_000:
        raise PaftaError("Çok fazla çizgi oluşuyor. Eşiği yükselt.")
    ends[:, [0, 2]], ends[:, [1, 3]] = t.c + ends[:, [0, 2]] * t.a, t.f + ends[:, [1, 3]] * t.e
    lines = shapely.get_parts(shapely.line_merge(shapely.multilinestrings(shapely.linestrings(ends.reshape(-1, 2, 2)))))
    cell = max(abs(t.a), abs(t.e))
    lines = shapely.simplify(lines[shapely.length(lines) >= 5 * cell], 1.5 * cell)
    if not len(lines):
        raise PaftaError("Bu eşikte sırt çizgisi oluşmadı. Eşiği düşür.")
    return gpd.GeoDataFrame({"no": np.arange(1, len(lines) + 1)}, geometry=lines, crs=crs)
