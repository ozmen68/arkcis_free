"""Yükseklik modelini elle düzeltme: çizilen alanın içini değiştirir. Özgün dosyaya dokunmaz, çalışma kopyasında ilerler."""
import shutil
from pathlib import Path

import numpy as np
import rasterio
import shapely
from rasterio import features
from rasterio.windows import Window

from . import raster
from .core import PaftaError, open_raster

DO = {"Çevresinden doldur (bina, ağaç, hata sil)": "fill", "Düzle: verilen kota getir": "flat", "Düzle: kenar kotlarının ortalamasına getir": "mean",
      "Yükselt ya da alçalt": "shift", "Yumuşat": "smooth", "En az bu kot olsun (set, dolgu)": "least", "En çok bu kot olsun (kazı, yatak)": "most"}
NEEDS = ("flat", "shift", "least", "most")
LIMIT = 25_000_000


def copy(layer, path):
    """Çalışma kopyası: 32 bit ondalık, özetsiz (düzenleme hızlı olsun)."""
    if not layer.raster or layer.online:
        raise PaftaError("Bilgisayarındaki bir yükseklik rasteri seç.")
    return raster._by_block(layer, path, lambda z, *_: z)


class Session:
    """Bir çalışma kopyasındaki değişiklikler; her adım geri alınabilir."""

    def __init__(self, path):
        self.path, self.done, self.undone = str(path), [], []

    def change(self, shape, what, value=0.0, blend=0.0):
        """shape: rasterin sisteminde alan. blend: sınırda yumuşak geçiş (m, veri biriminde). Değişen hücre sayısını döndürür."""
        if shape is None or shape.is_empty or shape.area == 0:
            raise PaftaError("Önce değiştirilecek alanı çiz.")
        with rasterio.open(self.path, "r+") as dst:
            win = self._window(dst, shape, blend)
            t = dst.window_transform(win)
            old = dst.read(1, window=win)
            z = np.where(old == dst.nodata, np.nan, old).astype("float64")
            inside = features.rasterize([shape], z.shape, transform=t, dtype="uint8") > 0
            if not inside.any():
                raise PaftaError("Çizilen alan bir hücreden küçük. Biraz daha büyük çiz.")
            new = _edit(z, inside, what, float(value))
            if blend > 0:
                from scipy import ndimage
                far = ndimage.distance_transform_edt(inside, sampling=(abs(t.e), abs(t.a)))
                share = np.clip(far / blend, 0, 1)
                new = np.where(inside & np.isfinite(z), z + (new - z) * share, new)
            out = np.where(np.isnan(new), dst.nodata, new).astype(dst.dtypes[0])
            count = int((out != old).sum())
            if not count:
                raise PaftaError("Bu işlem hiçbir hücreyi değiştirmedi.")
            dst.write(out, 1, window=win)
        self.done.append((win, old))
        self.undone.clear()
        self._overviews(win)
        return count

    def _window(self, dst, shape, blend):
        x0, y0, x1, y1 = shape.bounds
        (ca, ra), (cb, rb) = ~dst.transform * (x0, y1), ~dst.transform * (x1, y0)
        pad = 3
        r0, c0, r1, c1 = max(0, int(ra) - pad), max(0, int(ca) - pad), min(dst.height, int(rb) + pad + 1), min(dst.width, int(cb) + pad + 1)
        if r1 <= r0 or c1 <= c0:
            raise PaftaError("Çizilen alan yükseklik modelinin dışında.")
        if (r1 - r0) * (c1 - c0) > LIMIT:
            raise PaftaError("Çizilen alan çok büyük (en çok 25 milyon hücre). Daha küçük parçalarla ilerle.")
        return Window(c0, r0, c1 - c0, r1 - r0)

    def _swap(self, source, target):
        if not source:
            return False
        win, data = source.pop()
        with rasterio.open(self.path, "r+") as dst:
            target.append((win, dst.read(1, window=win)))
            dst.write(data, 1, window=win)
        self._overviews(win)
        return True

    def undo(self):
        return self._swap(self.done, self.undone)

    def redo(self):
        return self._swap(self.undone, self.done)

    def _overviews(self, _win):
        with rasterio.open(self.path, "r+") as dst:
            levels = dst.overviews(1)
            if levels:
                dst.build_overviews(levels, rasterio.enums.Resampling.average)

    def save(self, path):
        if Path(path).suffix.lower() not in (".tif", ".tiff"):
            raise PaftaError("Dosyanın uzantısı .tif olmalı.")
        shutil.copyfile(self.path, path)
        return open_raster(path)


def _edit(z, inside, what, value):
    ring = _ring(inside) & np.isfinite(z)
    new = z.copy()
    if what in ("fill", "mean") and not ring.any():
        raise PaftaError("Alanın çevresinde yüksekliği bilinen hücre yok.")
    if what == "fill":
        new[inside] = _fill(z, inside, ring)
    elif what == "flat":
        new[inside] = value
    elif what == "mean":
        new[inside] = z[ring].mean()
    elif what == "shift":
        new[inside] = z[inside] + value
    elif what == "least":
        new[inside] = np.fmax(z[inside], value)
    elif what == "most":
        new[inside] = np.fmin(z[inside], value)
    elif what == "smooth":
        from scipy import ndimage
        ok = np.isfinite(z)
        a = ndimage.gaussian_filter(np.where(ok, z, 0), 2)
        b = ndimage.gaussian_filter(ok.astype("float64"), 2)
        new = np.where(inside & ok, a / np.maximum(b, 1e-9), z)
    else:
        raise PaftaError(f"Bilinmeyen işlem: {what}")
    return new


def _ring(inside):
    from scipy import ndimage
    return ndimage.binary_dilation(inside, np.ones((3, 3), bool)) & ~inside


def _fill(z, inside, ring):
    """Laplace yüzeyi: kenar kotlarına oturan, içeride tepe ya da çukur üretmeyen en düzgün yüzey."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    where = np.full(z.shape, -1, "int64")
    n = int(inside.sum())
    if n > 1_000_000:
        raise PaftaError("Doldurulacak alan çok büyük (en çok 1 milyon hücre).")
    where[inside] = np.arange(n)
    r, c = np.nonzero(inside)
    i, j, diag, b = [], [], np.zeros(n), np.zeros(n)
    for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        y, x = r + dr, c + dc
        ok = (y >= 0) & (x >= 0) & (y < z.shape[0]) & (x < z.shape[1])
        k = np.flatnonzero(ok)
        y, x = y[ok], x[ok]
        near, edge = inside[y, x], ring[y, x]
        i.append(k[near]); j.append(where[y[near], x[near]])
        np.add.at(diag, k[near | edge], 1)
        np.add.at(b, k[edge], z[y[edge], x[edge]])
    diag[diag == 0] = 1
    i, j = np.concatenate(i), np.concatenate(j)
    a = coo_matrix((np.r_[-np.ones(len(i)), diag + 1e-12], (np.r_[i, np.arange(n)], np.r_[j, np.arange(n)])), (n, n)).tocsc()
    return spsolve(a, b)


def polygon(points):
    s = shapely.Polygon(points) if len(points) > 2 else shapely.Polygon()
    return s if s.is_valid else shapely.make_valid(s)
