"""Görüntü işleme: bant indeksleri, birleştirme, mozaik, keskinleştirme, sınıflandırma, coğrafi referanslama, ortofoto."""
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from affine import Affine
from pyproj import CRS
from rasterio import features
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import calculate_default_transform, reproject
from rasterio.windows import Window
from scipy import ndimage

from .core import PaftaError
from .raster import NODATA, _finish, _limit, _masked, _open, _profile, _target, _windows

SAMPLE = 200_000
COLORS = ["#2a78b5", "#e07b39", "#3f9b62", "#c2436b", "#7a62b3", "#c9a227", "#21918c", "#8a6a5c", "#5b6b7a", "#d9534f",
          "#6aa84f", "#1f4e79", "#b983c9", "#a0a83a", "#4fb3bf", "#7f3b08"]


def _image(src, window=None, bands=None):
    """(bant, satır, sütun) ondalık dizi ve bütün bantları dolu olan hücrelerin maskesi."""
    data = src.read(bands, window=window, masked=True)
    ok = ~np.ma.getmaskarray(data).any(axis=0)
    out = data.filled(0).astype("float64")
    ok &= np.isfinite(out).all(axis=0)
    return out, ok


def _crs(src):
    return CRS.from_user_input(src.crs) if src.crs else None


def _sample(src, limit=SAMPLE, seed=0):
    """Görüntünün her yerinden eşit aralıklı örnek pikseller: (piksel, bant)."""
    step = max(1, int(np.sqrt(src.width * src.height / limit)))
    rng, parts = np.random.default_rng(seed), []
    for out, _, _ in _windows(src.width, src.height):
        data, ok = _image(src, out)
        x = data[:, ok]
        if x.shape[1]:
            keep = rng.random(x.shape[1]) < 1 / step**2 if step > 1 else slice(None)
            parts.append(x[:, keep].T)
    got = np.vstack(parts) if parts else np.zeros((0, src.count))
    if len(got) < 2:
        raise PaftaError("Görüntüde yeterli dolu piksel yok.")
    return got


def _write_classes(path, src, predict, names):
    """`predict((n, bant)) -> 1..k` sonucunu sınıflı raster olarak yazar."""
    with rasterio.open(path, "w", **_profile(src.width, src.height, src.transform, _crs(src), "int32", 0)) as dst:
        for out, _, _ in _windows(src.width, src.height):
            data, ok = _image(src, out)
            res = np.zeros(ok.shape, "int32")
            if ok.any():
                res[ok] = predict(data[:, ok].T)
            dst.write(res, 1, window=out)
        tag_classes(dst, [[i, n, COLORS[(i - 1) % len(COLORS)]] for i, n in enumerate(names, 1)])
    return _finish(path)


def tag_classes(dst, classes):
    dst.update_tags(1, PAFTA_SINIFLAR=json.dumps(classes, ensure_ascii=False))


# --- bantlar ---------------------------------------------------------------------------------
INDICES = {
    "NDVI (bitki örtüsü)": ("nir", "red", lambda b: (b["nir"] - b["red"]) / (b["nir"] + b["red"])),
    "SAVI (seyrek bitki)": ("nir", "red", lambda b: 1.5 * (b["nir"] - b["red"]) / (b["nir"] + b["red"] + 0.5)),
    "EVI (gür bitki)": ("nir", "red", "blue", lambda b: 2.5 * (b["nir"] - b["red"]) / (b["nir"] + 6 * b["red"] - 7.5 * b["blue"] + 1)),
    "GNDVI (yeşil bitki)": ("nir", "green", lambda b: (b["nir"] - b["green"]) / (b["nir"] + b["green"])),
    "NDWI (su)": ("green", "nir", lambda b: (b["green"] - b["nir"]) / (b["green"] + b["nir"])),
    "MNDWI (su, kısa dalga)": ("green", "swir", lambda b: (b["green"] - b["swir"]) / (b["green"] + b["swir"])),
    "NDBI (yapılaşma)": ("swir", "nir", lambda b: (b["swir"] - b["nir"]) / (b["swir"] + b["nir"])),
    "NDSI (kar)": ("green", "swir", lambda b: (b["green"] - b["swir"]) / (b["green"] + b["swir"])),
    "NBR (yangın; kısa dalga 2)": ("nir", "swir", lambda b: (b["nir"] - b["swir"]) / (b["nir"] + b["swir"])),
}
BAND_NAMES = {"blue": "Mavi", "green": "Yeşil", "red": "Kırmızı", "nir": "Yakın kızılötesi", "swir": "Kısa dalga kızılötesi"}


def index(layer, path, kind, bands, scale=1.0):
    """`bands`: {ad: bant numarası}. `scale`: piksel değerini yansımaya (0-1) çeviren çarpan; yalnızca SAVI ve EVI'yi etkiler."""
    *need, fn = INDICES[kind]
    path = _target(path, layer)
    with _open(layer) as src:
        for n in need:
            if not 1 <= int(bands[n]) <= src.count:
                raise PaftaError(f"{BAND_NAMES[n]} için {int(bands[n])}. bant yok; görüntüde {src.count} bant var.")
        numbers = [int(bands[n]) for n in need]
        if len(set(numbers)) < len(numbers):
            raise PaftaError("Her renk için ayrı bir bant seç.")
        with rasterio.open(path, "w", **_profile(src.width, src.height, src.transform, _crs(src))) as dst, np.errstate(all="ignore"):
            for out, _, _ in _windows(src.width, src.height):
                data, ok = _image(src, out, numbers)
                res = fn({n: data[i] * scale for i, n in enumerate(need)})
                dst.write(np.where(ok & np.isfinite(res), res, NODATA).astype("float32"), 1, window=out)
    return _finish(path)


def _same_grid(layers):
    """Rasterleri ilkinin ızgarasına oturtur; (açılanlar, okunacaklar) döndürür. Kapatmak çağırana düşer."""
    opened, views = [], []
    try:
        base = _open(layers[0])
        opened.append(base)
        views.append(base)
        for l in layers[1:]:
            src = _open(l)
            opened.append(src)
            if (src.crs is None) != (base.crs is None):
                raise PaftaError(f"{l.name} rasterinin koordinat sistemi tanımsız.")
            if (src.width, src.height) != (base.width, base.height) or src.crs != base.crs or \
                    not src.transform.almost_equals(base.transform, 1e-9):
                src = WarpedVRT(src, crs=base.crs, transform=base.transform, width=base.width, height=base.height,
                                resampling=Resampling.bilinear, **({} if src.nodata is not None else {"add_alpha": False}))
                opened.append(src)
            views.append(src)
    except Exception:
        for s in reversed(opened):
            s.close()
        raise
    return opened, views


def compose(layers, path):
    """Rasterlerin bütün bantlarını tek dosyada toplar."""
    if len(layers) < 2:
        raise PaftaError("En az iki raster seç.")
    path = _target(path, *layers)
    opened, views = _same_grid(layers)
    try:
        base, count = views[0], sum(v.count for v in views)
        dtype = np.result_type(*(v.dtypes[0] for v in views)).name
        nodata = next((v.nodata for v in views if v.nodata is not None), None)
        with _masked(), rasterio.open(path, "w", **_profile(base.width, base.height, base.transform, _crs(base), dtype, nodata, count)) as dst:
            for out, _, _ in _windows(base.width, base.height):
                parts = [_image(v, out) for v in views]
                ok = np.all([o for _, o in parts], axis=0)
                data = np.where(ok, np.vstack([d for d, _ in parts]), 0 if nodata is None else nodata)
                dst.write(data.astype(dtype), window=out)
                if nodata is None:
                    dst.write_mask(ok, window=out)
            n = 0
            for l, v in zip(layers, views):
                for b in range(1, v.count + 1):
                    n += 1
                    dst.set_band_description(n, f"{l.name} {b}" if v.count > 1 else l.name)
    finally:
        for s in reversed(opened):
            s.close()
    return _finish(path)


def extract(layer, path, text):
    """`3, 2, 1` gibi bir listeyle bantları seçer ve sıralar."""
    path = _target(path, layer)
    try:
        bands = [int(x) for x in text.replace(";", ",").split(",") if x.strip()]
    except ValueError:
        raise PaftaError("Bantları virgülle ayırarak yaz: 4, 3, 2") from None
    with _open(layer) as src:
        if not bands or min(bands) < 1 or max(bands) > src.count:
            raise PaftaError(f"Bantlar 1 ile {src.count} arasında olmalı.")
        with _masked(), rasterio.open(path, "w", **_profile(src.width, src.height, src.transform, _crs(src), src.dtypes[0], src.nodata,
                                                            len(bands))) as dst:
            for out, _, _ in _windows(src.width, src.height):
                dst.write(src.read(bands, window=out), window=out)
                if src.nodata is None:
                    dst.write_mask(src.dataset_mask(window=out) > 0, window=out)
    return _finish(path)


MOSAIC = {"üstteki görüntü": "first", "ortalama": "mean", "en büyük": "max", "en küçük": "min", "yumuşak geçiş": "blend"}


def mosaic(layers, path, method="üstteki görüntü"):
    """Komşu görüntüleri ilk rasterin koordinat sistemi ve hücre boyutuyla birleştirir."""
    if len(layers) < 2:
        raise PaftaError("En az iki raster seç.")
    path, how, opened = _target(path, *layers), MOSAIC[method], []
    try:
        base = _open(layers[0])
        opened.append(base)
        cell, boxes, views = (base.transform.a, -base.transform.e), [], []
        for l in layers:
            src = _open(l) if l is not layers[0] else base
            if src is not base:
                opened.append(src)
            if src.count != base.count:
                raise PaftaError(f"Bant sayıları farklı: {layers[0].name} {base.count}, {l.name} {src.count}.")
            if (src.crs is None) != (base.crs is None):
                raise PaftaError(f"{l.name} rasterinin koordinat sistemi tanımsız.")
            b = src.bounds if src.crs == base.crs else rasterio.warp.transform_bounds(src.crs, base.crs, *src.bounds)
            boxes.append(b)
            views.append(src)
        b = np.array(boxes)
        # ızgara ilk rasterinkine oturur
        c0, c1 = np.floor((b[:, 0].min() - base.transform.c) / cell[0] + 1e-6), np.ceil((b[:, 2].max() - base.transform.c) / cell[0] - 1e-6)
        r0, r1 = np.floor((base.transform.f - b[:, 3].max()) / cell[1] + 1e-6), np.ceil((base.transform.f - b[:, 1].min()) / cell[1] - 1e-6)
        w, h = int(c1 - c0), int(r1 - r0)
        if w * h > 4e9:
            raise PaftaError("Mozaik çok büyük olurdu. Görüntüler birbirinden çok uzak olabilir.")
        t = base.transform @ Affine.translation(c0, r0)
        dtype, nodata = base.dtypes[0], base.nodata
        with _masked(), rasterio.open(path, "w", **_profile(w, h, t, _crs(base), dtype, nodata, base.count)) as dst:
            for out, _, _ in _windows(w, h):
                _mosaic_block(dst, out, t, views, base, how, dtype, nodata)
    finally:
        for s in reversed(opened):
            s.close()
    return _finish(path)


def _mosaic_block(dst, out, t, views, base, how, dtype, nodata):
    size = (int(out.height), int(out.width))
    left, bottom, right, top = rasterio.windows.bounds(out, t)
    acc, weight = np.zeros((base.count, *size)), np.zeros(size)
    best = {"max": -np.inf, "min": np.inf}.get(how)
    if best is not None:
        acc[:] = best
    seen = np.zeros(size, bool)
    for src in views:
        b = src.bounds if src.crs == base.crs else rasterio.warp.transform_bounds(src.crs, base.crs, *src.bounds)
        if b[0] >= right or b[2] <= left or b[1] >= top or b[3] <= bottom:
            continue
        same = src.crs == base.crs and np.allclose([src.transform.a, src.transform.e], [base.transform.a, base.transform.e], rtol=1e-9) \
            and abs(((src.transform.c - t.c) / t.a + 1e-6) % 1) < 2e-6 and abs(((src.transform.f - t.f) / t.e + 1e-6) % 1) < 2e-6
        area = rasterio.windows.transform(out, t)
        with WarpedVRT(src, crs=base.crs, transform=area, width=size[1], height=size[0], add_alpha=src.nodata is None,
                       resampling=Resampling.nearest if same else Resampling.bilinear) as v:
            data = v.read(range(1, src.count + 1)).astype("float64")
            ok = v.dataset_mask() > 0
        if how == "first":
            put = ok & ~seen
            acc[:, put] = data[:, put]
        elif how == "max":
            acc = np.where(ok, np.maximum(acc, data), acc)
        elif how == "min":
            acc = np.where(ok, np.minimum(acc, data), acc)
        else:
            if how == "blend":  # ağırlık, görüntünün kendi kenarına uzaklıkla artar
                y, x = np.mgrid[0:size[0], 0:size[1]]
                px, py = area.c + (x + .5) * area.a, area.f + (y + .5) * area.e
                near = np.minimum.reduce([px - b[0], b[2] - px, py - b[1], b[3] - py])
                k = np.where(ok, np.maximum(near / abs(area.a), 1e-3), 0)
            else:
                k = ok.astype(float)
            acc += np.where(ok, data * k, 0)
            weight += k
        seen |= ok
    if how in ("mean", "blend"):
        acc = np.divide(acc, weight, out=np.zeros_like(acc), where=weight > 0)
    if "int" in dtype:
        info = np.iinfo(dtype)
        acc = np.clip(np.round(np.where(seen, acc, 0)), info.min, info.max)
    dst.write(np.where(seen, acc, 0 if nodata is None else nodata).astype(dtype), window=out)
    if nodata is None:
        dst.write_mask(seen, window=out)


def pansharpen(multi, pan, path):
    """Brovey yöntemi: renkli görüntünün oranlarını ayrıntılı tek bantlı görüntünün parlaklığına uygular."""
    path = _target(path, multi, pan)
    with _open(multi) as ms, _open(pan) as p:
        if p.count != 1:
            raise PaftaError("Pankromatik görüntü tek bantlı olmalı.")
        if ms.count < 3 or p.transform.a >= ms.transform.a and ms.crs == p.crs:
            raise PaftaError("Renkli görüntü en az üç bantlı, pankromatik görüntü ondan daha ayrıntılı olmalı.")
        if ms.crs is None or p.crs is None:
            raise PaftaError("İki görüntünün de koordinat sistemi tanımlı olmalı.")
        dtype = ms.dtypes[0]
        with _masked(), WarpedVRT(ms, crs=p.crs, transform=p.transform, width=p.width, height=p.height, resampling=Resampling.cubic,
                                  add_alpha=ms.nodata is None) as v, \
                rasterio.open(path, "w", **_profile(p.width, p.height, p.transform, _crs(p), dtype, ms.nodata, ms.count)) as dst:
            for out, _, _ in _windows(p.width, p.height):
                data = v.read(range(1, ms.count + 1), window=out).astype("float64")
                sharp = p.read(1, window=out, masked=True)
                ok = (v.dataset_mask(window=out) > 0) & ~np.ma.getmaskarray(sharp)
                mean = data.mean(axis=0)
                res = data * np.divide(sharp.filled(0).astype(float), mean, out=np.zeros_like(mean), where=mean > 0)
                if "int" in dtype:
                    res = np.clip(np.round(res), np.iinfo(dtype).min, np.iinfo(dtype).max)
                dst.write(np.where(ok, res, 0 if ms.nodata is None else ms.nodata).astype(dtype), window=out)
                if ms.nodata is None:
                    dst.write_mask(ok, window=out)
    return _finish(path)


def pca(layer, path, count=3):
    """Temel bileşenler; ilk bant en çok bilgiyi taşır."""
    path = _target(path, layer)
    with _open(layer) as src:
        count = int(count)
        if src.count < 2 or not 1 <= count <= src.count:
            raise PaftaError(f"Bileşen sayısı 1 ile {src.count} arasında, görüntü en az iki bantlı olmalı.")
        n, total, cross = 0, np.zeros(src.count), np.zeros((src.count, src.count))
        shift = _sample(src, 10_000).mean(0)
        for out, _, _ in _windows(src.width, src.height):
            data, ok = _image(src, out)
            x = data[:, ok].T - shift
            n, total, cross = n + len(x), total + x.sum(0), cross + x.T @ x
        mean = total / n
        values, vectors = np.linalg.eigh(cross / n - np.outer(mean, mean))
        vectors = vectors[:, np.argsort(values)[::-1][:count]]
        vectors *= np.sign(vectors[np.abs(vectors).argmax(0), np.arange(count)])
        with rasterio.open(path, "w", **_profile(src.width, src.height, src.transform, _crs(src), count=count)) as dst:
            for out, _, _ in _windows(src.width, src.height):
                data, ok = _image(src, out)
                res = np.full((count, *ok.shape), NODATA)
                res[:, ok] = ((data[:, ok].T - shift - mean) @ vectors).T
                dst.write(res.astype("float32"), window=out)
            values = np.sort(values)[::-1]
            for i in range(count):
                dst.set_band_description(i + 1, f"Bileşen {i + 1} (%{100 * values[i] / values.sum():.1f})")
    return _finish(path)


KERNELS = {
    "yumuşat": np.outer([1, 2, 1], [1, 2, 1]) / 16,
    "keskinleştir": np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], float),
    "kenar (Laplace)": np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], float),
    "kenar (Sobel)": None,
}


def convolve(layer, path, kind="keskinleştir"):
    path = _target(path, layer)
    with _open(layer) as src, rasterio.open(path, "w", **_profile(src.width, src.height, src.transform, _crs(src), count=src.count)) as dst:
        for out, read, cut in _windows(src.width, src.height, 1):
            data, ok = _image(src, read)
            res = np.empty_like(data)
            for i, band in enumerate(data):
                # boş hücreler en yakın dolu değerle doldurulur ki sınırda sahte kenar oluşmasın
                if not ok.all() and ok.any():
                    band = band[tuple(ndimage.distance_transform_edt(~ok, return_distances=False, return_indices=True))]
                if KERNELS[kind] is None:
                    res[i] = np.hypot(ndimage.sobel(band, 0, mode="nearest"), ndimage.sobel(band, 1, mode="nearest"))
                else:
                    res[i] = ndimage.convolve(band, KERNELS[kind], mode="nearest")
            dst.write(np.where(ok, res, NODATA)[(slice(None), *cut)].astype("float32"), window=out)
    return _finish(path)


def change(before, after, path, threshold=2.0):
    """İki tarihin ilk bant farkı. Ortalamadan `threshold` standart sapma uzaklaşan hücreler azalma ya da artıştır."""
    path = _target(path, before, after)
    opened, (a, b) = _same_grid([before, after])
    try:
        n, total, square = 0, 0.0, 0.0
        for out, _, _ in _windows(a.width, a.height):
            (x, ox), (y, oy) = _image(a, out, [1]), _image(b, out, [1])
            d = (y - x)[0][ox & oy]
            n, total, square = n + len(d), total + d.sum(), square + (d * d).sum()
        if not n:
            raise PaftaError("İki raster örtüşmüyor.")
        mean = total / n
        limit = threshold * np.sqrt(max(square / n - mean**2, 0))
        with rasterio.open(path, "w", **_profile(a.width, a.height, a.transform, _crs(a), "int32", 0)) as dst:
            for out, _, _ in _windows(a.width, a.height):
                (x, ox), (y, oy) = _image(a, out, [1]), _image(b, out, [1])
                d = (y - x)[0] - mean
                res = np.where(d < -limit, 1, np.where(d > limit, 3, 2))
                dst.write(np.where(ox & oy, res, 0).astype("int32"), 1, window=out)
            tag_classes(dst, [[1, "Azalma", "#c0392b"], [2, "Değişmedi", "#e5e7ea"], [3, "Artış", "#2e8b57"]])
    finally:
        for s in reversed(opened):
            s.close()
    return _finish(path)


# --- sınıflandırma ---------------------------------------------------------------------------
def cluster(layer, path, classes=6):
    """Eğitim verisi olmadan benzer pikselleri kümeler (k-ortalama)."""
    from sklearn.cluster import KMeans
    path, k = _target(path, layer), int(classes)
    if not 2 <= k <= 100:
        raise PaftaError("Sınıf sayısı 2 ile 100 arasında olmalı.")
    with _open(layer) as src:
        x = _sample(src)
        mean, std = x.mean(0), np.where(x.std(0) > 0, x.std(0), 1)
        if len(np.unique(x, axis=0)) < k:
            raise PaftaError("Görüntüde bu kadar farklı değer yok. Sınıf sayısını azalt.")
        fit = KMeans(k, n_init=3, random_state=0).fit((x - mean) / std)
        order = np.argsort(fit.cluster_centers_.mean(1))  # koyudan açığa numaralanır
        rank = np.empty(k, int)
        rank[order] = np.arange(1, k + 1)
        centers = fit.cluster_centers_

        def predict(v):
            out = np.empty(len(v), "int32")
            for i in range(0, len(v), 500_000):
                d = ((v[i:i + 500_000, None] - mean) / std - centers) if k * v.shape[1] < 64 else None
                out[i:i + 500_000] = rank[(d**2).sum(2).argmin(1) if d is not None else fit.predict((v[i:i + 500_000] - mean) / std)]
            return out
        return _write_classes(path, src, predict, [f"Sınıf {i}" for i in range(1, k + 1)])


CLASSIFIERS = ("rastgele orman", "en büyük olasılık", "destek vektör", "en yakın ortalama", "en yakın komşu", "gradyan artırma")


def _training(src, training, field, least=2):
    """Eğitim nesnelerinin altındaki pikseller: (piksel, bant), kod, sınıf adları."""
    gdf = training.subset()
    gdf = gdf[gdf[field].notna() & gdf.geometry.notna() & ~gdf.geometry.is_empty]
    if src.crs is not None and gdf.crs is not None:
        gdf = gdf.to_crs(_crs(src))
    names = sorted(gdf[field].astype(str).unique())
    if len(names) < least:
        raise PaftaError("Eğitim katmanında en az iki farklı sınıf olmalı." if least > 1 else "Örnek katmanı boş.")
    codes = {n: i for i, n in enumerate(names, 1)}
    x, y = [], []
    for geom, name in zip(gdf.geometry, gdf[field].astype(str)):
        b = geom.bounds
        c0, r1 = ~src.transform @ (b[0], b[1])
        c1, r0 = ~src.transform @ (b[2], b[3])
        c0, r0 = max(0, int(np.floor(c0))), max(0, int(np.floor(r0)))
        c1, r1 = min(src.width, int(np.floor(c1)) + 1), min(src.height, int(np.floor(r1)) + 1)
        if c1 <= c0 or r1 <= r0:
            continue
        w = Window(c0, r0, c1 - c0, r1 - r0)
        data, ok = _image(src, w)
        inside = features.geometry_mask([geom], ok.shape, src.window_transform(w), invert=True, all_touched=geom.geom_type in ("Point", "MultiPoint"))
        ok &= inside
        x.append(data[:, ok].T)
        y.append(np.full(int(ok.sum()), codes[name]))
    x, y = np.vstack(x) if x else np.zeros((0, src.count)), np.concatenate(y) if y else np.zeros(0, int)
    small = [n for n, c in codes.items() if (y == c).sum() < 2]
    if small:
        raise PaftaError(f"Bu sınıfların altında yeterli piksel yok: {', '.join(small)}")
    return x, y, names


def _unique_rows(v):
    """np.unique(axis=0) karşılığı; küçük tamsayı bantlarda satırı tek sayıya paketleyerek hızlanır."""
    lo, span = v.min(0), np.ptp(v, axis=0) + 1
    if np.prod(span) < 2**62 and (v[:1000] == np.round(v[:1000])).all() and (v == np.round(v)).all():
        code = np.zeros(len(v), "int64")
        for b in range(v.shape[1]):
            code = code * int(span[b]) + (v[:, b] - lo[b]).astype("int64")
        _, first, back = np.unique(code, return_index=True, return_inverse=True)
        return v[first], back
    if len(v) > 100_000 and len(np.unique(v[:20_000], axis=0)) > 15_000:
        return v, np.arange(len(v))  # neredeyse hepsi farklı: sıralamak boşuna
    return np.unique(v, axis=0, return_inverse=True)


def estimator(method, x, y, count):
    """Ölçeklenmiş (piksel, bant) örnekler için boş sınıflandırıcı."""
    from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.kernel_approximation import Nystroem
    from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
    from sklearn.pipeline import make_pipeline
    from sklearn.svm import LinearSVC
    if method == "en büyük olasılık" and min(np.bincount(y)[1:]) <= x.shape[1]:
        raise PaftaError("En büyük olasılık için her sınıfta bant sayısından çok örnek gerekir. Örnek alanları büyüt.")
    return {"rastgele orman": lambda: RandomForestClassifier(100, n_jobs=-1, random_state=0, min_samples_leaf=min(2, max(1, len(y) // 20))),
            "en büyük olasılık": lambda: QuadraticDiscriminantAnalysis(priors=np.full(count, 1 / count), reg_param=1e-4),
            # çekirdek yaklaşığı: tahmin süresi örnek sayısına bağlı kalmaz
            "destek vektör": lambda: make_pipeline(Nystroem(gamma=1 / x.shape[1], n_components=min(200, len(x)), random_state=0), LinearSVC(C=10)),
            "en yakın ortalama": NearestCentroid,
            "en yakın komşu": lambda: KNeighborsClassifier(min(5, len(y)), algorithm="kd_tree" if x.shape[1] < 12 else "auto", n_jobs=-1),
            "gradyan artırma": lambda: HistGradientBoostingClassifier(random_state=0, min_samples_leaf=min(20, max(1, len(y) // 10)))}[method]()


def classify(layer, path, training, field, method="rastgele orman", other=None):
    """Örnek alanlardan öğrenip bütün görüntüyü (ya da aynı bantlı `other` görüntüsünü) sınıflandırır."""
    path = _target(path, layer, other)
    with _open(layer) as src:
        x, y, names = _training(src, training, field)
        bands = src.count
    rng = np.random.default_rng(0)
    most = {"destek vektör": 3000, "en yakın komşu": 5000}.get(method, 20000)  # sınıf başına
    keep = np.concatenate([rng.permutation(np.flatnonzero(y == c))[:most] for c in np.unique(y)])
    x, y = x[keep], y[keep]
    mean, std = x.mean(0), np.where(x.std(0) > 0, x.std(0), 1)
    model = estimator(method, x, y, len(names)).fit((x - mean) / std, y)

    def predict(v):  # yinelenen piksel değerleri bir kez hesaplanır
        unique, back = _unique_rows(v)
        got = np.concatenate([model.predict((unique[i:i + 200_000] - mean) / std) for i in range(0, len(unique), 200_000)])
        return got[back.ravel()]
    with _open(other or layer) as src:
        if src.count != bands:
            raise PaftaError(f"Örneklerin görüntüsünde {bands}, uygulanacak görüntüde {src.count} bant var. İkisi aynı olmalı.")
        return _write_classes(path, src, predict, names)


def accuracy(classified, reference, field):
    """Hata matrisi: satırlar haritadaki, sütunlar gerçek sınıf. Genel doğruluk ve kappa son satırlardadır."""
    if not classified.raster_classes:
        raise PaftaError("Bu araç sınıflı bir raster ister. Önce görüntüyü sınıflandır.")
    names = {int(v): n for v, n, _ in classified.raster_classes}
    with _open(classified) as src:
        x, y, truth = _training(src, reference, field)
    said = np.array([names.get(int(v), "?") for v in x[:, 0]])
    real = np.array([truth[c - 1] for c in y])
    every = sorted({*names.values(), *truth})
    m = np.array([[int(((said == a) & (real == b)).sum()) for b in every] for a in every])
    n, right = m.sum(), np.trace(m)
    chance = (m.sum(0) * m.sum(1)).sum() / n**2
    kappa = (right / n - chance) / (1 - chance) if chance < 1 else 1.0
    with np.errstate(all="ignore"):
        user, producer = np.diag(m) / m.sum(1) * 100, np.diag(m) / m.sum(0) * 100
    table = pd.DataFrame(m, columns=[f"gerçek_{e}" for e in every]).astype("float64")
    table.insert(0, "harita", every)
    table["kullanıcı_doğruluğu"] = user
    foot = pd.DataFrame([["Üretici doğruluğu (%)", *producer, np.nan], ["Genel doğruluk (%)", 100 * right / n, *[np.nan] * len(every)],
                         ["Kappa", kappa, *[np.nan] * len(every)]], columns=table.columns)
    table = pd.concat([table, foot], ignore_index=True)
    return gpd.GeoDataFrame(table, geometry=[None] * len(table))


def segment(layer, size=200, compact=10.0):
    """Görüntüyü benzer komşu piksellerden oluşan alanlara böler; bant ortalamalarını tabloya yazar."""
    from skimage.segmentation import slic
    with _open(layer) as src:
        _limit(src.width * 2, src.height)
        data, ok = _image(src)
        t, crs = src.transform, _crs(src)
    if ok.sum() < 4 or size < 4:
        raise PaftaError("Görüntü çok küçük ya da parça boyutu 4 pikselden az.")
    lo, hi = np.percentile(data[:, ok], [2, 98], axis=1)
    scaled = np.clip((data - lo[:, None, None]) / np.where(hi > lo, hi - lo, 1)[:, None, None], 0, 1)
    labels = slic(np.moveaxis(scaled, 0, -1), max(1, int(ok.sum() / size)), compact / 100, mask=ok, start_label=1, channel_axis=-1)
    parts = {}
    for geom, code in features.shapes(labels.astype("int32"), labels > 0, 4, t):
        parts.setdefault(int(code), []).append(shapely.geometry.shape(geom))
    codes = sorted(parts)
    count = ndimage.sum_labels(ok, labels, codes)
    out = {"piksel": count.astype(int)}
    for b in range(len(data)):
        out[f"bant{b + 1}"] = ndimage.mean(data[b], labels, codes)
    return gpd.GeoDataFrame(out, geometry=[shapely.unary_union(parts[c]) for c in codes], crs=crs)


# --- derin öğrenme ---------------------------------------------------------------------------------
def infer(layer, path, model_path, scale=1 / 255, names="", tile=512, overlap=64):
    """ONNX bölütleme modeli. Girdi (1, bant, satır, sütun), çıktı (1, sınıf, satır, sütun) olmalıdır."""
    import onnxruntime as ort
    path = _target(path, layer)
    if not Path(model_path).is_file():
        raise PaftaError(f"Model dosyası yok: {model_path}")
    try:
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        net = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
    except Exception as exc:
        raise PaftaError(f"Model açılamadı: {exc}") from exc
    entry, shape = net.get_inputs()[0], net.get_inputs()[0].shape
    if len(shape) != 4:
        raise PaftaError(f"Modelin girdisi (1, bant, satır, sütun) biçiminde olmalı; bu model {shape} istiyor.")
    th, tw = (s if isinstance(s, int) else int(tile) for s in shape[2:])
    kind = {"tensor(float)": "float32", "tensor(float16)": "float16", "tensor(uint8)": "uint8"}.get(entry.type)
    if kind is None:
        raise PaftaError(f"Modelin girdi türü desteklenmiyor: {entry.type}")
    labels = [n.strip() for n in names.split(",") if n.strip()]
    with _open(layer) as src:
        count = shape[1] if isinstance(shape[1], int) else src.count
        if src.count < count:
            raise PaftaError(f"Model {count} bant istiyor; görüntüde {src.count} bant var.")
        pad = min(int(overlap), th // 4, tw // 4)
        found = 0
        with rasterio.open(path, "w", **_profile(src.width, src.height, src.transform, _crs(src), "int32", 0)) as dst:
            for r in range(0, src.height, th - 2 * pad):
                for c in range(0, src.width, tw - 2 * pad):
                    w = Window(c - pad, r - pad, tw, th)
                    data = src.read(range(1, count + 1), window=w, boundless=True, fill_value=0).astype("float32")
                    ok = src.dataset_mask(window=w, boundless=True) > 0
                    try:
                        got = net.run(None, {entry.name: (data * scale if kind != "uint8" else data)[None].astype(kind)})[0]
                    except Exception as exc:
                        raise PaftaError(f"Model bu görüntüyle çalışmadı: {exc}") from exc
                    if got.ndim != 4 or got.shape[2:] != (th, tw):
                        raise PaftaError(f"Modelin çıktısı (1, sınıf, {th}, {tw}) olmalı; gelen {got.shape}.")
                    res = got[0].argmax(0) + 1 if got.shape[1] > 1 else (got[0, 0] > 0.5) + 1
                    found = max(found, got.shape[1], 2)
                    h, wd = min(th - 2 * pad, src.height - r), min(tw - 2 * pad, src.width - c)
                    cut = np.where(ok, res, 0)[pad:pad + h, pad:pad + wd]
                    dst.write(cut.astype("int32"), 1, window=Window(c, r, wd, h))
            labels += [f"Sınıf {i}" for i in range(len(labels) + 1, found + 1)]
            tag_classes(dst, [[i, labels[i - 1], COLORS[(i - 1) % len(COLORS)]] for i in range(1, found + 1)])
    return _finish(path)


# --- coğrafi referanslama ------------------------------------------------------------------------------
TRANSFORMS = {"benzerlik (kaydır, döndür, ölçekle)": 2, "1. derece (afin)": 3, "2. derece": 6, "3. derece": 10, "ince levha (esnek)": 3}


class Fit:
    """Noktalardan dönüşüm. `to_map(piksel)` ve `to_pixel(harita)`; ikisi ayrı ayrı uydurulur."""

    def __init__(self, pixel, world, kind):
        pixel, world = np.asarray(pixel, float).reshape(-1, 2), np.asarray(world, float).reshape(-1, 2)
        need = TRANSFORMS[kind]
        if len(pixel) < need:
            raise PaftaError(f"Bu dönüşüm için en az {need} nokta gerekir; {len(pixel)} nokta var.")
        self.kind = kind
        self.to_map, self.to_pixel = self._fit(pixel, world), self._fit(world, pixel)
        if kind in ("2. derece", "3. derece"):  # ters polinom yaklaşıktır; asıl dönüşüme göre düzeltilir
            forward, rough = self.to_map, self.to_pixel

            def refined(w):
                p = rough(w)
                for _ in range(3):
                    p = p + rough(2 * w - forward(p)) - rough(w)
                return p
            self.to_pixel = refined
        self.errors = np.hypot(*(self.to_map(pixel) - world).T)
        self.rms = float(np.sqrt((self.errors**2).mean()))

    def _terms(self, p):
        x, y = p.T
        order = {"1. derece (afin)": 1, "2. derece": 2, "3. derece": 3}[self.kind]
        return np.column_stack([x**i * y**j for d in range(order + 1) for i in range(d, -1, -1) for j in [d - i]])

    def _fit(self, a, b):
        ca, sa = a.mean(0), max(np.ptp(a, axis=0).max(), 1e-12)
        cb = b.mean(0)
        u, v = (a - ca) / sa, b - cb
        if self.kind == "ince levha (esnek)":
            from scipy.interpolate import RBFInterpolator
            if len(np.unique(u, axis=0)) < len(u) or np.linalg.matrix_rank(np.c_[np.ones(len(u)), u], 1e-9) < 3:
                raise PaftaError("Noktalar aynı yerde ya da tek doğru üzerinde olamaz.")
            fn = RBFInterpolator(u, v, kernel="thin_plate_spline", degree=1)
            return lambda p: np.concatenate([fn((p[i:i + 200_000] - ca) / sa) for i in range(0, len(p), 200_000)]) + cb
        if self.kind.startswith("benzerlik"):
            # görüntüde satırlar aşağı doğru artar; yansıma (y ekseni ters) da çözüme katılır
            best = None
            for s in (1, -1):
                z, w = u[:, 0] + 1j * s * u[:, 1], v[:, 0] + 1j * v[:, 1]
                m = np.column_stack([z, np.ones(len(z))])
                k, *_ = np.linalg.lstsq(m, w, rcond=None)
                err = abs(m @ k - w).sum()
                flip = s == -1
                if best is None or err < best[0] - 1e-9 or (abs(err - best[0]) <= 1e-9 and flip):
                    best = err, s, k
            _, s, k = best
            if abs(k[0]) < 1e-15:
                raise PaftaError("Noktalar aynı yerde olamaz.")

            def similar(p):
                q = (p - ca) / sa
                w = (q[:, 0] + 1j * s * q[:, 1]) * k[0] + k[1]
                return np.column_stack([w.real, w.imag]) + cb
            return similar
        m = self._terms(u)
        k, _, rank, _ = np.linalg.lstsq(m, v, rcond=1e-10)
        if rank < m.shape[1]:
            raise PaftaError("Noktalar dağınık değil: aynı yerde ya da tek doğru üzerinde olamaz.")
        return lambda p: self._terms((p - ca) / sa) @ k + cb


def georeference(layer, path, pixel, world, crs, kind="1. derece (afin)", smooth=True):
    """Görüntüyü denetim noktalarına oturtur. `pixel`: (sütun, satır), `world`: harita koordinatları."""
    path = _target(path, layer)
    fit = Fit(pixel, world, kind)
    with rasterio.open(layer.raster) as src:
        n = 40
        edge = np.linspace(0, 1, n)
        rim = np.vstack([np.c_[edge, 0 * edge], np.c_[edge, 0 * edge + 1], np.c_[0 * edge, edge], np.c_[0 * edge + 1, edge]])
        at = fit.to_map(rim * [src.width, src.height])
        x0, y0, x1, y1 = *at.min(0), *at.max(0)
        mid = fit.to_map(np.array([[0, 0], [1, 0], [0, 1]]) + [src.width / 2, src.height / 2])
        cell = float(np.sqrt(abs(np.linalg.det(mid[1:] - mid[0]))))
        if not np.isfinite([x0, y0, x1, y1, cell]).all() or cell <= 0:
            raise PaftaError("Dönüşüm bozuk sonuç verdi. Noktaları denetle.")
        w, h = int(np.ceil((x1 - x0) / cell)), int(np.ceil((y1 - y0) / cell))
        if w * h > 50 * src.width * src.height:
            raise PaftaError("Dönüşüm görüntüyü aşırı büyütüyor. Noktaları denetle ya da daha düşük dereceli bir dönüşüm seç.")
        t = Affine(cell, 0, x0, 0, -cell, y1)
        dtype, nodata = src.dtypes[0], src.nodata
        with _masked(), rasterio.open(path, "w", **_profile(w, h, t, crs, dtype, nodata, src.count)) as dst:
            dst.colorinterp = src.colorinterp
            if src.count == 1 and dtype == "uint8":
                try:
                    dst.write_colormap(1, src.colormap(1))
                    smooth = False  # renk tablolu görüntüde ara değer olmaz
                except ValueError:
                    pass
            for out, _, _ in _windows(w, h):
                y, x = np.mgrid[out.row_off:out.row_off + out.height, out.col_off:out.col_off + out.width]
                p = fit.to_pixel(np.column_stack([(x0 + (x.ravel() + .5) * cell), (y1 - (y.ravel() + .5) * cell)]))
                col, row = p.T - 0.5
                inside = (col > -0.5) & (col < src.width - 0.5) & (row > -0.5) & (row < src.height - 0.5)
                res = np.zeros((src.count, len(col)))
                if inside.any():
                    c0, c1 = max(0, int(col[inside].min()) - 1), min(src.width, int(col[inside].max()) + 3)
                    r0, r1 = max(0, int(row[inside].min()) - 1), min(src.height, int(row[inside].max()) + 3)
                    data = src.read(window=Window(c0, r0, c1 - c0, r1 - r0), masked=True)
                    at = np.vstack([row[inside] - r0, col[inside] - c0])
                    gone = ndimage.map_coordinates(np.ma.getmaskarray(data).any(0).astype("uint8"), np.round(at).astype(int), order=0, mode="nearest")
                    for b in range(src.count):
                        res[b, inside] = ndimage.map_coordinates(data.data[b].astype("float64"), at, order=1 if smooth else 0, mode="nearest")
                    inside[np.flatnonzero(inside)[gone > 0]] = False
                if "int" in dtype:
                    res = np.round(res)
                shape = (int(out.height), int(out.width))
                dst.write(np.where(inside, res, 0 if nodata is None else nodata).reshape(src.count, *shape).astype(dtype), window=out)
                if nodata is None:
                    dst.write_mask(inside.reshape(shape), window=out)
    return _finish(path)


def orthorectify(layer, path, dem, crs, cell=0.0):
    """Uydu görüntüsünü içindeki RPC katsayıları ve yükseklik verisiyle araziye oturtur."""
    path = _target(path, layer, dem)
    with rasterio.open(layer.raster) as src:
        if src.rpcs is None:
            raise PaftaError("Görüntüde RPC katsayısı yok. Bu araç uydu görüntüleri içindir; drone fotoğrafında kullanılamaz. "
                             "Elinde denetim noktası varsa “Coğrafi referansla” aracını kullan.")
        dst_crs = rasterio.crs.CRS.from_wkt(crs.to_wkt())
        opts = {"RPC_DEM": str(dem.raster), "RPC_DEMINTERPOLATION": "bilinear"} if dem is not None else {}
        t, w, h = calculate_default_transform(rasterio.crs.CRS.from_epsg(4326), dst_crs, src.width, src.height, rpcs=src.rpcs,
                                              resolution=cell or None, **opts)
        dtype = src.dtypes[0]
        nodata = src.nodata if src.nodata is not None else 0
        with rasterio.open(path, "w", **_profile(w, h, t, crs, dtype, nodata, src.count)) as dst:
            for b in range(1, src.count + 1):
                reproject(rasterio.band(src, b), rasterio.band(dst, b), rpcs=src.rpcs, src_crs=rasterio.crs.CRS.from_epsg(4326),
                          dst_transform=t, dst_crs=dst_crs, dst_nodata=nodata, resampling=Resampling.bilinear, **opts)
    return _finish(path)
