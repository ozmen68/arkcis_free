"""Su baskını: her hücrenin hangi su düzeyinde su altında kaldığını bir kez hesaplar; bütün düzeyler o rasterden okunur.

Baskın rasteri iki bantlıdır. 1: hücrenin su altında kaldığı en düşük düzey; 2: derinliğin ölçüldüğü taban. Düzey L iken
1. bandı L'den küçük ya da eşit olan hücreler sudadır ve derinlik L - tabandır. PAFTA_SU etiketi düzeyin neye göre olduğunu yazar."""
import json

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio import features

from . import kernels, raster
from .core import CRS, PaftaError

TAG = "PAFTA_SU"
BINS = 2000


def _write(path, h, w, t, crs, first, base, mode, unit_area):
    """first ve base: (h, w) diziler; ulaşılamayan hücreler boş kalır."""
    low, high = np.inf, -np.inf
    with rasterio.open(path, "w", **raster._profile(w, h, t, crs, count=2)) as dst:
        for out, _, _ in raster._windows(w, h):
            at = out.toslices()
            a, b = first[at], base[at]
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.any():
                low, high = min(low, float(a[ok].min())), max(high, float(a[ok].max()))
            dst.write(raster._pack(np.where(ok, a, np.nan), "float32", raster.NODATA), 1, window=out)
            dst.write(raster._pack(np.where(ok, b, np.nan), "float32", raster.NODATA), 2, window=out)
        if not np.isfinite(low):
            raise PaftaError("Su hiçbir yere ulaşmıyor. Kaynağın yükseklik rasterinin üzerinde olduğunu denetle.")
        dst.update_tags(**{TAG: json.dumps({"tür": mode, "alt": low, "üst": high, "alan": unit_area})})
        dst.set_band_description(1, "su altında kaldığı düzey")
        dst.set_band_description(2, "taban")
    return raster._finish(path)


def rising(dem, path, source=None, now=None):
    """Deniz, göl, baraj ya da taşma noktasından yükselen su. Kaynak yoksa çukurlar dahil her alçak yer sayılır.

    now: bugünkü su düzeyi; o düzeyde zaten su olan yerler (denizin, gölün kendisi) sayılmaz."""
    path = raster._target(path, dem)
    with raster.Scratch() as tmp:
        z, h, w, t, crs = raster._load(dem, tmp)
        if source is None:
            first = z
        else:
            start = raster._cells(source, t, (h, w), crs)
            start = start[np.isfinite(z[start])]
            if not len(start):
                raise PaftaError("Su kaynağı yükseklik rasterinin dışında ya da boş hücrede.")
            first = tmp.array(h * w, z.dtype)
            first[:] = np.inf
            kernels.flood(z, h, w, start, first)
        if now is not None:
            if first is z:
                first = tmp.array(h * w, z.dtype)
                first[:] = z
            for r in range(0, h * w, w * 256):
                part = first[r:r + w * 256]
                part[part <= now] = np.inf
        with raster._open(dem) as src:
            dx, dy = raster._cell_metres(src, rasterio.windows.Window(0, h // 2, 1, 1))
        return _write(path, h, w, t, crs, first.reshape(h, w), z.reshape(h, w), "kot", float(dx[0]) * float(dy[0]))


def river(dem, path, cells=1000, sea=None, streams=None):
    """Akarsuya göre yükseklik (HAND): suyun yatağından kaç metre yükselince hücreye ulaşacağı."""
    path = raster._target(path, dem)
    with raster.Scratch() as tmp:
        f = raster.Flow(dem, tmp, sea=sea)
        h, w = f.h, f.w
        if streams is not None:
            on = raster._cells(streams, f.t, (h, w), f.crs)
            on = on[f.acc[on] > 0]
        else:
            on = np.flatnonzero(f.acc >= max(2, cells))
        if not len(on):
            raise PaftaError(f"Akarsu bulunamadı. En yüksek birikim {int(f.acc.max())} hücre; eşiği düşür ya da akarsu katmanı seç.")
        del f.acc
        mark = tmp.array(h * w, "int32")
        mark[on] = np.arange(1, len(on) + 1)
        kernels.basins(f.code, h, w, mark)
        bed = f.z[on].astype("float64")
        hand = tmp.array(h * w, "float32")
        for r in range(0, h * w, w * 256):
            m = mark[r:r + w * 256]
            hand[r:r + w * 256] = np.where(m > 0, np.maximum(0, f.z[r:r + w * 256] - bed[np.maximum(m, 1) - 1]), np.nan)
        hand = hand.reshape(h, w)
        return _write(path, h, w, f.t, f.crs, hand, hand, "akarsu", f.dx * f.dy)


def info(layer):
    """Baskın rasterinin etiketi; başka raster için None."""
    if layer is None or not layer.raster or layer.online:
        return None
    if "su" not in layer._cache:
        try:
            with rasterio.open(layer.raster) as src:
                text = src.tags().get(TAG)
                layer._cache["su"] = json.loads(text) if text and src.count == 2 else None
        except (rasterio.errors.RasterioError, ValueError):
            layer._cache["su"] = None
    return layer._cache["su"]


def _need(layer):
    found = info(layer)
    if found is None:
        raise PaftaError(f"{layer.name} bir su baskını rasteri değil. Önce “Su baskını hazırla” ya da “Dere taşkını hazırla” aracını çalıştır.")
    return found


def suggest(found):
    """(başlangıç düzeyi, alt sınır, üst sınır, adım)"""
    low, high = found["alt"], found["üst"]
    top = min(high, low + max(20.0, (high - low) * .25)) if found["tür"] == "kot" else min(high, 20.0)
    step = max(.1, round((top - low) / 100, 1))
    return low + (top - low) * .25, low, max(top, low + .5), step


class Curve:
    """Düzeye karşı alan ve hacim: rasteri bir kez okur, her düzey anında yanıtlanır."""

    def __init__(self, layer):
        found = _need(layer)
        self.low, self.high, self.cell, self.name = found["alt"], found["üst"], found["alan"], layer.name
        span = max(self.high - self.low, 1e-6)
        self.edges = np.linspace(self.low, self.low + span, BINS + 1)
        count, base = np.zeros(BINS), np.zeros(BINS)
        with rasterio.open(layer.raster) as src:
            for out, _, _ in raster._windows(src.width, src.height):
                a, b = (src.read(k, window=out, masked=True).astype("float64").filled(np.nan).ravel() for k in (1, 2))
                ok = np.isfinite(a)
                i = np.clip(((a[ok] - self.low) / span * BINS).astype(int), 0, BINS - 1)
                count += np.bincount(i, minlength=BINS)
                base += np.bincount(i, b[ok], minlength=BINS)
        self.count, self.base = np.r_[0, np.cumsum(count)], np.r_[0, np.cumsum(base)]

    def at(self, level):
        """(alan m², hacim m³, ortalama derinlik m)"""
        n, s = np.interp(level, self.edges, self.count), np.interp(level, self.edges, self.base)
        area, volume = n * self.cell, max(0.0, (level * n - s) * self.cell)
        return float(area), float(volume), float(volume / area) if area > 0 else 0.0


def reached(layer, things):
    """Her nesnenin suya ilk değdiği düzey ve oradaki taban; hiç ulaşılmayanda boş."""
    _need(layer)
    g = things.subset()
    with rasterio.open(layer.raster) as src:
        geo = g.geometry.to_crs(src.crs) if src.crs is not None and g.crs is not None else g.geometry
        first, base = np.full(len(g), np.nan), np.full(len(g), np.nan)
        for i, s in enumerate(geo.values):
            if s is None or s.is_empty:
                continue
            x0, y0, x1, y1 = s.bounds
            r1, c0 = (int(np.floor(v)) for v in src.index(x0, y0))
            r0, c1 = (int(np.floor(v)) for v in src.index(x1, y1))
            r0, c0, r1, c1 = max(0, r0), max(0, c0), min(src.height - 1, r1), min(src.width - 1, c1)
            if r1 < r0 or c1 < c0:
                continue
            win = rasterio.windows.Window(c0, r0, c1 - c0 + 1, r1 - r0 + 1)
            a, b = (src.read(k, window=win, masked=True).astype("float64").filled(np.nan) for k in (1, 2))
            inside = features.rasterize([s], a.shape, transform=src.window_transform(win), all_touched=True, dtype="uint8") > 0
            a = np.where(inside, a, np.nan)
            if np.isfinite(a).any():
                first[i], base[i] = np.nanmin(a), np.nanmin(np.where(inside & np.isfinite(a), b, np.nan))
    return g, first, base


def levels(layer, start, stop, step, things=None, field=None):
    """Düzey çizelgesi: alan, hacim, derinlik, etkilenen nesne sayısı ve istenirse alan toplamı (örneğin nüfus)."""
    if step <= 0 or stop < start:
        raise PaftaError("Bitiş düzeyi başlangıçtan büyük, adım sıfırdan büyük olmalı.")
    steps = np.round(np.arange(start, stop + step * .5, step), 6)
    if len(steps) > 500:
        raise PaftaError(f"{len(steps)} düzey çok fazla. Adımı büyüt (en çok 500).")
    curve = Curve(layer)
    rows = {"düzey_m": steps}
    got = [curve.at(v) for v in steps]
    rows["alan_ha"] = [round(a / 1e4, 4) for a, _, _ in got]
    rows["hacim_m3"] = [round(v, 1) for _, v, _ in got]
    rows["ort_derinlik_m"] = [round(d, 2) for _, _, d in got]
    if things is not None:
        g, first, _ = reached(layer, things)
        rows["etkilenen"] = [int((first <= v).sum()) for v in steps]
        if field:
            amount = pd.to_numeric(g[field], errors="coerce").fillna(0).to_numpy("float64")
            rows[f"toplam_{field}"] = [float(amount[first <= v].sum()) for v in steps]
    return pd.DataFrame(rows)


def affected(layer, things, level):
    """Verilen düzeyde suya değen nesneler: suyun ilk ulaştığı düzey ve nesnedeki en büyük derinlik."""
    g, first, base = reached(layer, things)
    hit = first <= level
    if not hit.any():
        raise PaftaError(f"{level:g} m düzeyinde etkilenen nesne yok.")
    out = g[hit].reset_index(drop=True)
    out["su_düzeyi_m"], out["derinlik_m"] = np.round(first[hit], 2), np.round(level - base[hit], 2)
    return out


def extent(layer, level):
    """Su altında kalan alan, tek kayıt."""
    _need(layer)
    shapes = []
    with rasterio.open(layer.raster) as src:
        crs = CRS.from_user_input(src.crs) if src.crs else None
        for out, _, _ in raster._windows(src.width, src.height):
            wet = (src.read(1, window=out, masked=True).filled(np.inf) <= level).astype("uint8")
            if wet.any():
                shapes += [shapely.geometry.shape(s) for s, _ in features.shapes(wet, mask=wet > 0, transform=src.window_transform(out))]
    if not shapes:
        raise PaftaError(f"{level:g} m düzeyinde su altında kalan yer yok.")
    area, volume, mean = Curve(layer).at(level)
    return gpd.GeoDataFrame({"düzey_m": [float(level)], "alan_ha": [round(area / 1e4, 4)], "hacim_m3": [round(volume, 1)], "ort_derinlik_m": [round(mean, 2)]},
                            geometry=[shapely.union_all(shapes)], crs=crs)


def depth(layer, path, level):
    _need(layer)
    path = raster._target(path, layer)
    some = False
    with rasterio.open(layer.raster) as src:
        crs = CRS.from_user_input(src.crs) if src.crs else None
        with rasterio.open(path, "w", **raster._profile(src.width, src.height, src.transform, crs)) as dst:
            for out, _, _ in raster._windows(src.width, src.height):
                a, b = (src.read(k, window=out, masked=True).astype("float64").filled(np.nan) for k in (1, 2))
                d = np.where(a <= level, level - b, np.nan)
                some = some or np.isfinite(d).any()
                dst.write(raster._pack(d, "float32", raster.NODATA), 1, window=out)
    if not some:
        raise PaftaError(f"{level:g} m düzeyinde su altında kalan yer yok.")
    return raster._finish(path)


def legend(layer):
    """(ad, renk, None) satırları"""
    shades = color(np.zeros(3), -np.array([.3, 2, 6.0]), 0)
    text = f"{layer.water:.2f}".rstrip("0").rstrip(".").replace(".", ",")
    return [(f"{n} ({'su kotu' if (info(layer) or {}).get('tür') == 'kot' else 'yükselme'} {text} m)" if i == 0 else n, "#%02x%02x%02x" % tuple(int(v) for v in c[:3]), None)
            for i, (n, c) in enumerate(zip(("Sığ su", "2 m derin", "6 m ve daha derin"), shades))]


def color(first, base, level):
    """Ekrandaki piksellerin rengi (RGBA, 0-255): sığ açık, derin koyu mavi; kuru yer saydam."""
    wet = first <= level
    t = np.sqrt(np.clip(np.where(wet, level - base, 0) / 6, 0, 1))[..., None]
    out = np.zeros((*first.shape, 4), "uint8")
    out[..., :3] = np.array([158, 214, 245]) * (1 - t) + np.array([8, 48, 128]) * t
    out[..., 3] = np.where(wet, 190, 0)
    return out
