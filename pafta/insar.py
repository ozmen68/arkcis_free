"""Hazır InSAR ürünleriyle zemin hareketi: açma, güvenilir olmayan yeri ayıklama, düşey ve doğu-batı bileşen, alan özeti.

Desteklenen ürünler: ASF HyP3 (GAMMA ve burst), COMET LiCSAR ve sarımı açılmış fazı aynı ızgarada olan benzerleri.
İşaret: artı değer uyduya yaklaşma (bakış yönü) ya da yükselme (düşey), eksi değer uzaklaşma ya da çökme.
"""
import re
from datetime import date
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import shapely
from rasterio.enums import Resampling
from rasterio.features import geometry_mask, shapes
from rasterio.vrt import WarpedVRT
from scipy import ndimage

from . import core
from .core import PaftaError
from .raster import NODATA, _finish, _open, _profile, _target, _write

WAVE = 0.055465763                  # Sentinel-1, m
PARTS = {"los": ("_los_disp", ), "unw": ("_unw_phase", ".geo.unw"), "corr": ("_corr", ".geo.cc"), "theta": ("_lv_theta", ), "phi": ("_lv_phi", ),
         "e": (".geo.e", ), "n": (".geo.n", ), "u": (".geo.u", )}
VALUES = ("uydu bakış yönünde hareket (cm)", "düşey hareket (cm)", "girişim deseni (her renk turu 2,8 cm)", "güvenilirlik (koherans, 0-1)")
CREDIT = {"hyp3": "InSAR: ASF DAAC HyP3, Copernicus Sentinel verisi içerir", "licsar": "InSAR: COMET LiCSAR, Copernicus Sentinel verisi içerir"}


class Product:
    """Bir InSAR ürününün aynı klasördeki (ya da zip'teki) dosyaları."""

    def __init__(self, path):
        path = Path(str(path))
        if not path.exists():
            raise PaftaError(f"Dosya bulunamadı: {path.name}")
        if path.suffix.lower() == ".zip":
            import zipfile
            try:
                with zipfile.ZipFile(path) as z:
                    names = {f"/vsizip/{path.as_posix()}/{n}": n for n in z.namelist() if n.lower().endswith(".tif")}
            except (OSError, zipfile.BadZipFile) as exc:
                raise PaftaError(f"Zip açılamadı: {path.name}\n{exc}") from exc
            stem = path.stem
        else:
            low = path.name.lower()
            tail = next((t for ends in PARTS.values() for t in ends if low.endswith(t + ".tif")), None)
            stem = path.name[:-len(tail) - 4] if tail else path.stem
            names = {str(p): p.name for p in path.parent.glob("*.tif")}
        self.files, self.name = {}, stem
        for key, ends in PARTS.items():
            some = [f for f, n in names.items() if any(n.lower().endswith(t + ".tif") for t in ends)]
            own = [f for f in some if Path(names[f]).name.startswith(stem)]
            pool = own or (some if len(some) == 1 else [])      # LiCSAR'ın E, N, U dosyaları çerçevenin adını taşır
            if pool:
                self.files[key] = pool[0]
        if "los" not in self.files and "unw" not in self.files:
            raise PaftaError("Bu dosyanın yanında zemin hareketi (los_disp) ya da sarımı açılmış faz (unw_phase) yok. ASF HyP3 ya da LiCSAR ürününü bozmadan indirip zip'i ya da içindeki bir .tif'i seç.")
        self.kind = "licsar" if ".geo." in Path(names[self.files.get("unw", self.files.get("los"))]).name.lower() else "hyp3"
        days = [date(int(d[:4]), int(d[4:6]), int(d[6:])) for d in re.findall(r"(?<!\d)((?:19|20)\d\d(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01]))(?!\d)", stem)]
        self.days = days[:2] if len(days) >= 2 else None
        with rasterio.open(self.files.get("los") or self.files["unw"]) as src:
            self.width, self.height, self.transform, self.crs = src.width, src.height, src.transform, src.crs
        if self.crs is None:
            raise PaftaError("Üründe koordinat sistemi yok.")

    def read(self, key, grid=None):
        """Dosyayı ürünün (ya da verilen) ızgarasında okur; boş yer nan."""
        t, w, h, crs = grid or (self.transform, self.width, self.height, self.crs)
        with rasterio.open(self.files[key]) as src:
            empty = src.nodata if src.nodata is not None else 0.0
            if (src.width, src.height, src.crs) == (w, h, crs) and src.transform.almost_equals(t, 1e-6):
                a = src.read(1).astype("float64")
            else:
                with WarpedVRT(src, crs=crs, transform=t, width=w, height=h, resampling=Resampling.bilinear, src_nodata=empty, nodata=np.nan, dtype="float32") as v:
                    return v.read(1).astype("float64")
        return np.where((a == empty) | ~np.isfinite(a), np.nan, a)

    def motion(self, least=.3, grid=None):
        """Bakış yönünde hareket (m); koheransı düşük yer nan."""
        a = self.read("los", grid) if "los" in self.files else -self.read("unw", grid) * WAVE / (4 * np.pi)
        if least > 0 and "corr" in self.files:
            c = self.coherence(grid)
            a[~(c >= least)] = np.nan
        return a

    def coherence(self, grid=None):
        c = self.read("corr", grid)
        return c / 255 if np.nanmax(c, initial=0) > 1.5 else c

    def look(self, grid=None):
        """Yerden uyduya birim vektör: doğu, kuzey, yukarı."""
        if {"theta", "phi"} <= set(self.files):
            up, turn = self.read("theta", grid), self.read("phi", grid)
            return np.cos(up) * np.cos(turn), np.cos(up) * np.sin(turn), np.sin(up)
        if {"e", "n", "u"} <= set(self.files):
            return tuple(self.read(k, grid) for k in "enu")
        raise PaftaError(f"{self.name}: bakış yönü dosyaları yok (HyP3'te lv_theta ve lv_phi, LiCSAR'da E, N, U). HyP3'te ürünü isterken “include look vectors” seçilmeli.")

    def tags(self):
        out = {"KAYNAK": CREDIT[self.kind]}
        if self.days:
            out |= {"PAFTA_INSAR": " ".join(map(str, self.days)), "TARIH": str(self.days[1])}
        return out


def _tilt(a):
    """Görüntü boyunca giden eğik düzlem (yörünge ve hava etkisi); hareketli yerler az sayılır."""
    r, c = np.nonzero(np.isfinite(a))
    if len(r) < 100:
        raise PaftaError("Eğik düzlemi bulmaya yetecek kadar güvenilir piksel yok.")
    some = np.random.default_rng(0).permutation(len(r))[:200_000]
    y, x, v = r[some] / a.shape[0], c[some] / a.shape[1], a[r[some], c[some]]
    A, weight = np.column_stack([np.ones(len(x)), x, y]), np.ones(len(x))
    for _ in range(30):
        k = np.linalg.lstsq(A * weight[:, None], v * weight, rcond=None)[0]
        miss = np.abs(v - A @ k)
        scale = 1.5 * np.median(miss) + 1e-6
        weight = np.where(miss < 3 * scale, 1 / np.sqrt(1 + (miss / scale)**2), 0)
    yy, xx = np.mgrid[:a.shape[0], :a.shape[1]]
    return k[0] + k[1] * xx / a.shape[1] + k[2] * yy / a.shape[0]


def _still(a, place, transform, crs):
    """Hareketsiz sayılan yerdeki ortanca değer."""
    g = place.gdf
    if g.crs is not None:
        g = g.to_crs(crs)
    side = abs(transform.a)
    shapes = [s if s.area > 0 else s.buffer(3 * side) for s in g.geometry.dropna()]
    inside = geometry_mask(shapes, a.shape, transform, invert=True, all_touched=True) if shapes else np.zeros(a.shape, bool)
    v = a[inside & np.isfinite(a)]
    if len(v) < 5:
        raise PaftaError("Hareketsiz yerde yeterince güvenilir piksel yok. Kayalık ya da yapılaşmış başka bir yer seç.")
    return float(np.median(v))


def _span(a):
    """Renk ölçeğinin ucu: ortası sıfır, kırmızı uzaklaşma ve çökme, mavi yaklaşma ve yükselme."""
    v = np.abs(a[np.isfinite(a)])[::7] if a.size > 1e6 else np.abs(a[np.isfinite(a)])
    return max(float(np.percentile(v, 99.5)) if v.size else 1.0, 1e-3)


def open_product(path, out, value=VALUES[0], least=.3, still=None, flat=False):
    """Ürünü tek bantlı rastere çevirir."""
    out = _target(out)
    if not 0 <= least < 1:
        raise PaftaError("En az güvenilirlik 0 ile 1 arasında olmalı.")
    p = Product(path)
    if value == VALUES[3]:
        if "corr" not in p.files:
            raise PaftaError("Üründe koherans dosyası yok.")
        a = p.coherence()
    else:
        a = p.motion(least)
        if not np.isfinite(a).any():
            raise PaftaError("Bu güvenilirlikte hiç piksel kalmadı. En az güvenilirliği düşür.")
        if flat:
            a -= _tilt(a)
        if still is not None:
            a -= _still(a, still, p.transform, p.crs)
        if value == VALUES[1]:
            a /= p.look()[2]            # hareketin tümüyle düşey olduğu varsayılır
        a = np.mod(-a, WAVE / 2) / (WAVE / 2) if value == VALUES[2] else a * 100
    _write(out, np.where(np.isfinite(a), a, NODATA).astype("float32"), p.transform, p.crs)
    with rasterio.open(out, "r+") as dst:
        dst.set_band_description(1, value.split(" (")[0])
        dst.update_tags(**p.tags())
        if value in VALUES[:2]:
            dst.update_tags(1, PAFTA_SIFIR=str(_span(a)))
    return core.open_raster(out)


def split(up, down, out, least=.3, still=None):
    """Yükselen ve alçalan geçişten düşey ve doğu-batı hareket (cm). Kuzey-güney hareket görülmez, sıfır sayılır."""
    out = _target(out)
    a, b = Product(up), Product(down)
    grid = a.transform, a.width, a.height, a.crs
    (e1, _, u1), (e2, _, u2) = a.look(), b.look(grid)
    d1, d2 = a.motion(least), b.motion(least, grid)
    both = np.isfinite(d1) & np.isfinite(d2) & np.isfinite(e1) & np.isfinite(e2)
    if both.sum() < 10:
        raise PaftaError("İki ürün aynı yeri kapsamıyor ya da ortak güvenilir piksel yok.")
    if np.sign(np.nanmedian(e1[both])) == np.sign(np.nanmedian(e2[both])):
        raise PaftaError("İki ürün aynı yönden bakıyor. Biri yükselen (ascending), öteki alçalan (descending) geçişten olmalı.")
    if still is not None:
        d1, d2 = (d - _still(d, still, a.transform, a.crs) for d in (d1, d2))
    det = e1 * u2 - e2 * u1
    east, rise = (d1 * u2 - d2 * u1) / det * 100, (e1 * d2 - e2 * d1) / det * 100
    with rasterio.open(out, "w", **_profile(a.width, a.height, a.transform, a.crs, count=2)) as dst:
        for i, (v, name) in enumerate(((rise, "Düşey (cm, artı yükselme)"), (east, "Doğu-batı (cm, artı doğuya)")), 1):
            dst.write(np.where(both, v, NODATA).astype("float32"), i)
            dst.set_band_description(i, name)
        dst.update_tags(**a.tags())
        dst.update_tags(1, PAFTA_SIFIR=str(_span(rise[both])))
    return _finish(out)


def places(layer, areas, name=None, wide=0.0):
    """Alan, bina, hat ya da nokta başına hareket özeti. wide: nokta ve çizginin çevresindeki pay (m, 0: bir hücre)."""
    with _open(layer) as src:
        a = src.read(1, masked=True).filled(np.nan).astype("float64")
        t, crs, title = src.transform, src.crs, src.descriptions[0] or "hareket"
        days = src.tags().get("PAFTA_INSAR", "").split()
    if areas.gdf is None or not len(areas.gdf):
        raise PaftaError("Alan katmanı boş.")
    g = areas.gdf.to_crs(crs) if areas.gdf.crs is not None and crs is not None else areas.gdf
    metre = 111_320.0 if crs is not None and crs.is_geographic else 1.0
    near = (wide / metre) or abs(t.a) * .75
    years = (date.fromisoformat(days[1]) - date.fromisoformat(days[0])).days / 365.25 if len(days) == 2 else 0
    rows, keep = [], []
    for k, s in enumerate(g.geometry):
        if s is None or s.is_empty:
            continue
        s = s if s.area > 0 and not wide else s.buffer(near)
        c0, r1 = ~t @ (s.bounds[0], s.bounds[1])
        c1, r0 = ~t @ (s.bounds[2], s.bounds[3])
        r0, r1, c0, c1 = max(int(r0), 0), min(int(np.ceil(r1)) + 1, a.shape[0]), max(int(c0), 0), min(int(np.ceil(c1)) + 1, a.shape[1])
        if r0 >= r1 or c0 >= c1:
            continue
        part = a[r0:r1, c0:c1]
        at = t @ rasterio.Affine.translation(c0, r0)
        inside = geometry_mask([s], part.shape, at, invert=True)
        if not inside.any():
            inside = geometry_mask([s], part.shape, at, invert=True, all_touched=True)
        v = part[inside & np.isfinite(part)]
        base = [str(areas.gdf[name].iloc[k]) if name else str(k + 1), int(len(v)), round(100 * len(v) / max(inside.sum(), 1), 1)]
        rows.append(base + ([round(float(x), 2) for x in (v.mean(), np.median(v), v.min(), v.max(), v.std())] if len(v) else [np.nan] * 5) +
                    ([round(float(v.mean()) / years, 2) if len(v) else np.nan] if years else []))
        keep.append(k)
    if not rows:
        raise PaftaError("Alanlar görüntünün dışında.")
    cols = ["yer", "piksel", "güvenilir_%", "ortalama_cm", "ortanca_cm", "en_az_cm", "en_çok_cm", "sapma_cm"] + (["yıllık_cm"] if years else [])
    got = gpd.GeoDataFrame(rows, columns=cols, geometry=list(areas.gdf.geometry.iloc[keep]), crs=areas.gdf.crs)
    got.attrs["başlık"] = title
    return got


def zones(layer, limit=3.0, least=0.0):
    """Hareketi eşiği aşan yerlerin sınırı: çöken/uzaklaşan ve yükselen/yaklaşan ayrı. least: en küçük alan (m²)."""
    if limit <= 0:
        raise PaftaError("Eşik sıfırdan büyük olmalı.")
    with _open(layer) as src:
        a = src.read(1, masked=True).filled(np.nan).astype("float64")
        t, crs = src.transform, src.crs
    ok = np.isfinite(a)
    weight = ndimage.uniform_filter(ok.astype(float), 3)
    calm = np.divide(ndimage.uniform_filter(np.where(ok, a, 0), 3), weight, out=np.zeros_like(a), where=weight > .2)      # tek piksellik gürültü elensin
    rows = []
    for sign, text in ((-1, "çökme ya da uzaklaşma"), (1, "yükselme ya da yaklaşma")):
        mark, n = ndimage.label((sign * calm >= limit) & ok, np.ones((3, 3)))
        if not n:
            continue
        ids = np.arange(1, n + 1)
        mean, peak = ndimage.mean(a, mark, ids), (ndimage.maximum if sign > 0 else ndimage.minimum)(a, mark, ids)
        parts = {}
        for s, v in shapes(mark.astype("int32"), mark > 0, 8, t):
            parts.setdefault(int(v), []).append(shapely.geometry.shape(s))
        rows += [(text, round(float(mean[k - 1]), 2), round(float(peak[k - 1]), 2), shapely.make_valid(shapely.union_all(p))) for k, p in parts.items()]
    out = gpd.GeoDataFrame({"tür": [r[0] for r in rows], "ortalama_cm": [r[1] for r in rows], "uç_cm": [r[2] for r in rows]}, geometry=[r[3] for r in rows], crs=crs)
    if len(out):
        flat = out if crs is None or crs.is_projected else out.to_crs(out.estimate_utm_crs())
        out["alan_ha"] = np.round(flat.area / 1e4, 2)
        out = out[flat.area >= least].sort_values("alan_ha", ascending=False, ignore_index=True)
    if not len(out):
        raise PaftaError("Bu eşiği aşan yer yok. Eşiği düşür.")
    return out
