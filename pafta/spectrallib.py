"""Hazır tayf kitaplığıyla malzeme tanıma: mineral, bitki, yapay yüzey (USGS splib06a, 2007).

Karşılaştırma parlaklıkla değil, soğurma çukurlarının biçimiyle yapılır: görüntünün ve kitaplığın tayfı aynı
bantlara indirgenir, üst sargıya bölünür ve çukurların biçimi eşleştirilir. Bu yüzden gölge sonucu az etkiler.
"""
from functools import lru_cache
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio

from . import spectra
from .core import PaftaError
from .imagery import COLORS, _crs, _image, tag_classes
from .raster import _finish, _open, _profile, _target, _windows

GROUPS = ("mineraller", "bitkiler", "yapay yüzeyler", "hepsi")
OF = {"mineraller": ("mineral", "karışım ve toprak", "kaplama"), "bitkiler": ("bitki",), "yapay yüzeyler": ("yapay",)}
RANGES = {"kil, sülfat ve karbonat (2,0-2,45 µm)": (2000, 2450), "demirli mineraller (0,45-1,3 µm)": (450, 1300), "bütün tayf (bitki ve yapay yüzey için)": (420, 2450)}
STEAM = ((1330, 1480), (1780, 1990))        # havadaki su buharının kapattığı aralıklar (nm)
CREDIT = "Tayf kitaplığı: USGS splib06a (Clark ve ark., 2007)"
SHALLOW = .02                               # bundan sığ çukur tanıma için yetersizdir
# Bu minerallerin 2 µm ötesinde kendi çukuru yoktur; örneklerinde görülen, içine karışmış kilden gelir
NO_CLAY = ("Hematit", "Nanohematit", "Götit", "Limonit", "Maghemit", "Manyetit", "Ferrihidrit", "Lepidokrosit", "Pirit", "Pirotin", "Kalkopirit", "Arsenopirit", "Galen", "Sfalerit", "Bazalt",
           "Kromit", "İlmenit", "Kuprit", "Piroluzit", "Psilomelan", "Olivin", "Andradit", "Almandin", "Spesartin", "Grossular", "Kuvars", "Ortoklaz", "Mikroklin", "Albit", "Sanidin", "Zinober",
           "Kükürt", "Korund", "Kasiterit", "Rutil", "Brokit", "Halit", "Barit", "Sölestin", "Karbon")
MANY = 60                                   # haritada en çok bu kadar malzeme ayrı sınıf olur


@lru_cache(1)
def _all():
    with np.load(Path(__file__).with_name("tayf.npz")) as z:
        return z["dalga"].astype(float), z["ad"], z["grup"], z["kaynak"], z["yansima"] / 20000


def _plain(text):
    return text.strip().replace("İ", "i").replace("I", "ı").lower()


def names(group=GROUPS[3]):
    _, name, kind, *_ = _all()
    return sorted(set(name[np.isin(kind, OF[group])] if group in OF else name))


def pick(group, only=""):
    """Seçilen kitaplık satırlarının numaraları."""
    _, name, kind, *_ = _all()
    want = [_plain(w) for w in str(only or "").split(",") if w.strip()]
    if want:
        low = np.array([_plain(n) for n in name])
        missing = [w for w in want if not np.char.startswith(low, w).any()]
        if missing:
            raise PaftaError(f"Kitaplıkta yok: {', '.join(missing)}. Bazı adlar: {', '.join(names(group)[::12])}…")
        return np.flatnonzero([any(n == w or n.startswith(w) for w in want) for n in low])
    return np.flatnonzero(np.isin(kind, OF[group])) if group in OF else np.arange(len(name))


def _bands(src, span):
    """Aralığa giren, sıralı ve su buharı dışındaki bantlar: numara, dalga boyu (nm), genişlik (nm)."""
    lam = spectra.wavelengths(src)
    if lam is None:
        raise PaftaError("Görüntüde bantların dalga boyu yazılı değil. ENVI görüntüsünde .hdr dosyası görüntünün yanında olmalı.")
    order = np.argsort(lam, kind="stable")
    order = order[np.r_[True, np.diff(lam[order]) > .5]]
    gap = np.gradient(lam[order]) if len(order) > 1 else np.ones(1)
    ok = (lam[order] >= span[0]) & (lam[order] <= span[1]) & ~np.any([(lam[order] > a) & (lam[order] < b) for a, b in STEAM], 0)
    if ok.sum() < 8:
        raise PaftaError(f"Bu aralıkta {ok.sum()} bant var; tanıma için en az 8 gerekir. Hiperspektral görüntü (EnMAP, PRISMA, AVIRIS gibi) kullan; "
                         "Sentinel-2 ve Landsat'ın bantları mineral tanımaya yetmez.")
    return order[ok], lam[order][ok], np.clip(gap[ok], 1, 60)


def convolve(lam, wide, rows):
    """Kitaplık tayflarını görüntünün bantlarına indirger (çan biçimli bant): (satır, bant)."""
    grid, *_, data = _all()
    sigma = np.maximum(wide, grid[1] - grid[0]) / 2.355
    w = np.exp(-.5 * ((grid[None] - lam[:, None]) / sigma[:, None])**2)
    return data[rows] @ (w / w.sum(1, keepdims=True)).T


def _shape(v, lam):
    """(bant, n) tayftan çukur biçimi: birim uzunlukta 1 - (tayf / üst sargı); ve en derin çukur."""
    v = np.maximum(v, 1e-9)
    hole = 1 - v / spectra._hull(v, lam)
    return hole / np.maximum(np.sqrt((hole**2).sum(0)), 1e-9), hole.max(0)


def _reference(lam, wide, rows, asked=False):
    if lam[0] > 1900 and not asked:
        rows = rows[~np.isin(_all()[1][rows], NO_CLAY)]
    ref, deep = _shape(convolve(lam, wide, rows).T, lam)
    ok = deep >= SHALLOW * 1.5
    if not ok.any():
        raise PaftaError("Seçilen malzemelerin bu dalga boyu aralığında ayırt edici çukuru yok. Başka bir aralık seç.")
    return ref[:, ok], rows[ok]


def identify(layer, path, group=GROUPS[0], only="", span=tuple(RANGES)[0], least=90.0, report=lambda t: None):
    """Her pikselde en iyi uyan malzeme. Döner: sınıflı raster, özet tablo. least: en az uyum (%)."""
    path = _target(path, layer)
    if not 0 < least < 100:
        raise PaftaError("En az uyum 0 ile 100 arasında olmalı.")
    name = _all()[1]
    with _open(layer) as src:
        at, lam, wide = _bands(src, RANGES[span])
        ref, rows = _reference(lam, wide, pick(group, only), bool(str(only or "").strip()))
        labels, code = np.unique(name[rows], return_inverse=True)
        count, score, total = np.zeros(len(labels), "int64"), np.zeros(len(labels)), 0
        raw = np.empty((src.height, src.width), "int32")
        tiles = [out for out, _, _ in _windows(src.width, src.height)]
        for k, out in enumerate(tiles):
            report(f"Tayflar eşleştiriliyor: {k + 1}/{len(tiles)}")
            x, ok = _image(src, out)
            res = np.where(ok, -1, -2).astype("int32")
            if ok.any():
                v = x[at][:, ok].astype("float64")
                got, sure = np.empty(v.shape[1], "int32"), np.empty(v.shape[1])
                for i in range(0, v.shape[1], 20000):
                    hole, deep = _shape(v[:, i:i + 20000], lam)
                    fit = ref.T @ hole
                    best = fit.argmax(0)
                    q = np.take_along_axis(fit, best[None], 0)[0]
                    good = (q >= least / 100) & (deep >= SHALLOW)
                    got[i:i + 20000], sure[i:i + 20000] = np.where(good, code[best], -1), q
                res[ok] = got
                seen = got >= 0
                count += np.bincount(got[seen], minlength=len(labels))
                score += np.bincount(got[seen], sure[seen], len(labels))
                total += ok.sum()
            raw[out.row_off:out.row_off + out.height, out.col_off:out.col_off + out.width] = res
        if not count.any():
            raise PaftaError("Hiçbir piksel kitaplıktaki malzemelere yeterince uymadı. En az uyumu düşür ya da başka bir aralık seç.")
        order = np.argsort(-count, kind="stable")
        order = order[count[order] > 0][:MANY]
        number = np.full(len(labels) + 2, len(order) + 1, "int32")          # az görülen ve tanınmayan
        number[order], number[-2] = np.arange(1, len(order) + 1), 0          # -2: veri yok
        with rasterio.open(path, "w", **_profile(src.width, src.height, src.transform, _crs(src), "int32", 0)) as dst:
            dst.write(number[raw], 1)
            tag_classes(dst, [[i, str(labels[k]), COLORS[(i - 1) % len(COLORS)]] for i, k in enumerate(order, 1)] + [[len(order) + 1, "Tanınamadı", "#d9d9d9"]])
            dst.update_tags(KAYNAK=CREDIT)
        cell = abs(src.transform.a * src.transform.e) if _crs(src) is not None and _crs(src).is_projected else None
    table = {"malzeme": [str(labels[k]) for k in order], "piksel": count[order], "yüzde": np.round(100 * count[order] / total, 2), "ortalama_uyum_%": np.round(100 * score[order] / count[order], 1)}
    if cell:
        table["alan_ha"] = np.round(count[order] * cell / 1e4, 2)
    return _finish(path), gpd.GeoDataFrame(table, geometry=[None] * len(order))


def candidates(layer, training, field, group=GROUPS[0], span=tuple(RANGES)[0], most=5):
    """Örnek alanların ortalama tayfına en çok benzeyen malzemeler."""
    _, name, kind, title, _ = _all()
    with _open(layer) as src:
        at, lam, wide = _bands(src, RANGES[span])
        places, mean = spectra.library(src, training, field, 1)
    ref, rows = _reference(lam, wide, pick(group))
    hole, deep = _shape(mean[:, at].T.astype(float), lam)
    out = []
    for i, place in enumerate(places):
        fit, seen = ref.T @ hole[:, i], set()
        for k in np.argsort(-fit):
            if name[rows[k]] in seen:
                continue
            seen.add(name[rows[k]])
            out.append((str(place), len(seen), str(name[rows[k]]), round(100 * float(fit[k]), 1), str(kind[rows[k]]), str(title[rows[k]]), round(float(deep[i]), 3)))
            if len(seen) == most:
                break
    return gpd.GeoDataFrame({c: [r[j] for r in out] for j, c in enumerate(("örnek", "sıra", "malzeme", "uyum_%", "grup", "kitaplık_örneği", "çukur_derinliği"))}, geometry=[None] * len(out))


def table(only):
    """Kitaplıktaki tayflar: satır dalga boyu, sütun örnek. Grafik penceresinde çizilebilir."""
    rows = pick(GROUPS[3], only)
    if not str(only or "").strip():
        raise PaftaError(f"Malzeme adını yaz. Kitaplıkta {len(names())} malzeme var; örneğin: {', '.join(names(GROUPS[0])[::14])}.")
    grid, name, _, title, data = _all()
    out = {"dalga_boyu_nm": grid[::3].astype(int)}
    for k in rows[:40]:
        out[f"{name[k]} ({title[k]})" if f"{name[k]} ({title[k]})" not in out else f"{name[k]} ({title[k]}) {k}"] = np.round(data[k][::3], 4)
    return gpd.GeoDataFrame(out, geometry=[None] * len(out["dalga_boyu_nm"]))
