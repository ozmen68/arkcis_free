"""Zaman: tarih okuma, uzay-zaman küpü, eğilim sınaması ve yükselen sıcak noktalar."""
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy import sparse, stats
from scipy.spatial import cKDTree

from . import core, spatialstat
from .core import PaftaError

STEPS = {"Saat": "h", "Gün": "D", "Hafta": "W", "Ay": "M", "Üç ay": "Q", "Yıl": "Y"}
MAX_STEPS = 2000


def times(values):
    """Alanı zamana çevirir: tarih, gün.ay.yıl metni, YYYYAAGG ya da yıl. Okunamayan boş kalır."""
    s = pd.Series(values).reset_index(drop=True)
    if pd.api.types.is_datetime64_any_dtype(s.dtype):
        out = s.dt.tz_localize(None) if s.dt.tz is not None else s
    elif pd.api.types.is_numeric_dtype(s.dtype):
        n = pd.to_numeric(s, errors="coerce").astype("float64")
        seen = n.dropna()
        if len(seen) and seen.between(1000, 9999).all():
            out = pd.to_datetime(n.map(lambda v: f"{int(v)}-01-01" if np.isfinite(v) else None), errors="coerce", format="%Y-%m-%d")
        elif len(seen) and seen.between(10000101, 99991231).all():
            out = pd.to_datetime(n.map(lambda v: str(int(v)) if np.isfinite(v) else None), errors="coerce", format="%Y%m%d")
        else:
            out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    else:
        text = s.astype("string").str.strip()
        year_first = text.str.match(r"^\d{4}[-/.]").fillna(False).astype(bool)
        out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
        for rows, day in ((year_first, False), (~year_first, True)):
            if rows.any():
                out[rows] = pd.to_datetime(text[rows].str.replace(".", "/", n=2, regex=False), errors="coerce", dayfirst=day, format="mixed").astype("datetime64[ns]")
    if not out.notna().any():
        raise PaftaError("Alanda okunabilir tarih yok. Gün.ay.yıl, yıl-ay-gün ya da yalnızca yıl olabilir.")
    return out.astype("datetime64[ns]")


def time_fields(layer):
    """Zaman taşıyabilecek alanlar."""
    out = []
    for f in layer.fields:
        s = layer.gdf[f].dropna()
        if not len(s) or pd.api.types.is_bool_dtype(s.dtype):
            continue
        if pd.api.types.is_float_dtype(s.dtype) and not (s % 1 == 0).all():
            continue
        try:
            t = times(s.iloc[:: max(1, len(s) // 50)])
        except (PaftaError, ValueError, TypeError, OverflowError):
            continue
        if t.notna().mean() > .9:
            out.append(f)
    return out


def steps(low, high, step="Ay", every=1):
    """low ile high arasını kapsayan takvim adımlarının sınırları (adım sayısı + 1 zaman)."""
    freq = STEPS[step]
    a, b = pd.Timestamp(low).to_period(freq), pd.Timestamp(high).to_period(freq)
    count = (b.ordinal - a.ordinal) // int(every) + 1
    if count > MAX_STEPS:
        raise PaftaError(f"Çok fazla zaman dilimi oluşuyor ({core.fmt(count, 0)}). Daha uzun bir adım seç.")
    return pd.PeriodIndex.from_ordinals(a.ordinal + np.arange(count + 1) * int(every), freq=freq).start_time


def kendall(series):
    """Mann-Kendall eğilim sınaması, bütün satırlar birlikte: (S, z, p). series: n × zaman"""
    x = np.asarray(series, float)
    n, t = x.shape
    s = np.zeros(n)
    for k in range(1, t):
        s += np.sign(x[:, k:] - x[:, :-k]).sum(1)
    order = np.sort(x, 1)
    ties = np.zeros(n)
    run = np.ones(n)
    for k in range(1, t + 1):       # eşit değer öbekleri
        same = order[:, k] == order[:, k - 1] if k < t else np.zeros(n, bool)
        ties += np.where(same, 0, run * (run - 1) * (2 * run + 5))
        run = np.where(same, run + 1, 1)
    var = (t * (t - 1) * (2 * t + 5) - ties) / 18
    z = np.divide(s - np.sign(s), np.sqrt(np.maximum(var, 0)), out=np.zeros(n), where=var > 0)
    return s, z, 2 * stats.norm.sf(np.abs(z))


def cube(layer, time_field, cell, step="Ay", every=1, field=None):
    """Kare hücre × zaman adımı sayımı ya da toplamı. Hiç olay görmemiş hücreler alınmaz; son adım tamdır.

    (hücre merkezleri, değerler hücre × zaman, adım başlangıçları, koordinat sistemi)"""
    d = spatialstat.data(layer, [field] if field else [], 10)
    if cell <= 0:
        raise PaftaError("Hücre boyutu sıfırdan büyük olmalı.")
    sub = layer.subset()
    if len(d.gdf) != len(sub):      # boş değerli satırlar atıldıysa zamanı aynı satırlardan al
        ok = np.isfinite(pd.to_numeric(sub[field], errors="coerce").to_numpy("float64", na_value=np.nan)) if field else np.ones(len(sub), bool)
        sub = sub[ok & ~(sub.geometry.is_empty | sub.geometry.isna()).to_numpy()]
    t = times(sub[time_field])
    ok = t.notna().to_numpy()
    t, xy, v = t[ok], d.xy[ok], d.x[ok, 0] if field else np.ones(int(ok.sum()))
    every = int(every)
    if every < 1:
        raise PaftaError("Adım sayısı en az 1 olmalı.")
    p = t.dt.to_period(STEPS[step])
    order = p.astype("int64").to_numpy()
    k = (order - order.max()) // every          # adımlar son döneme göre hizalanır; eksik kalan ilk adımdır
    k -= k.min()
    count = int(k.max()) + 1
    if count < 4:
        raise PaftaError(f"Bu adımla yalnızca {count} zaman dilimi oluşuyor. En az 4 gerekir; daha kısa bir adım seç.")
    if count > MAX_STEPS:
        raise PaftaError(f"Çok fazla zaman dilimi oluşuyor ({count}). Daha uzun bir adım seç.")
    c = np.floor((xy - xy.min(0)) / cell + 1e-9).astype("int64")
    spot, row = np.unique(c, axis=0, return_inverse=True)
    if len(spot) * count > 50_000_000:
        raise PaftaError("Küp çok büyük. Hücreyi ya da zaman adımını büyüt.")
    x = np.zeros((len(spot), count))
    np.add.at(x, (row.ravel(), k), v)
    first = order.max() - (count - 1) * every - (every - 1)
    starts = pd.PeriodIndex.from_ordinals(first + np.arange(count) * every, freq=STEPS[step]).start_time
    return xy.min(0) + (spot + 0.5) * cell, x, starts, d.crs


KINDS = {"yeni": "ilk kez yalnızca son adımda anlamlı", "ardışık": "son adımlarda kesintisiz, öncesinde hiç", "yoğunlaşan": "adımların en az %90'ında, giderek güçleniyor",
         "kalıcı": "adımların en az %90'ında, belirgin değişim yok", "zayıflayan": "adımların en az %90'ında, giderek azalıyor",
         "ara ara": "gelip gidiyor, tersi hiç görülmemiş", "dalgalı": "son adımda anlamlı, geçmişte tersi görülmüş", "geçmişte kalan": "adımların en az %90'ında, ama son adımda değil"}


def emerging(centres, x, reach=0.0, back=1, correct=True):
    """Her hücre ve adım için Gi*, ardından zaman içindeki davranışa göre sınıf. (tablo, z küpü, uzaklık)"""
    n, t = x.shape
    if n < 10:
        raise PaftaError("Yükselen sıcak nokta için en az 10 dolu hücre gerekir. Hücreyi küçült.")
    reach = reach or spatialstat.auto_band(centres)
    pairs = cKDTree(centres).query_pairs(reach * (1 + 1e-9), output_type="ndarray")
    i, j = np.r_[pairs[:, 0], pairs[:, 1], np.arange(n)], np.r_[pairs[:, 1], pairs[:, 0], np.arange(n)]
    w = sparse.csr_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    near = w @ x
    total = np.cumsum(near, 1)
    back = int(max(back, 0))
    lagged = total - np.pad(total, ((0, 0), (back + 1, 0)))[:, :t]
    size = np.asarray(w.sum(1)) * np.minimum(np.arange(t) + 1, back + 1)
    big, mean, s = n * t, x.mean(), x.std()
    if s == 0:
        raise PaftaError("Bütün hücre ve adımlarda değer aynı.")
    low = s * np.sqrt(np.maximum((big * size - size**2) / (big - 1), 0))
    z = np.divide(lagged - mean * size, low, out=np.zeros_like(lagged), where=low > 0)
    p = 2 * stats.norm.sf(np.abs(z))
    sure = p <= (spatialstat.fdr(p.ravel(), .05) if correct else .05)
    hot, cold = sure & (z > 0), sure & (z < 0)
    _, tz, tp = kendall(z)
    kind = np.full(n, "desen yok", dtype=object)
    for mine, other, name, way in ((hot, cold, "sıcak", 1), (cold, hot, "soğuk", -1)):
        share, last, never = mine.mean(1), mine[:, -1], ~other.any(1)
        run = np.cumprod(mine[:, ::-1], 1).sum(1)       # sondaki kesintisiz adım sayısı
        only_run = mine.sum(1) == run
        up, down = (tp < .05) & (tz * way > 0), (tp < .05) & (tz * way < 0)
        picks = [((share >= .9) & last & up, "yoğunlaşan"), ((share >= .9) & last & down, "zayıflayan"), ((share >= .9) & last, "kalıcı"),
                 ((share >= .9) & ~last, "geçmişte kalan"), (last & only_run & (run == 1), "yeni"), (last & only_run & (run > 1), "ardışık"),
                 (last & ~never, "dalgalı"), (mine.any(1) & never, "ara ara")]
        for ok, text in picks:
            kind[(kind == "desen yok") & ok] = f"{text} {name}"
    _, cz, cp = kendall(x)
    return pd.DataFrame({"desen": kind, "toplam": x.sum(1), "son_z": z[:, -1], "sıcak_adım_yüzde": 100 * hot.mean(1), "soğuk_adım_yüzde": 100 * cold.mean(1),
                         "z_eğilimi": tz, "z_eğilimi_p": tp, "sayım_eğilimi": cz, "sayım_eğilimi_p": cp}), z, reach


def squares(centres, cell, frame, crs):
    c, h = np.asarray(centres), cell / 2
    return gpd.GeoDataFrame(frame, geometry=shapely.box(c[:, 0] - h, c[:, 1] - h, c[:, 0] + h, c[:, 1] + h), crs=crs)
