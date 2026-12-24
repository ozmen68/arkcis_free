"""Mekânsal istatistik: komşuluk, özilinti, sıcak nokta, dağılım ölçüleri, kümeleme ve regresyon."""
from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy import sparse, stats
from scipy.spatial import cKDTree

from . import network
from .core import PaftaError

NEAR = {"En yakın komşular": "knn", "Uzaklık bandı": "band", "Uzaklık arttıkça azalan": "inverse", "Kenar ya da köşe paylaşan alanlar": "touch"}
MAX_LINKS = 60_000_000


@dataclass
class Data:
    gdf: object         # çalışma sisteminde, boş değerler atılmış
    xy: np.ndarray
    x: np.ndarray       # n × alan
    crs: object


def data(layer, fields, least=10, extra=()):
    """Sayı alanları dolu nesneler."""
    g = layer.subset()
    work = network.work_crs(g)
    x = np.column_stack([pd.to_numeric(g[f], errors="coerce").to_numpy("float64", na_value=np.nan) for f in fields]) if fields else np.zeros((len(g), 0))
    ok = np.isfinite(x).all(1) & ~(g.geometry.is_empty | g.geometry.isna()).to_numpy()
    if ok.sum() < least:
        raise PaftaError(f"Değerleri dolu en az {least} nesne gerekir; {int(ok.sum())} tane var.")
    g = g[ok].to_crs(work).reset_index(drop=True)
    return Data(g, shapely.get_coordinates(shapely.centroid(g.geometry.values)), x[ok], work)


def _one(layer, field, least=10):
    d = data(layer, [field], least)
    if np.ptp(d.x[:, 0]) == 0:
        raise PaftaError(f"“{field}” alanındaki bütün değerler aynı.")
    return d, d.x[:, 0]


# --- komşuluk ------------------------------------------------------------------------
def auto_band(xy):
    """Her nesnenin en az bir komşusu olduğu en küçük uzaklık."""
    d = cKDTree(xy).query(xy, k=2)[0][:, 1]
    return float(d.max()) * (1 + 1e-9)


def weights(d, kind="knn", value=8.0):
    """Seyrek ağırlık matrisi (köşegensiz, satır standartlaştırılmamış). value: komşu sayısı ya da metre (0: kendiliğinden)."""
    n, xy = len(d.xy), d.xy
    if kind == "touch":
        if not (shapely.get_dimensions(d.gdf.geometry.values) == 2).all():
            raise PaftaError("Kenar ya da köşe paylaşma yalnızca alan katmanlarında kullanılır.")
        geo = d.gdf.geometry.values
        i, j = shapely.STRtree(geo).query(geo, predicate="dwithin", distance=1e-3)
    elif kind == "knn":
        k = int(value) if value > 0 else 8
        if not 1 <= k < n:
            raise PaftaError(f"Komşu sayısı 1 ile {n - 1} arasında olmalı.")
        near = cKDTree(xy).query(xy, k=k + 1)[1]
        mine = near == np.arange(n)[:, None]
        mine[~mine.any(1), -1] = True       # aynı yerde çok nesne varsa kendisi listede olmayabilir
        i, j = np.repeat(np.arange(n), k), near[~mine]
    else:
        reach = value if value > 0 else auto_band(xy)
        tree = cKDTree(xy)
        if tree.count_neighbors(tree, reach) > MAX_LINKS:
            raise PaftaError("Bu uzaklıkta çok fazla komşu var. Uzaklığı azalt ya da en yakın komşuları kullan.")
        p = tree.query_pairs(reach, output_type="ndarray")
        i, j = np.r_[p[:, 0], p[:, 1]], np.r_[p[:, 1], p[:, 0]]
    keep = i != j
    i, j = i[keep], j[keep]
    w = np.ones(len(i))
    if kind == "inverse":
        w = 1 / np.maximum(np.hypot(*(xy[i] - xy[j]).T), 1.0)      # 1 m altı 1 m sayılır
    if not len(i):
        raise PaftaError("Hiç komşu bulunamadı. Uzaklığı artır.")
    return sparse.csr_matrix((w, (i, j)), shape=(n, n))


def row_standard(w):
    s = np.asarray(w.sum(1)).ravel()
    return sparse.diags(np.divide(1.0, s, out=np.zeros_like(s), where=s > 0)) @ w


def _two_sided(z):
    return 2 * stats.norm.sf(np.abs(z))


def fdr(p, alpha):
    """Benjamini-Hochberg: aynı anda çok sayıda sınama için eşik."""
    s = np.sort(p)
    ok = np.flatnonzero(s <= alpha * np.arange(1, len(s) + 1) / len(s))
    return s[ok[-1]] if len(ok) else -1.0


# --- özilinti ---------------------------------------------------------------------------
def moran(x, w):
    """Küresel Moran I; rastgele dağıtma varsayımıyla (I, beklenen, z, p)."""
    w = row_standard(w)
    n, z = len(x), x - x.mean()
    s0 = w.sum()
    i = n / s0 * float(z @ (w @ z)) / float(z @ z)
    both = w + w.T
    s1 = float(both.multiply(both).sum()) / 2
    s2 = float(((np.asarray(w.sum(0)).ravel() + np.asarray(w.sum(1)).ravel())**2).sum())
    k = float((z**4).mean() / (z**2).mean()**2)
    mean = -1 / (n - 1)
    a = n * ((n * n - 3 * n + 3) * s1 - n * s2 + 3 * s0**2) - k * (n * (n - 1) * s1 - 2 * n * s2 + 6 * s0**2)
    var = a / ((n - 1) * (n - 2) * (n - 3) * s0**2) - mean**2
    score = (i - mean) / np.sqrt(var)
    return i, mean, score, float(_two_sided(score))


def general_g(x, w):
    """Getis-Ord genel G: yüksek mi, düşük mü değerler kümeleniyor? (G, beklenen, z, p)"""
    if x.min() < 0:
        raise PaftaError("Genel G eksi değerlerle hesaplanamaz.")
    n = len(x)
    s0 = w.sum()
    both = w + w.T
    s1 = float(both.multiply(both).sum()) / 2
    s2 = float(((np.asarray(w.sum(0)).ravel() + np.asarray(w.sum(1)).ravel())**2).sum())
    m1, m2, m3, m4 = (float((x**p).sum()) for p in (1, 2, 3, 4))
    g = float(x @ (w @ x)) / (m1**2 - m2)
    mean = s0 / (n * (n - 1))
    b0 = (n * n - 3 * n + 3) * s1 - n * s2 + 3 * s0**2
    b1 = -((n * n - n) * s1 - 2 * n * s2 + 6 * s0**2)
    b2 = -(2 * n * s1 - (n + 3) * s2 + 6 * s0**2)
    b3 = 4 * (n - 1) * s1 - 2 * (n + 1) * s2 + 8 * s0**2
    b4 = s1 - s2 + s0**2
    top = b0 * m2**2 + b1 * m4 + b2 * m1**2 * m2 + b3 * m1 * m3 + b4 * m1**4
    var = top / ((m1**2 - m2)**2 * n * (n - 1) * (n - 2) * (n - 3)) - mean**2
    z = (g - mean) / np.sqrt(var)
    return g, mean, z, float(_two_sided(z))


def by_distance(d, x, steps=10, start=0.0, step=0.0):
    """Moran z puanının uzaklıkla değişimi; tepe, kümelenmenin en belirgin olduğu uzaklıktır."""
    start = start or auto_band(d.xy)
    step = step or max((np.hypot(*np.ptp(d.xy, axis=0)) / 3 - start) / max(steps, 1), start / 5)
    rows = []
    for k in range(int(steps)):
        reach = start + k * step
        rows.append((reach, *moran(x, weights(d, "band", reach))))
    out = pd.DataFrame(rows, columns=["uzaklık_m", "moran_I", "beklenen", "z", "p"])
    out["tepe"] = np.where(out["z"] == out["z"].max(), "evet", "")
    return out


GROUPS = ["Yüksek-Yüksek küme", "Düşük-Düşük küme", "Yüksek-Düşük aykırı", "Düşük-Yüksek aykırı", "Anlamlı değil"]


FINE = 9999


def local_moran(x, w, tries=999, alpha=0.05, correct=True, seed=0):
    """Yerel Moran (LISA), koşullu yeniden dağıtımla p. (I, p, grup)"""
    w = row_standard(w).tocsr()
    n, z = len(x), (x - x.mean()) / x.std()
    lag = w @ z
    i = z * lag
    count = np.diff(w.indptr)
    if count.max(initial=0) > 1000:
        raise PaftaError("Bir nesnenin 1.000'den fazla komşusu var. Uzaklığı azalt.")
    r = np.random.default_rng(seed)
    size = max(1, int(count.max()))
    share = np.zeros((n, size))
    share[np.repeat(np.arange(n), count), np.concatenate([np.arange(c) for c in count]) if n else []] = w.data

    def beaten(rows, times):        # her nesneye kendisi dışından rastgele komşular
        out = np.zeros(len(rows))
        for _ in range(times):
            pick = (r.integers(0, n - 1, size=size) + r.integers(0, n - 1, size=len(rows))[:, None]) % (n - 1)
            pick += pick >= rows[:, None]
            out += z[rows] * (share[rows] * z[pick]).sum(1) >= i[rows]
        return out

    big, made = beaten(np.arange(n), tries), np.full(n, tries)
    if correct and tries < FINE:    # düzeltme, benzetim sayısının veremeyeceği kadar küçük p isteyebilir
        rows = np.flatnonzero(np.minimum(big, tries - big) < 10)
        big[rows] += beaten(rows, FINE - tries)
        made[rows] = FINE
    p = (np.minimum(big, made - big) + 1) / (made + 1)
    p[count == 0] = 1
    limit = fdr(p, alpha) if correct else alpha
    sure = p <= limit
    kind = np.select([~sure, (z > 0) & (lag > 0), (z < 0) & (lag < 0), (z > 0) & (lag < 0)], [4, 0, 1, 2], 3)
    return i, p, np.array(GROUPS, dtype=object)[kind]


HOT = ["Sıcak nokta %99", "Sıcak nokta %95", "Sıcak nokta %90", "Anlamlı değil", "Soğuk nokta %90", "Soğuk nokta %95", "Soğuk nokta %99"]
HOT_COLORS = ["#b2182b", "#ef6548", "#fdbb84", "#f0f0ea", "#c6dbef", "#6baed6", "#2166ac"]


def hot_spots(x, w, correct=True):
    """Getis-Ord Gi*: nesnenin kendisi de komşusu sayılır. (z, p, sınıf)"""
    w = (w + sparse.identity(len(x)) * (w.max() if w.nnz else 1.0)).tocsr()
    n, mean, s = len(x), x.mean(), x.std()
    a, b = np.asarray(w.sum(1)).ravel(), np.asarray(w.multiply(w).sum(1)).ravel()
    low = s * np.sqrt(np.maximum((n * b - a**2) / (n - 1), 0))
    z = np.divide(w @ x - mean * a, low, out=np.zeros(n), where=low > 0)
    return z, _two_sided(z), hot_class(z, correct)


def hot_class(z, correct=True):
    p = _two_sided(z)
    out = np.full(len(z), 3)
    for k, alpha in ((2, 0.10), (1, 0.05), (0, 0.01)):
        sure = p <= (fdr(p, alpha) if correct else alpha)
        out = np.where(sure, np.where(z > 0, k, 6 - k), out)
    return np.array(HOT, dtype=object)[out]


# --- nokta deseni ve dağılım --------------------------------------------------------------
def nearest_ratio(xy, area):
    """Ortalama en yakın komşu: (gözlenen, beklenen, oran, z, p)"""
    d = cKDTree(xy).query(xy, k=2)[0][:, 1].mean()
    n = len(xy)
    want = 0.5 / np.sqrt(n / area)
    z = (d - want) / (0.26136 / np.sqrt(n * n / area))
    return d, want, d / want, z, float(_two_sided(z))


def ripley(xy, area, steps=20, far=0.0, tries=99, seed=0):
    """L(d) = √(K/π); rastgele dağılımın alt ve üst sınırı aynı alanda benzetimle bulunur, kenar etkisi ikisinde de aynıdır."""
    far = far or np.sqrt(area.area / np.pi) / 2
    at, n = np.linspace(far / steps, far, int(steps)), len(xy)

    def curve(p):
        t = cKDTree(p)
        k = (t.count_neighbors(t, at) - n) * area.area / (n * (n - 1))
        return np.sqrt(np.maximum(k, 0) / np.pi)
    if n > 20_000:
        raise PaftaError("Ripley K en fazla 20.000 noktayla hesaplanır. Bir bölümünü seç.")
    shapely.prepare(area)
    r, box, sims = np.random.default_rng(seed), area.bounds, []
    share = area.area / shapely.box(*box).area
    for _ in range(int(tries)):
        p = np.empty((0, 2))
        while len(p) < n:
            q = r.uniform(box[:2], box[2:], (int((n - len(p)) / share * 1.2) + 10, 2))
            p = np.vstack([p, q[shapely.contains_xy(area, *q.T)]])
        sims.append(curve(p[:n]))
    seen, low, high = curve(xy), np.min(sims, 0), np.max(sims, 0)
    return pd.DataFrame({"uzaklık_m": at, "L_gözlenen": seen, "L_beklenen": np.mean(sims, 0), "L_alt": low, "L_üst": high,
                         "sonuç": np.select([seen > high, seen < low], ["kümelenmiş", "dağınık"], "rastgele")})


def median_centre(xy, w, tries=200):
    """Ağırlıklı uzaklık toplamını en aza indiren nokta (Weiszfeld)."""
    p = np.average(xy, axis=0, weights=w)
    for _ in range(tries):
        d = np.maximum(np.hypot(*(xy - p).T), 1e-9)
        q = np.average(xy, axis=0, weights=w / d)
        if np.hypot(*(q - p)) < 1e-4:
            break
        p = q
    return p


def spread(xy, w, size=1.0):
    """Ortalama merkez, ortanca merkez, standart uzaklık ve yön elipsi (büyük yarı eksen, küçük yarı eksen, kuzeyden açı)."""
    c = np.average(xy, axis=0, weights=w)
    q = xy - c
    var = np.cov(q.T, aweights=w, bias=True)
    val, vec = np.linalg.eigh(var)
    n = len(xy)
    axes = np.sqrt(np.maximum(val, 0) * 2 * (n / (n - 2) if n > 2 else 1))[::-1] * size      # √2: iki boyutta bir standart sapma düzeltmesi
    way = np.degrees(np.arctan2(*vec[:, 1])) % 180
    return c, median_centre(xy, w), float(np.sqrt(np.trace(var))) * size, axes, way


def ellipse(c, axes, way, n=181):
    t, a = np.linspace(0, 2 * np.pi, n), np.radians(way)
    u, v = axes[0] * np.cos(t), axes[1] * np.sin(t)
    ring = np.c_[c[0] + u * np.sin(a) + v * np.cos(a), c[1] + u * np.cos(a) - v * np.sin(a)]
    ring[-1] = ring[0]
    return shapely.Polygon(ring)


# --- kümeleme ----------------------------------------------------------------------------
def density_clusters(xy, method="DBSCAN", least=10, reach=0.0):
    """Nokta kümeleri; -1 gürültüdür. reach 0 ise uzaklık, k. komşu eğrisinin dirseğinden seçilir. (küme, kullanılan uzaklık)"""
    from sklearn.cluster import DBSCAN, HDBSCAN
    least = int(least)
    if not 2 <= least <= len(xy):
        raise PaftaError(f"Kümedeki en az nokta sayısı 2 ile {len(xy)} arasında olmalı.")
    xy = xy - xy.mean(0)
    if method == "HDBSCAN":
        return HDBSCAN(min_cluster_size=least, copy=True).fit_predict(xy), 0.0
    if reach <= 0:
        d = np.sort(cKDTree(xy).query(xy, k=least)[0][:, -1])
        line = d[0] + (d[-1] - d[0]) * np.linspace(0, 1, len(d))
        reach = float(d[np.argmax(line - d)]) or float(d[-1])
    return DBSCAN(eps=reach, min_samples=least).fit_predict(xy), reach


def groups(d, count=0, together=False, neighbours=8):
    """Öznitelikleri benzeyen gruplar. together: gruplar haritada bitişik kalır. (grup, siluet puanı, denenenler)"""
    from sklearn.cluster import AgglomerativeClustering, KMeans
    from sklearn.metrics import silhouette_score
    n = len(d.x)
    s = d.x.std(0)
    if (s == 0).any():
        raise PaftaError("Bütün değerleri aynı olan bir alan var. Onu listeden çıkar.")
    z = (d.x - d.x.mean(0)) / s
    link = None
    if together:
        if n > 30_000:
            raise PaftaError("Bitişik gruplama en fazla 30.000 nesneyle çalışır.")
        area = (shapely.get_dimensions(d.gdf.geometry.values) == 2).all()
        link = weights(d, "touch") if area else weights(d, "knn", min(neighbours, n - 1))
        link = link + link.T
        loose, part = sparse.csgraph.connected_components(link)
        if loose > 1:       # ayrık parçalar en yakın nesneleriyle bağlanır
            first = np.flatnonzero(part == np.argmax(np.bincount(part)))
            tree = cKDTree(d.xy[first])
            i = [k[np.argmin(tree.query(d.xy[k])[0])] for k in (np.flatnonzero(part == p) for p in range(loose)) if k[0] not in first]
            j = first[tree.query(d.xy[i])[1]]
            link = link + sparse.csr_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), shape=(n, n))

    def split(k):
        if together:
            return AgglomerativeClustering(k, connectivity=link).fit_predict(z)
        return KMeans(k, n_init=10, random_state=0).fit_predict(z)

    def score(lab):
        return silhouette_score(z, lab, sample_size=min(n, 5000), random_state=0) if len(np.unique(lab)) > 1 else -1.0
    count = int(count)
    if count and not 2 <= count < n:
        raise PaftaError(f"Grup sayısı 2 ile {n - 1} arasında olmalı.")
    tried = {k: (lab := split(k), score(lab)) for k in ([count] if count else range(2, min(11, n)))}
    best = max(tried, key=lambda k: tried[k][1])
    order = np.argsort(-np.bincount(tried[best][0]))        # en kalabalık grup 1 olsun
    rank = np.empty(len(order), int)
    rank[order] = np.arange(1, len(order) + 1)
    return rank[tried[best][0]], tried[best][1], pd.DataFrame({"grup_sayısı": list(tried), "siluet": [v[1] for v in tried.values()]})


# --- regresyon ----------------------------------------------------------------------------
def _design(x):
    return np.column_stack([np.ones(len(x)), x])


def _aicc(n, rss, k):
    """k: etkin parametre sayısı (sabit dahil)."""
    return n * np.log(rss / n) + n * np.log(2 * np.pi) + n * (n + k) / max(n - 2 - k, 1e-9)


def ols(y, x, names):
    """En küçük kareler: (katsayı tablosu, özet, tahmin, artık, standartlaştırılmış artık)"""
    a, n = _design(x), len(y)
    k = a.shape[1]
    if n <= k + 2:
        raise PaftaError("Nesne sayısı açıklayıcı alan sayısına göre az.")
    if np.linalg.matrix_rank((a - np.r_[0, x.mean(0)]) / np.r_[1, np.maximum(x.std(0), 1e-300)]) < k:
        raise PaftaError("Açıklayıcı alanlardan biri diğerlerinin birleşimi ya da sabit. Birini çıkar.")
    q, r = np.linalg.qr(a)
    beta = np.linalg.solve(r, q.T @ y)
    guess = a @ beta
    e = y - guess
    rss, tss = float(e @ e), float(((y - y.mean())**2).sum())
    s2, inv = rss / (n - k), np.linalg.inv(r)
    cov = inv @ inv.T
    se = np.sqrt(s2 * np.diag(cov))
    h = (q**2).sum(1)
    meat = inv @ (q.T * (e**2)) @ q @ inv.T * n / (n - k)       # HC1: değişen varyansa dayanıklı
    robust = np.sqrt(np.diag(meat))
    c = np.corrcoef(x.T) if x.shape[1] > 1 else np.ones((1, 1))
    vif = np.diag(np.linalg.inv(c)) if x.shape[1] > 1 else np.ones(1)
    t = beta / se
    table = pd.DataFrame({"değişken": ["Sabit", *names], "katsayı": beta, "std_hata": se, "t": t, "p": 2 * stats.t.sf(np.abs(t), n - k),
                          "dayanıklı_std_hata": robust, "dayanıklı_p": 2 * stats.t.sf(np.abs(beta / robust), n - k), "VIF": [np.nan, *vif]})
    r2 = 1 - rss / tss
    f = (tss - rss) / (k - 1) / s2
    g = e**2 / (rss / n)
    bp = float(n * (1 - ((g - a @ np.linalg.lstsq(a, g, rcond=None)[0])**2).sum() / ((g - g.mean())**2).sum()))
    jb = stats.jarque_bera(e)
    note = {"n": n, "R2": r2, "düzeltilmiş_R2": 1 - (1 - r2) * (n - 1) / (n - k), "AICc": _aicc(n, rss, k), "F": f, "F_p": float(stats.f.sf(f, k - 1, n - k)),
            "Koenker_BP": bp, "Koenker_p": float(stats.chi2.sf(bp, k - 1)), "Jarque_Bera": float(jb.statistic), "JB_p": float(jb.pvalue)}
    return table, note, guess, e, e / np.sqrt(np.maximum(s2 * (1 - h), 1e-300))


def glm(y, x, names, family):
    """Lojistik (0/1) ya da Poisson (sayım) regresyonu; yinelemeli ağırlıklı en küçük kareler."""
    if family == "logit" and not np.isin(y, (0, 1)).all():
        raise PaftaError("Lojistik regresyonda bağımlı alan yalnızca 0 ve 1 içermeli.")
    if family == "logit" and np.ptp(y) == 0:
        raise PaftaError("Bağımlı alanda hem 0 hem 1 bulunmalı.")
    if family == "poisson" and ((y < 0) | (y != np.round(y))).any():
        raise PaftaError("Poisson regresyonunda bağımlı alan sıfır ya da artı tam sayı olmalı.")
    mean, s = x.mean(0), x.std(0)
    if (s == 0).any():
        raise PaftaError("Açıklayıcı alanlardan biri sabit. Onu çıkar.")
    a = _design((x - mean) / s)
    b = np.zeros(a.shape[1])
    if family == "poisson":
        b[0] = np.log(max(y.mean(), 1e-9))
    for _ in range(100):
        eta = np.clip(a @ b, -500, 30 if family == "poisson" else 500)
        mu = np.exp(eta) if family == "poisson" else 1 / (1 + np.exp(-eta))
        w = np.maximum(mu if family == "poisson" else mu * (1 - mu), 1e-10)
        info = a.T @ (a * w[:, None])
        try:
            step = np.linalg.solve(info, a.T @ (y - mu))
        except np.linalg.LinAlgError:
            raise PaftaError("Açıklayıcı alanlardan biri diğerlerinin birleşimi. Birini çıkar.") from None
        b = b + step
        if np.abs(step).max() < 1e-9:
            break
    else:
        raise PaftaError("Model yakınsamadı. Açıklayıcı alanlar 0 ve 1'leri kusursuz ayırıyor olabilir.")
    cov = np.linalg.inv(info)
    back = np.diag(np.r_[1, 1 / s])
    back[0, 1:] = -mean / s         # özgün birimlere dönüş
    beta, se = back @ b, np.sqrt(np.diag(back @ cov @ back.T))
    with np.errstate(divide="ignore", invalid="ignore"):
        if family == "poisson":
            dev = 2 * (np.where(y > 0, y * np.log(y / mu), 0) - (y - mu)).sum()
            null = 2 * (np.where(y > 0, y * np.log(y / y.mean()), 0)).sum()
        else:
            like = lambda m: -2 * (y * np.log(np.maximum(m, 1e-300)) + (1 - y) * np.log(np.maximum(1 - m, 1e-300))).sum()
            dev, null = like(mu), like(np.full(len(y), y.mean()))
    z = beta / se
    table = pd.DataFrame({"değişken": ["Sabit", *names], "katsayı": beta, "std_hata": se, "z": z, "p": _two_sided(z), "exp_katsayı": np.exp(np.clip(beta, -700, 700))})
    return table, {"n": len(y), "sapma": dev, "boş_sapma": null, "açıklanan_sapma": 1 - dev / null}, mu, y - mu, (y - mu) / np.sqrt(w)


def gwr(xy, y, x, neighbours=0):
    """Coğrafi ağırlıklı regresyon; uyarlanır bisquare çekirdek. Komşu sayısı 0 ise AICc'yi en aza indiren değer aranır.

    (katsayılar n × k, yerel R², tahmin, standartlaştırılmış artık, özet)"""
    a, n = _design(x), len(y)
    k = a.shape[1]
    if n > 10_000:
        raise PaftaError("Coğrafi ağırlıklı regresyon en fazla 10.000 nesneyle çalışır.")
    least = max(k + 2, 10)
    if n <= least + 1:
        raise PaftaError("Bu kadar açıklayıcı alan için nesne sayısı az.")
    middle, size = x.mean(0), np.maximum(x.std(0), 1e-300)
    s = _design((x - middle) / size)
    d = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1)) if n <= 3000 else None
    tree = cKDTree(xy)

    def run(m, full=False):
        betas, hat, trace, r2 = np.empty((n, k)), np.empty(n), 0.0, np.empty(n)
        for lot in np.array_split(np.arange(n), max(1, n * m // 2_000_000 + 1)):
            if d is not None:
                near = np.argpartition(d[lot], m - 1, axis=1)[:, :m]
                h = np.take_along_axis(d[lot], near, 1)
            else:
                h, near = tree.query(xy[lot], k=m)
            top = h.max(1, keepdims=True) * (1 + 1e-9)
            w = np.maximum(1 - (h / np.maximum(top, 1e-12))**2, 0)**2
            q, yy = s[near], y[near]
            qw = q * w[..., None]
            left = qw.transpose(0, 2, 1) @ q
            try:
                c = np.linalg.solve(left, qw.transpose(0, 2, 1))
            except np.linalg.LinAlgError:
                return None
            b = (c @ yy[..., None])[..., 0]
            betas[lot] = b
            me = near == lot[:, None]
            row = (s[lot][:, None] @ c)[:, 0]
            hat[lot] = (row * me).sum(1)
            if full:
                mean = (w * yy).sum(1) / w.sum(1)
                res = yy - (q @ b[..., None])[..., 0]
                with np.errstate(divide="ignore", invalid="ignore"):
                    r2[lot] = 1 - (w * res**2).sum(1) / (w * (yy - mean[:, None])**2).sum(1)
                trace += float((row**2).sum())
        guess = (s * betas).sum(1)
        rss = float(((y - guess)**2).sum())
        v1 = float(hat.sum())
        if not np.isfinite(rss) or n - 2 - v1 <= 0:
            return None
        return _aicc(n, max(rss, 1e-300), v1), betas, r2, guess, hat, rss, v1, trace
    if neighbours:
        m = int(neighbours)
        if not least <= m <= n:
            raise PaftaError(f"Komşu sayısı {least} ile {n} arasında olmalı.")
    else:       # altın oran araması
        seen = {}

        def cost(m):
            if m not in seen:
                r = run(m)
                seen[m] = np.inf if r is None else r[0]
            return seen[m]
        low, high = least, n
        g = (5**0.5 - 1) / 2
        while high - low > 3:
            a1, a2 = int(round(high - g * (high - low))), int(round(low + g * (high - low)))
            if a1 >= a2:
                break
            if cost(a1) <= cost(a2):
                high = a2
            else:
                low = a1
        m = min(range(low, high + 1), key=cost)
    r = run(m, True)
    if r is None:
        raise PaftaError("Yerel modeller çözülemedi: komşulukta sabit kalan alan olabilir. Komşu sayısını artır.")
    aicc, b, r2, guess, hat, rss, v1, v2 = r
    s2 = rss / (n - 2 * v1 + v2)
    out = np.column_stack([b[:, 0] - (b[:, 1:] * middle / size).sum(1), b[:, 1:] / size])
    tss = float(((y - y.mean())**2).sum())
    note = {"n": n, "komşu_sayısı": m, "AICc": aicc, "R2": 1 - rss / tss, "düzeltilmiş_R2": 1 - (rss / (n - v1)) / (tss / (n - 1)), "etkin_parametre": v1}
    return out, r2, guess, (y - guess) / np.sqrt(np.maximum(s2 * (1 - hat), 1e-300)), note


def forest(y, x, names, new=None, classes=False, trees=300):
    """Rastgele orman: (tahmin, yeni yerlerin tahmini, önem tablosu, özet). Doğruluk, ağaçların görmediği kayıtlarla ölçülür."""
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.inspection import permutation_importance
    fit = (RandomForestClassifier if classes else RandomForestRegressor)(int(trees), oob_score=True, n_jobs=-1, random_state=0, min_samples_leaf=1 if classes else 3)
    fit.fit(x, y)
    pick = np.random.default_rng(0).choice(len(x), min(len(x), 2000), replace=False)
    imp = permutation_importance(fit, x[pick], y[pick], n_repeats=5, random_state=0).importances_mean
    table = pd.DataFrame({"değişken": names, "önem": imp / max(imp.sum(), 1e-300)}).sort_values("önem", ascending=False, ignore_index=True)
    seen = fit.classes_[fit.oob_decision_function_.argmax(1)] if classes else fit.oob_prediction_
    return seen, None if new is None else fit.predict(new), table, {"n": len(y), "doğruluk" if classes else "R2": fit.oob_score_}
