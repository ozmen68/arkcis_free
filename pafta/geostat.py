"""Kriging: deneysel variogram, model uydurma, tahmin ve hata yüzeyi, çapraz doğrulama.

Kovaryans C(h) = kısmi eşik × (1 - g(h / menzil)); külçe yalnızca h = 0'da eklenir. Hesap her hücre için en yakın noktalarla yapılır.

Yardımcı veri iki yolla katılır: raster dış eğilim olur (yerel doğrusal ilişki), nokta ölçümleri eş kriging ile kullanılır.
Deneysel Bayes kriging variogramı tek doğru saymaz: örtüşen alt kümelerin her birinde çok sayıda olası variogramı olabilirlikle tartar."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import rasterio
import shapely
from pyproj import CRS
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.stats import norm
from threadpoolctl import threadpool_limits

from . import network, raster
from .core import PaftaError

# Menzil her modelde yapının pratikte bittiği uzaklıktır (üstel ve Gauss'ta eşiğin %95'i)
SHAPES = {"Küresel": lambda r: np.where(r < 1, 1.5 * r - 0.5 * r**3, 1.0), "Üstel": lambda r: 1 - np.exp(-3 * r),
          "Gauss": lambda r: 1 - np.exp(-3 * r**2)}
KINDS = {"Olağan (ortalama bilinmiyor)": "ordinary", "Evrensel (doğrusal eğilim)": "universal", "Basit (ortalama sabit)": "simple",
         "Yardımcı rasterle (ör. yükseklik)": "drift", "Yardımcı ölçümlerle (eş kriging)": "co", "Deneysel Bayes (belirsizliği daha gerçekçi)": "bayes"}
WHAT = {"Tahmin": "value", "Standart hata": "error", "Eşiği aşma olasılığı": "chance"}
MAX_CELLS = 100_000_000
SUBSET, DRAWS = 100, 30      # Bayes: alt kümedeki nokta ve denenen variogram sayısı


@dataclass
class Variogram:
    shape: str
    nugget: float
    sill: float         # kısmi eşik (külçe hariç)
    reach: float
    angle: float = 0.0  # en uzun menzilin kuzeyden saat yönünde açısı
    ratio: float = 1.0  # kısa menzil / uzun menzil
    lags: np.ndarray = None
    gammas: np.ndarray = None
    pairs: np.ndarray = None

    def gamma(self, h):
        h = np.asarray(h, float)
        return np.where(h > 0, self.nugget + self.sill * SHAPES[self.shape](h / self.reach), 0.0)

    def cov(self, h):
        return self.sill * (1 - SHAPES[self.shape](h / self.reach)) + np.where(h < 1e-9, self.nugget, 0.0)

    def text(self):
        return f"{self.shape}: külçe {self.nugget:.4g}, kısmi eşik {self.sill:.4g}, menzil {self.reach:.4g} m" + (
            f", yön {self.angle:.0f}°, oran {self.ratio:.2f}" if self.ratio < 1 else "")


def data(layer, field):
    """Çalışma sisteminde nokta ve değerler; aynı yerdeki ölçümlerin ortalaması alınır."""
    g = layer.subset()
    crs = network.work_crs(g)
    v = g[field].astype("float64").to_numpy(na_value=np.nan)
    ok = np.isfinite(v)
    if ok.sum() < 10:
        raise PaftaError("Kriging için değeri dolu en az 10 nokta gerekir.")
    xy = shapely.get_coordinates(network.points_of(g[ok], crs))
    xy, k = np.unique(xy, axis=0, return_inverse=True)
    k = k.ravel()
    v = np.bincount(k, v[ok]) / np.bincount(k)
    if len(xy) < 10:
        raise PaftaError("Kriging için en az 10 farklı yerde ölçüm gerekir.")
    if np.ptp(v) == 0:
        raise PaftaError("Bütün değerler aynı; kriging yapılamaz.")
    return xy, v, CRS(crs)


def _turn(angle, ratio):
    """Yön farkını gideren dönüşüm: kısa eksendeki uzaklıklar büyütülür."""
    a = np.radians(angle)
    return np.array([[np.sin(a), np.cos(a)], [np.cos(a) / ratio, -np.sin(a) / ratio]]).T


def _drift(xy):
    return np.column_stack([np.ones(len(xy)), xy])


def empirical(xy, v, reach=0.0, bins=15, seed=0):
    """Deneysel variogram: (uzaklık, yarı varyans, çift sayısı)."""
    if len(xy) > 3000:
        pick = np.random.default_rng(seed).choice(len(xy), 3000, replace=False)
        xy, v = xy[pick], v[pick]
    i, j = np.triu_indices(len(xy), 1)
    h = np.hypot(*(xy[i] - xy[j]).T)
    top = reach if reach > 0 else np.hypot(*np.ptp(xy, axis=0)) / 3
    ok = h <= top
    if ok.sum() < 30:
        ok = h <= np.partition(h, min(len(h) - 1, 30))[min(len(h) - 1, 30)]
    h, half = h[ok], (v[i[ok]] - v[j[ok]])**2 / 2
    k = np.minimum((h / h.max() * bins).astype(int), bins - 1)
    n = np.bincount(k, minlength=bins)
    use = n > 0
    return np.bincount(k, h, bins)[use] / n[use], np.bincount(k, half, bins)[use] / n[use], n[use]


def fit(xy, v, shape="Otomatik", reach=0.0, bins=15, trend=False, neighbours=16, angle=0.0, ratio=1.0, by=None):
    """Ağırlıklı en küçük kareler (N/γ²: Cressie). Otomatikte modeller çapraz doğrulamayla karşılaştırılır. by: yardımcı değer"""
    if not 0 < ratio <= 1:
        raise PaftaError("Yön oranı 0 ile 1 arasında olmalı.")
    mid = xy.mean(0)
    p = (xy - mid) @ _turn(angle, ratio)
    y = v
    if trend or by is not None:       # eğilim çıkarılmazsa variogram sonsuza büyür
        d = _drift((xy - mid) / max(np.ptp(xy), 1e-9)) if by is None else np.column_stack((np.ones(len(v)), (by - by.mean()) / max(by.std(), 1e-12)))
        y = v - d @ np.linalg.lstsq(d, v, rcond=None)[0]
    lags, gam, n = empirical(p, y, reach, bins)
    var, far = max(float(np.var(y)), 1e-30), float(lags[-1])
    models = []
    for s in SHAPES if shape == "Otomatik" else [shape]:
        best = None
        for c0 in (0.05, 0.4):
            for a0 in (0.3, 0.8):
                def miss(q):
                    m = q[0] + q[1] * SHAPES[s](lags / (q[2] * far))
                    return np.sqrt(n) * (gam / var / np.maximum(m, 1e-9) - 1)
                r = least_squares(miss, [c0, 1 - c0, a0], bounds=([0, 1e-6, 1e-3], [20, 100, 5]))
                if best is None or r.cost < best.cost:
                    best = r
        c, sill, a = best.x
        # Gauss modeli külçesiz sayısal olarak kararsızdır
        models.append(Variogram(s, max(c, 1e-4 if s == "Gauss" else 0.0) * var, sill * var, a * far, angle, ratio, lags, gam, n))
    if len(models) == 1:
        return models[0]
    pick = np.random.default_rng(0).choice(len(xy), min(len(xy), 400), replace=False)
    kind = "universal" if trend else "ordinary" if by is None else "drift"
    return min(models, key=lambda m: float(np.sqrt(np.mean((leave_one_out(xy, v, m, kind, neighbours, pick, by)[0] - v[pick])**2))))


def _solve(p, xy, v, near, d0, model, kind, mean, by=None, here=None):
    """Bir küme hedef için kriging. p, xy: yön dönüşümü yapılmış; near: hedef × komşu. by, here: yardımcı değer (noktada, hedefte)"""
    n, k = near.shape
    q = xy[near]
    c = model.cov(np.sqrt(((q[:, :, None] - q[:, None])**2).sum(-1)))
    c0 = model.cov(d0)
    c[:, np.arange(k), np.arange(k)] = model.sill + model.nugget
    extra = {"simple": 0, "ordinary": 1, "drift": 2, "universal": 3}[kind]
    a, b = np.zeros((n, k + extra, k + extra)), np.zeros((n, k + extra))
    a[:, :k, :k], b[:, :k] = c, c0
    if extra:
        a[:, :k, k], a[:, k, :k], b[:, k] = 1, 1, 1
    if extra > 1:       # eğilim hedefe göre ve ölçekli: sayısal kararlılık
        f = q - p[:, None] if kind == "universal" else (by[near] - here[:, None])[..., None]
        size = np.maximum(d0.max(1), 1e-9)[:, None, None] if kind == "universal" else max(float(by.std()), 1e-12)
        f = f / size
        a[:, :k, k + 1:], a[:, k + 1:, :k] = f, f.transpose(0, 2, 1)
        # komşular tek doğru üzerindeyse ya da hepsinin yardımcı değeri aynıysa sistem tekil kalmasın
        a[:, k + 1:, k + 1:] -= np.eye(extra - 1) * 1e-10
    try:
        w = np.linalg.solve(a, b[..., None])[..., 0]
    except np.linalg.LinAlgError:
        w = (np.linalg.pinv(a) @ b[..., None])[..., 0]
    var = model.sill + model.nugget - (w * b).sum(1)
    z = (w[:, :k] * (v[near] - mean)).sum(1) + mean if kind == "simple" else (w[:, :k] * v[near]).sum(1)
    return z, np.sqrt(np.maximum(var, 0))


def estimate(at, xy, v, model, kind="ordinary", neighbours=16, by=None, here=None):
    """Verilen yerlerde (tahmin, standart hata)."""
    turn, mid = _turn(model.angle, model.ratio), xy.mean(0)
    p, q = (at - mid) @ turn, (xy - mid) @ turn
    d, near = cKDTree(q).query(p, k=min(neighbours, len(q)))
    return _solve(p, q, v, near, d, model, kind, v.mean(), by, here)


def leave_one_out(xy, v, model, kind="ordinary", neighbours=16, pick=None, by=None):
    """Her noktayı kendisi olmadan tahmin eder."""
    turn, mid = _turn(model.angle, model.ratio), xy.mean(0)
    q = (xy - mid) @ turn
    pick = np.arange(len(xy)) if pick is None else pick
    k = min(neighbours + 1, len(q))
    parts = []
    tree = cKDTree(q)
    for part in np.array_split(pick, max(1, len(pick) // 5000)):
        d, near = tree.query(q[part], k=k)
        keep = near != part[:, None]
        keep[keep.all(1), -1] = False
        parts.append(_solve(q[part], q, v, near[keep].reshape(len(part), -1), d[keep].reshape(len(part), -1), model, kind, v.mean(), by,
                            None if by is None else by[part]))
    return tuple(np.concatenate(x) for x in zip(*parts))


# --- eş kriging ------------------------------------------------------------------------------
@dataclass
class Pair:
    """Doğrusal eş bölgeselleşme modeli: iki değişken aynı biçim ve menzili paylaşır (değerler birim varyanslı)."""
    shape: str
    reach: float
    sills: np.ndarray       # 2×2, yarı tanımlı artı
    nuggets: np.ndarray     # 2×2
    angle: float = 0.0
    ratio: float = 1.0

    def cov(self, h, i, j):
        return self.sills[i, j] * (1 - SHAPES[self.shape](h / self.reach)) + np.where(h < 1e-9, self.nuggets[i, j], 0.0)

    @property
    def share(self):
        """İki değişkenin yapısal ilişkisi (-1 … 1)."""
        return float(self.sills[0, 1] / np.sqrt(max(self.sills[0, 0] * self.sills[1, 1], 1e-300)))


def _pairs(a, b, top, seed=0, most=3000):
    """İki nokta kümesi arasında `top` uzaklığına kadar çiftler: (sıra a, sıra b, uzaklık)"""
    r = np.random.default_rng(seed)
    ia = np.arange(len(a)) if len(a) <= most else r.choice(len(a), most, replace=False)
    ib = np.arange(len(b)) if len(b) <= most else r.choice(len(b), most, replace=False)
    m = cKDTree(a[ia]).sparse_distance_matrix(cKDTree(b[ib]), top, output_type="coo_matrix")
    return ia[m.row], ib[m.col], m.data


def fit_pair(xy, v, xy2, v2, model, bins=15):
    """Menzil iki değişkenin kendi variogramlarından ortak bulunur; ilişki çapraz kovaryanstan. v, v2: birim varyanslı

    Çapraz kovaryans aynı yerde ölçüm istemez; çapraz variogram isterdi."""
    turn, mid = _turn(model.angle, model.ratio), xy.mean(0)
    p, q = (xy - mid) @ turn, (xy2 - mid) @ turn
    own = [(model.lags, model.gammas, model.pairs), empirical(q, v2, float(model.lags[-1]) * 1.02, bins)]

    def closest(lags, gam, n, a):
        """Bu menzilde en iyi (uyumsuzluk, külçe, eşik)."""
        c = np.linspace(0, 0.95, 20)[:, None]
        g = c + (1 - c) * SHAPES[model.shape](lags / a)
        u = (n * gam / g).sum(1) / np.maximum((n * (gam / g)**2).sum(1), 1e-300)        # 1/ölçek, kapalı biçim
        miss = (n * (u[:, None] * gam / g - 1)**2).sum(1) / n.sum()
        i = int(np.argmin(miss))
        return miss[i], c[i, 0] / u[i], (1 - c[i, 0]) / u[i]
    tries = [(a, *(closest(*o, a) for o in own)) for a in model.lags[-1] * np.geomspace(0.1, 3, 40)]
    a, (_, n1, s1), (_, n2, s2) = min(tries, key=lambda t: t[1][0] + t[2][0])
    z, z2 = v - v.mean(), v2 - v2.mean()
    i, j, h = _pairs(p, q, a * 0.7)
    near = h < 1e-9
    r = 1 - SHAPES[model.shape](h[~near] / a)
    cross = float((r * z[i[~near]] * z2[j[~near]]).sum() / max((r**2).sum(), 1e-12))
    # ortalamayı veriden çıkarmak kovaryansı küçültür; ikincilin aynı yolla bulunan kovaryansına oranlamak bunu giderir
    k, l, h = _pairs(q, q, a * 0.7, 1)
    r = np.where(k != l, 1 - SHAPES[model.shape](h / a), 0)
    self_ = float((r * z2[k] * z2[l]).sum() / max((r**2).sum(), 1e-12))
    cross = cross / self_ * s2 if self_ > 0.05 * s2 else cross
    cross = np.clip(cross, -0.99 * np.sqrt(s1 * s2), 0.99 * np.sqrt(s1 * s2))
    same = float((z[i[near]] * z2[j[near]]).mean()) - cross if near.sum() >= 10 else 0.0
    same = np.clip(same, -0.99 * np.sqrt(n1 * n2), 0.99 * np.sqrt(n1 * n2))
    return Pair(model.shape, float(a), np.array([[s1, cross], [cross, s2]]), np.array([[n1, same], [same, n2]]), model.angle, model.ratio)


def _solve_pair(q1, z1, n1, d1, q2, z2, n2, d2, m):
    """Sıradan eş kriging: birincil ağırlıkların toplamı 1, ikincillerin 0. q1, q2: komşu koordinatları"""
    n, k, l = len(q1), n1.shape[1], n2.shape[1]
    a, b = np.zeros((n, k + l + 2, k + l + 2)), np.zeros((n, k + l + 2))
    far = lambda x, y: np.sqrt(((x[:, :, None] - y[:, None])**2).sum(-1))
    a[:, :k, :k], a[:, k:k + l, k:k + l], a[:, :k, k:k + l] = m.cov(far(q1, q1), 0, 0), m.cov(far(q2, q2), 1, 1), m.cov(far(q1, q2), 0, 1)
    i, j = np.arange(k), np.arange(k, k + l)
    a[:, i, i], a[:, j, j] = m.sills[0, 0] + m.nuggets[0, 0], m.sills[1, 1] + m.nuggets[1, 1] + 1e-9
    a[:, k:k + l, :k] = a[:, :k, k:k + l].transpose(0, 2, 1)
    a[:, :k, k + l] = a[:, k + l, :k] = a[:, k:k + l, k + l + 1] = a[:, k + l + 1, k:k + l] = 1
    b[:, :k], b[:, k:k + l], b[:, k + l] = m.cov(d1, 0, 0), m.cov(d2, 0, 1), 1
    try:
        w = np.linalg.solve(a, b[..., None])[..., 0]
    except np.linalg.LinAlgError:
        w = (np.linalg.pinv(a) @ b[..., None])[..., 0]
    z = (w[:, :k] * z1[n1]).sum(1) + (w[:, k:k + l] * z2[n2]).sum(1)
    return z, np.sqrt(np.maximum(m.sills[0, 0] + m.nuggets[0, 0] - (w * b).sum(1), 0))


# --- deneysel Bayes kriging -------------------------------------------------------------------------
class Bayes:
    """Örtüşen alt kümeler; her birinde olabilirlikle tartılmış variogramlar. Sonuç normal dağılımların karışımıdır."""

    def __init__(self, xy, v, model, seed=0):
        self.xy, self.v, self.model = xy, v, model
        self.mid, self.turn = xy.mean(0), _turn(model.angle, model.ratio)
        self.q = (xy - self.mid) @ self.turn
        tree, self.sets = cKDTree(self.q), []
        rng = np.random.default_rng(seed)
        for part in self._split(np.arange(len(xy))):
            centre = self.q[part].mean(0)
            idx = np.sort(tree.query(centre, k=min(SUBSET, len(xy)))[1]) if len(part) < len(xy) else part
            self.sets.append((centre, idx, *self._models(idx, rng)))
        self.centres = cKDTree(np.array([s[0] for s in self.sets]))

    def _split(self, idx):
        if len(idx) <= (SUBSET if len(idx) == len(self.xy) else SUBSET // 2):
            return [idx]
        axis = int(np.argmax(np.ptp(self.q[idx], axis=0)))
        idx = idx[np.argsort(self.q[idx, axis], kind="stable")]
        return self._split(idx[:len(idx) // 2]) + self._split(idx[len(idx) // 2:])

    def _models(self, idx, rng):
        """(ağırlıklar, [külçe, eşik, menzil] dizisi, ters matrisler)"""
        q, v, n, shape = self.q[idx], self.v[idx], len(idx), SHAPES[self.model.shape]
        i, j = np.triu_indices(n, 1)
        h = np.hypot(*(q[i] - q[j]).T)
        full = np.sqrt(((q[:, None] - q[None])**2).sum(-1))
        top = max(np.quantile(h, 0.6), 1e-9)
        use, bins = h <= top, 12
        k = np.minimum((h[use] / top * bins).astype(int), bins - 1)
        count = np.bincount(k, minlength=bins)
        ok = count > 0
        lags = np.bincount(k, h[use], bins)[ok] / count[ok]
        ranges, shares = top * np.geomspace(0.08, 3, 24), np.linspace(0, 1, 13)
        ranges, shares = (g.ravel() for g in np.meshgrid(ranges, shares, indexing="ij"))
        g = np.maximum(shares[:, None] + (1 - shares[:, None]) * shape(lags / ranges[:, None]), 1e-9)

        def fitted(values):
            """Sütun sütun deneysel variogram ve ızgara üzerinde en iyi model."""
            half = (values[i[use]] - values[j[use]])**2 / 2
            gam = np.stack([np.bincount(k, half[:, c], bins)[ok] / count[ok] for c in range(half.shape[1])], 1)
            x, y = (count[ok] / g) @ gam, (count[ok] / g**2) @ gam**2
            c = np.argmin(-x**2 / np.maximum(y, 1e-300), axis=0)
            size = np.arange(half.shape[1])
            s = y[c, size] / np.maximum(x[c, size], 1e-300)
            return np.column_stack((s * shares[c], s * (1 - shares[c]), ranges[c]))

        def matrix(m):
            c = m[1] * (1 - shape(full / m[2]))
            c[np.diag_indices(n)] = m[0] + m[1] * (1 + 1e-7) + 1e-12 * self.v.var()
            return c
        base = fitted(v[:, None])
        noise = rng.normal(size=(n, DRAWS))
        models = np.vstack((base, fitted(np.linalg.cholesky(matrix(base[0])) @ noise)))
        inverse, score = np.empty((len(models), n + 1, n + 1)), np.empty(len(models))
        a = np.ones((n + 1, n + 1))
        a[n, n] = 0
        for c, m in enumerate(models):
            a[:n, :n] = matrix(m)
            b = inverse[c] = np.linalg.inv(a)
            # kısıtlı olabilirlik: |C|·(1ᵀC⁻¹1) = -|A|
            score[c] = -0.5 * (np.linalg.slogdet(a)[1] + v @ b[:n, :n] @ v)
        w = np.exp(score - score.max())
        keep = w > 0.01 * w.max()
        return w[keep] / w[keep].sum(), models[keep], inverse[keep]

    def mixture(self, at, own=None):
        """Karışımın parçaları: (ağırlık, ortalama, varyans), her biri hedef × parça. own: hedefin kendi sırası (dışarıda bırakılır)"""
        p = (at - self.mid) @ self.turn
        many = len(self.sets)
        d, near = self.centres.query(p, k=min(4, many))
        d, near = d.reshape(len(p), -1), near.reshape(len(p), -1)
        if many >= 4:       # dördüncü merkezde ağırlık sıfır: alt kümeler arasında basamak oluşmaz
            blend = np.maximum(1 - d[:, :3] / np.maximum(d[:, 3:], 1e-12), 0)**2 + 1e-12
            near = near[:, :3]
        else:
            blend = 1 / np.maximum(d, 1e-9)**2
        blend /= blend.sum(1, keepdims=True)
        width = max(len(s[2]) for s in self.sets)
        shape = SHAPES[self.model.shape]
        w, mean, var = (np.zeros((len(p), near.shape[1], width)) for _ in range(3))
        for t in np.unique(near):
            _, idx, weights, models, inverse = self.sets[t]
            row, slot = np.nonzero(near == t)
            h = np.sqrt(((p[row, None] - self.q[idx][None])**2).sum(-1))
            v, n = self.v[idx], len(idx)
            place = np.full(len(row), -1)
            if own is not None:
                s = np.searchsorted(idx, own[row])
                hit = (s < n) & (idx[np.minimum(s, n - 1)] == own[row])
                place[hit] = s[hit]
            for c, (nugget, sill, reach) in enumerate(models):
                b, solved = np.ones((len(row), n + 1)), inverse[c]
                b[:, :n] = sill * (1 - shape(h / reach)) + np.where(h < 1e-9, nugget, 0)
                x = b @ solved
                m, s2 = x[:, :n] @ v, nugget + sill - (x * b).sum(1)
                o = place >= 0
                if o.any():     # Dubrule: noktayı çıkarmanın sonucu ters matristen okunur
                    k = place[o]
                    diag = solved[k, k]
                    m[o], s2[o] = v[k] - (solved[:n, :n] @ v)[k] / diag, 1 / diag
                w[row, slot, c], mean[row, slot, c], var[row, slot, c] = blend[row, slot] * weights[c], m, np.maximum(s2, 0)
        return tuple(x.reshape(len(p), -1) for x in (w, mean, var))

    def estimate(self, at, own=None):
        w, m, s2 = self.mixture(at, own)
        z = (w * m).sum(1)
        return z, np.sqrt((w * (s2 + (m - z[:, None])**2)).sum(1))

    def above(self, at, limit):
        w, m, s2 = self.mixture(at)
        se = np.sqrt(s2)
        return (w * np.where(se > 0, norm.sf((limit - m) / np.maximum(se, 1e-300)), m > limit)).sum(1)


# --- yardımcı veri -------------------------------------------------------------------------------------
def sample(layer, xy, crs):
    """Rasterin noktalardaki değeri (en yakın hücreler arasında doğrusal); dışarıda boş."""
    with raster._open(layer) as src, WarpedVRT(src, crs=crs.to_wkt(), resampling=Resampling.bilinear) as vrt:
        out = np.fromiter((x[0] if not np.ma.getmaskarray(x)[0] else np.nan for x in vrt.sample(xy, masked=True)), "float64", len(xy))
    return out


def check(xy, v, crs, model, kind, neighbours, by=None, given=None):
    """Çapraz doğrulama: nokta tablosu ve özet. given: hazır (tahmin, standart hata)"""
    z, se = given if given is not None else leave_one_out(xy, v, model, kind, neighbours, by=by)
    miss = z - v
    with np.errstate(divide="ignore", invalid="ignore"):
        std = np.where(se > 0, miss / se, np.nan)
    table = gpd.GeoDataFrame({"ölçülen": v, "tahmin": z, "hata": miss, "standart_hata": se, "ölçekli_hata": std}, geometry=shapely.points(xy), crs=crs)
    note = {"ortalama_hata": miss.mean(), "KOKH": np.sqrt((miss**2).mean()), "ortalama_standart_hata": np.sqrt((se**2).mean()),
            "ölçekli_KOKH": np.sqrt(np.nanmean(std**2)), "R2": np.corrcoef(v, z)[0, 1]**2 if np.ptp(z) > 0 else 0.0}
    return table, note


def krige(layer, path, field, cell, shape="Otomatik", kind="ordinary", what="value", neighbours=16, reach=0.0, angle=0.0, ratio=1.0,
          limit=0.0, given=None, helper=None, points=None, field2=None):
    """Raster yazar; (çapraz doğrulama tablosu, özet, model) döndürür. given: (külçe, kısmi eşik, menzil)

    helper: yardımcı raster (drift); points, field2: yardımcı ölçümler (co). Bu türlerde özetteki `yardımsız_KOKH`
    aynı noktaların yardımcı veri olmadan hatasıdır."""
    if cell <= 0:
        raise PaftaError("Hücre boyutu sıfırdan büyük olmalı.")
    neighbours = int(neighbours)
    if not 3 <= neighbours <= 64:
        raise PaftaError("Komşu sayısı 3 ile 64 arasında olmalı.")
    if kind == "drift" and helper is None:
        raise PaftaError("Bu yöntem için “Yardımcı raster” seç (ör. yükseklik modeli).")
    if kind == "co" and (points is None or not field2):
        raise PaftaError("Eş kriging için “Yardımcı ölçümler” katmanını ve değer alanını seç.")
    if kind in ("universal", "drift"):
        neighbours = max(neighbours, 6)
    xy, v, crs = data(layer, field)
    by = None
    if kind == "drift":
        by = sample(helper, xy, crs)
        ok = np.isfinite(by)
        if ok.sum() < 10:
            raise PaftaError("Yardımcı raster ölçüm noktalarının en az 10'unu kapsamalı.")
        xy, v, by = xy[ok], v[ok], by[ok]
        if np.ptp(by) == 0 or np.ptp(v) == 0:
            raise PaftaError("Yardımcı rasterin ya da ölçümlerin değeri bütün noktalarda aynı.")
    pad = np.array([-cell, -cell, cell, cell]) / 2
    t, w, h = raster._grid(np.r_[xy.min(0), xy.max(0)] + pad, cell, MAX_CELLS)
    model = fit(xy, v, shape, reach, 15, kind == "universal", neighbours, angle, ratio, by)
    if given and given[2] > 0:
        if kind in ("co", "bayes"):
            raise PaftaError("Elle variogram bu yöntemde kullanılmaz; menzili 0 yap.")
        if min(given[:2]) < 0 or sum(given[:2]) <= 0:
            raise PaftaError("Külçe ve kısmi eşik eksi olamaz; toplamları sıfırdan büyük olmalı.")
        model.nugget, model.sill, model.reach = given[0], max(given[1], 1e-12), given[2]
    turn, mid = _turn(model.angle, model.ratio), xy.mean(0)
    q = (xy - mid) @ turn
    tree, x, k = cKDTree(q), t.c + (np.arange(w) + 0.5) * cell, min(neighbours, len(q))
    mean, cross = v.mean(), None
    if kind == "bayes":
        bayes = Bayes(xy, v, model)
        cross = [np.concatenate(c) for c in zip(*(bayes.estimate(xy[p], p) for p in np.array_split(np.arange(len(xy)), len(xy) // 2000 + 1)))]
    elif kind == "co":
        xy2, v2, crs2 = data(points, field2)
        if crs2 != crs:
            xy2 = shapely.get_coordinates(gpd.GeoSeries(shapely.points(xy2), crs=crs2).to_crs(crs))
        size, z1, z2 = v.std(), (v - mean) / v.std(), (v2 - v2.mean()) / v2.std()
        pair = fit_pair(xy, z1, xy2, z2, fit(xy, z1, model.shape, reach, 15, False, neighbours, angle, ratio))
        q2 = (xy2 - mid) @ turn
        tree2, k2 = cKDTree(q2), min(neighbours, len(q2))

        def both(p, skip=None):
            d, near = tree.query(p, k=k if skip is None else min(k + 1, len(q)))
            if skip is not None:
                keep = near != skip[:, None]
                keep[keep.all(1), -1] = False
                d, near = d[keep].reshape(len(p), -1), near[keep].reshape(len(p), -1)
            d2, near2 = tree2.query(p, k=k2)
            z, se = _solve_pair(q[near], z1, near, d, q2[near2], z2, near2, d2, pair)
            return z * size + mean, se * size
        def tested(pick):
            return [np.concatenate(c) for c in zip(*(both(q[p], p) for p in np.array_split(pick, len(pick) // 2000 + 1)))]
        # az ölçümde rastlantısal ilişki güçlü görünebilir: ilişkinin ne kadarına güvenileceğini çapraz doğrulama seçer
        pick = np.random.default_rng(0).choice(len(q), min(len(q), 400), replace=False)
        off, best = pair.sills[0, 1], []
        for part in (0.0, 0.25, 0.5, 0.75, 1.0):
            pair.sills[0, 1] = pair.sills[1, 0] = off * part
            best.append((float(np.mean((tested(pick)[0] - v[pick])**2)), part))
        part = min(best)[1]
        pair.sills[0, 1] = pair.sills[1, 0] = off * part
        if part == 0:
            pair.nuggets[0, 1] = pair.nuggets[1, 0] = 0
        cross = tested(np.arange(len(q)))

    def rows(r, n, here=None):
        at = np.column_stack((np.tile(x, n), np.repeat(t.f - (np.arange(r, r + n) + 0.5) * cell, w)))
        if kind == "bayes":
            if what == "chance":
                return r, bayes.above(at, limit).reshape(n, w)
            z, se = bayes.estimate(at)
        else:
            p = (at - mid) @ turn
            if kind == "co":
                z, se = both(p)
            else:
                ok = slice(None) if here is None else np.isfinite(here)
                z, se = np.full(len(p), np.nan), np.full(len(p), np.nan)
                d, near = tree.query(p[ok], k=k)
                z[ok], se[ok] = _solve(p[ok], q, v, near, d, model, kind, mean, by, None if here is None else here[ok])
        if what == "error":
            z = se
        elif what == "chance":
            z = np.where(np.isnan(z), np.nan, np.where(se > 0, norm.sf((limit - z) / np.maximum(se, 1e-300)), (z > limit).astype(float)))
        return r, z.reshape(n, w)
    step = max(1, (2000 if kind == "bayes" else 8000) // w)
    path = raster._target(path)
    with rasterio.open(path, "w", **raster._profile(w, h, t, crs)) as dst, threadpool_limits(1), ThreadPoolExecutor() as pool:
        starts = range(0, h, step)
        with (WarpedVRT(rasterio.open(helper.raster), crs=crs.to_wkt(), transform=t, width=w, height=h, resampling=Resampling.bilinear)
              if kind == "drift" else nullcontext()) as vrt:
            for lot in range(0, len(starts), 64):       # bekleyen sonuçlar belleği doldurmasın
                jobs = []
                for r in starts[lot:lot + 64]:
                    n = min(step, h - r)
                    here = raster._read(vrt, window=Window(0, r, w, n)).ravel() if vrt else None
                    jobs.append(pool.submit(rows, r, n, here))
                for job in jobs:
                    r, z = job.result()
                    dst.write(raster._pack(z, "float32", raster.NODATA), 1, window=Window(0, r, w, len(z)))
    raster._finish(path)
    table, note = check(xy, v, crs, model, kind, neighbours, by, cross)
    if kind in ("drift", "co"):
        plain = fit(xy, v, shape, reach, 15, False, neighbours, angle, ratio)
        note["yardımsız_KOKH"] = np.sqrt(np.mean((leave_one_out(xy, v, plain, "ordinary", neighbours)[0] - v)**2))
        note["ilişki"] = pair.share if kind == "co" else np.corrcoef(v, by)[0, 1]
    return table, note, model
