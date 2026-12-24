"""Kriging: deneysel variogram, model uydurma, tahmin ve hata yüzeyi, çapraz doğrulama.

Kovaryans C(h) = kısmi eşik × (1 - g(h / menzil)); külçe yalnızca h = 0'da eklenir. Hesap her hücre için en yakın noktalarla yapılır."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import rasterio
import shapely
from pyproj import CRS
from rasterio.windows import Window
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.stats import norm

from . import network, raster
from .core import PaftaError

# Menzil her modelde yapının pratikte bittiği uzaklıktır (üstel ve Gauss'ta eşiğin %95'i)
SHAPES = {"Küresel": lambda r: np.where(r < 1, 1.5 * r - 0.5 * r**3, 1.0), "Üstel": lambda r: 1 - np.exp(-3 * r),
          "Gauss": lambda r: 1 - np.exp(-3 * r**2)}
KINDS = {"Olağan (ortalama bilinmiyor)": "ordinary", "Evrensel (doğrusal eğilim)": "universal", "Basit (ortalama sabit)": "simple"}
WHAT = {"Tahmin": "value", "Standart hata": "error", "Eşiği aşma olasılığı": "chance"}
MAX_CELLS = 10_000_000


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


def fit(xy, v, shape="Otomatik", reach=0.0, bins=15, trend=False, neighbours=16, angle=0.0, ratio=1.0):
    """Ağırlıklı en küçük kareler (N/γ²: Cressie). Otomatikte modeller çapraz doğrulamayla karşılaştırılır."""
    if not 0 < ratio <= 1:
        raise PaftaError("Yön oranı 0 ile 1 arasında olmalı.")
    mid = xy.mean(0)
    p = (xy - mid) @ _turn(angle, ratio)
    y = v
    if trend:       # eğilim çıkarılmazsa variogram sonsuza büyür
        d = _drift((xy - mid) / max(np.ptp(xy), 1e-9))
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
    kind = "universal" if trend else "ordinary"
    return min(models, key=lambda m: float(np.sqrt(np.mean((leave_one_out(xy, v, m, kind, neighbours, pick)[0] - v[pick])**2))))


def _solve(p, xy, v, near, d0, model, kind, mean):
    """Bir küme hedef için kriging. p, xy: yön dönüşümü yapılmış; near: hedef × komşu."""
    n, k = near.shape
    q = xy[near]
    c = model.cov(np.sqrt(((q[:, :, None] - q[:, None])**2).sum(-1)))
    c0 = model.cov(d0)
    c[:, np.arange(k), np.arange(k)] = model.sill + model.nugget
    extra = {"simple": 0, "ordinary": 1, "universal": 3}[kind]
    a, b = np.zeros((n, k + extra, k + extra)), np.zeros((n, k + extra))
    a[:, :k, :k], b[:, :k] = c, c0
    if extra:
        a[:, :k, k], a[:, k, :k], b[:, k] = 1, 1, 1
    if extra == 3:      # koordinatlar hedefe göre ve ölçekli: sayısal kararlılık
        size = np.maximum(d0.max(1), 1e-9)[:, None, None]
        f = (q - p[:, None]) / size
        a[:, :k, k + 1:], a[:, k + 1:, :k] = f, f.transpose(0, 2, 1)
        a[:, k + 1:, k + 1:] -= np.eye(2) * 1e-10       # komşular tek doğru üzerindeyse sistem tekil kalmasın
    try:
        w = np.linalg.solve(a, b[..., None])[..., 0]
    except np.linalg.LinAlgError:
        w = (np.linalg.pinv(a) @ b[..., None])[..., 0]
    var = model.sill + model.nugget - (w * b).sum(1)
    z = (w[:, :k] * (v[near] - mean)).sum(1) + mean if kind == "simple" else (w[:, :k] * v[near]).sum(1)
    return z, np.sqrt(np.maximum(var, 0))


def estimate(at, xy, v, model, kind="ordinary", neighbours=16):
    """Verilen yerlerde (tahmin, standart hata)."""
    turn, mid = _turn(model.angle, model.ratio), xy.mean(0)
    p, q = (at - mid) @ turn, (xy - mid) @ turn
    d, near = cKDTree(q).query(p, k=min(neighbours, len(q)))
    return _solve(p, q, v, near, d, model, kind, v.mean())


def leave_one_out(xy, v, model, kind="ordinary", neighbours=16, pick=None):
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
        parts.append(_solve(q[part], q, v, near[keep].reshape(len(part), -1), d[keep].reshape(len(part), -1), model, kind, v.mean()))
    return tuple(np.concatenate(x) for x in zip(*parts))


def check(xy, v, crs, model, kind, neighbours):
    """Çapraz doğrulama: nokta tablosu ve özet."""
    z, se = leave_one_out(xy, v, model, kind, neighbours)
    miss = z - v
    with np.errstate(divide="ignore", invalid="ignore"):
        std = np.where(se > 0, miss / se, np.nan)
    table = gpd.GeoDataFrame({"ölçülen": v, "tahmin": z, "hata": miss, "standart_hata": se, "ölçekli_hata": std}, geometry=shapely.points(xy), crs=crs)
    note = {"ortalama_hata": miss.mean(), "KOKH": np.sqrt((miss**2).mean()), "ortalama_standart_hata": np.sqrt((se**2).mean()),
            "ölçekli_KOKH": np.sqrt(np.nanmean(std**2)), "R2": np.corrcoef(v, z)[0, 1]**2 if np.ptp(z) > 0 else 0.0}
    return table, note


def krige(layer, path, field, cell, shape="Otomatik", kind="ordinary", what="value", neighbours=16, reach=0.0, angle=0.0, ratio=1.0,
          limit=0.0, given=None):
    """Raster yazar; (çapraz doğrulama tablosu, özet, model) döndürür. given: (külçe, kısmi eşik, menzil)"""
    if cell <= 0:
        raise PaftaError("Hücre boyutu sıfırdan büyük olmalı.")
    neighbours = int(neighbours)
    if not 3 <= neighbours <= 64:
        raise PaftaError("Komşu sayısı 3 ile 64 arasında olmalı.")
    if kind == "universal":
        neighbours = max(neighbours, 6)
    xy, v, crs = data(layer, field)
    model = fit(xy, v, shape, reach, 15, kind == "universal", neighbours, angle, ratio)
    if given and given[2] > 0:
        if min(given[:2]) < 0 or sum(given[:2]) <= 0:
            raise PaftaError("Külçe ve kısmi eşik eksi olamaz; toplamları sıfırdan büyük olmalı.")
        model.nugget, model.sill, model.reach = given[0], max(given[1], 1e-12), given[2]
    pad = np.array([-cell, -cell, cell, cell]) / 2
    t, w, h = raster._grid(np.r_[xy.min(0), xy.max(0)] + pad, cell)
    if w * h > MAX_CELLS:
        raise PaftaError(f"Kriging en fazla {MAX_CELLS // 10**6} milyon hücreyle çalışır. Hücre boyutunu büyüt.")
    turn, mid = _turn(model.angle, model.ratio), xy.mean(0)
    q = (xy - mid) @ turn
    tree, x, k = cKDTree(q), t.c + (np.arange(w) + 0.5) * cell, min(neighbours, len(q))
    mean = v.mean()

    def rows(r, n):
        at = np.column_stack((np.tile(x, n), np.repeat(t.f - (np.arange(r, r + n) + 0.5) * cell, w)))
        p = (at - mid) @ turn
        d, near = tree.query(p, k=k)
        z, se = _solve(p, q, v, near, d, model, kind, mean)
        if what == "error":
            z = se
        elif what == "chance":
            z = np.where(se > 0, norm.sf((limit - z) / np.maximum(se, 1e-300)), (z > limit).astype(float))
        return r, z.reshape(n, w)
    step = max(1, 8000 // w)
    path = raster._target(path)
    with rasterio.open(path, "w", **raster._profile(w, h, t, crs)) as dst, ThreadPoolExecutor() as pool:
        starts = range(0, h, step)
        for lot in range(0, len(starts), 64):       # bekleyen sonuçlar belleği doldurmasın
            for r, z in pool.map(lambda r: rows(r, min(step, h - r)), starts[lot:lot + 64]):
                dst.write(raster._pack(z, "float32", raster.NODATA), 1, window=Window(0, r, w, len(z)))
    raster._finish(path)
    table, note = check(xy, v, crs, model, kind, neighbours)
    return table, note, model
