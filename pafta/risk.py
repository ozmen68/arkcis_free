"""Erozyon (RUSLE) ve heyelan duyarlılığı."""
import numpy as np
import pandas as pd
import rasterio

from . import raster
from .core import CRS, PaftaError

EROSION = [(0, 5, "Çok hafif (< 5)", "#1a9850"), (5, 12, "Hafif (5-12)", "#a6d96a"), (12, 35, "Orta (12-35)", "#fee08b"),
           (35, 60, "Şiddetli (35-60)", "#f46d43"), (60, np.inf, "Çok şiddetli (> 60)", "#a50026")]
METHODS = {"Lojistik regresyon": "logit", "Frekans oranı": "ratio"}
BANDS = [(1, "Çok düşük", "#1a9850"), (2, "Düşük", "#a6d96a"), (3, "Orta", "#fee08b"), (4, "Yüksek", "#f46d43"), (5, "Çok yüksek", "#a50026")]
MOST = 200_000          # öğrenmede kullanılan en çok hücre


def _grids(layers):
    from .imagery import _same_grid
    return _same_grid(layers)


def soil_loss(ls, path, r, k, c=None, p=1.0, ndvi=None, classes=False):
    """RUSLE: A = R·K·LS·C·P (ton/hektar/yıl). R, K, C, P sayı ya da raster olabilir; ndvi verilirse C ondan hesaplanır."""
    parts = {"R": r, "K": k, "C": c if ndvi is None else ndvi, "P": p}
    if parts["C"] is None:
        raise PaftaError("Bitki örtüsü çarpanı (C) için sayı, raster ya da NDVI rasteri ver.")
    maps = {n: v for n, v in parts.items() if hasattr(v, "raster")}
    fixed = {n: float(v) for n, v in parts.items() if n not in maps}
    if any(v < 0 for v in fixed.values()):
        raise PaftaError("Çarpanlar eksi olamaz.")
    path = raster._target(path, ls, *maps.values())
    opened, views = _grids([ls, *maps.values()])
    low, high = np.inf, -np.inf
    try:
        base = views[0]
        crs = CRS.from_user_input(base.crs) if base.crs else None
        with rasterio.open(path, "w", **raster._profile(base.width, base.height, base.transform, crs, "uint8" if classes else "float32", 0 if classes else raster.NODATA)) as dst:
            for out, _, _ in raster._windows(base.width, base.height):
                got = raster._read(base, window=out).astype("float64")
                for name, src in zip(maps, views[1:]):
                    v = raster._read(src, window=out).astype("float64")
                    if name == "C" and ndvi is not None:
                        if np.isfinite(v).any():
                            low, high = min(low, float(np.nanmin(v))), max(high, float(np.nanmax(v)))
                        v = np.clip(np.exp(-2 * v / np.maximum(1 - v, 1e-6)), 0, 1)      # Van der Knijff ve ark. (2000)
                    got = got * np.where(v < 0, np.nan, v)
                for v in fixed.values():
                    got = got * v
                if classes:
                    kind = np.digitize(got, [e[1] for e in EROSION[:-1]]) + 1.0
                    got = np.where(np.isnan(got), np.nan, kind)
                dst.write(raster._pack(got, "uint8" if classes else "float32", 0 if classes else raster.NODATA), 1, window=out)
    finally:
        for s in reversed(opened):
            s.close()
    if ndvi is not None and (low < -1.001 or high > 1.001):
        raise PaftaError(f"NDVI değerleri -1 ile 1 arasında olmalı; bu rasterde {low:g} ile {high:g} arasında. Önce indeks aracıyla NDVI hesapla.")
    return raster._classed(path, [(i, name, color) for i, (_, _, name, color) in enumerate(EROSION, 1)]) if classes else raster._finish(path)


# --- heyelan -------------------------------------------------------------------------------------------
class _Factor:
    def __init__(self, name, values, bins):
        self.name = name
        ok = values[np.isfinite(values)]
        if not len(ok):
            raise PaftaError(f"{name} rasterinde kullanılabilir hücre yok.")
        some = np.unique(ok)
        self.classes = len(some) <= 12 and np.allclose(some, np.round(some))     # sınıf rasteri (litoloji gibi)
        if len(some) < 2:
            raise PaftaError(f"{name} her yerde aynı değerde; etken olarak kullanılamaz.")
        self.values = some
        self.edges = None if self.classes else np.unique(np.quantile(ok, np.linspace(0, 1, bins + 1))[1:-1])
        self.n = len(some) if self.classes else len(self.edges) + 1
        self.mean, self.std = float(ok.mean()), float(ok.std()) or 1.0

    def kind(self, v):
        """Hücrenin sınıfı; boş ya da görülmemiş sınıf -1."""
        if self.classes:
            i = np.clip(np.searchsorted(self.values, v), 0, self.n - 1)
            return np.where(np.isfinite(v) & (np.abs(self.values[i] - v) < .5), i, -1)
        return np.where(np.isfinite(v), np.digitize(v, self.edges, right=True), -1)

    def label(self, i):
        if self.classes:
            return f"{self.values[i]:g}"
        if self.n == 1:
            return "tümü"
        e = self.edges
        return f"≤ {e[0]:.4g}" if i == 0 else f"> {e[-1]:.4g}" if i == self.n - 1 else f"{e[i - 1]:.4g} - {e[i]:.4g}"


def auc(yes, no):
    """Heyelanlı bir hücrenin heyelansız bir hücreden yüksek puan alma olasılığı."""
    from scipy.stats import rankdata
    if not len(yes) or not len(no):
        return float("nan")
    rank = rankdata(np.r_[yes, no])
    return float((rank[:len(yes)].sum() - len(yes) * (len(yes) + 1) / 2) / (len(yes) * len(no)))


class _Model:
    def __init__(self, method, factors):
        self.method, self.factors = method, factors

    def _table(self, v):
        """Lojistik regresyonun sütunları: sayılar ölçekli (ve karesi), sınıflar 0/1."""
        cols = []
        for j, f in enumerate(self.factors):
            if f.classes:
                kind = f.kind(v[:, j])
                cols += [(kind == i).astype("float64") for i in range(1, f.n)]
            else:
                z = np.clip((v[:, j] - f.mean) / f.std, -5, 5)
                cols += [z, z * z]
        return np.column_stack(cols)

    def fit(self, v, y, weight):
        if self.method == "ratio":
            self.ratio = []
            for j, f in enumerate(self.factors):
                kind = f.kind(v[:, j])
                hit = np.bincount(kind[y], minlength=f.n) / max(1, y.sum())
                area = np.bincount(kind[~y], weight[~y], minlength=f.n) + np.bincount(kind[y], weight[y], minlength=f.n)
                self.ratio.append(hit / np.maximum(area / area.sum(), 1e-12))
        else:
            from sklearn.linear_model import LogisticRegression
            self.logit = LogisticRegression(max_iter=2000, class_weight="balanced").fit(self._table(v), y)
        return self

    def score(self, v):
        if self.method == "ratio":
            return sum(r[np.maximum(f.kind(v[:, j]), 0)] for j, (f, r) in enumerate(zip(self.factors, self.ratio)))
        return self.logit.predict_proba(self._table(v))[:, 1]


def landslide(factors, slides, path, method="logit", bins=8, test=30.0, classes=False, seed=1):
    """Heyelan duyarlılığı. slides: bilinen heyelanlar (alan ya da nokta). Döner: raster, etken çizelgesi, doğruluk satırları.

    Denetim heyelan bazında yapılır: heyelanların `test` yüzdesi öğrenmeye hiç girmez, doğruluk onlarda ölçülür."""
    if len(factors) < 2:
        raise PaftaError("En az iki etken rasteri seç: örneğin eğim, bakı, yer şekli, akarsuya uzaklık.")
    if not 0 <= test <= 60:
        raise PaftaError("Denetime ayrılan pay %0 ile %60 arasında olmalı.")
    path = raster._target(path, *factors)
    names = [f.name for f in factors]
    if len(set(names)) < len(names):
        raise PaftaError("Aynı etken iki kez seçilmiş.")
    rng = np.random.default_rng(seed)
    opened, views = _grids(factors)
    try:
        base = views[0]
        h, w, crs = base.height, base.width, CRS.from_user_input(base.crs) if base.crs else None
        geo = slides.subset().geometry.dropna()
        geo = geo[~geo.is_empty]
        if crs is not None and geo.crs is not None:
            geo = geo.to_crs(crs)
        if len(geo) < 5:
            raise PaftaError(f"En az 5 heyelan kaydı gerekiyor; {slides.name} katmanında {len(geo)} kayıt var.")
        one = {}
        for i, s in enumerate(geo.values):
            a = _burned(s, base.transform, h, w)
            if len(a):
                one[i] = a
        if len(one) < 5:
            raise PaftaError(f"Etken rasterlerinin üzerinde yalnızca {len(one)} heyelan var; en az 5 gerekiyor.")
        slide_cells, first = np.unique(np.concatenate(list(one.values())), return_index=True)
        owner = np.concatenate([np.full(len(a), i) for i, a in one.items()])[first]
        # öğrenme örneği: heyelanlı hücreler ve rastgele seçilen heyelansız hücreler
        if len(slide_cells) > MOST // 2:
            keep = np.sort(rng.choice(len(slide_cells), MOST // 2, replace=False))
            slide_cells, owner = slide_cells[keep], owner[keep]
        want = min(MOST // 2, max(20_000, 5 * len(slide_cells)))
        all_slides = np.unique(np.concatenate(list(one.values())))
        other = np.unique(rng.integers(0, h * w, want * 2)) if h * w > want * 2 else np.arange(h * w)
        other = np.setdiff1d(other, all_slides)
        cells = np.r_[slide_cells, other]
        y = np.r_[np.ones(len(slide_cells), bool), np.zeros(len(other), bool)]
        v = _at(views, cells, w)
        ok = np.isfinite(v).all(1)
        y, v, owner = y[ok], v[ok], np.r_[owner, np.full(len(other), -1)][ok]
        if y.sum() < 5 or (~y).sum() < 50:
            raise PaftaError("Bütün etkenlerin dolu olduğu yeterli hücre yok. Rasterlerin aynı alanı kapladığını denetle.")
        made = [_Factor(n, v[~y, j], int(bins)) for j, n in enumerate(names)]
        for j, f in enumerate(made):                    # yalnızca heyelanlarda görülen sınıf da tanınsın
            if f.classes:
                f.values = np.unique(np.r_[f.values, np.round(v[y, j])]); f.n = len(f.values)
        weight = np.where(y, 1.0, max(1.0, (h * w - len(all_slides)) / max(1, (~y).sum())))
        rows, held = [], np.zeros(len(y), bool)
        groups = rng.permutation(np.unique(owner[y]))
        count = int(round(len(groups) * test / 100))
        if count >= 2 and len(groups) - count >= 3:
            held = np.isin(owner, groups[:count]) & y
            held |= ~y & (rng.random(len(y)) < test / 100)
            trial = _Model(method, made).fit(v[~held], y[~held], weight[~held])
            s = trial.score(v)
            rows += [("Öğrenmede kullanılmayan heyelanlarda AUC", auc(s[held & y], s[held & ~y])), ("Öğrenmede kullanılan heyelanlarda AUC", auc(s[~held & y], s[~held & ~y]))]
            rows += [("Denetime ayrılan heyelan", count)]
        model = _Model(method, made).fit(v, y, weight)
        rows += [("Kullanılan heyelan", len(groups)), ("Heyelanlı hücre", int(y.sum()))]
        s = model.score(v[~y])
        cuts = np.quantile(s, [.4, .6, .8, .9])             # alanın %40, %20, %20, %10, %10'u
        low, high = float(s.min()), float(s.max())
        kind = np.digitize(model.score(v[y]), cuts) + 1
        for i, (_, name, _) in enumerate(BANDS, 1):
            rows.append((f"{name} sınıfındaki heyelan (%)", float((kind == i).mean() * 100)))
        with rasterio.open(path, "w", **raster._profile(w, h, base.transform, crs, "uint8" if classes else "float32", 0 if classes else raster.NODATA)) as dst:
            for out, _, _ in raster._windows(w, h):
                data = np.stack([raster._read(s_, window=out).astype("float64").ravel() for s_ in views], 1)
                good = np.isfinite(data).all(1)
                got = np.full(len(data), np.nan)
                if good.any():
                    p = model.score(data[good])
                    got[good] = np.digitize(p, cuts) + 1 if classes else np.clip((p - low) / max(high - low, 1e-12), 0, 1) if method == "ratio" else p
                got = got.reshape(int(out.height), int(out.width))
                dst.write(raster._pack(got, "uint8" if classes else "float32", 0 if classes else raster.NODATA), 1, window=out)
    finally:
        for s_ in reversed(opened):
            s_.close()
    layer = raster._classed(path, BANDS) if classes else raster._finish(path)
    return layer, _factor_table(made, v, y, weight), rows


def _burned(shape, t, h, w):
    from rasterio import features
    if shape.geom_type in ("Point", "MultiPoint"):
        x, y = np.array([(p.x, p.y) for p in getattr(shape, "geoms", [shape])]).T
        c, r = ~t * (x, y)
        r, c = np.floor(r).astype("int64"), np.floor(c).astype("int64")
        ok = (r >= 0) & (c >= 0) & (r < h) & (c < w)
        return np.unique(r[ok] * w + c[ok])
    x0, y0, x1, y1 = shape.bounds
    (ca, ra), (cb, rb) = ~t * (x0, y1), ~t * (x1, y0)
    r0, c0, r1, c1 = max(0, int(ra)), max(0, int(ca)), min(h, int(rb) + 1), min(w, int(cb) + 1)
    if r1 <= r0 or c1 <= c0:
        return np.empty(0, "int64")
    win = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)
    a = features.rasterize([shape], (r1 - r0, c1 - c0), transform=rasterio.windows.transform(win, t), dtype="uint8")
    if not a.any():
        a = features.rasterize([shape], a.shape, transform=rasterio.windows.transform(win, t), all_touched=True, dtype="uint8")
    r, c = np.nonzero(a)
    return (r + r0).astype("int64") * w + c + c0


def _at(views, cells, w):
    """Hücrelerdeki değerler: (hücre, etken). Blok blok okunur."""
    out = np.full((len(cells), len(views)), np.nan)
    r, c = cells // w, cells % w
    for win, _, _ in raster._windows(w, views[0].height):
        k = np.flatnonzero((r >= win.row_off) & (r < win.row_off + win.height) & (c >= win.col_off) & (c < win.col_off + win.width))
        if len(k):
            for j, src in enumerate(views):
                out[k, j] = raster._read(src, window=win)[(r[k] - win.row_off).astype(int), (c[k] - win.col_off).astype(int)]
    return out


def _factor_table(factors, v, y, weight):
    rows = []
    for j, f in enumerate(factors):
        kind = f.kind(v[:, j])
        hit = np.bincount(kind[y & (kind >= 0)], minlength=f.n) / y.sum() * 100
        area = np.bincount(kind[kind >= 0], weight[kind >= 0], minlength=f.n)
        area = area / area.sum() * 100
        for i in range(f.n):
            rows.append((f.name, f.label(i), round(area[i], 2), round(hit[i], 2), round(hit[i] / area[i], 3) if area[i] > 0 else None))
    return pd.DataFrame(rows, columns=["etken", "sınıf", "alan_%", "heyelan_%", "frekans_oranı"])
