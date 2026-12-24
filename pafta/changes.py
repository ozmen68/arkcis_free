"""Gelişmiş değişim algılama: IR-MAD, değişim vektörü, radar log oranı, ışınım eşitleme ve zaman serisi eğilimi."""
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import sieve
from scipy import stats

from .core import PaftaError
from .imagery import _crs, _image, _same_grid, tag_classes
from .raster import NODATA, _finish, _profile, _target, _windows
from .sar import _is_db, _local, otsu

METHODS = ("IR-MAD (ışık farkına dayanıklı)", "değişim vektörü (CVA)", "radar log oranı")
LIMIT = 400_000


def _opened(before, after):
    opened, (a, b) = _same_grid([before, after])
    if a.count != b.count:
        for s in reversed(opened):
            s.close()
        raise PaftaError(f"İki görüntünün bant sayısı aynı olmalı ({a.count} ve {b.count}).")
    return opened, a, b


def _pairs(a, b, bands=None):
    """İki görüntüden aynı yerlerin örneği: (n, bant), (n, bant)"""
    step = max(1, int(np.ceil(np.sqrt(a.width * a.height / LIMIT))))
    xs, ys = [], []
    for out, _, _ in _windows(a.width, a.height):
        (x, ox), (y, oy) = _image(a, out, bands), _image(b, out, bands)
        r0, c0 = -int(out.row_off) % step, -int(out.col_off) % step
        cut = slice(r0, None, step), slice(c0, None, step)
        ok = (ox & oy)[cut]
        xs.append(x[(slice(None), *cut)][:, ok].T)
        ys.append(y[(slice(None), *cut)][:, ok].T)
    x, y = np.concatenate(xs).astype("float64"), np.concatenate(ys).astype("float64")
    if len(x) < 50:
        raise PaftaError("İki görüntü yeterince örtüşmüyor.")
    return x, y


def _balance(x, bins=24):
    """Örnek ağırlıkları: deniz gibi tek tür geniş yüzeyler "değişmedi" tanımını tek başına belirlemesin."""
    z = (x - x.mean(0)) / x.std(0)
    t = z @ np.linalg.eigh(z.T @ z)[1][:, -1]
    lo, hi = np.percentile(t, [1, 99])
    i = np.clip((t - lo) / max(hi - lo, 1e-12) * bins, 0, bins - 1).astype(int)
    w = 1 / np.maximum(np.bincount(i, minlength=bins)[i], len(x) * .01)
    return w / w.mean()


def _middle(v, w):
    """Ağırlıklı ortanca"""
    i = np.argsort(v)
    c = np.cumsum(w[i])
    return v[i][np.searchsorted(c, c[-1] / 2)]


class Mad:
    """Yinelemeli ağırlıklı çok değişkenli değişim dönüşümü (Nielsen 2007)."""

    def __init__(self, x, y, rounds=30):
        n = x.shape[1]
        flat = (x.std(0) < 1e-12) | (y.std(0) < 1e-12)
        if flat.any():
            raise PaftaError(f"{int(np.flatnonzero(flat)[0]) + 1}. bant iki tarihten birinde tek değerli; o bandı çıkar.")
        self.sx, self.sy = x.std(0), y.std(0)
        x, y = x / self.sx, y / self.sy
        base = _balance(x)
        w, old = base.copy(), np.full(n, 10.0)
        for _ in range(rounds):
            mx, my = np.average(x, 0, w), np.average(y, 0, w)
            u, v = x - mx, y - my
            total = w.sum()
            xx, yy, xy = (u * w[:, None]).T @ u / total, (v * w[:, None]).T @ v / total, (u * w[:, None]).T @ v / total
            keep = 1e-9 * np.eye(n)
            lx, ly = np.linalg.cholesky(xx + keep), np.linalg.cholesky(yy + keep)
            k = np.linalg.solve(lx, np.linalg.solve(ly, xy.T).T)
            p, rho, q = np.linalg.svd(k)
            rho = np.clip(rho, 0, 1 - 1e-9)
            a, b = np.linalg.solve(lx.T, p), np.linalg.solve(ly.T, q.T)
            self.a, self.b, self.mx, self.my, self.var = a, b, mx, my, 2 * (1 - rho)
            chi = (((u @ a - v @ b)**2) / np.maximum(self.var, 1e-9)).sum(1)
            w = base * np.maximum(stats.chi2.sf(chi, n), 1e-12)
            if w.sum() < 10 * n:
                break
            if np.abs(rho - old).max() < 1e-3:
                break
            old = rho
        # ağırlıklar yayılımı olduğundan küçük gösterir; bütün örneğin ortancasından yeniden ölçülür
        d = (x - self.mx) @ self.a - (y - self.my) @ self.b
        self.var = np.maximum(self.var, np.array([1.4826 * _middle(np.abs(d[:, i]), base) for i in range(n)])**2)
        self.n, self.rho = n, rho

    def chi(self, x, y):
        d = (x / self.sx - self.mx) @ self.a - (y / self.sy - self.my) @ self.b
        return (d**2 / np.maximum(self.var, 1e-9)).sum(1)

    def same(self, x, y):
        """Değişmemiş olma olasılığı."""
        return stats.chi2.sf(self.chi(x, y), self.n)


def _lines(x, y, w):
    """Bant bant dik (iki yönde de hata sayan) doğru: y'yi x'e çevirir. -> eğim, kesim"""
    out = []
    for i in range(x.shape[1]):
        mx, my = np.average(x[:, i], weights=w), np.average(y[:, i], weights=w)
        sxx, syy, sxy = (np.average(p * q, weights=w) for p, q in ((x[:, i] - mx, x[:, i] - mx), (y[:, i] - my, y[:, i] - my), (x[:, i] - mx, y[:, i] - my)))
        k = (sxx - syy + np.sqrt((sxx - syy)**2 + 4 * sxy**2)) / (2 * sxy) if abs(sxy) > 1e-15 else 1.0
        k = k if k > 0 else 1.0
        out.append((k, mx - k * my))
    return np.array(out)


def equalize(before, after, path):
    """Sonraki görüntünün ışınımını, değişmeyen yerlerden bulunan doğrularla öncekine eşitler."""
    path = _target(path, before, after)
    opened, a, b = _opened(before, after)
    try:
        x, y = _pairs(a, b)
        p = Mad(x, y).same(x, y)
        keep = p > .95
        if keep.sum() < max(30, 5 * x.shape[1]):
            keep = p >= np.quantile(p, .95)
        line = _lines(x[keep], y[keep], np.ones(keep.sum()))
        with rasterio.open(path, "w", **_profile(a.width, a.height, a.transform, _crs(a), count=a.count)) as dst:
            for out, _, _ in _windows(a.width, a.height):
                v, ok = _image(b, out)
                dst.write(np.where(ok, v * line[:, 0, None, None] + line[:, 1, None, None], NODATA).astype("float32"), window=out)
            for i, d in enumerate(a.descriptions, 1):
                if d:
                    dst.set_band_description(i, d)
            dst.update_tags(PAFTA_ESITLEME="; ".join(f"bant {i}: x {k:.4f} + {c:.4f}" for i, (k, c) in enumerate(line, 1)))
    finally:
        for s in reversed(opened):
            s.close()
    return _finish(path)


def detect(before, after, path, method=METHODS[0], strict=99.0, least=10, size=5, second=None, report=lambda t: None):
    """Değişen yerler (sınıflı raster) ve değişim şiddeti. strict: yüzde; büyüdükçe yalnızca kesin değişimler kalır, 0 ise eşik kendiliğinden bulunur (IR-MAD'da %99)."""
    path = _target(path, before, after)
    if not 0 <= strict < 100:
        raise PaftaError("Kesinlik 0 ile 100 arasında olmalı (0: kendiliğinden).")
    opened, a, b = _opened(before, after)
    try:
        if a.width * a.height > 4e8:
            raise PaftaError("Görüntüler çok büyük. Önce çalışma alanına göre kes.")
        n, radar = a.count, method == METHODS[2]
        force, sign = np.full((a.height, a.width), np.nan, "float32"), None
        report("Örnek alınıyor")
        if radar:
            db = _is_db(a)
            if _is_db(b) != db:
                raise PaftaError("Görüntülerden biri dB, öteki doğrusal güç. Önce aynı birime çevir.")
            size = int(size)
            total = 0
            for out, read, cut in _windows(a.width, a.height, size):
                (x, ox), (y, oy) = _image(a, read, [1]), _image(b, read, [1])
                x, y = (10**(v[0].astype("float64") / 10) if db else v[0].astype("float64") for v in (x, y))
                ok = ox & oy & (x > 0) & (y > 0)
                d = 10 * np.log10(np.maximum(_local(y, ok, size)[0], 1e-10) / np.maximum(_local(x, ok, size)[0], 1e-10))
                force[out.toslices()] = np.where(ok, d, np.nan)[cut]
                total += int(ok.sum())
            v = force[np.isfinite(force)]
            if v.size < 50:
                raise PaftaError("İki görüntü yeterince örtüşmüyor.")
            mid = np.median(v)
            force -= mid
            wide = 1.4826 * np.median(np.abs(v - mid))      # değişmeyen yerlerin yayılımı
            limit = max(stats.norm.isf((1 - strict / 100) / 2) * wide, .5) if strict else max(3.0, 3 * wide)      # 3 dB: gücün iki katı
            sign = True
        else:
            x, y = _pairs(a, b)
            if method == METHODS[0]:
                mad = Mad(x, y)
                run = mad.chi
                limit = stats.chi2.isf(1 - (strict or 99) / 100, n)
            else:
                p = Mad(x, y).same(x, y) if n > 1 else np.ones(len(x))
                keep = p >= np.quantile(p, .5)
                line = _lines(x[keep], y[keep], np.ones(keep.sum()))
                rest = y * line[:, 0] + line[:, 1] - x
                noise = np.maximum(1.4826 * np.median(np.abs(rest - np.median(rest, 0)), 0), 1e-9)
                run = lambda u, v: ((((v * line[:, 0] + line[:, 1]) - u) / noise)**2).sum(1)
                limit = stats.chi2.isf(1 - strict / 100, n) if strict else None
            blocks = list(_windows(a.width, a.height))
            for k, (out, _, _) in enumerate(blocks, 1):
                (u, ou), (v, ov) = _image(a, out), _image(b, out)
                ok = ou & ov
                part = np.full(ok.shape, np.nan)
                part[ok] = np.sqrt(run(u[:, ok].T.astype("float64"), v[:, ok].T.astype("float64")))
                force[out.toslices()] = part
                report(f"Değişim hesaplanıyor: %{100 * k / len(blocks):.0f}")
            v = force[np.isfinite(force)]
            limit = np.sqrt(limit) if limit is not None else float(np.exp(otsu(np.log(np.maximum(v, 1e-6)))[0]))
        ok = np.isfinite(force)
        res = np.where(force > limit, 3, np.where(force < -limit, 2, 1)) if sign else np.where(force > limit, 2, 1)
        res = np.where(ok, res, 0).astype("int32")
        if least > 1:
            res = np.where(ok, sieve(res, int(least), mask=ok), 0)
        profile = lambda *more: _profile(a.width, a.height, a.transform, _crs(a), *more)
        with rasterio.open(path, "w", **profile("int32", 0)) as dst:
            dst.write(res.astype("int32"), 1)
            tag_classes(dst, [[1, "Değişmedi", "#e5e7ea"], [2, "Azaldı", "#c0392b"], [3, "Arttı", "#2e8b57"]] if sign else [[1, "Değişmedi", "#e5e7ea"], [2, "Değişti", "#c0392b"]])
        second = second or Path(path).with_name(Path(path).stem + "_siddet.tif")
        with rasterio.open(second, "w", **profile()) as dst:
            dst.write(np.where(ok, force, NODATA).astype("float32"), 1)
            dst.set_band_description(1, "Fark (dB)" if sign else "Değişim şiddeti")
    finally:
        for s in reversed(opened):
            s.close()
    main, extra = _finish(path), _finish(str(second))
    extra.name = "Değişim şiddeti" + (" (dB)" if sign else "")
    return main, extra


def trend(layers, path, strict=95.0):
    """Üç ya da daha çok tarihin ilk bandında eğilim: Sen eğimi (tarih başına), Mann-Kendall olasılığı ve anlamlı eğim."""
    path = _target(path, *layers)
    n = len(layers)
    if not 4 <= n <= 60:
        raise PaftaError("Eğilim için 4 ile 60 arasında tarih seç; listede eskiden yeniye sırala.")
    opened, same = _same_grid(layers)
    try:
        first = same[0]
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        base = n * (n - 1) * (2 * n + 5) / 18
        with rasterio.open(path, "w", **_profile(first.width, first.height, first.transform, _crs(first), count=3)) as dst:
            for out, _, _ in _windows(first.width, first.height):
                got = [_image(s, out, [1]) for s in same]
                ok = np.logical_and.reduce([g[1] for g in got])
                res = np.full((3, *ok.shape), NODATA)
                if ok.any():
                    v = np.stack([g[0][0][ok] for g in got]).astype("float64")
                    slopes, score = np.empty((len(pairs), v.shape[1]), "float32"), np.zeros(v.shape[1])
                    for k, (i, j) in enumerate(pairs):
                        d = v[j] - v[i]
                        slopes[k] = d / (j - i)
                        score += np.sign(d)
                    order = np.sort(v, 0)
                    ties, run = np.zeros(v.shape[1]), np.ones(v.shape[1])
                    for i in range(1, n + 1):      # eşit değerler varyansı küçültür
                        eq = order[i] == order[i - 1] if i < n else np.zeros(v.shape[1], bool)
                        ties += np.where(eq, 0, run * (run - 1) * (2 * run + 5))
                        run = np.where(eq, run + 1, 1)
                    var = np.maximum(base - ties / 18, 1e-9)
                    z = (score - np.sign(score)) / np.sqrt(var)
                    p, s = 2 * stats.norm.sf(np.abs(z)), np.median(slopes, 0)
                    res[:, ok] = s, p, np.where(p < 1 - strict / 100, s, 0)
                dst.write(res.astype("float32"), window=out)
            for i, d in enumerate(("Eğim (tarih başına)", "Olasılık (p)", "Anlamlı eğim"), 1):
                dst.set_band_description(i, d)
    finally:
        for s in reversed(opened):
            s.close()
    return _finish(path)
