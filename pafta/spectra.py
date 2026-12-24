"""Hiperspektral analiz: tayf kitaplığı, açı eşleştirme, hedef arama, karışım çözme, gürültü ayırma ve sıra dışı piksel."""
import geopandas as gpd
import numpy as np
import rasterio

from .core import PaftaError
from .imagery import COLORS, _crs, _image, _sample, _training, tag_classes
from .raster import NODATA, _finish, _open, _profile, _target, _windows

MATCH = ("açı (SAM)", "bilgi farkı (SID)")
SEEK = ("uyarlamalı kosinüs (ACE)", "eşleşen süzgeç (MF)")


def wavelengths(src):
    """Bantların dalga boyu (nm); dosyada yoksa None."""
    out = []
    for i in range(1, src.count + 1):
        t = {k.lower(): v for k, v in src.tags(i).items()}
        v = t.get("wavelength") or t.get("central_wavelength_um")
        if v is None and "central_wavelength_um" in {k.lower() for k in src.tags(i, ns="IMAGERY")}:
            v = src.tags(i, ns="IMAGERY")["CENTRAL_WAVELENGTH_UM"]
        try:
            v = float(str(v).split()[0])
        except (ValueError, IndexError):
            return None
        out.append(v * 1000 if v < 100 else v)
    return np.array(out)


def library(src, training, field, least=2):
    """Örnek alanlardaki ortalama tayflar: adlar, (sınıf, bant) dizi"""
    x, y, names = _training(src, training, field, least)
    return names, np.array([x[y == i].mean(0) for i in range(1, len(names) + 1)])


def _smooth(x):
    return x / np.maximum(np.sqrt((x * x).sum(0)), 1e-12)


def match(layer, path, training, field, method=MATCH[0], limit=0.0):
    """Her pikseli tayfı en çok benzeyen sınıfa verir. Açı, aydınlanma farkından etkilenmez. limit: en büyük açı (derece) ya da fark; 0 sınırsız."""
    path = _target(path, layer)
    with _open(layer) as src:
        names, ref = library(src, training, field)
        if src.count < 3:
            raise PaftaError("Tayf eşleştirme en az üç bant ister.")
        with rasterio.open(path, "w", **_profile(src.width, src.height, src.transform, _crs(src), "int32", 0)) as dst:
            for out, _, _ in _windows(src.width, src.height):
                x, ok = _image(src, out)
                res = np.zeros(ok.shape, "int32")
                if ok.any():
                    v = x[:, ok].astype("float64")
                    if method == MATCH[0]:
                        d = np.degrees(np.arccos(np.clip(_smooth(ref.T).T @ _smooth(v), -1, 1)))
                    else:
                        p, q = (np.maximum(a, 1e-9) for a in (v, ref.T))
                        p, q = p / p.sum(0), q / q.sum(0)
                        lp, lq = np.log(p), np.log(q)
                        d = np.stack([((p - q[:, [i]]) * (lp - lq[:, [i]])).sum(0) for i in range(len(names))])
                    best = d.argmin(0)
                    res[ok] = np.where((limit > 0) & (d.min(0) > limit), len(names) + 1, best + 1)
                dst.write(res, 1, window=out)
            tag_classes(dst, [[i, n, COLORS[(i - 1) % len(COLORS)]] for i, n in enumerate(names, 1)] + ([[len(names) + 1, "Benzemeyen", "#d9d9d9"]] if limit > 0 else []))
    return _finish(path)


def _background(src):
    x = _sample(src).astype("float64")
    mean = x.mean(0)
    cov = np.cov((x - mean).T) if x.shape[1] > 1 else np.array([[x.var()]])
    keep = np.trace(cov) / len(cov) * 1e-8
    return mean, np.linalg.inv(np.atleast_2d(cov) + keep * np.eye(x.shape[1]))


def seek(layer, path, training, field, method=SEEK[0]):
    """Hedef tayfın (malzeme, bitki, boya) her pikselde ne kadar bulunduğu; sınıf başına bir bant."""
    path = _target(path, layer)
    with _open(layer) as src:
        names, ref = library(src, training, field, 1)
        mean, inv = _background(src)
        with rasterio.open(path, "w", **_profile(src.width, src.height, src.transform, _crs(src), count=len(names))) as dst:
            for out, _, _ in _windows(src.width, src.height):
                x, ok = _image(src, out)
                res = np.full((len(names), *ok.shape), NODATA)
                if ok.any():
                    v = x[:, ok].T.astype("float64") - mean
                    own = np.maximum(((v @ inv) * v).sum(1), 1e-12)
                    for i, r in enumerate(ref):
                        d = r - mean
                        w = inv @ d
                        power = max(d @ w, 1e-12)
                        res[i, ok] = v @ w / power if method == SEEK[1] else np.sign(v @ w) * (v @ w)**2 / (power * own)
                dst.write(res.astype("float32"), window=out)
            for i, n in enumerate(names, 1):
                dst.set_band_description(i, n)
    return _finish(path)


def endmembers(x, count, seed=0):
    """Saf tayflar (VCA): karışımların oluşturduğu çokgenin köşeleri. x: (n, bant)"""
    r = np.random.default_rng(seed)
    y = x.T
    mean = y.mean(1, keepdims=True)
    u = np.linalg.svd((y - mean) @ (y - mean).T / y.shape[1])[0][:, :count - 1]
    z = u.T @ (y - mean)
    z = np.vstack([z, np.full(z.shape[1], np.sqrt((z**2).sum(0).max()))])
    a, pick = np.zeros((count, count)), []
    a[-1, 0] = 1
    for i in range(count):
        w = r.random(count)
        f = w - a @ np.linalg.pinv(a) @ w
        f /= max(np.linalg.norm(f), 1e-12)
        k = int(np.abs(f @ z).argmax())
        pick.append(k)
        a[:, i] = z[:, k]
    return x[pick]


def _fractions(v, ref):
    """Toplamı 1, hepsi artı olan paylar (en küçük kareler, etkin küme). v: (bant, n), ref: (k, bant)"""
    k, n = len(ref), v.shape[1]
    big = 1e3 * np.abs(ref).max()
    a = np.vstack([ref.T, np.full(k, big)])
    b = np.vstack([v, np.full(n, big)])
    g, h = a.T @ a, a.T @ b
    out, alive = np.zeros((k, n)), np.ones((k, n), bool)
    todo = np.arange(n)
    for _ in range(3 * k):
        again = []
        shape = alive[:, todo]
        code = (1 << np.arange(k)) @ shape
        for c in np.unique(code):
            at = todo[code == c]
            on = np.flatnonzero(alive[:, at[0]])
            f = np.linalg.solve(g[np.ix_(on, on)] + 1e-9 * np.trace(g) / k * np.eye(len(on)), h[np.ix_(on, at)])
            bad = f.min(0) < -1e-9
            out[:, at] = 0
            out[np.ix_(on, at)] = np.maximum(f, 0)
            if bad.any() and len(on) > 1:
                worst = on[f[:, bad].argmin(0)]
                alive[worst, at[bad]] = False
                again.append(at[bad])
        if not again:
            break
        todo = np.concatenate(again)
    return out / np.maximum(out.sum(0), 1e-12)


def unmix(layer, path, training=None, field=None, count=4):
    """Her pikselde malzemelerin payı (0-1) ve artık hata. Örnek yoksa saf tayflar görüntüden bulunur."""
    path, count = _target(path, layer), int(count)
    with _open(layer) as src:
        if training is not None:
            names, ref = library(src, training, field)
        else:
            if not 2 <= count <= min(20, src.count):
                raise PaftaError(f"Malzeme sayısı 2 ile {min(20, src.count)} arasında olmalı.")
            ref = endmembers(_sample(src).astype("float64"), count)
            names = [f"Malzeme {i}" for i in range(1, count + 1)]
        if len(names) < 2 or len(names) > src.count:
            raise PaftaError("En az iki malzeme gerekir ve malzeme sayısı bant sayısını geçemez.")
        with rasterio.open(path, "w", **_profile(src.width, src.height, src.transform, _crs(src), count=len(names) + 1)) as dst:
            for out, _, _ in _windows(src.width, src.height):
                x, ok = _image(src, out)
                res = np.full((len(names) + 1, *ok.shape), NODATA)
                if ok.any():
                    v = x[:, ok].astype("float64")
                    f = _fractions(v, ref)
                    res[:-1, ok] = f
                    res[-1, ok] = np.sqrt(((v - ref.T @ f)**2).mean(0))
                dst.write(res.astype("float32"), window=out)
            for i, n in enumerate([*names, "Artık hata (RMSE)"], 1):
                dst.set_band_description(i, n)
            lam = wavelengths(src)
    return _finish(path), _table(names, ref, lam)


def _table(names, ref, lam):
    data = {"bant": np.arange(1, ref.shape[1] + 1)}
    if lam is not None:
        data["dalga_boyu_nm"] = np.round(lam, 1)
    for n, r in zip(names, ref):
        data[str(n) if str(n) not in data else f"{n}_"] = np.round(r, 6)
    return gpd.GeoDataFrame(data, geometry=[None] * ref.shape[1])


def spectrum(layer, training, field):
    """Örnek alanların ortalama tayf tablosu: satır bant, sütun sınıf. Grafik penceresinde çizilebilir."""
    with _open(layer) as src:
        names, ref = library(src, training, field, 1)
        return _table(names, ref, wavelengths(src))


def anomaly(layer, path):
    """Çevresine benzemeyen pikseller (RX): ortalamadan Mahalanobis uzaklığı."""
    path = _target(path, layer)
    with _open(layer) as src:
        mean, inv = _background(src)
        with rasterio.open(path, "w", **_profile(src.width, src.height, src.transform, _crs(src))) as dst:
            for out, _, _ in _windows(src.width, src.height):
                x, ok = _image(src, out)
                res = np.full(ok.shape, NODATA)
                v = x[:, ok].T.astype("float64") - mean
                res[ok] = np.sqrt(np.maximum(((v @ inv) * v).sum(1), 0))
                dst.write(res.astype("float32"), 1, window=out)
            dst.set_band_description(1, "Sıra dışılık")
    return _finish(path)


def mnf(layer, path, count=10):
    """En az gürültü dönüşümü: bileşenler sinyal/gürültü oranına göre sıralanır; ilkleri bilgiyi, sonları gürültüyü taşır."""
    path, count = _target(path, layer), int(count)
    with _open(layer) as src:
        if not 1 <= count <= src.count or src.count < 3:
            raise PaftaError(f"Görüntü en az üç bantlı, bileşen sayısı en çok {src.count} olmalı.")
        n = m = 0
        size = src.count
        total, cross, noise = np.zeros(size), np.zeros((size, size)), np.zeros((size, size))
        shift = _sample(src, 10_000).mean(0).astype("float64")
        for out, _, _ in _windows(src.width, src.height):
            x, ok = _image(src, out)
            x = x.astype("float64") - shift[:, None, None]
            v = x[:, ok].T
            n, total, cross = n + len(v), total + v.sum(0), cross + v.T @ v
            both = ok[:, 1:] & ok[:, :-1]                     # gürültü: komşu piksellerin farkı
            d = (x[:, :, 1:] - x[:, :, :-1])[:, both].T
            m, noise = m + len(d), noise + d.T @ d
        if n < size * 3 or m < size * 3:
            raise PaftaError("Bu kadar bant için yeterli dolu piksel yok.")
        mean = total / n
        cov, noise = cross / n - np.outer(mean, mean), noise / m / 2
        val, vec = np.linalg.eigh(noise + 1e-10 * np.trace(noise) / size * np.eye(size))
        white = vec / np.sqrt(np.maximum(val, 1e-30))
        snr, turn = np.linalg.eigh(white.T @ cov @ white)
        order = np.argsort(snr)[::-1][:count]
        t = white @ turn[:, order]
        t *= np.sign(t[np.abs(t).argmax(0), np.arange(count)])
        with rasterio.open(path, "w", **_profile(src.width, src.height, src.transform, _crs(src), count=count)) as dst:
            for out, _, _ in _windows(src.width, src.height):
                x, ok = _image(src, out)
                res = np.full((count, *ok.shape), NODATA)
                res[:, ok] = ((x[:, ok].T.astype("float64") - shift - mean) @ t).T
                dst.write(res.astype("float32"), window=out)
            for i, k in enumerate(order, 1):
                dst.set_band_description(i, f"MNF {i} (sinyal/gürültü {max(snr[k] - 1, 0):.1f})")
    return _finish(path)


def continuum(layer, path):
    """Süreklilik giderme: tayfı üstten saran çizgiye böler; soğurma çukurları karşılaştırılabilir olur (1: çukur yok)."""
    path = _target(path, layer)
    with _open(layer) as src:
        n = src.count
        if n < 4:
            raise PaftaError("Süreklilik giderme en az dört bant ister.")
        lam = wavelengths(src)
        lam = np.arange(n, dtype=float) if lam is None or (np.diff(lam) <= 0).any() else lam
        with rasterio.open(path, "w", **_profile(src.width, src.height, src.transform, _crs(src), count=n)) as dst:
            for out, _, _ in _windows(src.width, src.height):
                x, ok = _image(src, out)
                res = np.full(x.shape, NODATA)
                if ok.any():
                    v = x[:, ok].astype("float64")
                    top = np.concatenate([_hull(v[:, i:i + 20000], lam) for i in range(0, v.shape[1], 20000)], 1)      # bellek için parça parça
                    res[:, ok] = np.divide(v, top, out=np.ones_like(v), where=top > 1e-12)
                dst.write(res.astype("float32"), window=out)
            for i, d in enumerate(src.descriptions, 1):
                if d:
                    dst.set_band_description(i, d)
    return _finish(path)


def _hull(v, lam):
    """Üst sargı: tayfı üstten saran en kısa kırık çizgi. Bantlar tek geçişte gezilir, çukurda kalan köşeler geri atılır."""
    n, m = v.shape
    every = np.arange(m)
    corner, top = np.zeros((n, m), "int16"), np.zeros(m, int)
    for j in range(1, n):
        who = every
        while True:
            who = who[top[who] > 0]
            if not who.size:
                break
            p, q = corner[top[who], who], corner[top[who] - 1, who]
            base = v[q, who]
            who = who[(v[p, who] - base) * (lam[j] - lam[q]) <= (v[j, who] - base) * (lam[p] - lam[q])]
            top[who] -= 1
        top += 1
        corner[top, every] = j
    on = np.zeros((n, m), bool)
    for k in range(n):
        who = np.flatnonzero(top >= k)
        on[corner[k, who], who] = True
    band = np.arange(n)[:, None]
    left = np.maximum.accumulate(np.where(on, band, 0), 0)
    right = np.minimum.accumulate(np.where(on, band, n - 1)[::-1], 0)[::-1]
    a, b = np.take_along_axis(v, left, 0), np.take_along_axis(v, right, 0)
    wide = np.where(right > left, lam[right] - lam[left], 1)
    return np.maximum(a + (b - a) * (lam[:, None] - lam[left]) / wide, v)
