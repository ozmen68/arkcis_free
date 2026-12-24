"""Sınıflandırma sonrası ve nesne tabanlı araçlar: temizleme, birleştirme, denetim noktaları, sınıf alanları, değişim matrisi."""
import numpy as np
import geopandas as gpd
import pandas as pd
import rasterio
import shapely
from pyproj import Geod
from rasterio import features
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from scipy import ndimage

from .core import PaftaError
from .imagery import COLORS, _crs, _image, _training, estimator, tag_classes
from .raster import _finish, _limit, _open, _profile, _target, _windows


def _classes(layer):
    if not layer.raster_classes:
        raise PaftaError(f"{layer.name} sınıflı bir raster değil. Önce görüntüyü sınıflandır.")
    return [[int(v), str(n), c] for v, n, c in layer.raster_classes]


def _codes(src, window=None):
    """Sınıf kodları; boş hücre 0."""
    return src.read(1, window=window, masked=True).filled(0).astype("int32")


def _table(df):
    return gpd.GeoDataFrame(df, geometry=[None] * len(df))


# --- örnekler --------------------------------------------------------------------------------------
def separability(layer, training, field):
    """Sınıfların görüntüde ne kadar ayrıldığı: Jeffries-Matusita uzaklığı (0 aynı, 2 tam ayrık)."""
    with _open(layer) as src:
        x, y, names = _training(src, training, field)
    rows, stat = [], {}
    for i, n in enumerate(names, 1):
        v = x[y == i]
        if len(v) <= x.shape[1]:
            raise PaftaError(f"{n} sınıfında bant sayısından çok piksel gerekir. Örnek alanlarını büyüt.")
        cov = np.atleast_2d(np.cov(v.T)) + np.eye(x.shape[1]) * max(1e-9, 1e-6 * x.var())
        stat[n] = v.mean(0), cov, len(v)
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            (m1, c1, n1), (m2, c2, n2) = stat[names[a]], stat[names[b]]
            c, d = (c1 + c2) / 2, m1 - m2
            dist = d @ np.linalg.solve(c, d) / 8 + .5 * (np.linalg.slogdet(c)[1] - .5 * (np.linalg.slogdet(c1)[1] + np.linalg.slogdet(c2)[1]))
            jm = 2 * (1 - np.exp(-max(dist, 0)))
            rows.append({"sınıf_1": names[a], "piksel_1": n1, "sınıf_2": names[b], "piksel_2": n2, "ayrılık_JM": round(float(jm), 3),
                         "yorum": "iyi ayrılıyor" if jm >= 1.8 else "kısmen karışıyor" if jm >= 1.2 else "karışıyor; örnekleri gözden geçir ya da sınıfları birleştir"})
    return _table(pd.DataFrame(rows).sort_values("ayrılık_JM", ignore_index=True))


def check_points(layer, count=300, how="sınıf alanıyla orantılı", seed=0):
    """Sınıflı raster üzerinde rastgele denetim noktaları; `gerçek` alanı doldurulmak üzere boştur."""
    count = int(count)
    if not 10 <= count <= 100_000:
        raise PaftaError("Nokta sayısı 10 ile 100.000 arasında olmalı.")
    names = {v: n for v, n, _ in _classes(layer)}
    rng, got = np.random.default_rng(seed), {}
    with _open(layer) as src:
        total = {v: 0 for v in names}
        for w, _, _ in _windows(src.width, src.height):
            a = _codes(src, w)
            for v in np.unique(a):
                if v not in names:
                    continue
                at = np.flatnonzero(a.ravel() == v)
                total[v] += len(at)
                pick = at if len(at) <= count else rng.choice(at, count, replace=False)
                r, c = np.divmod(pick, a.shape[1])
                # her bloktan rastgele anahtarla; en küçük anahtarlar bütün rasterin düzgün örneğidir
                key = np.sort(rng.random(len(at)))[:len(pick)]
                rng.shuffle(pick_order := np.arange(len(pick)))
                got.setdefault(v, []).append(np.column_stack([key, (r + w.row_off)[pick_order], (c + w.col_off)[pick_order]]))
        have = [v for v in names if total[v]]
        if not have:
            raise PaftaError("Rasterde sınıflı hücre yok.")
        cells = sum(total.values())
        if how == "her sınıfa eşit":
            want = {v: count // len(have) for v in have}
        else:
            want = {v: max(1 if how == "tamamen rastgele" else min(10, count // len(have)), round(count * total[v] / cells)) for v in have}
        rows, points, t = [], [], src.transform
        for v in have:
            q = np.vstack(got[v])
            q = q[np.argsort(q[:, 0])][:want[v]]
            for _, r, c in q:
                points.append(shapely.Point(t.c + (c + .5) * t.a, t.f + (r + .5) * t.e))
                rows.append(names[v])
        order = rng.permutation(len(rows))
        return gpd.GeoDataFrame({"harita": np.array(rows, object)[order], "gerçek": pd.array([None] * len(rows), dtype="str")},
                                geometry=np.array(points, object)[order], crs=_crs(src))


# --- sonucu düzeltme ----------------------------------------------------------------------------------
def clean(layer, path, window=3, smallest=0):
    """Tuz-biber görünümünü giderir: çoğunluk süzgeci ve küçük parçaları komşusuna katma."""
    path, window, smallest = _target(path, layer), int(window), int(smallest)
    if window % 2 == 0 or not 1 <= window <= 31:
        raise PaftaError("Süzgeç genişliği 1 ile 31 arasında tek sayı olmalı (1: süzme).")
    kinds = _classes(layer)
    if window == 1 and smallest < 2:
        raise PaftaError("Süzgeç genişliğini ya da en küçük parça boyutunu ayarla.")
    with _open(layer) as src:
        if smallest > 1:
            _limit(src.width, src.height)
        part = []
        with rasterio.open(path, "w", **_profile(src.width, src.height, src.transform, _crs(src), "int32", 0)) as dst:
            pad = window // 2
            for out, read, cut in _windows(src.width, src.height, pad):
                a = _codes(src, read)
                if window > 1:
                    best, keep = np.zeros(a.shape, "float32"), a.copy()
                    for v in np.unique(a[a > 0]):
                        n = ndimage.uniform_filter((a == v).astype("float32"), window, mode="constant")
                        n += (a == v) * 1e-3      # eşitlikte hücre sınıfını korur
                        keep = np.where((n > best) & (a > 0), v, keep)
                        best = np.maximum(best, n)
                    a = keep
                a = a[cut]
                if smallest > 1:
                    part.append((out, a))
                else:
                    dst.write(a, 1, window=out)
            if smallest > 1:
                whole = np.zeros((src.height, src.width), "int32")
                for w, a in part:
                    whole[w.row_off:w.row_off + a.shape[0], w.col_off:w.col_off + a.shape[1]] = a
                whole = features.sieve(whole, smallest, mask=whole > 0, connectivity=4)
                dst.write(whole, 1)
            tag_classes(dst, kinds)
    return _finish(path)


def merge(layer, path, text):
    """Sınıfları birleştirir ya da yeniden adlandırır. Her satır ya da virgül: `eski = yeni`."""
    path, kinds = _target(path, layer), _classes(layer)
    move, known = {}, {n: n for _, n, _ in kinds}
    for part in filter(None, (p.strip() for p in text.replace("\n", ",").split(","))):
        old, eq, new = (x.strip() for x in part.partition("="))
        if not eq or not new:
            raise PaftaError(f"“{part}” anlaşılmadı. Örnek: Çam = Orman, Meşe = Orman")
        if old not in known:
            raise PaftaError(f"“{old}” adlı sınıf yok. Sınıflar: {', '.join(known)}")
        move[old] = new
    if not move:
        raise PaftaError("Birleştirilecek sınıfları yaz. Örnek: Çam = Orman, Meşe = Orman")
    names, table, color = [], {0: 0}, {}
    for v, n, c in kinds:
        new = move.get(n, n)
        if new not in names:
            names.append(new)
        color.setdefault(new, c)
        if n == new:
            color[new] = c
        table[v] = names.index(new) + 1
    keys = np.array(sorted(table))
    to = np.array([table[k] for k in keys], "int32")
    with _open(layer) as src, rasterio.open(path, "w", **_profile(src.width, src.height, src.transform, _crs(src), "int32", 0)) as dst:
        for w, _, _ in _windows(src.width, src.height):
            a = _codes(src, w)
            i = np.clip(np.searchsorted(keys, a), 0, len(keys) - 1)
            dst.write(np.where(keys[i] == a, to[i], 0).astype("int32"), 1, window=w)
        tag_classes(dst, [[i, n, color[n]] for i, n in enumerate(names, 1)])
    return _finish(path)


def correct(layer, path, areas, field):
    """Çizilen alanların içindeki hücrelere, alanın tablosunda yazan sınıfı verir."""
    path, kinds = _target(path, layer), _classes(layer)
    gdf = areas.subset()
    gdf = gdf[gdf[field].notna() & gdf.geometry.notna() & ~gdf.geometry.is_empty]
    if not len(gdf):
        raise PaftaError("Düzeltme alanı yok ya da sınıf alanı boş.")
    code = {n: v for v, n, _ in kinds}
    for n in gdf[field].astype(str).unique():
        if n not in code:
            code[n] = max(code.values()) + 1
            kinds.append([code[n], n, COLORS[(code[n] - 1) % len(COLORS)]])
    with _open(layer) as src:
        if src.crs is not None and gdf.crs is not None:
            gdf = gdf.to_crs(_crs(src))
        shapes, tree = list(gdf.geometry), shapely.STRtree(gdf.geometry.values)
        value = [code[str(n)] for n in gdf[field]]
        with rasterio.open(path, "w", **_profile(src.width, src.height, src.transform, _crs(src), "int32", 0)) as dst:
            for w, _, _ in _windows(src.width, src.height):
                a, b = _codes(src, w), src.window_bounds(w)
                near = sorted(tree.query(shapely.box(*b), "intersects"))
                if near:
                    new = features.rasterize([(shapes[i], value[i]) for i in near], a.shape, transform=src.window_transform(w), dtype="int32")
                    a = np.where((new > 0) & (a > 0), new, a)
                dst.write(a, 1, window=w)
            tag_classes(dst, kinds)
    return _finish(path)


# --- ölçme ----------------------------------------------------------------------------------------------
def _row_areas(src):
    """Her satırdaki bir hücrenin alanı (m²)."""
    t, crs = src.transform, _crs(src)
    if crs is None or not crs.is_geographic:
        k = crs.axis_info[0].unit_conversion_factor if crs is not None else 1.0
        return np.full(src.height, abs(t.a * t.e) * k * k)
    geod, out = Geod(ellps="WGS84"), np.empty(src.height)
    edge = np.clip(t.f + np.arange(src.height + 1) * t.e, -90, 90)
    for i in range(src.height):
        out[i] = abs(geod.polygon_area_perimeter([0, t.a, t.a, 0], [edge[i], edge[i], edge[i + 1], edge[i + 1]])[0])
    return out


def areas(layer):
    """Sınıfların hücre sayısı, alanı ve payı."""
    kinds = _classes(layer)
    n, m2 = {v: 0 for v, _, _ in kinds}, {v: 0.0 for v, _, _ in kinds}
    with _open(layer) as src:
        size = _row_areas(src)
        for w, _, _ in _windows(src.width, src.height):
            a = _codes(src, w)
            row = np.broadcast_to(size[w.row_off:w.row_off + a.shape[0], None], a.shape)
            for v in n:
                on = a == v
                n[v] += int(on.sum())
                m2[v] += float(row[on].sum())
    total = sum(m2.values())
    if not total:
        raise PaftaError("Rasterde sınıflı hücre yok.")
    return _table(pd.DataFrame({"sınıf": [k for _, k, _ in kinds], "hücre": [n[v] for v, _, _ in kinds], "alan_ha": [m2[v] / 1e4 for v, _, _ in kinds],
                                "alan_km2": [m2[v] / 1e6 for v, _, _ in kinds], "pay_yüzde": [100 * m2[v] / total for v, _, _ in kinds]}))


def changes(before, after, path):
    """İki sınıflı raster arasında neyin neye dönüştüğü. -> (değişim rasteri, hektar matrisi)"""
    path, a, b = _target(path, before, after), _classes(before), _classes(after)
    pairs, area = {}, {}
    with _open(before) as one, _open(after) as two:
        size = _row_areas(one)
        if (one.crs is None) != (two.crs is None):
            raise PaftaError("Rasterlerden birinin koordinat sistemi tanımlı değil.")
        shared = dict(crs=one.crs, transform=one.transform, width=one.width, height=one.height, resampling=Resampling.nearest)
        with WarpedVRT(two, src_crs=two.crs or one.crs, nodata=0, src_nodata=0, **shared) as warp, \
                rasterio.open(path, "w", **_profile(one.width, one.height, one.transform, _crs(one), "int32", 0)) as dst:
            for w, _, _ in _windows(one.width, one.height):
                x, y = _codes(one, w), _codes(warp, w)
                row = np.broadcast_to(size[w.row_off:w.row_off + x.shape[0], None], x.shape)
                out = np.zeros(x.shape, "int32")
                for i, (v, n, _) in enumerate(a):
                    for j, (u, k, _) in enumerate(b):
                        on = (x == v) & (y == u)
                        if not on.any():
                            continue
                        area[i, j] = area.get((i, j), 0) + float(row[on].sum())
                        name = "Değişmedi" if n == k else f"{n} → {k}"
                        out[on] = pairs.setdefault(name, len(pairs) + 1)
                dst.write(out, 1, window=w)
            if not pairs:
                raise PaftaError("Rasterler çakışmıyor.")
            hue = iter(COLORS * 99)
            tag_classes(dst, [[v, n, "#dddddd" if n == "Değişmedi" else next(hue)] for n, v in pairs.items()])
    m = np.array([[area.get((i, j), 0) / 1e4 for j in range(len(b))] for i in range(len(a))])
    table = pd.DataFrame(m, columns=[f"sonra_{n}" for _, n, _ in b])
    table.insert(0, "önce", [n for _, n, _ in a])
    table["toplam_ha"] = m.sum(1)
    foot = pd.DataFrame([["Toplam (ha)", *m.sum(0), m.sum()]], columns=table.columns)
    return _finish(path), _table(pd.concat([table, foot], ignore_index=True))


# --- nesne tabanlı ------------------------------------------------------------------------------------------
def describe(layer, gdf):
    """Alanların altındaki görüntünün bant ortalaması, dağılımı ve alanın biçimi: (alan, öznitelik)."""
    with _open(layer) as src:
        _limit(src.width * 2, src.height)
        data, ok = _image(src)
        g = gdf.to_crs(_crs(src)) if src.crs is not None and gdf.crs is not None else gdf
        shapes = [(s, i) for i, s in enumerate(g.geometry, 1) if s is not None and not s.is_empty]
        lab = features.rasterize(shapes, ok.shape, transform=src.transform, dtype="int32") if shapes else np.zeros(ok.shape, "int32")
    lab = np.where(ok, lab, 0)
    idx = np.arange(1, len(g) + 1)
    n = np.bincount(lab.ravel(), minlength=len(g) + 1)[1:]
    out = []
    for band in data:
        s = np.bincount(lab.ravel(), band.ravel(), len(idx) + 1)[1:]
        q = np.bincount(lab.ravel(), band.ravel()**2, len(idx) + 1)[1:]
        mean = s / np.maximum(n, 1)
        out += [mean, np.sqrt(np.maximum(q / np.maximum(n, 1) - mean**2, 0))]
    a, p = shapely.area(g.geometry.values), shapely.length(g.geometry.values)
    round_ = np.where(p > 0, 4 * np.pi * np.nan_to_num(a) / np.maximum(p, 1e-12)**2, 0)
    return np.column_stack([*out, np.log1p(np.nan_to_num(a)), round_]), n > 0


def classify_objects(layer, segments, training, field, method="rastgele orman"):
    """Parçaları (alan katmanı) piksel yerine bütün olarak sınıflandırır; örneklerin en çok örttüğü parçalardan öğrenir."""
    seg = segments.gdf.reset_index(drop=True)
    seg = seg[seg.geometry.notna() & ~seg.geometry.is_empty].reset_index(drop=True)
    t = training.subset()
    t = t[t[field].notna() & t.geometry.notna() & ~t.geometry.is_empty]
    if not len(seg) or not len(t):
        raise PaftaError("Parça ya da örnek katmanı boş.")
    if seg.crs is not None and t.crs is not None:
        t = t.to_crs(seg.crs)
    x, good = describe(layer, seg)
    i, j = shapely.STRtree(seg.geometry.values).query(t.geometry.values, "intersects")
    a, b = t.geometry.values[i], seg.geometry.values[j]
    dim = shapely.get_dimensions(a)
    cover = np.where(dim == 2, shapely.area(shapely.intersection(shapely.make_valid(a), b)) / np.maximum(np.minimum(shapely.area(b), np.where(dim == 2, shapely.area(a), np.inf)), 1e-12), 1.0)
    votes = {}
    for k in np.flatnonzero(cover >= .5):
        d = votes.setdefault(int(j[k]), {})
        n = str(t[field].iat[int(i[k])])
        d[n] = d.get(n, 0) + cover[k]
    rows = [k for k in votes if good[k]]
    y = np.array([max(votes[k], key=votes[k].get) for k in rows])
    names = sorted(set(y))
    if len(names) < 2:
        raise PaftaError("Örnekler en az iki farklı sınıfın parçalarını örtmeli.")
    few = [n for n in names if (y == n).sum() < 2]
    if few:
        raise PaftaError(f"Bu sınıflarda en az iki parça örneklenmeli: {', '.join(few)}")
    mean, std = x[good].mean(0), np.where(x[good].std(0) > 0, x[good].std(0), 1)
    z = (x - mean) / std
    code = np.array([names.index(v) + 1 for v in y])
    model = estimator(method, z[rows], code, len(names)).fit(z[rows], code)
    said = np.array([*names, None], object)[np.where(good, model.predict(z), len(names) + 1) - 1]
    out = seg.copy()
    out["sınıf"] = said
    if hasattr(model, "predict_proba"):
        out["güven"] = np.where(good, np.round(100 * model.predict_proba(z).max(1), 1), np.nan)
    return out

