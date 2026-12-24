"""Bölge tasarımı, Huff modeli ve en yakın merkez alanları."""
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from . import core, network
from .core import PaftaError


def neighbours(geo):
    """Kenar paylaşan alanlar. Kopuk parçalar en yakın komşuya bağlanır ki her yer bir bölgeye girebilsin."""
    n = len(geo)
    i, j = shapely.STRtree(geo).query(geo, predicate="intersects")
    keep = i < j
    i, j = i[keep], j[keep]
    if len(i):          # yalnızca köşeden değenler komşu sayılmaz
        line = shapely.length(shapely.intersection(shapely.boundary(geo[i]), shapely.boundary(geo[j]))) > 1e-6
        i, j = i[line], j[line]
    c = shapely.get_coordinates(shapely.centroid(geo))
    while True:
        count, lab = connected_components(csr_matrix((np.ones(len(i)), (i, j)), shape=(n, n)), directed=False)
        if count == 1:
            break
        small = np.flatnonzero(lab == np.argmin(np.bincount(lab)))
        rest = np.flatnonzero(lab != lab[small[0]])
        a, b = shapely.STRtree(geo[rest]).query_nearest(geo[small], return_distance=True, all_matches=False)
        k = int(np.argmin(b))
        i, j = np.r_[i, small[a[0][k]]], np.r_[j, rest[a[1][k]]]
    adj = [[] for _ in range(n)]
    for a, b in zip(i.tolist(), j.tolist()):
        adj[a].append(b)
        adj[b].append(a)
    return adj, c


def _connected_without(adj, lab, x):
    """x çıkınca bölgesi tek parça kalır mı?"""
    mine = [y for y in adj[x] if lab[y] == lab[x]]
    if len(mine) < 2:
        return bool(mine)
    left, seen, stack = set(mine[1:]), {x, mine[0]}, [mine[0]]
    while stack and left:
        for y in adj[stack.pop()]:
            if y not in seen and lab[y] == lab[x]:
                seen.add(y)
                left.discard(y)
                stack.append(y)
    return not left


def _grow(adj, c, w, k, rng):
    """Uzak tohumlardan başlar; her adımda en hafif bölge, kendine en yakın boş komşuyu alır."""
    n = len(w)
    seeds = [int(rng.integers(n))]
    while len(seeds) < k:
        d = np.min([((c - c[s]) ** 2).sum(1) for s in seeds], 0)
        d[seeds] = 0
        seeds.append(int(rng.choice(n, p=d / d.sum())) if d.sum() > 0 else int(np.setdiff1d(np.arange(n), seeds)[0]))
    lab = np.full(n, -1)
    lab[seeds] = np.arange(k)
    load = w[seeds].astype(float)
    edge = [set(y for y in adj[s] if lab[y] < 0) for s in seeds]
    left = n - k
    while left:
        for r in np.argsort(load, kind="stable"):
            edge[r] = {y for y in edge[r] if lab[y] < 0}
            if edge[r]:
                x = min(edge[r], key=lambda y: ((c[y] - c[seeds[r]]) ** 2).sum())
                lab[x] = r
                load[r] += w[x]
                edge[r].update(y for y in adj[x] if lab[y] < 0)
                left -= 1
                break
    return lab


def _balance(adj, c, w, k, lab, rounds=400):
    """Sınırdaki alanları komşu bölgeye verir ya da değiş tokuş eder; bölgeler tek parça kalır."""
    goal = w.sum() / k
    spread = c.var(0).sum() or 1.0
    load = np.bincount(lab, w, k)
    size = np.bincount(lab, minlength=k)
    mean = np.column_stack([np.bincount(lab, c[:, a], k) for a in (0, 1)]) / size[:, None]

    def far(x, r):
        return ((c[x] - mean[r]) ** 2).sum() / spread / len(w)
    for _ in range(rounds):
        moved = 0
        for x in np.argsort(-np.abs(load[lab] - goal), kind="stable").tolist():
            a = lab[x]
            if size[a] < 2:
                continue
            best = (-1e-12, None)
            for b in {lab[y] for y in adj[x]} - {a}:
                before = (load[a] - goal) ** 2 + (load[b] - goal) ** 2
                after = (load[a] - w[x] - goal) ** 2 + (load[b] + w[x] - goal) ** 2
                gain = (after - before) / goal ** 2 + 0.05 * (far(x, b) - far(x, a))
                if gain < best[0]:
                    best = (gain, b)
            if best[1] is None or not _connected_without(adj, lab, x):
                continue
            b = best[1]
            lab[x] = b
            for r, s in ((a, -1), (b, 1)):
                mean[r] = (mean[r] * size[r] + s * c[x]) / (size[r] + s)
                size[r] += s
                load[r] += s * w[x]
            moved += 1
        if not moved:
            break
    return lab


def design(gdf, field=None, count=4, tries=8):
    """Alanları, seçilen değerin toplamı dengeli ve her biri tek parça olan bölgelere ayırır."""
    count = int(count)
    if not 2 <= count <= len(gdf):
        raise PaftaError(f"Bölge sayısı 2 ile {len(gdf)} arasında olmalı.")
    if len(gdf) > 50_000:
        raise PaftaError("Bölge tasarımı en fazla 50.000 alanla çalışır.")
    w = network.weights_of(gdf, field)
    src = core._valid(gdf)
    if len(src) != len(gdf):
        raise PaftaError("Katmanda geometrisi boş kayıt var. Önce onları sil.")
    geo = src.geometry.to_crs(network.work_crs(src)).values
    adj, c = neighbours(np.asarray(geo, object))
    best = (np.inf, None)
    rng = np.random.default_rng(0)
    for _ in range(max(1, tries if len(w) < 5000 else 2)):
        lab = _balance(adj, c, w, count, _grow(adj, c, w, count, rng))
        load = np.bincount(lab, w, count)
        mean = np.column_stack([np.bincount(lab, c[:, a], count) for a in (0, 1)]) / np.bincount(lab, minlength=count)[:, None]
        score = np.abs(load / load.mean() - 1).max() + 0.3 * ((c - mean[lab]) ** 2).sum() / (((c - c.mean(0)) ** 2).sum() or 1)
        if score < best[0]:
            best = (score, lab)
    lab = best[1]
    order = np.lexsort((-np.array([c[lab == r][:, 1].mean() for r in range(count)]),))      # kuzeyden güneye numara
    lab = np.argsort(order)[lab] + 1
    members = src.assign(bölge=lab)
    name = field or "alan_sayısı"
    load = pd.Series(w).groupby(lab).sum()
    zones = gpd.GeoDataFrame({"bölge": load.index, "alan_sayısı": pd.Series(lab).groupby(lab).size().to_numpy()}, crs=src.crs,
                             geometry=[shapely.union_all(src.geometry.values[lab == r]) for r in load.index])
    if field:
        zones[f"{name}_toplam"] = load.to_numpy()
    zones["dengeden_sapma_yüzde"] = 100 * (load.to_numpy() / load.mean() - 1)
    return zones, members


def huff(demand, weight, stores, names, power, exponent=2.0, cost=None):
    """Huff modeli: her talep noktasının mağazaları seçme olasılığı. cost: talep × mağaza (yoksa kuş uçuşu)."""
    if exponent <= 0:
        raise PaftaError("Uzaklık üssü sıfırdan büyük olmalı.")
    if len(stores) > 200:
        raise PaftaError("Huff modeli en fazla 200 merkezle çalışır.")
    w, size = network.weights_of(demand, weight), network.weights_of(stores, power)
    if cost is None:
        crs = network.work_crs(demand)
        a, b = (shapely.get_coordinates(network.points_of(g, crs)) for g in (demand, stores))
        cost = np.sqrt(((a[:, None] - b[None]) ** 2).sum(2))
        floor = 1.0
    else:
        floor = max(float(cost[np.isfinite(cost)].min(initial=1.0)), 0.01)
    pull = size / np.maximum(cost, floor) ** exponent       # sonsuz uzaklık çekimi sıfırlar
    total = pull.sum(1, keepdims=True)
    share = np.divide(pull, total, out=np.zeros_like(pull), where=total > 0)
    top = np.where(total[:, 0] > 0, np.array(names, object)[share.argmax(1)], None)
    out = demand.reset_index(drop=True).assign(seçilen_merkez=top, olasılık=share.max(1))
    sales = w @ share
    shops = stores.reset_index(drop=True).assign(beklenen_talep=sales, pazar_payı_yüzde=100 * sales / w.sum())
    return out, shops


def thiessen(points, names=None):
    """Her noktaya en yakın yerler (Voronoi)."""
    work = network.work_crs(points)
    p = network.points_of(points, work)
    xy = shapely.get_coordinates(p)
    _, first = np.unique(xy, axis=0, return_index=True)
    first = np.sort(first)
    if len(first) < 2:
        raise PaftaError("En az iki farklı nokta gerekir.")
    x0, y0, x1, y1 = *xy.min(0), *xy.max(0)
    pad = 0.1 * max(x1 - x0, y1 - y0)
    frame = shapely.box(x0 - pad, y0 - pad, x1 + pad, y1 + pad)
    cells = shapely.get_parts(shapely.voronoi_polygons(shapely.multipoints(xy[first]), extend_to=frame))
    cells = shapely.intersection(cells, frame)
    i, j = shapely.STRtree(cells).query(p[first], predicate="intersects")
    _, one = np.unique(i, return_index=True)
    out = points.iloc[first].reset_index(drop=True).set_geometry(gpd.GeoSeries(cells[j[one]], crs=work))
    return out.to_crs(points.crs)


def summarize(areas, items, field=None):
    """Her alanın içindeki nesne sayısı ve seçilen alanın toplamı, ortalaması. Çizgi uzunluğu ve alan ölçüsü kesilerek hesaplanır."""
    src = core._valid(areas).reset_index(drop=True)
    work = network.work_crs(src)
    a, b = src.to_crs(work), core._valid(items).to_crs(work).reset_index(drop=True)
    i, j = shapely.STRtree(b.geometry.values).query(a.geometry.values, predicate="intersects")
    n = len(src)
    out = src.assign(sayı=np.bincount(i, minlength=n))
    kind = shapely.get_dimensions(b.geometry.values).max() if len(b) else 0
    share = np.ones(len(i))
    if kind:
        cut = shapely.intersection(a.geometry.values[i], b.geometry.values[j])
        size = shapely.length if kind == 1 else shapely.area
        part = size(cut)
        out["uzunluk_m" if kind == 1 else "alan_m2"] = np.bincount(i, part, n)
        whole = size(b.geometry.values[j])
        share = np.divide(part, whole, out=np.zeros(len(i)), where=whole > 0)
    if field:
        v = pd.to_numeric(b[field], errors="coerce").to_numpy("float64", na_value=np.nan)[j]
        ok = np.isfinite(v)
        total = np.bincount(i[ok], v[ok] * share[ok], n)        # kısmen içeride kalan nesne payı kadar sayılır
        base = np.bincount(i[ok], share[ok], n)
        out[f"{field}_toplam"] = total
        out[f"{field}_ortalama"] = np.divide(total, base, out=np.full(n, np.nan), where=base > 0)
    return out
