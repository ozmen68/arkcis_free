"""Yol ağı: çizgi katmanından yönlü ağ, en kısa yol, hizmet alanı, tesis seçimi ve araç rotaları.

Ağ metre birimli bir sistemde kurulur; uzunluklar elipsoit üzerindendir. Sonuçlar yol katmanının sistemine çevrilir."""
import itertools
import os
import re
from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pyproj import CRS, Transformer
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from shapely.ops import substring

from . import core
from .core import PaftaError

JOINS = {"Ortak köşelerde (OSM ve benzeri)": "vertex", "Yalnızca çizgi uçlarında": "end", "Çizgilerin kesiştiği her yerde": "cross"}
COSTS = {"Süre (dakika)": "time", "Mesafe (m)": "length"}
UNITS = {"time": "dk", "length": "m"}
FORWARD = {"yes", "true", "1", "1.0", "f", "ft", "evet", "e", "forward"}
BACKWARD = {"-1", "-1.0", "t", "tf", "reverse", "ters"}
TOL = 0.001      # m; bundan yakın köşeler aynı sayılır
TINY = 1e-9      # sıfır maliyet seyrek matriste "bağlantı yok" demektir
MAX_PAIRS = 20_000_000


def work_crs(gdf):
    """Metre birimli çalışma sistemi. Web Mercator uzunlukları bozduğu için kullanılmaz."""
    if gdf.crs is None:
        raise PaftaError("Katmanın koordinat sistemi tanımlı olmalı.")
    crs = CRS(gdf.crs)
    if crs.is_projected and abs(crs.axis_info[0].unit_conversion_factor - 1) < 1e-9 and crs.to_epsg() != 3857:
        return crs
    return gdf.estimate_utm_crs()


def points_of(gdf, crs):
    """Katmandaki nesnelerin ağ sistemindeki noktaları. Çizgi ve alanlarda içteki bir nokta alınır."""
    if gdf.crs is None:
        raise PaftaError("Nokta katmanının koordinat sistemi tanımlı olmalı.")
    geo = gdf.geometry.to_crs(crs)
    out = np.where(geo.geom_type == "Point", geo.values, geo.representative_point().values)
    if shapely.is_missing(out).any() or shapely.is_empty(out).any():
        raise PaftaError("Nokta katmanında geometrisi boş kayıt var. Önce onları sil.")
    if not len(out):
        raise PaftaError("Nokta katmanı boş.")
    return out


def _speeds(values, default):
    if default <= 0:
        raise PaftaError("Hız sıfırdan büyük olmalı.")
    if values is None:
        return None
    out = pd.to_numeric(values, errors="coerce").to_numpy("float64", na_value=np.nan, copy=True)
    text = np.isnan(out)
    if text.any():     # "50 km/h" ya da "30 mph"
        def read(v):
            m = re.match(r"\s*(\d+(?:[.,]\d+)?)\s*(mph)?", str(v))
            return float(m[1].replace(",", ".")) * (1.609344 if m[2] else 1) if m else np.nan
        out[text] = [read(v) for v in values.to_numpy(object)[text]]
    out[~(out > 0)] = default
    return out


def _cross(lines):
    """Kesişen çizgilere ortak köşe ekler."""
    i, j = shapely.STRtree(lines).query(lines, predicate="intersects")
    keep = i < j
    i, j = i[keep], j[keep]
    if not len(i):
        return lines
    hit = shapely.intersection(lines[i], lines[j])
    xy, k = shapely.get_coordinates(hit, return_index=True)
    who, pts = np.concatenate([i[k], j[k]]), np.concatenate([xy, xy])
    order = np.argsort(who, kind="stable")
    who, pts = who[order], pts[order]
    lines = lines.copy()
    ids, starts = np.unique(who, return_index=True)
    for n, chunk in zip(ids, np.split(pts, starts[1:])):
        c = shapely.get_coordinates(lines[n])
        own = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(c, axis=0).T))])
        pos = shapely.line_locate_point(lines[n], shapely.points(chunk))
        fresh = np.abs(pos[:, None] - own[None]).min(1) > TOL
        # Var olan köşeye denk gelen kesişimde o köşe kullanılır; yakın köşeleri ağ kurulurken eşleriz.
        allc, allp = np.vstack([c, chunk[fresh]]), np.concatenate([own, pos[fresh]])
        lines[n] = shapely.linestrings(allc[np.argsort(allp, kind="stable")])
    return lines


class Network:
    def __init__(self, gdf, cost="time", speed=None, default=50.0, oneway=None, join="vertex", name=None, barriers=None):
        self.cost, self.crs = cost, gdf.crs
        self.work = work_crs(gdf)
        geo = gdf.geometry.to_crs(self.work)
        parts, owner = shapely.get_parts(shapely.force_2d(geo.values), return_index=True)
        ok = (shapely.get_type_id(parts) == 1) & ~shapely.is_empty(parts) & (shapely.length(parts) > 0)
        lines, owner = parts[ok], owner[ok]
        if not len(lines):
            raise PaftaError("Yol katmanında çizgi yok. Ağ için çizgi katmanı seç.")
        if not np.isfinite(shapely.get_coordinates(lines)).all():
            raise PaftaError("Yol katmanında geçersiz koordinat var.")
        if join == "cross":
            lines = _cross(lines)
        self._split(lines, join)
        owner = owner[self.line]
        kmh = _speeds(gdf[speed] if speed else None, default)
        kmh = np.full(len(owner), float(default)) if kmh is None else kmh[owner]
        self.minutes = self.metres / kmh * 0.06
        base = np.maximum(self.minutes if cost == "time" else self.metres, TINY)
        self.fwd, self.back = base.copy(), base.copy()
        if oneway:
            way = gdf[oneway].astype("string").str.strip().str.lower().fillna("").to_numpy(str)[owner]
            self.back[np.isin(way, list(FORWARD))] = np.inf
            self.fwd[np.isin(way, list(BACKWARD))] = np.inf
        self.names = None if name is None else gdf[name].astype("string").fillna("").to_numpy(object)[owner]
        if barriers is not None and len(barriers):
            self._block(barriers)

    def _split(self, lines, join):
        xy, line = shapely.get_coordinates(lines, return_index=True)
        _, first, vid = np.unique(xy[:, 0] + 1j * xy[:, 1], return_index=True, return_inverse=True)
        pts = xy[first]
        pairs = cKDTree(pts).query_pairs(TOL, output_type="ndarray")
        if len(pairs):
            n = len(pts)
            _, group = connected_components(csr_matrix((np.ones(len(pairs)), pairs.T), shape=(n, n)), directed=False)
            vid = group[vid]
        ends = np.zeros(len(xy), bool)
        change = np.flatnonzero(np.diff(line)) + 1
        starts, stops = np.concatenate([[0], change]), np.concatenate([change, [len(xy)]]) - 1
        ends[starts] = ends[stops] = True
        if join != "end":
            ends |= np.bincount(vid)[vid] > 1
        at = np.flatnonzero(ends)
        s, e = at[:-1], at[1:]
        same = line[s] == line[e]
        s, e = s[same], e[same]
        to = Transformer.from_crs(self.work, self.work.geodetic_crs, always_xy=True)
        lon, lat = to.transform(*xy.T)
        step = np.zeros(len(xy))
        step[1:] = self.work.get_geod().inv(lon[:-1], lat[:-1], lon[1:], lat[1:])[2]
        run = np.cumsum(step)
        self.metres = run[e] - run[s]
        size = e - s + 1
        which = np.repeat(np.arange(len(s)), size)
        flat = np.arange(size.sum()) - np.repeat(np.cumsum(size) - size, size) + np.repeat(s, size)
        self.geom = shapely.linestrings(xy[flat], indices=which)
        self.line = line[s]
        nodes, uv = np.unique(np.concatenate([vid[s], vid[e]]), return_inverse=True)
        self.u, self.v = uv[:len(s)], uv[len(s):]
        self.n = len(nodes)
        self.xy = np.empty((self.n, 2))
        self.xy[self.u], self.xy[self.v] = xy[s], xy[e]

    def _block(self, barriers):
        """Engellerin değdiği yol parçalarını çıkarır; kalan parçalar engelin iki yanında kopuk olur."""
        if barriers.crs is None:
            raise PaftaError("Engel katmanının koordinat sistemi tanımlı olmalı.")
        shapes = np.array([g for g in barriers.geometry.to_crs(self.work).values if g is not None and not g.is_empty], object)
        points = np.array([p for g in shapes for p in shapely.get_parts(g) if p.geom_type == "Point"], object)
        solid = [p.buffer(0.05) for g in shapes for p in shapely.get_parts(g) if p.geom_type != "Point"]
        if len(points):
            tree = shapely.STRtree(self.geom)
            (i, e), far = tree.query_nearest(points, return_distance=True)
            i, e = i[far <= 50], e[far <= 50]      # yola 50 m'den uzak nokta engel sayılmaz
            on = shapely.line_interpolate_point(self.geom[e], shapely.line_locate_point(self.geom[e], points[i]))
            solid += list(shapely.buffer(on, 0.05))
        if not solid:
            return
        wall = shapely.union_all(np.array(solid, object))
        shapely.prepare(wall)
        hit = shapely.intersects(self.geom, wall)
        if not hit.any():
            return
        new = {k: [] for k in ("u", "v", "geom", "share", "old")}
        nodes, count = [], self.n
        for e in np.flatnonzero(hit):
            g, total = self.geom[e], self.geom[e].length
            for p in shapely.get_parts(g.difference(wall)):
                if p.geom_type != "LineString" or p.length <= 0:
                    continue
                c = shapely.get_coordinates(p)
                ends = []
                for q, old in ((c[0], self.u[e]), (c[-1], self.v[e])):
                    if np.hypot(*(q - self.xy[old])) < 1e-6:
                        ends.append(old)
                    else:
                        ends.append(count)
                        nodes.append(q)
                        count += 1
                for k, x in zip(new, (*ends, p, p.length / total, e)):
                    new[k].append(x)
        keep, old = ~hit, np.array(new["old"], int)
        share = np.array(new["share"], float)
        for k in ("metres", "minutes", "fwd", "back"):
            a = getattr(self, k)
            setattr(self, k, np.concatenate([a[keep], a[old] * share]))
        for k in ("u", "v"):
            setattr(self, k, np.concatenate([getattr(self, k)[keep], np.array(new[k], int)]))
        self.line = np.concatenate([self.line[keep], self.line[old]])
        if self.names is not None:
            self.names = np.concatenate([self.names[keep], self.names[old]])
        geom = np.empty(keep.sum() + len(old), object)
        geom[:keep.sum()], geom[keep.sum():] = self.geom[keep], new["geom"]
        self.geom = geom
        if not len(geom):
            raise PaftaError("Engeller yol ağının tamamını kapatıyor.")
        self.n, self.xy = count, np.vstack([self.xy, np.array(nodes).reshape(-1, 2)])

    def locate(self, points, snap):
        """Her noktanın en yakın yolu, yol üzerindeki yeri ve uzaklığı. Uzakta kalanlarda yol -1 olur."""
        if snap <= 0:
            raise PaftaError("Yola en fazla uzaklık sıfırdan büyük olmalı.")
        points = np.asarray(points, object)
        (i, e), far = shapely.STRtree(self.geom).query_nearest(points, max_distance=snap, return_distance=True, all_matches=False)
        edge, dist = np.full(len(points), -1), np.full(len(points), np.nan)
        edge[i], dist[i] = e, far
        pos = np.zeros(len(points))
        pos[i] = shapely.line_locate_point(self.geom[e], points[i])
        return edge, pos, dist

    def graph(self, *groups, snap=500.0):
        """Nokta grupları eklenmiş ağ ve her grubun düğüm numaraları (bağlanamayan: -1)."""
        found = [self.locate(g, snap) for g in groups]
        edge, pos = np.concatenate([f[0] for f in found]), np.concatenate([f[1] for f in found])
        length = shapely.length(self.geom)
        node = np.full(len(edge), -1)
        ok = edge >= 0
        start, end = ok & (pos <= TOL), ok & (pos >= length[edge] - TOL)
        node[end], node[start] = self.v[edge[end]], self.u[edge[start]]
        inner = np.flatnonzero(ok & ~start & ~end)
        m = len(self.geom)
        u, v, e = self.u, self.v, np.arange(m)
        a, b = np.zeros(m), length.copy()
        n = self.n
        if len(inner):
            key, back = np.unique(np.c_[edge[inner], pos[inner]], axis=0, return_inverse=True)
            node[inner] = n + back.reshape(-1)
            ke, kp, kn = key[:, 0].astype(int), key[:, 1], n + np.arange(len(key))
            n += len(key)
            first = np.r_[True, ke[1:] != ke[:-1]]
            last = np.r_[first[1:], True]
            cut = np.zeros(m, bool)
            cut[ke] = True
            # Her kesme noktasından öncekiyle arası, yol başına bir de son parça
            nu = np.where(first, self.u[ke], np.r_[0, kn[:-1]])
            na = np.where(first, 0.0, np.r_[0, kp[:-1]])
            u = np.concatenate([u[~cut], nu, kn[last]])
            v = np.concatenate([v[~cut], kn, self.v[ke[last]]])
            a = np.concatenate([a[~cut], na, kp[last]])
            b = np.concatenate([b[~cut], kp, length[ke[last]]])
            e = np.concatenate([e[~cut], ke, ke[last]])
        g = Graph(self, u, v, e, a, b, n)
        stops = np.cumsum([len(x) for x in groups])[:-1]
        return g, np.split(node, stops)

    def components(self):
        """Yönden bağımsız kopuk parça numaraları (yol parçası başına) ve parça uzunlukları."""
        _, lab = connected_components(csr_matrix((np.ones(len(self.u)), (self.u, self.v)), shape=(self.n, self.n)), directed=False)
        lab = lab[self.u]
        _, lab = np.unique(lab, return_inverse=True)
        size = np.bincount(lab, self.metres)
        rank = np.empty(len(size), int)
        rank[np.argsort(-size, kind="stable")] = np.arange(len(size))
        return rank[lab], np.sort(size)[::-1]


class Graph:
    def __init__(self, net, u, v, edge, a, b, n):
        self.net, self.u, self.v, self.edge, self.a, self.b, self.n = net, u, v, edge, a, b, n
        self.share = (b - a) / shapely.length(net.geom)[edge]
        f, r = net.fwd[edge] * self.share, net.back[edge] * self.share
        self.f, self.r = np.maximum(f, TINY), np.maximum(r, TINY)
        k = np.arange(len(u))
        go, come = np.isfinite(self.f), np.isfinite(self.r)
        src, dst = np.concatenate([u[go], v[come]]), np.concatenate([v[go], u[come]])
        w, sub = np.concatenate([self.f[go], self.r[come]]), np.concatenate([k[go], ~k[come]])   # ~k: ters yönde
        key = src.astype("int64") * n + dst
        order = np.lexsort((w, key))
        key, w, sub = key[order], w[order], sub[order]
        first = np.r_[True, key[1:] != key[:-1]] if len(key) else np.zeros(0, bool)
        self.key, self.sub, w = key[first], sub[first], w[first]   # paralel yollardan ucuzu
        self.m = csr_matrix((w, (self.key // n, self.key % n)), shape=(n, n))
        self._t = None

    def matrix(self, reverse=False):
        if not reverse:
            return self.m
        if self._t is None:
            self._t = self.m.T.tocsr()
        return self._t

    def table(self, src, dst, limit=np.inf, reverse=False):
        """Kaynaklardan hedeflere maliyetler. Ulaşılamayan: sonsuz."""
        if len(src) * len(dst) > MAX_PAIRS:
            raise PaftaError(f"{len(src):,} × {len(dst):,} eşleşme çok büyük. Nokta sayısını azalt.".replace(",", "."))
        if len(dst) < len(src):     # arama sayısı az olan taraftan yapılır
            return self.table(dst, src, limit, not reverse).T
        out = np.full((len(src), len(dst)), np.inf)
        ok, good = np.flatnonzero(src >= 0), dst >= 0
        size = max(1, int(8_000_000 // max(self.n, 1)))
        for i in range(0, len(ok), size):
            some = ok[i:i + size]
            d = dijkstra(self.matrix(reverse), indices=src[some], limit=limit)
            out[np.ix_(some, good)] = d[:, dst[good]]
        return out

    def paths(self, a, targets, reverse=False, limit=np.inf):
        """a düğümünden hedeflere giden yollar: (parça, ters mi) dizileri. `reverse`: hedeflerden a'ya."""
        d, prev = dijkstra(self.matrix(reverse), indices=a, return_predecessors=True, limit=limit)
        out = []
        for t in targets:
            if t < 0 or not np.isfinite(d[t]):
                out.append(None)
                continue
            chain = [t]
            while chain[-1] != a:
                chain.append(prev[chain[-1]])
            chain = np.array(chain if reverse else chain[::-1], "int64")
            out.append(self.sub[np.searchsorted(self.key, chain[:-1] * self.n + chain[1:])])
        return out

    def coords(self, sub):
        k = ~sub if sub < 0 else sub
        g = self.net.geom[self.edge[k]]
        if self.share[k] < 1 - 1e-12:
            g = substring(g, self.a[k], self.b[k])
        c = shapely.get_coordinates(g)
        return c[::-1] if sub < 0 else c

    def line(self, path, at=None):
        if not len(path):
            return shapely.LineString([at, at])
        c = np.vstack([self.coords(s) for s in path])
        return shapely.LineString(c[np.r_[True, (np.diff(c, axis=0) != 0).any(1)]] if len(np.unique(c, axis=0)) > 1 else c)

    def sums(self, path):
        k = np.where(path < 0, ~path, path)
        e = self.edge[k]
        return float((self.net.metres[e] * self.share[k]).sum()), float((self.net.minutes[e] * self.share[k]).sum())


def _frame(net, rows, geometry):
    return gpd.GeoDataFrame(rows, geometry=list(geometry), crs=net.work).to_crs(net.crs)


def labels(gdf, field=None):
    """Kullanıcının tanıyacağı adlar: seçilen alan ya da sıra numarası."""
    if field:
        return [str(v) for v in gdf[field]]
    return [str(i + 1) for i in range(len(gdf))]


def _need(nodes, names, what, snap):
    bad = [n for n, k in zip(names, nodes) if k < 0]
    if bad:
        raise PaftaError(f"{what} yola {snap:g} m'den uzak: {', '.join(bad[:10])}{'…' if len(bad) > 10 else ''}. "
                         "Uzaklık sınırını büyüt ya da noktaları yola yaklaştır.")


# --- sıralama --------------------------------------------------------------
def _exact(c):
    """Held-Karp: ilk ve son durak sabit, aradakilerin en iyi sırası."""
    n = len(c) - 2
    best = {(1 << i, i): (c[0, i + 1], None) for i in range(n)}
    for size in range(2, n + 1):
        for some in itertools.combinations(range(n), size):
            bits = sum(1 << i for i in some)
            for j in some:
                rest = bits ^ (1 << j)
                best[bits, j] = min((best[rest, k][0] + c[k + 1, j + 1], k) for k in some if k != j)
    full = (1 << n) - 1
    j = min(range(n), key=lambda i: best[full, i][0] + c[i + 1, n + 1])
    order, bits = [], full
    while j is not None:
        order.append(j + 1)
        bits, j = bits ^ (1 << j), best[bits, j][1]
    return [0, *order[::-1], n + 1]


def _improve(tour, c):
    """2-opt ve parça taşıma. Yönlü (gidiş ve dönüşü farklı) maliyetlerle doğru çalışır."""
    tour = np.array(tour)
    n = len(tour)
    while True:
        ahead = np.r_[0, np.cumsum(c[tour[:-1], tour[1:]])]
        behind = np.r_[0, np.cumsum(c[tour[1:], tour[:-1]])]
        best = (-1e-9, None)
        i, j = np.triu_indices(n - 1, 1)
        i, j = i[i > 0], j[i > 0]
        if len(i):
            gain = (c[tour[i - 1], tour[j]] + c[tour[i], tour[j + 1]] + behind[j] - behind[i]
                    - c[tour[i - 1], tour[i]] - c[tour[j], tour[j + 1]] - ahead[j] + ahead[i])
            k = int(np.argmin(gain))
            if gain[k] < best[0]:
                best = (gain[k], np.r_[tour[:i[k]], tour[i[k]:j[k] + 1][::-1], tour[j[k] + 1:]])
        for size in (1, 2, 3):
            for s in range(1, n - size):
                part = tour[s:s + size]
                rest = np.r_[tour[:s], tour[s + size:]]
                off = c[tour[s - 1], part[0]] + c[part[-1], tour[s + size]] - c[tour[s - 1], tour[s + size]]
                put = c[rest[:-1], part[0]] + c[part[-1], rest[1:]] - c[rest[:-1], rest[1:]] - off
                k = int(np.argmin(put))
                if put[k] < best[0]:
                    best = (put[k], np.r_[rest[:k + 1], part, rest[k + 1:]])
        if best[1] is None:
            return tour.tolist()
        tour = best[1]


def _length(tour, c):
    return float(c[tour[:-1], tour[1:]].sum())


def best_order(c, end="free"):
    """Durakların en iyi sırası. end: free (son serbest), last (son durak sabit), return (başa dön)."""
    n = len(c)
    if n < 3:
        return list(range(n)) + ([0] if end == "return" else [])
    if end == "last":
        full = c
    else:
        full = np.zeros((n + 1, n + 1))
        full[:n, :n] = c
        if end == "return":
            full[:n, n] = c[:, 0]
    m = len(full)
    if m <= 12:
        tour = _exact(full)
    else:
        left, tour = set(range(1, m - 1)), [0]
        while left:
            tour.append(min(left, key=lambda j: full[tour[-1], j]))
            left.remove(tour[-1])
        tour = _improve([*tour, m - 1], full)
        rng = np.random.default_rng(0)
        for _ in range(60 if m <= 60 else 15 if m <= 150 else 3):
            p = np.sort(rng.choice(np.arange(1, m - 1), 3, replace=False))
            kick = [*tour[:p[0]], *tour[p[1]:p[2]], *tour[p[0]:p[1]], *tour[p[2]:]]
            kick = _improve(kick, full)
            if _length(kick, full) < _length(tour, full) - 1e-9:
                tour = kick
    if end == "last":
        return tour
    return [*tour[:-1], 0] if end == "return" else tour[:-1]


# --- çözümler ----------------------------------------------------------------
def _legs(net, g, nodes, order):
    out = []
    for i, j in zip(order[:-1], order[1:]):
        path = np.array([], int) if nodes[i] == nodes[j] else g.paths(nodes[i], [nodes[j]])[0]
        out.append(path)
    return out


def _turn(before, after):
    a, b = before[-1] - before[-2], after[1] - after[0]
    angle = np.degrees(np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b))
    if abs(angle) < 25:
        return "Düz devam et"
    if abs(angle) > 165:
        return "Geri dön"
    side = "sola" if angle > 0 else "sağa"
    return f"Hafif {side} dön" if abs(angle) < 55 else f"Sert {side} dön" if abs(angle) > 125 else f"{side.capitalize()} dön"


def _directions(net, g, path, target):
    """Aynı adlı ardışık yolları tek adımda toplar."""
    rows, shapes, last = [], [], None
    k = np.where(path < 0, ~path, path)
    names = net.names[g.edge[k]] if net.names is not None else np.full(len(path), "", object)
    cuts = np.flatnonzero(np.r_[True, names[1:] != names[:-1]]) if len(path) else []
    for s, e in zip(cuts, [*cuts[1:], len(path)]):
        line = g.line(path[s:e])
        c = shapely.get_coordinates(line)
        what = "Yola çık" if last is None else _turn(last, c)
        metres, minutes = g.sums(path[s:e])
        rows.append((f"{what}: {names[s] or 'adsız yol'}", metres, minutes))
        shapes.append(line)
        last = c
    return rows, shapes


def route(net, stops, names, mode="given", snap=500.0):
    """Rota ayakları, sıralı duraklar ve yol tarifi (üç tablo)."""
    pts = points_of(stops, net.work)
    if len(pts) < 2:
        raise PaftaError("Rota için en az iki durak gerekir.")
    if len(pts) > 400:
        raise PaftaError("Bir rotada en fazla 400 durak olabilir.")
    g, (nodes,) = net.graph(pts, snap=snap)
    _need(nodes, names, "Bu duraklar", snap)
    order = list(range(len(pts)))
    if mode == "given_return":
        order.append(0)
    elif mode != "given":
        c = g.table(nodes, nodes)
        lost = [names[i] for i in range(len(pts)) if np.isinf(np.delete(c[0], i)).any() and np.isinf(c[0, i])]
        if lost:
            raise PaftaError(f"Bu duraklara ilk duraktan ulaşılamıyor: {', '.join(lost[:10])}")
        big = 1e6 * (c[np.isfinite(c)].max() + 1)
        order = best_order(np.where(np.isinf(c), big, c), mode)
    legs = _legs(net, g, nodes, order)
    rows, shapes, steps, step_shapes, visits = [], [], [], [], [(names[order[0]], 0.0, 0.0)]
    far = late = 0.0
    for n, (i, j, path) in enumerate(zip(order[:-1], order[1:], legs), 1):
        if path is None:
            raise PaftaError(f"“{names[i]}” ile “{names[j]}” arasında yol yok. Ağ kopuk ya da tek yön buna izin vermiyor; "
                             "“Ağı denetle” aracı kopuk yolları gösterir.")
        metres, minutes = g.sums(path)
        far, late = far + metres, late + minutes
        p = shapely.get_coordinates(net.geom[0])[0] if not len(path) else None
        rows.append((n, names[i], names[j], metres, minutes, far, late))
        shapes.append(g.line(path, shapely.get_coordinates(pts[i])[0] if p is not None else None))
        r, s = _directions(net, g, path, names[j])
        for (text, m, t), line in zip(r, s):
            steps.append((len(steps) + 1, n, text, m, t))
            step_shapes.append(line)
        steps.append((len(steps) + 1, n, f"Varış: {names[j]}", 0.0, 0.0))
        c = shapely.get_coordinates(shapes[-1])[-1]
        step_shapes.append(shapely.LineString([c, c]))
        visits.append((names[j], far, late))
    legs = _frame(net, pd.DataFrame(rows, columns=["sıra", "başlangıç", "bitiş", "mesafe_m", "süre_dk", "toplam_m", "toplam_dk"]), shapes)
    table = pd.DataFrame(visits, columns=["durak", "varış_m", "varış_dk"])
    table.insert(0, "sıra", np.arange(1, len(table) + 1))
    halts = _frame(net, table, [pts[i] for i in order])
    guide = _frame(net, pd.DataFrame(steps, columns=["sıra", "ayak", "tarif", "mesafe_m", "süre_dk"]), step_shapes)
    return legs, halts, guide


def breaks_of(text):
    try:
        out = sorted({core.to_float(p) for p in re.split(r"[;\s]+|,(?=\s)", str(text).strip()) if p})
    except ValueError:
        raise PaftaError(f"Sınırlar sayı olmalı ve noktalı virgülle ayrılmalı. Örnek: 5; 10; 15. Yazılan: {text}") from None
    if not out or out[0] <= 0:
        raise PaftaError("En az bir pozitif sınır yaz. Örnek: 5; 10; 15")
    return out


def _reached(g, d, limit, reverse):
    """Sınır içinde kalan yol parçaları (alt parça, başlangıç, bitiş)."""
    span = g.b - g.a
    out_of_u, out_of_v = (g.r, g.f) if reverse else (g.f, g.r)
    with np.errstate(invalid="ignore"):
        p = np.clip((limit - d[g.u]) / out_of_u, 0, 1)      # u ucundan ilerleme oranı
        q = np.clip((limit - d[g.v]) / out_of_v, 0, 1)
    p, q = np.where(np.isfinite(out_of_u) & (d[g.u] <= limit), p, 0), np.where(np.isfinite(out_of_v) & (d[g.v] <= limit), q, 0)
    full = p + q >= 1 - 1e-12
    k = np.flatnonzero(full)
    parts = [(k, g.a[k], g.b[k])]
    k = np.flatnonzero(~full & (p > 0))
    parts.append((k, g.a[k], g.a[k] + p[k] * span[k]))
    k = np.flatnonzero(~full & (q > 0))
    parts.append((k, g.b[k] - q[k] * span[k], g.b[k]))
    k, a, b = (np.concatenate(x) for x in zip(*parts))
    e = g.edge[k]
    geom = g.net.geom[e].copy()
    for i in np.flatnonzero((a > 0) | (b < shapely.length(geom) - 1e-9)):
        geom[i] = substring(geom[i], a[i], b[i])
    line = shapely.get_type_id(geom) == 1
    return geom[line]


def _around(roads, width):
    """Yolların çevresindeki alan. Komşu yollar parça parça, aynı anda birleştirilir."""
    order = np.argsort(shapely.get_coordinates(shapely.centroid(roads))[:, 0], kind="stable")
    parts = np.array_split(shapely.buffer(roads[order], width, quad_segs=4), min(os.cpu_count() or 1, len(roads) // 500 + 1))
    if len(parts) == 1:
        return shapely.union_all(parts[0])
    with ThreadPoolExecutor(len(parts)) as pool:
        return shapely.union_all(list(pool.map(shapely.union_all, parts)))


def service_area(net, places, names, breaks, snap=500.0, width=50.0, reverse=False, rings=True, merge=False, holes=True):
    """Hizmet alanları (alan) ve ulaşılan yollar (çizgi)."""
    if width <= 0:
        raise PaftaError("Yol çevresi genişliği sıfırdan büyük olmalı.")
    pts = points_of(places, net.work)
    g, (nodes,) = net.graph(pts, snap=snap)
    _need(nodes, names, "Bu tesisler", snap)
    groups = [("Tümü", nodes)] if merge else [(n, nodes[[i]]) for i, n in enumerate(names)]
    areas, lines = [], []
    unit = UNITS[net.cost]
    for name, src in groups:
        d = dijkstra(g.matrix(reverse), indices=src, limit=breaks[-1], min_only=True)
        inner, low = None, 0.0
        for top in breaks:
            roads = _reached(g, d, top, reverse)
            if not len(roads):
                roads = np.array([shapely.LineString([p, p]) for p in shapely.get_coordinates(pts)[:1]], object)
            fresh = roads
            if inner is not None:       # iç halkanın bütünüyle örttüğü yolları yeniden birleştirmeye gerek yok
                safe = inner.buffer(-1.01 * width)
                shapely.prepare(safe)
                fresh = roads[~shapely.covers(safe, roads)]
            area = _around(fresh, width) if len(fresh) else inner
            if inner is not None:
                area = area.union(inner)
            if holes:       # yol ağının içinde kalan boşluklar da hizmet alanıdır
                area = shapely.union_all([shapely.Polygon(p.exterior) for p in shapely.get_parts(area)])
            shown = area.difference(inner) if rings and inner is not None else area
            areas.append((name, low if rings else 0.0, top, f"{(low if rings else 0):g} - {top:g} {unit}", shown))
            lines.append((name, top, float(shapely.length(roads).sum()), shapely.multilinestrings(list(roads))))
            inner, low = area, top
    areas = [a for a in areas if not a[-1].is_empty]
    a = _frame(net, pd.DataFrame([x[:-1] for x in areas], columns=["tesis", "alt_sınır", "üst_sınır", "aralık"]), [x[-1] for x in areas])
    b = _frame(net, pd.DataFrame([x[:-1] for x in lines], columns=["tesis", "üst_sınır", "yol_m"]), [x[-1] for x in lines])
    return a, b


def closest(net, events, event_names, places, place_names, count=1, limit=0.0, snap=500.0, from_place=True):
    """Her olay için en yakın tesisler ve rotaları."""
    count = int(count)
    if count < 1:
        raise PaftaError("Tesis sayısı en az 1 olmalı.")
    p, q = points_of(events, net.work), points_of(places, net.work)
    g, (a, b) = net.graph(p, q, snap=snap)
    _need(b, place_names, "Bu tesisler", snap)
    c = g.table(a, b, limit if limit > 0 else np.inf, reverse=from_place)
    pairs = [(i, int(j), rank) for i in range(len(p)) for rank, j in enumerate(np.argsort(c[i], kind="stable")[:count], 1)
             if np.isfinite(c[i, j])]
    if not pairs:
        raise PaftaError("Hiçbir olaya sınır içinde ulaşılamadı.")
    # Yollar, sayısı az olan taraftan aranır: bir arama o noktanın bütün eşlerini verir.
    side = 1 if len({j for _, j, _ in pairs}) < len({i for i, _, _ in pairs}) else 0
    groups, paths = {}, {}
    for i, j, _ in pairs:
        groups.setdefault((i, j)[side], []).append((i, j))
    for one, some in groups.items():
        top = max(c[i, j] for i, j in some) * (1 + 1e-9) + 1e-6
        if side:
            found = g.paths(b[one], [a[i] for i, _ in some], not from_place, top)
        else:
            found = g.paths(a[one], [b[j] for _, j in some], from_place, top)
        paths.update(zip(some, found))
    rows, shapes = [], []
    for i, j, rank in pairs:
        path = paths[i, j]
        metres, minutes = g.sums(path) if len(path) else (0.0, 0.0)
        rows.append((event_names[i], place_names[j], rank, metres, minutes))
        shapes.append(g.line(path, shapely.get_coordinates(p[i])[0]))
    out = _frame(net, pd.DataFrame(rows, columns=["olay", "tesis", "yakınlık", "mesafe_m", "süre_dk"]), shapes)
    return out, [event_names[i] for i in range(len(p)) if not np.isfinite(c[i]).any()]


def matrix(net, origins, onames, targets=None, tnames=None, limit=0.0, snap=500.0):
    """Kaynak-hedef maliyetleri; harita için düz çizgilerle."""
    p = points_of(origins, net.work)
    q = p if targets is None else points_of(targets, net.work)
    g, (a, b) = net.graph(p, q, snap=snap)
    c = g.table(a, b, limit if limit > 0 else np.inf)
    ok = np.isfinite(c)
    if targets is None:
        np.fill_diagonal(ok, False)
        tnames = onames
    i, j = np.nonzero(ok)
    if len(i) > 1_000_000:
        raise PaftaError("Sonuç bir milyon satırı aşıyor. Bir üst sınır ver ya da nokta sayısını azalt.")
    if not len(i):
        raise PaftaError("Hiçbir kaynaktan hedefe ulaşılamadı.")
    lines = shapely.linestrings(np.stack([shapely.get_coordinates(p)[i], shapely.get_coordinates(q)[j]], 1))
    col = "süre_dk" if net.cost == "time" else "mesafe_m"
    return _frame(net, pd.DataFrame({"kaynak": np.array(onames, object)[i], "hedef": np.array(tnames, object)[j], col: c[i, j]}), lines)


def inspect(net):
    """Kopuk parçalar ve çıkmaz uçlar."""
    part, size = net.components()
    roads = _frame(net, pd.DataFrame({"parça": part + 1, "parça_m": size[part], "ana_ağ": np.where(part == 0, "evet", "hayır"),
                                      "mesafe_m": net.metres, "süre_dk": net.minutes}), net.geom)
    degree = np.bincount(np.concatenate([net.u, net.v]), minlength=net.n)
    ends = np.flatnonzero(degree == 1)
    out = [roads]
    if len(ends):       # başka bir yola çok yakın çıkmaz uç, çoğu zaman çizim hatasıdır
        pts = shapely.points(net.xy[ends])
        tree = shapely.STRtree(net.geom)
        i, e = tree.query(pts, predicate="dwithin", distance=2.0)
        other = (net.u[e] != ends[i]) & (net.v[e] != ends[i])
        near = np.zeros(len(ends), bool)
        near[i[other]] = True
        out.append(_frame(net, pd.DataFrame({"durum": np.where(near, "başka yola 2 m'den yakın ama bağlı değil", "çıkmaz uç")}), pts))
    return out


# --- tesis seçimi --------------------------------------------------------------
GOALS = {"Toplam erişimi en aza indir": "median", "En çok talebi kapsa (sınır gerekir)": "cover",
         "Her yeri en az tesisle kapsa (sınır gerekir)": "minimum", "Uzaklıkla azalan talebi en çoğa çıkar (sınır gerekir)": "attend"}


def _swap(cost, w, count, fixed):
    """Teitz-Bart değişim yöntemi: talep × aday maliyetlerinde en iyi `count` aday. Birkaç başlangıçla çalışır."""
    n = cost.shape[1]
    must = list(np.flatnonzero(fixed))
    rng = np.random.default_rng(0)
    best = (np.inf, None)
    for start in range(4):
        chosen = list(must)
        near = cost[:, chosen].min(1) if chosen else np.full(len(cost), cost.max() + 1)
        while len(chosen) < count:
            total = (w[:, None] * np.minimum(cost, near[:, None])).sum(0)
            total[chosen] = np.inf
            j = int(np.argmin(total)) if start == 0 else int(rng.choice(np.setdiff1d(np.arange(n), chosen)))
            chosen.append(j)
            near = np.minimum(near, cost[:, j])
        while True:
            own = cost[:, chosen]
            rank = np.argsort(own, 1, kind="stable")
            row = np.arange(len(cost))
            d1 = own[row, rank[:, 0]]
            d2 = own[row, rank[:, 1]] if len(chosen) > 1 else np.full(len(cost), np.inf)
            gain = w[:, None] * np.minimum(cost - d1[:, None], 0)
            loss = w[:, None] * (np.minimum(cost, d2[:, None]) - d1[:, None]) - gain
            delta = np.full((len(chosen), n), np.inf)
            base = gain.sum(0)
            for r in range(len(chosen)):
                if chosen[r] not in must:
                    delta[r] = base + loss[rank[:, 0] == r].sum(0)
            delta[:, chosen] = np.inf
            r, j = np.unravel_index(np.argmin(delta), delta.shape)
            if not delta[r, j] < -1e-9 * max(1.0, abs(float((w * d1).sum()))):
                break
            chosen[r] = int(j)
        total = float((w * cost[:, chosen].min(1)).sum())
        if total < best[0] - 1e-12:
            best = (total, sorted(chosen))
    return best[1]


def _cover(near, w, fixed, count=None):
    """Kapsama sorunlarını tam sayılı programla çözer. count yoksa en az tesisle kapsar."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import eye, hstack, vstack
    d, n = near.shape
    a = csr_matrix(near.astype(float))
    low = np.r_[fixed.astype(float), np.zeros(0 if count is None else d)]
    if count is None:
        res = milp(np.ones(n), constraints=LinearConstraint(a, 1, np.inf), integrality=np.ones(n), bounds=Bounds(low, 1),
                   options={"time_limit": 60})
    else:
        lim = csr_matrix(np.r_[np.ones(n), np.zeros(d)])
        res = milp(np.r_[np.zeros(n), -w], integrality=np.r_[np.ones(n), np.zeros(d)], bounds=Bounds(low, 1),
                   constraints=LinearConstraint(vstack([hstack([a, -eye(d)]), lim]).tocsr(), np.r_[np.zeros(d), 0], np.r_[np.full(d, np.inf), count]),
                   options={"time_limit": 60})
    return None if res.x is None else sorted(np.flatnonzero(res.x[:n] > 0.5).tolist())


def choose_sites(cost, w, goal, count, limit=0.0, fixed=None):
    """Seçilen aday sıraları ve her talebin atandığı aday (-1: hizmet alamıyor)."""
    d, n = cost.shape
    fixed = np.zeros(n, bool) if fixed is None else fixed
    count = int(count)
    if goal != "median" and limit <= 0:
        raise PaftaError("Bu amaç için bir üst sınır (süre ya da mesafe) yaz.")
    if goal != "minimum" and not max(1, fixed.sum()) <= count <= n:
        raise PaftaError(f"Tesis sayısı {max(1, int(fixed.sum()))} ile {n} arasında olmalı.")
    if limit > 0:
        cost = np.where(cost <= limit, cost, np.inf)
    near = np.isfinite(cost)
    if not near.any():
        raise PaftaError("Hiçbir talep noktasına adaylardan ulaşılamıyor.")
    if goal == "minimum":
        able = near.any(1)
        chosen = _cover(near[able], w[able], fixed)
        if chosen is None:
            raise PaftaError("Çözüm bir dakikada bulunamadı. Aday sayısını azalt.")
    else:
        # Ulaşılamayan talep her ulaşılandan ağırdır; böylece önce kapsama artar.
        far = 10 * float(cost[near].max()) + 1
        c = {"median": lambda: np.where(near, cost, far), "cover": lambda: np.where(near, 0.0, 1.0),
             "attend": lambda: np.where(near, np.where(near, cost, 0) / limit, 1.0)}[goal]()
        chosen = _swap(c, w, count, fixed)
        if goal == "cover":
            better = _cover(near, w, fixed, count)
            if better and (w * near[:, better].any(1)).sum() > (w * near[:, chosen].any(1)).sum():
                chosen = better
    own = cost[:, chosen]
    who = np.array(chosen)[np.argmin(own, 1)]
    return chosen, np.where(np.isfinite(own.min(1)), who, -1)


def weights_of(gdf, field):
    if not field:
        return np.ones(len(gdf))
    w = pd.to_numeric(gdf[field], errors="coerce").fillna(0).to_numpy("float64")
    if (w < 0).any() or not w.sum() > 0:
        raise PaftaError(f"“{field}” alanındaki değerler negatif olamaz ve toplamı sıfırdan büyük olmalı.")
    return w


def allocate(net, demand, dnames, weight, sites, snames, goal, count, limit=0.0, snap=500.0, fixed=None, from_place=True):
    """Seçilen tesisler ve talep-tesis bağlantıları."""
    p, q = points_of(demand, net.work), points_of(sites, net.work)
    w = weights_of(demand, weight)
    g, (a, b) = net.graph(p, q, snap=snap)
    c = g.table(b, a, limit if limit > 0 else np.inf, reverse=not from_place).T
    must = np.zeros(len(q), bool)
    if fixed:
        must = sites[fixed].astype("string").str.strip().str.lower().isin(["1", "1.0", "true", "evet", "yes", "e"]).fillna(False).to_numpy(bool)
    chosen, who = choose_sites(c, w, goal, count, limit, must)
    col = "süre_dk" if net.cost == "time" else "mesafe_m"
    rows = []
    for j in chosen:
        mine = who == j
        rows.append((snames[j], int(mine.sum()), float(w[mine].sum()), 100 * float(w[mine].sum() / w.sum()),
                     float((w[mine] * c[mine, j]).sum() / w[mine].sum()) if w[mine].sum() else 0.0))
    places = _frame(net, pd.DataFrame(rows, columns=["tesis", "nokta_sayısı", "talep", "talep_yüzde", f"ortalama_{col}"]), q[chosen])
    i = np.flatnonzero(who >= 0)
    lines = shapely.linestrings(np.stack([shapely.get_coordinates(q)[who[i]], shapely.get_coordinates(p)[i]], 1))
    links = _frame(net, pd.DataFrame({"tesis": np.array(snames, object)[who[i]], "talep_noktası": np.array(dnames, object)[i],
                                      "talep": w[i], col: c[i, who[i]]}), lines)
    out = [places, links]
    lost = np.flatnonzero(who < 0)
    if len(lost):
        out.append(_frame(net, pd.DataFrame({"talep_noktası": np.array(dnames, object)[lost], "talep": w[lost]}), p[lost]))
    return out


# --- araç rotaları -----------------------------------------------------------------
def plan_vehicles(c, load, capacity, longest=0.0, service=0.0):
    """Clarke-Wright birleştirme ve turlar arası taşıma. c[0]: depo. Turlar depo olmadan döner."""
    n = len(c)
    longest = longest if longest > 0 else np.inf

    def cost(r):
        t = [0, *r, 0]
        return _length(t, c) + service * len(r)

    def ordered(r):
        if len(r) < 2:
            return list(r)
        k = [0, *r]
        return [k[i] for i in best_order(c[np.ix_(k, k)], "return")[1:-1]]
    bad = [i for i in range(1, n) if load[i] > capacity or cost([i]) > longest]
    if bad:
        return None, bad
    routes = {i: [i] for i in range(1, n)}
    home = {i: i for i in range(1, n)}
    i, j = np.nonzero(~np.eye(n - 1, dtype=bool)) if n > 2 else (np.zeros(0, int),) * 2
    i, j = i + 1, j + 1
    save = c[i, 0] + c[0, j] - c[i, j]
    for k in np.argsort(-save, kind="stable"):
        if save[k] <= 0:
            break
        a, b = home[i[k]], home[j[k]]
        if a == b or routes[a][-1] != i[k] or routes[b][0] != j[k]:
            continue
        both = routes[a] + routes[b]
        if load[both].sum() <= capacity and cost(both) <= longest:
            routes[a] = both
            for x in routes.pop(b):
                home[x] = a
    routes = [ordered(r) for r in routes.values()]
    for _ in range(200):        # bir durağı başka tura taşımak toplamı azaltıyorsa taşı
        best = (-1e-9, None)
        for x, r in enumerate(routes):
            for k, s in enumerate(r):
                rest = r[:k] + r[k + 1:]
                off = cost(rest) - cost(r) if rest else -cost(r)
                for y, o in enumerate(routes):
                    if x == y or load[o].sum() + load[s] > capacity:
                        continue
                    t = np.array([0, *o, 0])
                    put = c[t[:-1], s] + c[s, t[1:]] - c[t[:-1], t[1:]]
                    m = int(np.argmin(put))
                    if off + put[m] + service < best[0] and cost(o) + put[m] + service <= longest:
                        best = (off + put[m] + service, (x, rest, y, [*o[:m], s, *o[m:]]))
        if best[1] is None:
            break
        x, rest, y, more = best[1]
        routes[x], routes[y] = rest, ordered(more)
        routes = [r for r in routes if r]
    return routes, []


def vehicles(net, depot, orders, names, load=None, capacity=0.0, count=0, longest=0.0, service=0.0, snap=500.0):
    """Tek depodan çıkan araçların rotaları ve durak sıraları."""
    start, p = points_of(depot, net.work)[:1], points_of(orders, net.work)
    if len(p) > 400:
        raise PaftaError("Bir planda en fazla 400 sipariş olabilir.")
    if service and net.cost != "time":
        raise PaftaError("Durak süresi yalnızca “Süre” ölçütüyle kullanılır.")
    g, (a, b) = net.graph(start, p, snap=snap)
    names = ["Depo", *names]
    nodes = np.r_[a, b]
    _need(nodes, names, "Bu noktalar", snap)
    c = g.table(nodes, nodes)
    lost = [names[i] for i in range(1, len(nodes)) if np.isinf(c[0, i]) or np.isinf(c[i, 0])]
    if lost:
        raise PaftaError(f"Depodan bu siparişlere gidilip dönülemiyor: {', '.join(lost[:10])}")
    w = np.r_[0.0, weights_of(orders, load)]
    routes, bad = plan_vehicles(c, w, capacity if capacity > 0 else np.inf, longest, service)
    if bad:
        raise PaftaError(f"Tek başına bile kapasiteyi ya da tur sınırını aşan siparişler: {', '.join(names[i] for i in bad[:10])}")
    count = int(count)
    if 0 < count < len(routes):
        raise PaftaError(f"{count} araç yetmiyor; bu koşullarla {len(routes)} araç gerekiyor. "
                         "Araç sayısını, kapasiteyi ya da tur sınırını büyüt.")
    pts = np.concatenate([start, p])
    rows, shapes, visits = [], [], []
    for car, r in enumerate(routes, 1):
        metres = minutes = 0.0
        tour, line = [0, *r, 0], []
        for k, path in enumerate(_legs(net, g, nodes, tour)):
            m, t = g.sums(path) if len(path) else (0.0, 0.0)
            metres, minutes = metres + m, minutes + t
            line += [g.line(path)] if len(path) else []
            if k < len(r):
                visits.append((car, k + 1, names[r[k]], float(w[r[k]]), metres, minutes, pts[r[k]]))
                minutes += service
        rows.append((car, len(r), float(w[r].sum()), metres, minutes))
        shapes.append(shapely.multilinestrings(line) if line else shapely.LineString([shapely.get_coordinates(start)[0]] * 2))
    a = _frame(net, pd.DataFrame(rows, columns=["araç", "durak_sayısı", "yük", "mesafe_m", "süre_dk"]), shapes)
    b = _frame(net, pd.DataFrame([v[:-1] for v in visits], columns=["araç", "sıra", "sipariş", "yük", "varış_m", "varış_dk"]),
               [v[-1] for v in visits])
    return a, b
