"""Topoğrafik üretim: Türkiye pafta bölümlemesi, grid ve coğrafi ağ, genelleştirme.

Bölümleme: 1:100.000 paftalar 30' x 30'. Harfler 44° kuzeyden güneye A'dan, sayılar 24° doğudan doğuya 12'den başlar.
"""
import re

import geopandas as gpd
import numpy as np
import shapely
from pyproj import CRS, Transformer
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .core import PaftaError
from .network import work_crs

SCALES = (100_000, 50_000, 25_000, 10_000, 5_000, 2_000, 1_000)
QUARTER = {"a": (0, 0), "b": (1, 0), "c": (1, 1), "d": (0, 1)}        # sol üstten saat yönünde
LETTERS = "ABCDEFGHIJKLMNOPR"
DATUMS = {"TUREF / ITRF96": 5252, "ED50": 4230}
BASE = {5252: 5253, 4230: 2319}         # 3 derecelik TM dilimleri: 27, 30, ... 45
MAX_SHEETS = 50_000


def _zone(datum, lon):
    k = int(np.clip(round((lon - 27) / 3), 0, 6))
    return BASE[datum] + k


def _split(quad, i, j, n):
    """Köşeleri (sol üst, sağ üst, sağ alt, sol alt) verilen dörtgenin n x n bölümünden biri."""
    q = np.asarray(quad, float)

    def at(u, v):
        return (q[0] * (1 - u) + q[1] * u) * (1 - v) + (q[3] * (1 - u) + q[2] * u) * v
    return np.array([at((i + di) / n, (j + dj) / n) for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1))])


def parse(name):
    """'I29-a-01-b-3-c' ya da 'I29a1' -> (ölçek, parçalar)."""
    text = re.sub(r"[\s\-_.]", "", str(name)).upper().replace("İ", "I")
    m = re.fullmatch(r"([A-PR])(\d{2})(?:([ABCD])(?:([1-4])|(\d{2})(?:([ABCD])(?:([1-4])([ABCD])?)?)?)?)?", text)
    if not m or m[5] and not 1 <= int(m[5]) <= 25:
        raise PaftaError(f"Pafta adı anlaşılmadı: {name}. Örnek: I29, I29-a, I29-a1, I29-a-01, I29-a-01-b, I29-a-01-b-3-c")
    parts = [None if p is None else p.lower() if p.isalpha() and k > 1 else p for k, p in enumerate(m.groups(), 1)]
    scale = 25_000 if m[4] else SCALES[{0: 0, 1: 1, 2: 3, 3: 4, 4: 5, 5: 6}[sum(p is not None for p in (m[3], m[5], m[6], m[7], m[8]))]]
    return scale, parts


def _quad(parts, datum):
    """Paftanın köşeleri ve bulunduğu sistem (EPSG)."""
    letter, number, half, small, ten, five, two, one = parts
    west, north = 24 + (int(number) - 12) * .5, 44 - LETTERS.index(letter) * .5
    q = np.array([(west, north), (west + .5, north), (west + .5, north - .5), (west, north - .5)])
    if half:
        q = _split(q, *QUARTER[half], 2)
    if small:
        return _split(q, *QUARTER["abcd"[int(small) - 1]], 2), datum
    if ten:
        j, i = divmod(int(ten) - 1, 5)
        q = _split(q, i, j, 5)
    if five:
        q = _split(q, *QUARTER[five], 2)
    if not two:
        return q, datum
    epsg = _zone(datum, q[:, 0].mean())         # 1:2.000 ve büyüğü dik koordinatta bölünür
    q = np.column_stack(Transformer.from_crs(datum, epsg, always_xy=True).transform(*q.T))
    q = _split(q, *QUARTER["abcd"[int(two) - 1]], 2)
    if one:
        q = _split(q, *QUARTER[one], 2)
    return q, epsg


def label(parts):
    head = parts[0] + parts[1]
    if parts[3]:
        return f"{head}-{parts[2]}{parts[3]}"
    return "-".join([head, *(p for p in parts[2:] if p)])


def sheet(name, datum=5252):
    scale, parts = parse(name)
    return frame([(label(parts), scale, *_quad(parts, datum))], datum)


def frame(rows, datum):
    geo = []
    for *_, q, epsg in rows:
        ring = shapely.segmentize(shapely.polygons(q), np.ptp(q[:, 0]) / 8)
        if epsg != datum:
            c = shapely.get_coordinates(ring)
            ring = shapely.polygons(np.column_stack(Transformer.from_crs(epsg, datum, always_xy=True).transform(*c.T)))
        geo.append(ring)
    return gpd.GeoDataFrame({"pafta": [r[0] for r in rows], "ölçek": [r[1] for r in rows]}, geometry=geo, crs=datum)


def index(area, scale, datum=5252, only=None):
    """Alana değen paftalar. area: herhangi bir sistemdeki katman verisi."""
    if scale not in SCALES:
        raise PaftaError("Desteklenen ölçekler: " + ", ".join(f"1:{s:,}".replace(",", ".") for s in SCALES))
    geo = area.geometry.dropna()
    geo = geo[~geo.is_empty].to_crs(datum)
    if not len(geo):
        raise PaftaError("Katmanda geometrisi olan nesne yok.")
    x0, y0, x1, y1 = geo.total_bounds
    if x0 < 24 or x1 > 46 or y0 < 35.5 or y1 > 44:
        raise PaftaError("Türkiye pafta bölümlemesi 24-46° doğu ve 35,5-44° kuzey arasında tanımlıdır.")
    count = np.ceil((x1 - x0) / .5 + 1) * np.ceil((y1 - y0) / .5 + 1)
    tree = shapely.STRtree(geo.to_numpy())
    rows = []

    def keep(parts):
        q, epsg = _quad(parts, datum)
        test = q if epsg == datum else np.column_stack(Transformer.from_crs(epsg, datum, always_xy=True).transform(*q.T))
        return (q, epsg) if len(tree.query(shapely.polygons(test), predicate="intersects")) else None

    def walk(parts, level):
        found = keep(parts)
        if not found:
            return
        if len(rows) >= MAX_SHEETS:
            raise PaftaError(f"{MAX_SHEETS:,} paftadan çok çıkıyor. Daha küçük bir alan ya da ölçek seç.".replace(",", "."))
        now = {0: 100_000, 1: 50_000, 2: 10_000, 3: 5_000, 4: 2_000, 5: 1_000}[level]
        if now == scale:
            rows.append((label(parts), scale, *found))
            return
        if scale == 25_000 and level == 1:
            for k in "1234":
                sub = [*parts[:3], k, None, None, None, None]
                f = keep(sub)
                if f:
                    rows.append((label(sub), scale, *f))
            return
        slot, values = {0: (2, "abcd"), 1: (4, [f"{i:02d}" for i in range(1, 26)]), 2: (5, "abcd"), 3: (6, "1234"), 4: (7, "abcd")}[level]
        for v in values:
            walk([*parts[:slot], v, *parts[slot + 1:]], level + 1)
    if count > 2000:
        raise PaftaError("Alan çok geniş.")
    for col in range(int(np.floor((x0 - 24) * 2)), int(np.floor((x1 - 24) * 2)) + 1):
        for row in range(int(np.floor((44 - y1) * 2)), int(np.floor((44 - y0) * 2)) + 1):
            if 0 <= row < len(LETTERS):
                walk([LETTERS[row], f"{col + 12:02d}", None, None, None, None, None, None], 0)
    if not rows:
        raise PaftaError("Alana değen pafta bulunamadı.")
    return frame(rows, datum)


def grid(area, step, crs, degrees=False):
    """Kilometre gridi (crs biriminde) ya da coğrafi ağ (derece). Çizgiler ve etiketleri."""
    if step <= 0:
        raise PaftaError("Aralık sıfırdan büyük olmalı.")
    system = CRS(crs)
    if degrees:
        system = system.geodetic_crs or CRS(4326)
        system = CRS(system.to_2d())
    elif system.is_geographic:
        raise PaftaError("Kilometre gridi için haritanın metre birimli bir koordinat sistemi olmalı.")
    b = area.geometry.to_crs(system).total_bounds
    if not np.isfinite(b).all():
        raise PaftaError("Katmanda geometrisi olan nesne yok.")
    lo, hi = np.floor(b[:2] / step + 1e-9), np.ceil(b[2:] / step - 1e-9)
    hi = np.maximum(hi, lo + 1)
    if (hi - lo).max() > 5000:
        raise PaftaError("Aralık bu alan için çok küçük.")
    rows, geo = [], []
    (x0, y0), (x1, y1) = lo * step, hi * step
    for axis, k0, k1 in ((0, lo[0], hi[0]), (1, lo[1], hi[1])):
        for k in range(int(k0), int(k1) + 1):
            v = k * step
            line = shapely.linestrings([(v, y0), (v, y1)] if axis == 0 else [(x0, v), (x1, v)])
            rows.append(("Boylam" if degrees else "Sağa", v, dms(v, "D" if v >= 0 else "B")) if axis == 0 else ("Enlem" if degrees else "Yukarı", v, dms(v, "K" if v >= 0 else "G")))
            if not degrees:
                rows[-1] = (*rows[-1][:2], f"{v:.0f}")
            geo.append(shapely.segmentize(line, max(x1 - x0, y1 - y0) / 64))
    return gpd.GeoDataFrame(rows, columns=["yön", "değer", "etiket"], geometry=geo, crs=system)


def dms(v, side=""):
    s = round(abs(v) * 3600, 2)
    d, m = int(s // 3600), int(s % 3600 // 60)
    s = s - d * 3600 - m * 60
    return f"{d}°" + (f"{m:02d}'" if m or s else "") + (f"{s:04.1f}\"".replace(".0\"", "\"") if s else "") + side


# --- genelleştirme
def coverage(gdf, tolerance):
    """Ortak sınırları bozmadan sadeleştirir; komşu alanlar arasında boşluk açılmaz."""
    if tolerance <= 0:
        raise PaftaError("Tolerans sıfırdan büyük olmalı.")
    work = work_crs(gdf)
    geo = shapely.force_2d(gdf.geometry.to_crs(work).to_numpy())
    good = np.array([g is not None and not g.is_empty for g in geo], bool)
    if not np.isin(shapely.get_type_id(geo[good]), (3, 6)).all():
        raise PaftaError("Ortak sınırlı sadeleştirme alan katmanı ister.")
    if not shapely.coverage_is_valid(geo[good]):
        raise PaftaError("Alanlar örtüşüyor ya da sınırları tam oturmuyor. Önce Topoloji denetimi ile düzelt.")
    geo[good] = shapely.coverage_simplify(geo[good], tolerance)
    return gdf.set_geometry(gpd.GeoSeries(geo, index=gdf.index, crs=work)).to_crs(gdf.crs)


def _chaikin(c, times, closed):
    for _ in range(times):
        if closed:
            a, b = c[:-1], c[1:]
            c = np.empty((2 * len(a) + 1, 2))
            c[0:-1:2], c[1:-1:2] = a * .75 + b * .25, a * .25 + b * .75
            c[-1] = c[0]
        else:
            a, b = c[:-1], c[1:]
            mid = np.empty((2 * len(a), 2))
            mid[0::2], mid[1::2] = a * .75 + b * .25, a * .25 + b * .75
            c = np.vstack([c[:1], mid[1:-1], c[-1:]])
    return c


def smooth(gdf, times=2):
    """Köşeleri yuvarlar (Chaikin). Çizgilerin uçları yerinde kalır."""
    times = int(times)
    if not 1 <= times <= 6:
        raise PaftaError("Yumuşatma sayısı 1 ile 6 arasında olmalı.")

    def one(g):
        if g is None or g.is_empty:
            return g
        kind = g.geom_type
        if kind == "LineString":
            c = shapely.get_coordinates(g)
            return shapely.linestrings(_chaikin(c, times, g.is_closed)) if len(c) > 2 else shapely.force_2d(g)
        if kind == "Polygon":
            rings = [shapely.linearrings(_chaikin(shapely.get_coordinates(r), times, True)) for r in (g.exterior, *g.interiors)]
            return shapely.polygons(rings[0], rings[1:])
        if kind in ("MultiLineString", "MultiPolygon"):
            return type(g)([one(p) for p in g.geoms])
        raise PaftaError("Yumuşatma çizgi ve alan katmanlarında çalışır.")
    return gdf.set_geometry(gpd.GeoSeries([one(g) for g in gdf.geometry], index=gdf.index, crs=gdf.crs))


def buildings(gdf, near=10.0, least=25.0, tolerance=1.0):
    """Yakın binaları birleştirir, küçükleri atar, girinti çıkıntıları sadeleştirir."""
    if min(near, least, tolerance) < 0:
        raise PaftaError("Değerler sıfırdan küçük olamaz.")
    work = work_crs(gdf)
    geo = shapely.make_valid(shapely.force_2d(gdf.geometry.dropna().to_crs(work).to_numpy()))
    geo = geo[~shapely.is_empty(geo)]
    if not np.isin(shapely.get_type_id(geo), (3, 6)).all() or not len(geo):
        raise PaftaError("Bina genelleştirme alan katmanı ister.")
    half = near / 2 + 1e-6
    # Yakın binalar kümelenir, her küme ayrı birleştirilir; bütün kenti tek geometri yapmak çok yavaştır.
    i, j = shapely.STRtree(geo).query(geo, predicate="dwithin", distance=near)
    group = connected_components(coo_matrix((np.ones(len(i)), (i, j)), (len(geo), len(geo))), directed=False)[1]
    order = np.argsort(group, kind="stable")
    fat = shapely.buffer(geo[order], half, join_style="mitre", mitre_limit=2)
    big = shapely.union_all(shapely.multipolygons(shapely.get_parts(fat), indices=np.repeat(group[order], shapely.get_num_geometries(fat)))[:, None], axis=1)
    parts = shapely.get_parts(shapely.buffer(big, -half, join_style="mitre", mitre_limit=2))
    if tolerance:
        parts = shapely.simplify(parts, tolerance)
        # dar çıkıntı ve girintiler
        parts = shapely.buffer(shapely.buffer(parts, -tolerance / 2, join_style="mitre"), tolerance / 2, join_style="mitre")
    parts = shapely.get_parts(parts)
    parts = parts[(shapely.area(parts) >= least) & (shapely.get_type_id(parts) == 3)]
    if not len(parts):
        raise PaftaError("Bu en küçük alanla hiçbir bina kalmıyor.")
    src, out = shapely.STRtree(shapely.point_on_surface(geo)).query(parts, predicate="intersects")[::-1]
    count = np.bincount(out, minlength=len(parts))
    return gpd.GeoDataFrame({"bina_sayısı": count, "alan_m2": shapely.area(parts).round(2)}, geometry=gpd.GeoSeries(parts, crs=work)).to_crs(gdf.crs)


def thin(gdf, least, keep=None):
    """Kısa çıkmaz yolları (ya da dere kollarını) atar; ağın bağlantısı bozulmaz."""
    if least <= 0:
        raise PaftaError("En kısa uzunluk sıfırdan büyük olmalı.")
    work = work_crs(gdf)
    geo = shapely.force_2d(gdf.geometry.to_crs(work).to_numpy())
    good = np.array([g is not None and not g.is_empty and g.geom_type in ("LineString", "MultiLineString") for g in geo], bool)
    if not good.any():
        raise PaftaError("Bu araç çizgi katmanında çalışır.")
    size, live = shapely.length(geo), good.copy()
    ends = np.full((len(geo), 2, 2), np.nan)
    for i in np.nonzero(good)[0]:
        p = shapely.get_parts(geo[i])
        ends[i] = shapely.get_coordinates(p[0])[0], shapely.get_coordinates(p[-1])[-1]
    node = np.full((len(geo), 2), -1)
    node[good] = np.unique(ends[good].reshape(-1, 2).round(3), axis=0, return_inverse=True)[1].reshape(-1, 2)
    while True:
        degree = np.bincount(node[live].ravel(), minlength=node.max() + 1)
        loose = live & (size < least) & ((degree[node] == 1).any(1)) & ~((degree[node] == 1).all(1) & (size >= least))
        # Aynı kavşakta yalnızca en kısa dal atılır; yoksa uzun yolun ucu da kopar.
        if not loose.any():
            break
        idx = np.nonzero(loose)[0]
        joint = np.where(degree[node[idx, 0]] == 1, node[idx, 1], node[idx, 0])
        order = np.lexsort((size[idx], joint))
        first = np.r_[True, np.diff(joint[order]) != 0]
        live[idx[order[first]]] = False
    return gdf[live | ~good].reset_index(drop=True), int((good & ~live).sum())
