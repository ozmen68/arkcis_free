"""Yüzey analizi: TIN, hacim, kesit, görüş hattı, görünürlük, güneşlenme ve Z değerleri."""
from datetime import date as Date

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from pyproj import CRS, Transformer
from rasterio import features
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.windows import Window
from scipy.spatial import Delaunay

from . import network, raster
from .core import PaftaError

EARTH = 6_371_000.0
REFRACTION = 0.13       # ışığın havada kırılması dünya eğriliğinin etkisini bu oranda azaltır


class Surface:
    """Belleğe alınmış yükseklik rasteri: konumdan yükseklik ve metre cinsinden hücre boyutu."""

    def __init__(self, layer):
        self.z, self.t, self.crs = raster._whole(layer)
        if self.crs is None:
            raise PaftaError(f"{layer.name} katmanının koordinat sistemi tanımlı olmalı.")
        with raster._open(layer) as src:
            dx, dy = raster._cell_metres(src, Window(0, 0, src.width, src.height))
        self.dx, self.dy = dx, dy

    def cell(self, x, y):
        """Satır ve sütun; tam sayı değerler hücre merkezidir."""
        return (np.asarray(y) - self.t.f) / self.t.e - 0.5, (np.asarray(x) - self.t.c) / self.t.a - 0.5

    def crossings(self, x, y):
        """İki uç arasındaki hattın hücre merkezi çizgilerini kestiği oranlar (0-1). Dar tepeler yalnızca burada yakalanır."""
        r, c = self.cell(x, y)
        out = []
        for a, b in (r, c):
            if abs(b - a) > 1e-9:
                k = np.arange(np.ceil(min(a, b)), np.floor(max(a, b)) + 1)
                out.append((k[:1_000_000] - a) / (b - a))
        return np.concatenate(out) if out else np.empty(0)

    def at(self, x, y):
        """Çift doğrusal yükseklik. Kenardaki yarım hücrede en yakın hücre kullanılır; veri yoksa NaN."""
        r, c = self.cell(x, y)
        h, w = self.z.shape
        inside = (r >= -0.5) & (r <= h - 0.5) & (c >= -0.5) & (c <= w - 0.5)
        r, c = np.clip(np.nan_to_num(r), 0, h - 1), np.clip(np.nan_to_num(c), 0, w - 1)
        r0, c0 = np.floor(r).astype(int), np.floor(c).astype(int)
        r1, c1 = np.minimum(r0 + 1, h - 1), np.minimum(c0 + 1, w - 1)
        a, b = r - r0, c - c0
        corners = np.stack([self.z[r0, c0], self.z[r0, c1], self.z[r1, c0], self.z[r1, c1]])
        weight = np.stack([(1 - a) * (1 - b), (1 - a) * b, a * (1 - b), a * b])
        weight = np.where(np.isnan(corners), 0, weight)
        total = weight.sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            out = (np.nan_to_num(corners) * weight).sum(0) / total
        return np.where(inside & (total > 0.25), out, np.nan)


def vertices(gdf, field=None):
    """Bütün köşeler (x, y, z). Alan seçilmezse geometrinin kendi Z değeri kullanılır."""
    geo = gdf.geometry.values
    xyz, who = shapely.get_coordinates(geo, include_z=True, return_index=True)
    if field:
        xyz[:, 2] = pd.to_numeric(gdf[field], errors="coerce").to_numpy("float64", na_value=np.nan)[who]
    xyz = xyz[np.isfinite(xyz).all(1)]
    if not len(xyz):
        raise PaftaError("Yükseklik bulunamadı: geometride Z değeri yok. Yükseklik alanını seç.")
    return xyz


def triangulate(xyz):
    """Aynı yerdeki köşelerin ortalamasıyla Delaunay üçgenleri."""
    flat, where = np.unique(xyz[:, :2], axis=0, return_inverse=True)
    where = where.reshape(-1)
    z = np.bincount(where, xyz[:, 2]) / np.bincount(where)
    if len(flat) < 3:
        raise PaftaError("TIN için en az üç farklı nokta gerekir.")
    mid = flat.mean(0)
    try:
        tri = Delaunay(flat - mid)
    except Exception as exc:
        raise PaftaError("Üçgen kurulamadı: noktalar tek bir doğru üzerinde olabilir.") from exc
    return np.c_[flat, z], tri


def _collect(points, field, lines, line_field):
    src = points.subset()
    work = network.work_crs(src)
    parts = [vertices(src.to_crs(work), field)]
    if lines is not None:       # kırık hatlar sık köşelenir ki üçgenler onları kesmesin
        g = lines.subset().to_crs(work)
        size = np.sqrt(np.prod(np.ptp(parts[0][:, :2], axis=0)) / len(parts[0])) if len(parts[0]) > 1 else 10.0
        step = max(size / 2, shapely.length(g.geometry.values).sum() / 200_000, 1e-3)
        g = g.set_geometry(gpd.GeoSeries(shapely.segmentize(g.geometry.values, step), index=g.index, crs=work))
        parts.append(vertices(g, line_field))
    return src.crs, work, np.vstack(parts)


def tin(points, field=None, lines=None, line_field=None, boundary=None, longest=0.0):
    """Üçgen ağı: her üçgen Z değerli bir alan, eğimi ve bakısıyla."""
    crs, work, xyz = _collect(points, field, lines, line_field)
    if len(xyz) > 2_000_000:
        raise PaftaError("TIN en fazla 2 milyon noktayla kurulur. Noktaları seyrelt.")
    p, tri = triangulate(xyz)
    c = p[tri.simplices]
    keep = np.ones(len(c), bool)
    if longest > 0:
        keep &= np.hypot(*(c - np.roll(c, 1, 1))[..., :2].transpose(2, 0, 1)).max(1) <= longest
    if boundary is not None:
        area = shapely.union_all(boundary.subset().to_crs(work).geometry.values)
        shapely.prepare(area)
        keep &= shapely.contains_xy(area, *c[..., :2].mean(1).T)
    c = c[keep]
    if not len(c):
        raise PaftaError("Sınır ve en uzun kenar koşuluna uyan üçgen yok.")
    a, b = c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]
    n = np.cross(a, b)
    n = np.where(n[:, [2]] < 0, -n, n)
    slope = np.degrees(np.arctan2(np.hypot(n[:, 0], n[:, 1]), n[:, 2]))
    aspect = np.where(slope > 1e-9, np.degrees(np.arctan2(n[:, 0], n[:, 1])) % 360, np.nan)
    size = np.linalg.norm(n, axis=1) / 2
    geo = shapely.polygons(np.concatenate([c, c[:, :1]], 1))
    out = gpd.GeoDataFrame({"eğim_derece": slope, "bakı": aspect, "ortalama_z": c[..., 2].mean(1), "alan_3b_m2": size}, geometry=geo, crs=work)
    return out if crs == work else out.to_crs(crs)


def tin_raster(points, path, cell, field=None, lines=None, line_field=None, boundary=None):
    """Nokta, eş yükselti ve kırık hatlardan doğrusal yükseklik modeli."""
    from scipy.interpolate import LinearNDInterpolator
    _, work, xyz = _collect(points, field, lines, line_field)
    p, tri = triangulate(xyz)
    fn = LinearNDInterpolator(tri, p[:, 2])
    t, w, h = raster._grid((*p[:, :2].min(0), *p[:, :2].max(0)), cell)
    mid = p[:, :2].mean(0)
    x = t.c + (np.arange(w) + 0.5) * cell - mid[0]
    z = np.empty((h, w))
    step = max(1, 400_000 // w)
    for r in range(0, h, step):
        y = t.f - (np.arange(r, min(h, r + step)) + 0.5) * cell - mid[1]
        z[r:r + step] = fn(np.column_stack([np.tile(x, len(y)), np.repeat(y, w)])).reshape(-1, w)
    if boundary is not None:
        z[features.geometry_mask(boundary.subset().to_crs(work).geometry, z.shape, t)] = np.nan
    return raster._write(raster._target(path), z, t, CRS(work))


# --- hacim --------------------------------------------------------------------
def volume(layer, path, other=None, level=0.0, areas=None, field=None):
    """Kazı ve dolgu. Fark = tasarım - mevcut: artı dolgu, eksi kazı. Fark rasteri ve hacim tablosu döner."""
    s = Surface(layer)
    if other is not None:
        with raster._open(other) as src:
            goal = np.full(s.z.shape, np.nan)
            reproject(raster._read(src), goal, src_transform=src.transform, src_crs=src.crs, dst_transform=s.t, dst_crs=s.crs,
                      src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.bilinear)
    else:
        goal = level
    diff = goal - s.z
    size = np.broadcast_to((s.dx * s.dy)[:, None], diff.shape)
    if areas is None:
        zones, names = [np.isfinite(diff)], ["Tümü"]
        shapes = [shapely.box(*rasterio.transform.array_bounds(*diff.shape, s.t))]
    else:
        g = areas.subset().to_crs(s.crs)
        shapes, names = list(g.geometry), network.labels(g, field)
        zones = (~features.geometry_mask([q], diff.shape, s.t) & np.isfinite(diff) for q in shapes)
    rows, used = [], np.zeros(diff.shape, bool)
    for name, inside in zip(names, zones):
        used |= inside
        d, a = diff[inside], size[inside]
        fill, cut = float((d * a)[d > 0].sum()), float(-(d * a)[d < 0].sum())
        rows.append((name, cut, fill, fill - cut, float(a[d < 0].sum()), float(a[d > 0].sum()), float(a.sum())))
    if not used.any():
        raise PaftaError("Yüzeyler ya da alanlar örtüşmüyor.")
    table = gpd.GeoDataFrame(pd.DataFrame(rows, columns=["alan", "kazı_m3", "dolgu_m3", "net_m3", "kazı_alanı_m2", "dolgu_alanı_m2", "ölçülen_m2"]),
                             geometry=shapes, crs=s.crs)
    raster._write(raster._target(path, layer, other), np.where(used, diff, np.nan), s.t, s.crs)
    return table


# --- kesit ve Z -----------------------------------------------------------------------
def profile(lines, layers, step=0.0, field=None):
    """Hat boyunca uzaklık ve her yüzeyin yüksekliği."""
    g = lines.subset()
    work = network.work_crs(g)
    names, rows, points = network.labels(g, field), [], []
    surfaces = [Surface(l) for l in layers]
    for name, line in zip(names, g.geometry.to_crs(work)):
        if line is None or line.is_empty:
            continue
        line = shapely.line_merge(line)
        parts = shapely.get_parts(line)
        for k, part in enumerate(parts):
            total = part.length
            gap = step if step > 0 else max(total / 500, 1e-6)
            if total / gap > 200_000:
                raise PaftaError("Örnek aralığı çok küçük: bir hatta 200.000'den fazla nokta oluşuyor.")
            d = np.unique(np.r_[np.arange(0, total, gap), shapely.line_locate_point(part, shapely.points(shapely.get_coordinates(part))), total])
            p = shapely.line_interpolate_point(part, d)
            z = {}
            for l, s in zip(layers, surfaces):
                x, y = Transformer.from_crs(work, s.crs, always_xy=True).transform(*shapely.get_coordinates(p).T)
                z[l.name] = s.at(x, y)
            rows.append(pd.DataFrame({"hat": name if len(parts) == 1 else f"{name}.{k + 1}", "uzaklık_m": d, **z}))
            points.append(p)
    if not rows:
        raise PaftaError("Kesit için çizgi yok.")
    return gpd.GeoDataFrame(pd.concat(rows, ignore_index=True), geometry=np.concatenate(points), crs=work).to_crs(g.crs)


def add_z(layer, dem, offset=0.0):
    """Geometrilere yüzeyden Z verir; yüzey dışında kalan köşeler 0 yerine boş Z alır."""
    s, g = Surface(dem), layer.subset().reset_index(drop=True)
    xy = shapely.get_coordinates(g.geometry.values)
    x, y = Transformer.from_crs(g.crs, s.crs, always_xy=True).transform(*xy.T)
    z = s.at(x, y) + offset
    if not np.isfinite(z).any():
        raise PaftaError("Katman ile yüzey örtüşmüyor.")
    geo = shapely.set_coordinates(shapely.force_3d(g.geometry.values.copy()), np.c_[xy, z])
    return g.set_geometry(gpd.GeoSeries(geo, crs=g.crs))


def measures(layer):
    """3B uzunluk, yüzey alanı, en küçük ve en büyük Z."""
    g = layer.subset().reset_index(drop=True)
    if not shapely.has_z(g.geometry.values).any():
        raise PaftaError("Geometrilerde Z değeri yok. Önce “Yüzeyden yükseklik ata” aracını kullan.")
    work = g.geometry.to_crs(network.work_crs(g)).values
    xyz, who = shapely.get_coordinates(work, include_z=True, return_index=True)
    n = len(g)
    z = pd.Series(xyz[:, 2]).groupby(who)
    out = g.assign(z_en_az=z.min().reindex(range(n)).to_numpy(), z_en_çok=z.max().reindex(range(n)).to_numpy())
    dim = shapely.get_dimensions(work)
    if (dim == 1).any():
        lines, own = shapely.get_parts(work, return_index=True)
        c, k = shapely.get_coordinates(lines, include_z=True, return_index=True)
        same = k[1:] == k[:-1]
        d = np.diff(c, axis=0)[same]
        o = own[k[1:][same]]
        flat, full = np.bincount(o, np.hypot(d[:, 0], d[:, 1]), n), np.bincount(o, np.linalg.norm(d, axis=1), n)
        out["uzunluk_2b_m"], out["uzunluk_3b_m"] = np.where(dim == 1, flat, np.nan), np.where(dim == 1, full, np.nan)
    if (dim == 2).any():
        out["alan_3b_m2"] = [np.nan if k != 2 else _area(q) for q, k in zip(work, dim)]
    return out


def _area(polygon):
    """Newell yöntemi: düzlemsel yüzlerde (duvar ve çatı dahil) gerçek alan."""
    total = 0.0
    for p in shapely.get_parts(polygon):
        n = np.zeros(3)
        for k, ring in enumerate([p.exterior, *p.interiors]):
            c = shapely.get_coordinates(ring, include_z=True)
            v = np.cross(c[:-1] - c[0], c[1:] - c[0]).sum(0)
            v = v if v[np.argmax(np.abs(v))] > 0 else -v
            n = n + v if k == 0 else n - v
        total += np.linalg.norm(n) / 2
    return total


# --- görüş --------------------------------------------------------------------------------
def _drop(d):
    return d**2 * (1 - REFRACTION) / (2 * EARTH)


def sight(dem, eyes, targets, eye=1.7, height=0.0, names=None, target_names=None):
    """Her gözlemciden her hedefe görüş hattı: görünen ve görünmeyen kısımlar, varsa ilk engel."""
    s = Surface(dem)
    work = network.work_crs(eyes)
    a, b = (shapely.get_coordinates(network.points_of(g, work)) for g in (eyes, targets))
    if len(a) * len(b) > 5000:
        raise PaftaError("En fazla 5.000 görüş hattı hesaplanır. Nokta sayısını azalt.")
    names = names or network.labels(eyes)
    target_names = target_names or network.labels(targets)
    to = Transformer.from_crs(work, s.crs, always_xy=True)
    step = max(min(s.dx.min(), s.dy.min()) / 2, 1e-3)
    rows, shapes, blocks, stops = [], [], [], []
    for i, p in enumerate(a):
        for j, q in enumerate(b):
            far = np.hypot(*(q - p))
            if far < 1e-6:
                continue
            cross = s.crossings(*to.transform(*np.array([p, q]).T))
            d = np.unique(np.r_[np.linspace(0, far, int(min(far / step, 100_000)) + 2), np.clip(cross, 0, 1) * far])
            d = d[np.r_[True, np.diff(d) > 1e-6]]
            d[-1] = far
            xy = p + (q - p) * (d / far)[:, None]
            z = s.at(*to.transform(*xy.T)) - _drop(d)
            if not np.isfinite(z[[0, -1]]).all():
                rows.append((names[i], target_names[j], "bilinmiyor", "yüzey dışında", far))
                shapes.append(shapely.linestrings([p, q]))
                continue
            top = z[0] + eye
            with np.errstate(invalid="ignore"):
                angle = (z[1:] - top) / d[1:]
            horizon = np.maximum.accumulate(np.r_[-np.inf, np.nan_to_num(angle, nan=-np.inf)[:-1]])
            seen = np.nan_to_num(angle, nan=-np.inf) >= horizon - 1e-12
            goal = (z[-1] + height - top) / far
            clear = bool(goal >= horizon[-1] - 1e-12)
            cuts = np.flatnonzero(np.diff(seen.astype(int))) + 1
            for m, n in zip(np.r_[0, cuts], np.r_[cuts, len(seen)]):
                rows.append((names[i], target_names[j], "evet" if clear else "hayır", "görünür" if seen[m] else "görünmez", far))
                shapes.append(shapely.linestrings(np.c_[xy, z + _drop(d)][[m, n]]))
            if not clear:
                k = int(np.flatnonzero(np.nan_to_num(angle[:-1], nan=-np.inf) > goal + 1e-12)[0]) + 1
                blocks.append((names[i], target_names[j], float(d[k]), float(z[k] + _drop(d[k]))))
                stops.append(shapely.Point(xy[k]))
    if not rows:
        raise PaftaError("Gözlemci ve hedef aynı yerde.")
    lines = gpd.GeoDataFrame(pd.DataFrame(rows, columns=["gözlemci", "hedef", "hedef_görünür", "durum", "uzaklık_m"]), geometry=shapes, crs=work)
    out = [lines.to_crs(eyes.crs)]
    if blocks:
        out.append(gpd.GeoDataFrame(pd.DataFrame(blocks, columns=["gözlemci", "hedef", "engele_uzaklık_m", "engel_z"]), geometry=stops,
                                    crs=work).to_crs(eyes.crs))
    return out


def _view(z, dx, dy, r, c, top, height, reach):
    """Bir gözlemcinin gördüğü hücreler. Çevredeki her hücreye bir ışın gönderilir; bütün ışınlar birlikte ilerler."""
    h, w = z.shape
    out = np.zeros(z.shape, bool)
    out[r, c] = True
    big = int(min(max(r, h - 1 - r, c, w - 1 - c), np.ceil(reach / min(dx, dy))))
    j = np.arange(-big, big + 1)
    for major, sign in ((0, -1), (0, 1), (1, -1), (1, 1)):
        horizon = np.full(len(j), -np.inf)
        size, cross = (dy, dx) if major == 0 else (dx, dy)
        room = (r if sign < 0 else h - 1 - r) if major == 0 else (c if sign < 0 else w - 1 - c)
        width, centre = (w, c) if major == 0 else (h, r)
        for k in range(1, min(big, room) + 1):
            line = z[r + sign * k] if major == 0 else z[:, c + sign * k]
            # Önce bu halkadaki hücreler, önceki halkaların ufkuyla karşılaştırılır
            off = np.arange(max(-k, -centre), min(k, width - 1 - centre) + 1)
            ray = np.rint(off * (big / k)).astype(int) + big
            d = np.hypot(k * size, off * cross)
            low = line[centre + off] - _drop(d) - top
            with np.errstate(invalid="ignore"):
                seen = ((low + height) / d >= horizon[ray] - 1e-12) & (d <= reach)
            idx = centre + off[seen]
            if major == 0:
                out[r + sign * k, idx] = True
            else:
                out[idx, c + sign * k] = True
            # Sonra ışınların ufku, iki komşu hücre arasındaki yükseklikle güncellenir
            pos = centre + j * (k / big)
            ok = (pos >= 0) & (pos <= width - 1)
            if not ok.any():
                break
            q = pos[ok]
            i0 = np.floor(q).astype(int)
            f = q - i0
            i1 = np.minimum(i0 + 1, width - 1)
            v = np.where(f < 1e-9, line[i0], line[i0] * (1 - f) + line[i1] * f)
            d = np.hypot(k * size, j[ok] * (k / big) * cross)
            with np.errstate(invalid="ignore"):
                angle = (v - _drop(d) - top) / d
            horizon[ok] = np.fmax(horizon[ok], angle)
    return out & np.isfinite(z)


def viewshed(dem, path, eyes, eye=1.7, height=0.0, reach=0.0):
    """Her hücreyi kaç gözlemcinin gördüğü."""
    s = Surface(dem)
    p = shapely.get_coordinates(network.points_of(eyes, s.crs))
    if len(p) > 250:
        raise PaftaError("Görünürlük en fazla 250 gözlemciyle hesaplanır.")
    count = np.zeros(s.z.shape, "uint8")
    used = 0
    for x, y in p:
        r, c = (int(round(float(v))) for v in s.cell(x, y))
        ground = float(s.at(np.array([x]), np.array([y]))[0])
        if not (0 <= r < s.z.shape[0] and 0 <= c < s.z.shape[1]) or not np.isfinite(ground):
            continue
        used += 1
        count += _view(s.z, s.dx[r], s.dy[r], r, c, max(ground, float(np.nan_to_num(s.z[r, c], nan=ground))) + eye, height,
                       reach if reach > 0 else np.inf)
    if not used:
        raise PaftaError("Gözlemcilerin hiçbiri yüzeyin üzerinde değil.")
    return raster._write(raster._target(path, dem), np.where(np.isfinite(s.z), count, np.nan), s.t, s.crs, "int16", -1)


# --- güneş ------------------------------------------------------------------------------------
def sun(lat, day, hour):
    """Güneş saatine göre yükseklik ve yön (radyan, kuzeyden saat yönünde)."""
    decl = np.radians(23.45) * np.sin(2 * np.pi * (284 + day) / 365)
    lat, h = np.radians(lat), np.radians(15 * (hour - 12))
    up = np.arcsin(np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(h))
    east, north = -np.cos(decl) * np.sin(h), np.cos(lat) * np.sin(decl) - np.sin(lat) * np.cos(decl) * np.cos(h)
    return up, np.arctan2(east, north) % (2 * np.pi)


def shadow(z, dx, dy, up, way):
    """Güneş bu konumdayken gölgede kalan hücreler."""
    e, n = np.sin(way) / dx, np.cos(way) / dy
    step = 1 / max(abs(e), abs(n))          # güneşe doğru bir hücrelik adımın uzunluğu (m)
    rise = np.tan(up) * step
    span = np.nanmax(z) - np.nanmin(z)
    count = int(min(np.ceil(span / rise) if rise > 0 else max(z.shape), max(z.shape)))
    high = np.where(np.isnan(z), -np.inf, z)
    dark = np.zeros(z.shape, bool)
    h, w = z.shape
    for k in range(1, count + 1):
        r, c = -n * step * k, e * step * k
        r0, c0 = int(np.floor(r)), int(np.floor(c))
        fr, fc = r - r0, c - c0
        best = None
        for i, a in ((r0, 1 - fr), (r0 + 1, fr)):
            for j, b in ((c0, 1 - fc), (c0 + 1, fc)):
                if a * b < 1e-9:
                    continue
                part = np.full(z.shape, -np.inf)
                if abs(i) < h and abs(j) < w:
                    part[max(0, -i):h - max(0, i), max(0, -j):w - max(0, j)] = high[max(0, i):h - max(0, -i), max(0, j):w - max(0, -j)]
                best = part * (a * b) if best is None else best + part * (a * b)
        dark |= best - k * rise > high + 1e-9
    return dark


def sunshine(dem, path, day="21.06.2026", what="hours", every=0.5):
    """Bir gündeki doğrudan güneş: saat ya da açık havada kWh/m²."""
    try:
        d, m, y = (int(v) for v in day.replace("/", ".").replace("-", ".").split("."))
        number = Date(y, m, d).timetuple().tm_yday
    except ValueError:
        raise PaftaError("Tarihi gün.ay.yıl olarak yaz. Örnek: 21.06.2026") from None
    if not 0.05 <= every <= 3:
        raise PaftaError("Saat aralığı 0,05 ile 3 arasında olmalı.")
    s = Surface(dem)
    if s.z.size > 4_000_000:
        raise PaftaError("Güneşlenme en fazla 4 milyon hücreyle hesaplanır. Rasteri kes ya da hücreyi büyüt.")
    h, w = s.z.shape
    lat = Transformer.from_crs(s.crs, 4326, always_xy=True).transform(*(s.t * (w / 2, h / 2)))[1]
    dx, dy = float(s.dx.mean()), float(s.dy.mean())
    east, north = raster._gradient(s.z, s.dx, s.dy)
    norm = np.sqrt(1 + east**2 + north**2)
    total = np.zeros(s.z.shape)
    for hour in np.arange(every / 2, 24, every):
        up, way = sun(lat, number, hour)
        if up < np.radians(0.5):
            continue
        face = (np.sin(up) - np.cos(up) * (east * np.sin(way) + north * np.cos(way))) / norm
        lit = (face > 0) & ~shadow(s.z, dx, dy, up, way)
        if what == "hours":
            total += lit * every
        else:       # Meinel yaklaşımı: havanın kalınlığıyla azalan ışınım
            air = 1 / (np.sin(up) + 0.50572 * (np.degrees(up) + 6.07995)**-1.6364)
            total += np.where(lit, 1.353 * 0.7**(air**0.678) * face, 0) * every
    return raster._write(raster._target(path, dem), np.where(np.isfinite(s.z), total, np.nan), s.t, s.crs)
