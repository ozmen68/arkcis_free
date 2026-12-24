"""Denizcilik ve batimetri: iskandil seyreltme, derinlik alanları, omurga altı açıklığı, deniz tabanı sınıfları."""
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio import features
from rasterio.windows import Window
from scipy import ndimage
from scipy.spatial import cKDTree

from . import raster
from .core import PaftaError, open_raster
from .imagery import tag_classes
from .network import work_crs

SEABED = [[1, "Çukur / kanal", "#2b4c7e"], [2, "Alçak düzlük", "#7fa6c9"], [3, "Düzlük", "#dfe6d2"], [4, "Yamaç", "#c9a66b"], [5, "Sırt / tepe", "#a4472c"]]
STATES = ["Geçilemez", "Riskli", "Güvenli"]


def depths(values, up):
    """Derinlik (aşağı artı). up: değerler yükseklikse (deniz altı eksi) işaret çevrilir."""
    return -values if up else values


def thin(gdf, field, near, up=False):
    """En sığ iskandilleri koruyarak seyreltir: kalan her noktanın çevresinde kendisinden sığ nokta atılmaz."""
    if near <= 0:
        raise PaftaError("Aralık sıfırdan büyük olmalı.")
    work = gdf.geometry.to_crs(work_crs(gdf))
    z = depths(pd.to_numeric(gdf[field], errors="coerce").to_numpy("float64", na_value=np.nan), up)
    good = np.nonzero((work.geom_type == "Point").to_numpy() & ~work.is_empty.to_numpy() & np.isfinite(z))[0]
    if not len(good):
        raise PaftaError("Derinliği olan nokta yok.")
    xy = shapely.get_coordinates(work.iloc[good].to_numpy())
    tree, dead, keep = cKDTree(xy), np.zeros(len(good), bool), []
    for i in np.argsort(z[good], kind="stable"):
        if not dead[i]:
            keep.append(good[i])
            dead[tree.query_ball_point(xy[i], near)] = True
    return gdf.iloc[np.sort(keep)].reset_index(drop=True)


def _breaks(text):
    try:
        out = sorted({float(t.replace(",", ".")) for t in text.replace(";", " ").split()})
    except ValueError:
        raise PaftaError("Derinlikleri boşlukla ayrılmış sayılar olarak yaz: 0 5 10 20 50") from None
    if not out:
        raise PaftaError("En az bir derinlik yaz.")
    return out


def _areas(codes, ok, t, crs):
    parts = [(shapely.geometry.shape(g), int(v)) for g, v in features.shapes(codes.astype("int32"), mask=ok, transform=t)]
    return gpd.GeoDataFrame({"k": [v for _, v in parts]}, geometry=[g for g, _ in parts], crs=crs).dissolve("k", as_index=False)


def areas(layer, text, up=False):
    """Derinlik aralıklarına göre alanlar."""
    cuts = _breaks(text)
    a, t, crs = raster._whole(layer)
    d, ok = depths(a, up), np.isfinite(a)
    if not ok.any():
        raise PaftaError("Rasterde değer yok.")
    g = _areas(np.digitize(np.nan_to_num(d), cuts), ok, t, crs)
    lo, hi = [None, *cuts], [*cuts, None]
    g["en_az"], g["en_çok"] = [lo[k] for k in g["k"]], [hi[k] for k in g["k"]]
    g["aralık"] = [f"{cuts[0]:g} m'den sığ" if lo[k] is None else f"{lo[k]:g} m'den derin" if hi[k] is None else f"{lo[k]:g} - {hi[k]:g} m" for k in g["k"]]
    return g[["aralık", "en_az", "en_çok", "geometry"]].astype({"en_az": "float64", "en_çok": "float64"})


def _need(draft, margin):
    if draft <= 0 or margin < 0:
        raise PaftaError("Draft sıfırdan büyük, güvenlik payı sıfır ya da büyük olmalı.")


def clearance(layer, draft, margin, tide=0.0, up=False):
    """Geminin geçebileceği alanlar."""
    _need(draft, margin)
    a, t, crs = raster._whole(layer)
    d, ok = depths(a, up) + tide, np.isfinite(a)
    if not ok.any():
        raise PaftaError("Rasterde değer yok.")
    g = _areas(np.digitize(np.nan_to_num(d), [draft, draft + margin]), ok, t, crs)
    g["durum"] = [STATES[k] for k in g["k"]]
    return g[["durum", "geometry"]]


def track(gdf, layer, draft, margin, tide=0.0, up=False):
    """Rota boyunca omurga altı açıklığı; durumu aynı olan ardışık kesimler tek çizgidir."""
    _need(draft, margin)
    with raster._open(layer) as src:
        crs, step = src.crs, min(src.res) / 2
        lines = shapely.get_parts(shapely.force_2d(gdf.geometry.dropna().to_crs(crs).to_numpy()))
        total = shapely.length(lines).sum()
        if total / step > 5_000_000:
            raise PaftaError("Rota bu raster çözünürlüğü için çok uzun.")
        rows, geo = [], []
        for n, line in enumerate(lines, 1):
            if line.geom_type != "LineString" or line.length == 0:
                raise PaftaError("Rota katmanı çizgi olmalı.")
            at = np.unique(np.append(np.arange(0, line.length, step), line.length))
            xy = shapely.get_coordinates(shapely.line_interpolate_point(line, at))
            v = np.array([x.filled(np.nan)[0] if not isinstance(x[0], float) else x[0] for x in (np.ma.asarray(s, dtype="float64") for s in src.sample(xy, masked=True))])
            ukc = depths(v, up) + tide - draft
            state = np.where(np.isnan(ukc), 3, np.digitize(np.nan_to_num(ukc), [0, margin]))
            cut = np.r_[0, np.nonzero(np.diff(state))[0] + 1, len(state)]
            for s, e in zip(cut[:-1], cut[1:]):
                a, b = at[s], at[min(e, len(at) - 1)]
                if b <= a:
                    a = at[s - 1]
                least = np.nan if state[s] == 3 else float(np.min(ukc[s:e]))
                rows.append((n, [*STATES, "Veri yok"][state[s]], round(a, 1), round(b, 1), round(least, 2)))
                geo.append(shapely.ops.substring(line, a, b))
    return gpd.GeoDataFrame(rows, columns=["rota", "durum", "başlangıç", "bitiş", "en_az_açıklık_m"], geometry=geo, crs=crs)


def _position(a, inner, outer):
    """Hücrenin çevresindeki halkanın ortalamasına göre yüksekliği (BPI/TPI)."""
    yy, xx = np.mgrid[-outer:outer + 1, -outer:outer + 1]
    far = np.hypot(yy, xx)
    ring = ((far <= outer) & (far >= inner)).astype(float)
    ok = np.isfinite(a)
    base = np.nanmean(a)
    from scipy.signal import fftconvolve
    n = np.round(fftconvolve(ok.astype(float), ring, mode="same"))
    with np.errstate(all="ignore"):
        return np.where(ok & (n > 0), a - base - fftconvolve(np.where(ok, a - base, 0), ring, mode="same") / n, np.nan)


def position(layer, path, inner, outer, up=True):
    inner, outer = int(inner), int(outer)
    if not 1 <= inner < outer <= 250:
        raise PaftaError("İç yarıçap en az 1, dış yarıçap ondan büyük ve en çok 250 hücre olmalı.")
    path = raster._target(path, layer)
    a, t, crs = raster._whole(layer)
    return raster._write(path, _position(a if up else -a, inner, outer), t, crs)


def roughness(layer, path):
    """Yüzey pürüzlülüğü (VRM): 0 düz, 1 çok pürüzlü. Eğimden etkilenmez."""
    path = raster._target(path, layer)
    a, t, crs = raster._whole(layer)
    with raster._open(layer) as src:
        dx, dy = (d[:, None] for d in raster._cell_metres(src, Window(0, 0, src.width, src.height)))
    ok = np.isfinite(a)
    gx, gy = np.full(a.shape, np.nan), np.full(a.shape, np.nan)
    gx[:, 1:-1], gy[1:-1] = (a[:, 2:] - a[:, :-2]) / 2, (a[2:] - a[:-2]) / 2
    gx, gy = gx / dx, gy / dy
    size = np.sqrt(1 + gx**2 + gy**2)
    good = np.isfinite(size)
    n = ndimage.uniform_filter(good.astype(float), 3, mode="constant") * 9
    parts = [ndimage.uniform_filter(np.where(good, p, 0), 3, mode="constant") * 9 for p in (-gx / size, -gy / size, 1 / size)]
    with np.errstate(all="ignore"):
        out = np.where(good & (n > 0), np.clip(1 - np.sqrt(sum(p * p for p in parts)) / n, 0, 1), np.nan)
    return raster._write(path, np.where(ok, out, np.nan), t, crs)


def seabed(layer, path, fine, broad, steep=5.0, up=True):
    """Dar ve geniş konum indeksinden taban şekilleri."""
    fine, broad = int(fine), int(broad)
    if not 1 < fine < broad <= 250:
        raise PaftaError("Dar yarıçap en az 2, geniş yarıçap ondan büyük ve en çok 250 hücre olmalı.")
    path = raster._target(path, layer)
    a, t, crs = raster._whole(layer)
    a = a if up else -a
    with raster._open(layer) as src:
        dx, dy = (d[:, None] for d in raster._cell_metres(src, Window(0, 0, src.width, src.height)))
    gy, gx = np.gradient(a)
    slope = np.degrees(np.arctan(np.hypot(gx / dx, gy / dy)))
    near, far = (_position(a, max(1, r // 2), r) for r in (fine, broad))
    near, far = (np.where(np.isfinite(p), p, 0) / (np.nanstd(p) or 1) for p in (near, far))
    code = np.where(slope > steep, 4, 3)
    code = np.where((far < -.5) & (slope <= steep), 2, code)
    code = np.where((far <= -1) | (near <= -1), 1, code)
    code = np.where((far >= 1) | (near >= 1), 5, code)
    raster._write(path, np.where(np.isfinite(a), code, np.nan).astype(float), t, crs, "uint8", 0)
    with rasterio.open(path, "r+") as dst:
        tag_classes(dst, SEABED)
    return open_raster(path)
