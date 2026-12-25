"""Yükseklik verisi: Copernicus 30 m karoları, yükseklik katmanından okuma ve jeoit farkı."""
from pathlib import Path

import numpy as np
import rasterio
from pyproj import CRS, Transformer
from rasterio.enums import Resampling
from rasterio.errors import RasterioError
from rasterio.vrt import WarpedVRT
from scipy import ndimage

from .core import PaftaError

SOURCE = "https://copernicus-dem-30m.s3.amazonaws.com"
CREDIT = "© DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA"


def tile(lat, lon):
    """Güneybatı köşesi verilen bir derecelik karonun adresi."""
    name = f"Copernicus_DSM_COG_10_{'N' if lat >= 0 else 'S'}{abs(lat):02d}_00_{'E' if lon >= 0 else 'W'}{abs(lon):03d}_00_DEM"
    return f"{SOURCE}/{name}/{name}.tif"


def _degrees(crs, bounds):
    x0, y0, x1, y1 = bounds
    edge = np.linspace(0, 1, 9)
    x, y = np.meshgrid(x0 + (x1 - x0) * edge, y0 + (y1 - y0) * edge)
    lon, lat = Transformer.from_crs(crs, 4326, always_xy=True).transform(x.ravel(), y.ravel())
    return np.min(lon), np.min(lat), np.max(lon), np.max(lat)


def _warped(src, crs, transform, width, height):
    fine = max(abs(src.transform.a) * (111000 if src.crs.is_geographic else 1), 1e-9) < abs(transform.a) * .6
    with WarpedVRT(src, crs=crs, transform=transform, width=width, height=height, resampling=Resampling.average if fine else Resampling.bilinear,
                   src_nodata=src.nodata, nodata=-32768.0, dtype="float32") as v:
        a = v.read(1).astype("float64")
    a[(a <= -32768) | ~np.isfinite(a)] = np.nan
    return a


def download(crs, transform, width, height, report=lambda t: None):
    """İstenen ızgarada deniz seviyesinden yükseklik (m). Deniz karoları yoktur; oralar 0 olur."""
    crs = CRS.from_user_input(crs)
    x0, y1 = transform.c, transform.f
    west, south, east, north = _degrees(crs, (x0, y1 + transform.e * height, x0 + transform.a * width, y1))
    names = [(a, b) for a in range(int(np.floor(south)), int(np.floor(north)) + 1) for b in range(int(np.floor(west)), int(np.floor(east)) + 1)]
    if len(names) > 60:
        raise PaftaError(f"Alan çok geniş: {len(names)} yükseklik karosu gerekiyor (en çok 60). Çalışma alanı seç.")
    out, found = np.full((height, width), np.nan), 0
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_HTTP_TIMEOUT="60", GDAL_HTTP_MAX_RETRY="3", GDAL_HTTP_RETRY_DELAY="2"):
        for n, (a, b) in enumerate(names, 1):
            report(f"Yükseklik verisi indiriliyor: {n}/{len(names)}")
            try:
                src = rasterio.open("/vsicurl/" + tile(a, b))
            except RasterioError as e:
                if "404" in str(e) or "403" in str(e) or "not exist" in str(e) or "not recognized" in str(e):
                    continue                                   # açık deniz: karo yayımlanmamış
                raise PaftaError("Yükseklik verisi indirilemedi. İnternet bağlantısını denetle ya da kendi yükseklik rasterini seç.") from e
            with src:
                part = _warped(src, crs, transform, width, height)
            out = np.where(np.isfinite(out), out, part)
            found += 1
    if not found:
        try:                                                   # bağlantı mı yok, deniz mi?
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"), rasterio.open("/vsicurl/" + tile(39, 32)):
                pass
        except RasterioError as e:
            raise PaftaError("Yükseklik verisi indirilemedi. İnternet bağlantısını denetle ya da kendi yükseklik rasterini seç.") from e
    return np.nan_to_num(out, nan=0.0)


def from_layer(layer, crs, transform, width, height):
    with rasterio.open(layer.raster) as src:
        if src.crs is None:
            raise PaftaError("Yükseklik rasterinin koordinat sistemi yok.")
        a = _warped(src, crs, transform, width, height)
    if not np.isfinite(a).any():
        raise PaftaError("Yükseklik rasteri çalışma alanını örtmüyor.")
    return a


def geoid(lon, lat):
    """Deniz seviyesi (EGM96) ile elipsoit arasındaki fark (m)."""
    with rasterio.open(Path(__file__).with_name("geoit.tif")) as d:
        a, t = d.read(1) / 10.0, d.transform
    a = np.concatenate([a, a[:, :2]], 1)
    col = ((np.asarray(lon, float) + 180) % 360) / t.a
    row = (90 - np.asarray(lat, float)) / -t.e
    return ndimage.map_coordinates(a, [np.clip(row, 0, 720), col], order=1, mode="nearest")


def fetch(area, path, cell=30.0, report=lambda t: None):
    """Çalışma alanını örten yükseklik rasteri (Copernicus GLO-30, deniz seviyesinden metre)."""
    from .raster import _finish, _profile, _target
    path = _target(path)
    if not 10 <= cell <= 2000:
        raise PaftaError("Hücre boyutu 10 ile 2000 metre arasında olmalı.")
    if not len(area.gdf) or area.gdf.crs is None:
        raise PaftaError("Çalışma alanı boş ya da koordinat sistemi yok.")
    crs = area.gdf.estimate_utm_crs()
    x0, y0, x1, y1 = area.gdf.to_crs(crs).total_bounds
    x0, y1 = np.floor(x0 / cell) * cell, np.ceil(y1 / cell) * cell
    width, height = max(1, int(np.ceil((x1 - x0) / cell))), max(1, int(np.ceil((y1 - y0) / cell)))
    if width * height > 1e8:
        raise PaftaError("Alan bu hücre boyutu için çok büyük. Hücreyi büyüt.")
    t = rasterio.Affine(cell, 0, x0, 0, -cell, y1)
    a = download(crs, t, width, height, report)
    with rasterio.open(path, "w", **_profile(width, height, t, crs)) as dst:
        dst.write(a.astype("float32"), 1)
        dst.set_band_description(1, "Yükseklik (m)")
        dst.update_tags(KAYNAK=CREDIT)
    return _finish(path)
