"""Konumlu fotoğraflar: telefon, kamera, drone ve 360° görüntüleri çekildiği yere nokta olarak koyar."""
import re
from datetime import datetime
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import shapely
from PIL import Image, ImageOps
from pyproj import CRS

from .core import Layer, PaftaError
from .drone import _degrees, _ratio

EXT = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}
FIELD = "fotoğraf"


def find(paths):
    """Dosya ve klasörlerden fotoğraf yolları."""
    out = []
    for p in map(Path, paths):
        out += sorted(q for q in p.rglob("*") if q.suffix.lower() in EXT and q.is_file()) if p.is_dir() else [p] if p.suffix.lower() in EXT else []
    return out


def read(path):
    """Fotoğrafın konumu, yönü, tarihi ve 360° olup olmadığı."""
    try:
        with Image.open(path) as im:
            w, h = im.size
            exif, note = im.getexif(), im.info.get("xmp", b"")
            sub, gps = exif.get_ifd(0x8769), exif.get_ifd(0x8825)
    except Exception as exc:
        raise PaftaError(f"Fotoğraf okunamadı: {Path(path).name}") from exc
    note = note.decode("utf-8", "ignore") if isinstance(note, bytes) else str(note)

    def tag(name):
        m = re.search(rf'{name}(?:="|>)\s*([^"<]+)', note)
        return m[1].strip() if m else None

    def number(name):
        try:
            return float(tag(name))
        except (TypeError, ValueError):
            return None
    out = {"en": w, "boy": h, "enlem": None, "boylam": None, "yükseklik": None, "yön": None, "tarih": None, "makine": str(exif.get(0x0110, "")).strip("\0 ") or None}
    try:
        lat, lon = _degrees(gps[2], gps.get(1, "N")), _degrees(gps[4], gps.get(3, "E"))
        if np.isfinite([lat, lon]).all() and (lat or lon) and abs(lat) <= 90 and abs(lon) <= 180:
            out["enlem"], out["boylam"] = lat, lon
            if 6 in gps:
                out["yükseklik"] = round(_ratio(gps[6]) * (-1 if gps.get(5) in (1, b"\x01") else 1), 2)
    except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError):
        pass
    out["360"] = tag("ProjectionType") == "equirectangular" or (w == 2 * h and w >= 3000)
    way = number("GPano:PoseHeadingDegrees")
    if way is None:
        way = number("drone-dji:GimbalYawDegree")
    if way is None and 17 in gps:
        way = _ratio(gps[17])
    if way is not None and np.isfinite(way):
        out["yön"] = round(way % 360, 1)
    try:
        out["tarih"] = datetime.strptime(str(sub.get(0x9003) or exif.get(0x0132)).strip("\0 ")[:19], "%Y:%m:%d %H:%M:%S")
    except ValueError:
        pass
    return out


def load(paths, crs=None, report=lambda t: None):
    """-> nokta katmanı, konumu olmayan ya da okunamayan dosyaların adları"""
    files, rows, spots, left = find(paths), [], [], []
    if not files:
        raise PaftaError("Seçilen yerde fotoğraf yok.")
    for i, p in enumerate(files):
        if i % 50 == 0:
            report(f"Fotoğraflar okunuyor: {i}/{len(files)}")
        try:
            r = read(p)
        except PaftaError:
            r = {"enlem": None}
        if r["enlem"] is None:
            left.append(p.name)
            continue
        spots.append(shapely.Point(r["boylam"], r["enlem"]))
        rows.append({"ad": p.stem, "tarih": r["tarih"], "yön": r["yön"], "yükseklik": r["yükseklik"], "360": "evet" if r["360"] else "hayır", "makine": r["makine"], FIELD: str(p.resolve())})
    if not rows:
        raise PaftaError(f"{len(files)} fotoğrafın hiçbirinde konum bilgisi yok. Telefonda kameranın konum izni kapalı olabilir; mesajlaşma uygulamaları da konumu siler.")
    g = gpd.GeoDataFrame(rows, geometry=spots, crs=4326)
    g["yön"], g["yükseklik"] = g["yön"].astype("float64"), g["yükseklik"].astype("float64")
    layer = Layer("Fotoğraflar", g.to_crs(crs) if crs is not None else g)
    layer.color, layer.size = "#d9480f", 9
    return layer, left


def views(layer, reach=40.0, wide=60.0):
    """Yönü belli fotoğrafların baktığı yer: yelpaze biçiminde alanlar."""
    g = layer.gdf[layer.gdf["yön"].notna() & (layer.gdf["360"] != "evet")]
    if not len(g):
        return None
    p, out = g.to_crs(4326), []
    for (_, r), s in zip(g.iterrows(), p.geometry):
        local = CRS.from_proj4(f"+proj=aeqd +lat_0={s.y} +lon_0={s.x} +datum=WGS84 +units=m")
        a = np.radians(r["yön"] + np.linspace(-wide / 2, wide / 2, 13))
        fan = shapely.Polygon([(0, 0), *zip(reach * np.sin(a), reach * np.cos(a))])
        out.append(gpd.GeoSeries([fan], crs=local).to_crs(g.crs).iloc[0])
    view = Layer("Bakış yönleri", gpd.GeoDataFrame({"ad": g["ad"].to_numpy(), "yön": g["yön"].to_numpy()}, geometry=out, crs=g.crs))
    view.color, view.opacity, view.fill = "#d9480f", .35, .5
    return view


def picture(path, most=6000):
    """Ekranda gösterilecek görüntü (RGB); telefonun yan çevirdiği fotoğraf düzeltilir."""
    try:
        with Image.open(path) as im:
            im.draft("RGB", (most, most))
            im = ImageOps.exif_transpose(im)
            im.thumbnail((most, most))
            return np.asarray(im.convert("RGB"))
    except FileNotFoundError as exc:
        raise PaftaError(f"Fotoğraf yerinde yok: {path}") from exc
    except Exception as exc:
        raise PaftaError(f"Fotoğraf açılamadı: {Path(path).name}") from exc


def look(img, yaw, pitch, fov, w, h):
    """360° görüntüden bir bakış. yaw: ortadan sağa derece, pitch: yukarı derece, fov: yatay görüş açısı."""
    f = w / 2 / np.tan(np.radians(fov) / 2)
    x, y = np.meshgrid(np.arange(w) - (w - 1) / 2, (h - 1) / 2 - np.arange(h))
    a = np.radians(pitch)
    up, ahead = y * np.cos(a) + f * np.sin(a), f * np.cos(a) - y * np.sin(a)
    lon, lat = np.arctan2(x, ahead) + np.radians(yaw), np.arctan2(up, np.hypot(x, ahead))
    H, W = img.shape[:2]
    u = ((lon / (2 * np.pi) + .5) % 1) * W - .5
    v = np.clip((.5 - lat / np.pi) * H - .5, 0, H - 1)
    wide = np.concatenate([img[:, -1:], img, img[:, :1]], 1)            # dikişte iz kalmasın
    return cv2.remap(wide, (u + 1).astype("f4"), v.astype("f4"), cv2.INTER_LINEAR)
