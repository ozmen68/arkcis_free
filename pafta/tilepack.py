"""Karo paketi (MBTiles): haritayı internetsiz altlık olarak yazma ve var olan paketleri tanıma."""
import math
import sqlite3
from pathlib import Path

import numpy as np
from PySide6.QtCore import QBuffer, QByteArray, QIODevice, Qt
from PySide6.QtGui import QImage, QPainter

from . import render
from .core import CRS, PaftaError
from .online import WORLD

SIZE, BLOCK, EDGE = 256, 8, 96           # karo, aynı anda çizilen karo sayısı (kenar), taşan yazılar için pay
MAX_TILES, MAX_ZOOM = 60_000, 22
FORMATS = {"PNG (saydam, çizgi ve alan haritası)": "png", "JPEG (küçük dosya, hava görüntüsü)": "jpg"}


def _meta(path):
    try:
        with sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True) as db:
            return dict(db.execute("select name, value from metadata").fetchall())
    except sqlite3.Error:
        return {}


def is_vector(path):
    """MBTiles paketi vektör karo mu taşıyor?"""
    return _meta(path).get("format", "").lower() in ("pbf", "mvt")


def tile_range(ext, z):
    """Web Mercator alanını örten karolar: (x0, y0, x1, y1); y yukarıdan aşağı, uçlar dahil."""
    n, side = 2 ** z, 2 * WORLD / 2 ** z
    f = lambda v: min(n - 1, max(0, int(v)))
    return (f(math.floor((ext[0] + WORLD) / side)), f(math.floor((WORLD - ext[3]) / side)),
            f(math.ceil((ext[2] + WORLD) / side) - 1), f(math.ceil((WORLD - ext[1]) / side) - 1))


def count(ext, low, high):
    return sum((b - a + 1) * (d - c + 1) for a, c, b, d in (tile_range(ext, z) for z in range(low, high + 1)))


def zoom_of(ext, width):
    """Ekrandaki ayrıntıya denk gelen yakınlık düzeyi."""
    return int(np.clip(round(math.log2(2 * WORLD / SIZE / ((ext[2] - ext[0]) / max(1, width)))), 0, MAX_ZOOM))


def build(layers, extent, crs, path, low, high, form="png", name="Pafta", report=lambda t: None):
    """Görünen katmanları karolara çizer. Çevrimiçi altlıklar pakete girmez: sunucuların kuralları toplu indirmeyi yasaklar."""
    low, high = int(low), int(high)
    if not 0 <= low <= high <= MAX_ZOOM:
        raise PaftaError(f"Yakınlık düzeyleri 0 ile {MAX_ZOOM} arasında olmalı ve küçükten büyüğe gitmeli.")
    layers = [l for l in layers if l.visible and not l.online and l.kind != "table"]
    if not layers:
        raise PaftaError("Pakete girecek katman yok. Çevrimiçi altlıklar pakete konmaz; kendi katmanlarını aç ve görünür yap.")
    if crs is None:
        raise PaftaError("Haritanın koordinat sistemi yok.")
    path = Path(path)
    if path.suffix.lower() != ".mbtiles":
        raise PaftaError("Çıktı bir .mbtiles dosyası olmalı.")
    from rasterio.warp import transform_bounds
    merc = CRS.from_epsg(3857)
    ext = np.clip(transform_bounds(crs, merc, *extent, densify_pts=41), -WORLD, WORLD)
    if not (ext[2] > ext[0] and ext[3] > ext[1]):
        raise PaftaError("Alan boş ya da dünya haritasının dışında.")
    total = count(ext, low, high)
    if total > MAX_TILES:
        raise PaftaError(f"Bu ayarla {total:,} karo gerekir; en fazla {MAX_TILES:,}. En yakın düzeyi küçült ya da daha küçük bir alan seç.".replace(",", "."))
    part = path.with_name(path.name + ".yarim")
    part.unlink(missing_ok=True)
    done, kept, errors = 0, 0, []
    db = sqlite3.connect(part)
    try:
        db.execute("create table metadata (name text, value text)")
        db.execute("create table tiles (zoom_level integer, tile_column integer, tile_row integer, tile_data blob)")
        box = transform_bounds(merc, "EPSG:4326", *ext)
        db.executemany("insert into metadata values (?, ?)", [
            ("name", name), ("type", "baselayer" if form == "jpg" else "overlay"), ("version", "1.3"), ("description", "Pafta ile hazırlandı"), ("format", form),
            ("bounds", ",".join(f"{v:.7f}" for v in box)), ("minzoom", str(low)), ("maxzoom", str(high)),
            ("center", f"{(box[0] + box[2]) / 2:.7f},{(box[1] + box[3]) / 2:.7f},{low}"),
            ("attribution", " | ".join(dict.fromkeys(l.attribution for l in layers if l.attribution)))])
        for z in range(low, high + 1):
            side = 2 * WORLD / 2 ** z
            x0, y0, x1, y1 = tile_range(ext, z)
            for ty in range(y0, y1 + 1, BLOCK):
                for tx in range(x0, x1 + 1, BLOCK):
                    nx, ny = min(BLOCK, x1 - tx + 1), min(BLOCK, y1 - ty + 1)
                    report(f"Düzey {z}: {done:,} / {total:,} karo".replace(",", "."))
                    W, H, pad = nx * SIZE + 2 * EDGE, ny * SIZE + 2 * EDGE, EDGE * side / SIZE
                    view = (tx * side - WORLD - pad, WORLD - (ty + ny) * side - pad, (tx + nx) * side - WORLD + pad, WORLD - ty * side + pad)
                    img = QImage(W, H, QImage.Format_ARGB32_Premultiplied)
                    img.fill(Qt.white if form == "jpg" else Qt.transparent)
                    p = QPainter(img)
                    errors += render.draw_map(p, layers, merc, view, W, H, 1.0, False)
                    p.end()
                    alpha = np.frombuffer(img.constBits(), np.uint8).reshape(H, img.bytesPerLine() // 4, 4)[..., 3]
                    rows = []
                    for j in range(ny):
                        for i in range(nx):
                            top, left = EDGE + j * SIZE, EDGE + i * SIZE
                            if form == "png" and not alpha[top:top + SIZE, left:left + SIZE].any():
                                continue
                            data = QByteArray()
                            buf = QBuffer(data)
                            buf.open(QIODevice.WriteOnly)
                            tile = img.copy(left, top, SIZE, SIZE)
                            (tile.convertToFormat(QImage.Format_RGB888) if form == "jpg" else tile).save(buf, form.upper(), 85 if form == "jpg" else -1)
                            rows.append((z, tx + i, 2 ** z - 1 - (ty + j), data.data()))      # satır numarası aşağıdan yukarı
                    db.executemany("insert into tiles values (?, ?, ?, ?)", rows)
                    done, kept = done + nx * ny, kept + len(rows)
        db.execute("create unique index tile_index on tiles (zoom_level, tile_column, tile_row)")
        db.commit()
        db.close()
        if not kept:
            raise PaftaError("Bu alanda çizilecek bir şey yok.")
        part.replace(path)
    except sqlite3.Error as exc:
        raise PaftaError(f"Paket yazılamadı: {exc}") from exc
    except OSError as exc:
        raise PaftaError(f"Paket yazılamadı; dosya başka bir programda açık olabilir.\n{exc}") from exc
    finally:
        db.close()
        part.unlink(missing_ok=True)
    return kept, list(dict.fromkeys(errors))
