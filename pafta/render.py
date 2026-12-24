"""Katmanları bir QPainter üzerine çizer. Ekran, PNG ve PDF aynı kodu kullanır."""
import math

import numpy as np
import pandas as pd
import rasterio
import shapely
import shiboken6
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPolygonF
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.vrt import WarpedVRT

SELECT = QColor("#00c8e6")
MAX_LABELS = 600


def metres_per_unit(crs, y):
    if crs is None:
        return 1.0
    if crs.is_geographic:
        return 111320.0 * max(0.01, math.cos(math.radians(max(-89, min(89, y)))))
    return crs.axis_info[0].unit_conversion_factor or 1.0


def _polygon(xy):
    poly = QPolygonF()
    poly.resize(len(xy))
    if len(xy):
        ptr = shiboken6.getCppPointer(poly.data())[0]
        np.frombuffer(shiboken6.VoidPtr(ptr, len(xy) * 16, True), dtype=np.float64)[:] = xy.ravel()
    return poly


def _split(geoms, owner):
    """(sahip, koordinatlar) çiftleri."""
    xy, idx = shapely.get_coordinates(geoms, return_index=True)
    if not len(xy):
        return
    cuts = np.flatnonzero(np.diff(idx)) + 1
    starts = np.r_[0, cuts]
    for s, part in zip(starts, np.split(xy, cuts)):
        yield owner[idx[s]], part


def draw_vector(p, layer, crs, ext, w, h, k, selection=True):
    arr, tree, _ = layer.geoms(crs)
    rows = np.sort(tree.query(shapely.box(*ext)))
    if not len(rows):
        return
    sx, sy = w / (ext[2] - ext[0]), h / (ext[3] - ext[1])
    scr = lambda xy: np.column_stack(((xy[:, 0] - ext[0]) * sx, (ext[3] - xy[:, 1]) * sy))
    parts, own = shapely.get_parts(arr[rows], return_index=True)
    parts, own2 = shapely.get_parts(parts, return_index=True)  # iç içe koleksiyonlar
    own = rows[own[own2]]
    types = shapely.get_type_id(parts)
    colors = layer.feature_colors()
    sel = layer.selected if selection else np.zeros(len(layer.gdf), dtype=bool)
    color = lambda i: QColor(colors[i]) if colors is not None else QColor(layer.color)
    tol = 0.4 / sx / k

    is_poly = types == 3
    if is_poly.any():
        simple = shapely.simplify(parts[is_poly], tol, preserve_topology=False)
        # ekranda bir pikselden küçülen alanlar kaybolmasın
        gone = shapely.is_empty(simple)
        simple[gone] = shapely.envelope(parts[is_poly][gone])
        rings, ro = shapely.get_rings(simple, return_index=True)
        paths = {}
        for i, xy in _split(rings, own[is_poly][ro]):
            paths.setdefault(i, QPainterPath()).addPolygon(_polygon(scr(xy)))
        for i, path in paths.items():
            c = color(i)
            fill = QColor(c)
            fill.setAlphaF(0.55)
            p.setPen(QPen(c.darker(150), layer.width * k))
            p.setBrush(fill)
            p.drawPath(path)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(SELECT, (layer.width + 2) * k))
        for i, path in paths.items():
            if sel[i]:
                p.drawPath(path)

    is_line = (types == 1) | (types == 2)
    if is_line.any():
        lines = shapely.simplify(parts[is_line], tol, preserve_topology=False)
        p.setBrush(Qt.NoBrush)
        for i, xy in _split(lines, own[is_line]):
            p.setPen(QPen(SELECT if sel[i] else color(i), (layer.width * 1.6 + (2 if sel[i] else 0)) * k))
            p.drawPolyline(_polygon(scr(xy)))

    is_pt = types == 0
    if is_pt.any():
        r = layer.size * k / 2
        xy = scr(shapely.get_coordinates(parts[is_pt]))
        for i, (x, y) in zip(own[is_pt], xy):
            p.setPen(QPen(SELECT if sel[i] else QColor("white"), (2.4 if sel[i] else 0.8) * k))
            p.setBrush(color(i))
            p.drawEllipse(QPointF(x, y), r, r)

    if layer.label_field in layer.gdf:
        _labels(p, layer, arr, rows, ext, scr, k)


def _labels(p, layer, arr, rows, ext, scr, k):
    font = QFont()
    font.setPixelSize(max(1, round(12 * k)))
    p.setFont(font)
    fm = p.fontMetrics()
    values = layer.gdf[layer.label_field]
    used, drawn = [], 0
    view = shapely.box(*ext)
    for i in rows:
        if drawn >= MAX_LABELS or len(used) > 4000:
            break
        if not format_value(values[i]):
            continue
        g = shapely.intersection(arr[i], view) if shapely.is_valid(arr[i]) else arr[i]
        if g.is_empty:
            continue
        x, y = scr(shapely.get_coordinates(shapely.point_on_surface(g)))[0]
        text = format_value(values[i])
        tw = fm.horizontalAdvance(text)
        dy = -(layer.size / 2 + 3) * k if shapely.get_dimensions(g) == 0 else fm.ascent() / 2
        box = QRectF(x - tw / 2, y + dy - fm.ascent(), tw, fm.height())
        if any(box.intersects(u) for u in used):
            continue
        used.append(box)
        drawn += 1
        path = QPainterPath()
        path.addText(QPointF(box.left(), y + dy), font, text)
        p.setPen(QPen(QColor("white"), 3 * k, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.setBrush(Qt.NoBrush)
        p.drawPath(path)
        p.fillPath(path, QColor("#1c2430"))


def format_value(v):
    if v is None or v is pd.NA or v is pd.NaT or v != v:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return "Evet" if v else "Hayır"
    if isinstance(v, (float, np.floating)):
        text = f"{v:.6f}".rstrip("0").rstrip(".")
        return text.replace(".", ",") or "0"
    return str(v)


def draw_raster(p, layer, crs, ext, w, h):
    W, H = max(1, round(w)), max(1, round(h))
    scale = min(1.0, 2400 / max(W, H))
    W, H = max(1, round(W * scale)), max(1, round(H * scale))
    bands, limits = layer.raster_stretch()
    with rasterio.open(layer.raster) as src:
        src_crs = src.crs or (crs.to_wkt() if crs else "EPSG:3857")
        dst = crs.to_wkt() if crs else src_crs
        add_alpha = src.nodata is None and src.count not in (2, 4)
        with WarpedVRT(src, src_crs=src_crs, crs=dst, transform=from_bounds(*ext, W, H), width=W, height=H,
                       resampling=Resampling.bilinear if src.dtypes[0] != "uint8" or src.count >= 3 else Resampling.nearest,
                       add_alpha=add_alpha) as vrt:
            data = vrt.read(bands, masked=True)
            if src.count == 1:
                try:
                    cmap = src.colormap(1)
                except ValueError:
                    cmap = None
            else:
                cmap = None
            mask = vrt.read(vrt.count) if add_alpha else vrt.dataset_mask()
            alpha = np.where(np.ma.getmaskarray(data).any(axis=0), 0, np.where(mask > 0, 255, 0))
    out = np.zeros((H, W, 4), np.uint8)
    if cmap:
        lut = np.zeros((256, 4), np.uint8)
        for key, val in cmap.items():
            if 0 <= key < 256:
                lut[key] = val
        out[..., :3] = lut[np.clip(data[0].filled(0), 0, 255).astype(np.uint8)][..., :3]
    else:
        for b in range(3):
            j = b if len(bands) == 3 else 0
            lo, hi = limits[j]
            v = (data[j].filled(lo).astype(np.float64) - lo) / (hi - lo)
            out[..., b] = np.clip(np.nan_to_num(v) * 255, 0, 255)
    out[..., 3] = alpha
    img = QImage(out.tobytes(), W, H, W * 4, QImage.Format_RGBA8888).copy()
    p.drawImage(QRectF(0, 0, w, h), img)


def draw_map(p, layers, crs, ext, w, h, k=1.0, selection=True):
    """Katman listesi üstten alta sıralıdır; alttan üste çizilir. Hatalı katmanların iletilerini döndürür."""
    errors = []
    p.setRenderHint(QPainter.Antialiasing)
    for layer in reversed(layers):
        if not layer.visible or layer.kind == "table":
            continue
        p.save()
        p.setOpacity(layer.opacity)
        try:
            if layer.raster:
                draw_raster(p, layer, crs, ext, w, h)
            else:
                draw_vector(p, layer, crs, ext, w, h, k, selection)
        except Exception as exc:  # bir katman bozuksa diğerleri yine çizilsin
            errors.append(f"{layer.name}: {exc}")
        p.restore()
    return errors


def nice_length(metres):
    base = 10 ** math.floor(math.log10(metres))
    return max(m * base for m in (1, 2, 5) if m * base <= metres)


def length_text(m):
    return f"{m / 1000:g} km".replace(".", ",") if m >= 1000 else f"{m:g} m".replace(".", ",")


def draw_layout(p, layers, crs, ext, title, w, h, dpi):
    """Yatay sayfa: solda harita; sağda lejant, kuzey oku ve ölçek."""
    mm = dpi / 25.4
    margin, side = 10 * mm, 58 * mm
    p.fillRect(QRectF(0, 0, w, h), Qt.white)

    def text(x, y, width, s, size, bold=False, align=Qt.AlignLeft):
        f = QFont()
        f.setPixelSize(max(1, round(size * mm)))
        f.setBold(bold)
        p.setFont(f)
        p.setPen(QColor("#1c2430"))
        s = p.fontMetrics().elidedText(s, Qt.ElideRight, int(width))
        p.drawText(QRectF(x, y, width, size * 1.6 * mm), int(align | Qt.AlignVCenter), s)

    top = margin
    if title:
        text(margin, margin - 2 * mm, w - 2 * margin, title, 7, True)
        top += 12 * mm
    frame = QRectF(margin, top, w - 2 * margin - side - 5 * mm, h - top - margin)
    cx, cy = (ext[0] + ext[2]) / 2, (ext[1] + ext[3]) / 2
    res = max((ext[2] - ext[0]) / frame.width(), (ext[3] - ext[1]) / frame.height())
    view = (cx - res * frame.width() / 2, cy - res * frame.height() / 2,
            cx + res * frame.width() / 2, cy + res * frame.height() / 2)
    p.save()
    p.setClipRect(frame)
    p.translate(frame.topLeft())
    errors = draw_map(p, layers, crs, view, frame.width(), frame.height(), dpi / 96, selection=False)
    p.restore()
    p.setPen(QPen(QColor("#1c2430"), 0.35 * mm))
    p.setBrush(Qt.NoBrush)
    p.drawRect(frame)

    x, y, bottom = frame.right() + 5 * mm, top, h - margin
    north = QPainterPath(QPointF(x + side / 2, y + 7 * mm))
    for dx, dy in ((4, 21), (0, 17), (-4, 21)):
        north.lineTo(x + side / 2 + dx * mm, y + dy * mm)
    north.closeSubpath()
    p.fillPath(north, QColor("#1c2430"))
    text(x, y, side, "K", 4.5, True, Qt.AlignHCenter)
    y += 27 * mm
    text(x, y, side, "Lejant", 4.5, True)
    y += 9 * mm
    limit = bottom - 30 * mm
    for layer in layers:
        if not layer.visible or layer.kind == "table":
            continue
        rows = [(layer.name, None if layer.cat_field or layer.raster else layer.color, 0)]
        if layer.cat_field:
            rows += [(format_value(v), c, 4) for v, c in layer.cats]
        for name, col, indent in rows:
            if y > limit:
                break
            left = x + indent * mm
            if col:
                c = QColor(col)
                p.setPen(QPen(c.darker(150), 0.25 * mm))
                kind = layer.geometry_name()
                if kind == "Çizgi":
                    p.setPen(QPen(c, 0.8 * mm))
                    p.drawLine(QPointF(left, y + 2.4 * mm), QPointF(left + 6 * mm, y + 2.4 * mm))
                elif kind == "Nokta":
                    p.setBrush(c)
                    p.drawEllipse(QPointF(left + 3 * mm, y + 2.4 * mm), 1.4 * mm, 1.4 * mm)
                else:
                    c.setAlphaF(0.55)
                    p.setBrush(c)
                    p.drawRect(QRectF(left, y + 0.6 * mm, 6 * mm, 3.6 * mm))
                left += 8 * mm
            text(left, y, x + side - left, name, 3)
            y += 6 * mm

    mpp = res * metres_per_unit(crs, cy)
    if mpp > 0:
        length = nice_length(mpp * side * 0.85)
        px = length / mpp
        by = bottom - 17 * mm
        p.fillRect(QRectF(x, by, px / 2, 2 * mm), QColor("#1c2430"))
        p.setPen(QPen(QColor("#1c2430"), 0.25 * mm))
        p.setBrush(Qt.NoBrush)
        p.drawRect(QRectF(x, by, px, 2 * mm))
        text(x, by - 6 * mm, side, length_text(length), 3)
        text(x, by + 3 * mm, side, f"Ölçek 1:{round(mpp * dpi / 0.0254):,}".replace(",", "."), 3)
    text(x, bottom - 6 * mm, side, crs.name if crs else "Koordinat sistemi tanımsız", 2.6)
    return errors
