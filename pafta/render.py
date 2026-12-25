"""Katmanları bir QPainter üzerine çizer. Ekran, PNG ve PDF aynı kodu kullanır."""
import math

import numpy as np
import pandas as pd
import rasterio
import shapely
from affine import Affine
from pyproj import CRS, Transformer
import shiboken6
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPolygonF, QTransform
from rasterio.enums import ColorInterp, Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject
from rasterio.windows import Window

from . import diagrams, online, symbology
from .edit import evaluate

SELECT = QColor("#00c8e6")
MAX_LABELS = 600
LINE_STYLES = {"düz": Qt.SolidLine, "kesikli": Qt.DashLine, "noktalı": Qt.DotLine, "kesik-nokta": Qt.DashDotLine}
PATTERNS = {"dolu": Qt.SolidPattern, "boş": Qt.NoBrush, "eğik tarama": Qt.BDiagPattern, "çapraz tarama": Qt.DiagCrossPattern,
            "yatay tarama": Qt.HorPattern, "noktalı": Qt.Dense6Pattern}
MARKERS = ["daire", "kare", "üçgen", "baklava", "yıldız", "artı"]


def fill_brush(layer, color, k=1.0):
    style = PATTERNS[layer.pattern]
    if style == Qt.NoBrush:
        return QBrush(Qt.NoBrush)
    c = QColor(color)
    if style == Qt.SolidPattern:
        c.setAlphaF(layer.fill)
    brush = QBrush(c, style)
    brush.setTransform(QTransform.fromScale(k, k))
    return brush


def draw_marker(p, kind, x, y, r):
    if kind == "daire":
        p.drawEllipse(QPointF(x, y), r, r)
    elif kind == "kare":
        p.drawRect(QRectF(x - r * 0.9, y - r * 0.9, r * 1.8, r * 1.8))
    else:
        if kind == "artı":
            t = r / 3
            pts = [(-t, -r), (t, -r), (t, -t), (r, -t), (r, t), (t, t), (t, r), (-t, r), (-t, t), (-r, t), (-r, -t), (-t, -t)]
        elif kind == "yıldız":
            pts = [((r if i % 2 == 0 else r * 0.45) * math.sin(i * math.pi / 5),
                    -(r if i % 2 == 0 else r * 0.45) * math.cos(i * math.pi / 5)) for i in range(10)]
        else:
            n, turn = (3, 0) if kind == "üçgen" else (4, 0)
            pts = [(r * math.sin(turn + i * 2 * math.pi / n), -r * math.cos(turn + i * 2 * math.pi / n)) for i in range(n)]
        p.drawPolygon(QPolygonF([QPointF(x + a, y + b) for a, b in pts]))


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


def _rows(layer, tree, ext):
    """Görünümdeki satırlar; hiçbir kurala uymayanlar çizilmez."""
    rows, off = np.sort(tree.query(shapely.box(*ext))), diagrams.hidden(layer)
    return rows if off is None else rows[~off[rows]]


def draw_vector(p, layer, crs, ext, w, h, k, selection=True):
    kind = layer.symbol["kind"] if layer.symbol else None
    if kind == diagrams.HEAT:
        return diagrams.draw_heat(p, layer, crs, ext, w, h, k)
    _draw_shapes(p, layer, crs, ext, w, h, k, selection)
    if kind == diagrams.DOTS:
        diagrams.draw_dots(p, layer, crs, ext, w, h, k)
    elif kind in (diagrams.PIE, diagrams.BARS):
        diagrams.draw_charts(p, layer, crs, ext, w, h, k)
    return None


def _draw_shapes(p, layer, crs, ext, w, h, k, selection):
    arr, tree, _ = layer.geoms(crs)
    rows = _rows(layer, tree, ext)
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
    sizes = layer.feature_sizes()
    color = lambda i: QColor(colors[i]) if colors is not None else QColor(layer.color)
    dash = LINE_STYLES[layer.line_style]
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
            p.setPen(QPen(c.darker(150), layer.width * k, dash) if layer.width else Qt.NoPen)
            p.setBrush(fill_brush(layer, c, k))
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
            width = layer.width * 1.6 if sizes is None else sizes[i] / 5
            p.setPen(QPen(SELECT if sel[i] else color(i), (width + (2 if sel[i] else 0)) * k, dash))
            p.drawPolyline(_polygon(scr(xy)))

    is_pt = types == 0
    if is_pt.any():
        xy = scr(shapely.get_coordinates(parts[is_pt]))
        order = np.arange(len(xy))
        if sizes is not None:  # küçükler büyüklerin üstünde kalsın
            order = np.argsort(-sizes[own[is_pt]], kind="stable")
        for i, (x, y) in zip(own[is_pt][order], xy[order]):
            r = (layer.size if sizes is None else sizes[i]) * k / 2
            p.setPen(QPen(SELECT if sel[i] else QColor("white"), (2.4 if sel[i] else 0.8) * k))
            p.setBrush(color(i))
            draw_marker(p, layer.marker, x, y, r)


def _middle(g):
    """Çizginin ortasındaki kenarın iki ucu."""
    g = max(shapely.get_parts(g), key=shapely.length)
    c = shapely.get_coordinates(g)
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
    i = min(len(c) - 2, max(0, int(np.searchsorted(run, run[-1] / 2)) - 1))
    return c[i:i + 2]


def _label_along(p, layer, ends, text, font, fm, tw, k, used):
    """Etiketi kenar boyunca, kenarın üstüne ve ters durmayacak biçimde yazar."""
    (x, y), d = ends.mean(0), ends[1] - ends[0]
    if np.hypot(*d) < tw * .6:                       # ölçü kenara sığmıyor
        return False
    angle = np.degrees(np.arctan2(d[1], d[0]))
    angle = angle - 180 if angle >= 89.99 else angle + 180 if angle < -90.01 else angle      # dik yazı sağdan okunur
    turn = QTransform().translate(x, y).rotate(angle)
    area = turn.map(QPolygonF(QRectF(-tw / 2, -fm.ascent() - 2 * k, tw, fm.ascent())))
    if any(area.intersects(QPolygonF(u)) for u in used if u.intersects(area.boundingRect())):
        return False
    used.append(area.boundingRect().adjusted(tw * .1, 0, -tw * .1, 0) if abs(angle) > 10 else area.boundingRect())
    path = QPainterPath()
    path.addText(QPointF(-tw / 2, -3 * k), font, text)
    path = turn.map(path)
    p.setPen(QPen(QColor("white"), 3 * k, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.setBrush(Qt.NoBrush)
    p.drawPath(path)
    p.fillPath(path, QColor(layer.label_color))
    return True


def draw_labels(p, layer, crs, ext, w, h, k, used):
    """Etiketleri yazar. `used`, tüm katmanların ortak dolu alan listesidir; etiketler çakışmaz."""
    if not (layer.label_expr or layer.label_field in layer.gdf):
        return
    arr, tree, _ = layer.geoms(crs)
    rows = _rows(layer, tree, ext)
    if not len(rows):
        return
    sx, sy = w / (ext[2] - ext[0]), h / (ext[3] - ext[1])
    scr = lambda xy: np.column_stack(((xy[:, 0] - ext[0]) * sx, (ext[3] - xy[:, 1]) * sy))
    font = QFont()
    font.setPixelSize(max(1, round(layer.label_size * k)))
    p.setFont(font)
    fm = p.fontMetrics()
    rows = rows[:6000]
    if layer.label_expr:
        values = evaluate(layer.gdf.iloc[rows], layer.label_expr)
    else:
        values = layer.gdf[layer.label_field].iloc[rows]
    sizes, drawn = layer.feature_sizes(), 0
    view = shapely.box(*ext)
    for i, value in zip(rows, values):
        if drawn >= MAX_LABELS or len(used) > 4000:
            break
        text = format_value(value)
        if not text:
            continue
        g = shapely.intersection(arr[i], view) if shapely.is_valid(arr[i]) else arr[i]
        if g.is_empty:
            continue
        tw = fm.horizontalAdvance(text)
        if layer.label_along and shapely.get_dimensions(g) == 1:
            if _label_along(p, layer, scr(_middle(g)), text, font, fm, tw, k, used):
                drawn += 1
            continue
        x, y = scr(shapely.get_coordinates(shapely.point_on_surface(g)))[0]
        size = layer.size if sizes is None else sizes[i]
        dy = -(size / 2 + 3) * k if shapely.get_dimensions(g) == 0 else fm.ascent() / 2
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
        p.fillPath(path, QColor(layer.label_color))


def format_value(v):
    if v is None or v is pd.NA or v is pd.NaT or v != v:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return "Evet" if v else "Hayır"
    if isinstance(v, (float, np.floating)):
        text = f"{v:.6f}".rstrip("0").rstrip(".")
        return text.replace(".", ",") or "0"
    return str(v)


def _source_pixels(src, src_crs, crs, ext, W, H):
    """Görünümün kapladığı bölgeyi ekran çözünürlüğünde okur (varsa piramitleri kullanır)."""
    x = np.linspace(ext[0], ext[2], 21)
    y = np.linspace(ext[1], ext[3], 21)
    gx, gy = (g.ravel() for g in np.meshgrid(x, y))
    if crs is not None and src_crs is not None and crs != src_crs:
        gx, gy = Transformer.from_crs(crs, src_crs, always_xy=True).transform(gx, gy)
    ok = np.isfinite(gx) & np.isfinite(gy)
    if not ok.any():
        return None
    col, row = (~src.transform) @ (gx[ok], gy[ok])
    if crs != src_crs:  # eğrilen kenarlar için pay
        col = np.r_[col, col.min() - np.ptp(col) * 0.02, col.max() + np.ptp(col) * 0.02]
        row = np.r_[row, row.min() - np.ptp(row) * 0.02, row.max() + np.ptp(row) * 0.02]
    if not ok.all():  # görünümün bir bölümü dönüştürülemiyorsa eldeki en geniş alanı oku
        col, row = np.r_[col, 0, src.width], np.r_[row, 0, src.height]
    step = max(np.ptp(col) / W, np.ptp(row) / H, 1e-9)
    c0, c1 = max(0, math.floor(col.min() - 2 * step)), min(src.width, math.ceil(col.max() + 2 * step))
    r0, r1 = max(0, math.floor(row.min() - 2 * step)), min(src.height, math.ceil(row.max() + 2 * step))
    if c0 >= c1 or r0 >= r1:
        return None
    w = max(1, min(c1 - c0, W * 2, math.ceil((c1 - c0) / step)))
    h = max(1, min(r1 - r0, H * 2, math.ceil((r1 - r0) / step)))
    window = Window(c0, r0, c1 - c0, r1 - r0)
    return window, w, h, src.window_transform(window) @ Affine.scale((c1 - c0) / w, (r1 - r0) / h)


def draw_raster(p, layer, crs, ext, w, h):
    W, H = max(1, round(w)), max(1, round(h))
    scale = min(1.0, 2400 / max(W, H))
    W, H = max(1, round(W * scale)), max(1, round(H * scale))
    bands, limits = layer.raster_stretch()
    now = layer.moment_band()
    if now == 0:                                    # zaman çubuğunun aralığında veri yok
        return
    if now:
        bands, limits = [now], limits[:1]
    if layer.water is not None:
        bands, limits = [1, 2], None
    with online.env():
        if layer.online:
            out = _raster_rgba(online.dataset(layer.raster), layer, bands, limits, crs, ext, W, H)
        else:
            with rasterio.open(layer.raster) as src:
                out = _raster_rgba(src, layer, bands, limits, crs, ext, W, H)
    if out is not None:
        img = QImage(out.tobytes(), W, H, W * 4, QImage.Format_RGBA8888).copy()
        p.drawImage(QRectF(0, 0, w, h), img)


def _raster_rgba(src, layer, bands, limits, crs, ext, W, H):
    src_crs = CRS.from_user_input(src.crs) if src.crs else crs
    found = _source_pixels(src, src_crs, crs, ext, W, H)
    if found is None:
        return None
    window, sw, sh, src_tf = found
    cmap = None
    if src.count == 1 and src.dtypes[0] == "uint8":
        try:
            cmap = src.colormap(1)
        except ValueError:
            pass
    smooth = cmap is None and not layer.raster_classes
    method = Resampling.bilinear if smooth else Resampling.nearest
    data = src.read(bands, window=window, out_shape=(len(bands), sh, sw), masked=True, resampling=method)
    mask = np.ma.getmaskarray(data).any(axis=0)
    if ColorInterp.alpha in src.colorinterp:
        mask |= src.read(src.colorinterp.index(ColorInterp.alpha) + 1, window=window, out_shape=(sh, sw)) == 0
    values = data.filled(0).astype("float32")
    mask |= ~np.isfinite(values).all(axis=0)
    values[:, mask] = np.nan
    dst = np.full((len(bands), H, W), np.nan, "float32")
    same = src_crs or CRS.from_epsg(3857)
    # maskeli pikseller NaN olarak taşınır, sonuçta saydam kalır
    reproject(values, dst, src_transform=src_tf, dst_transform=from_bounds(*ext, W, H), src_crs=same,
              dst_crs=crs or same, src_nodata=np.nan, dst_nodata=np.nan, resampling=method)
    out = np.zeros((H, W, 4), np.uint8)
    good = np.isfinite(dst).all(axis=0)
    dst = np.nan_to_num(dst)
    if layer.water is not None:
        from . import flood
        out[:] = flood.color(dst[0], dst[1], layer.water)
        out[~good, 3] = 0
        return out
    if layer.raster_classes:
        for value, _, color in layer.raster_classes:
            c = QColor(color)
            out[np.isclose(dst[0], value) & good] = c.red(), c.green(), c.blue(), 255
        return out
    if cmap:
        lut = np.zeros((256, 4), np.uint8)
        for key, val in cmap.items():
            if 0 <= key < 256:
                lut[key] = val
        out[:] = lut[np.clip(dst[0].round(), 0, 255).astype(np.uint8)]
        out[~good, 3] = 0
        return out
    if len(bands) == 1:
        lo, hi = limits[0]
        lut = symbology.ramp_colors(layer.raster_ramp, 256, layer.raster_reverse)
        out[..., :3] = lut[np.clip((dst[0] - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)]
    else:
        for b in range(3):
            lo, hi = limits[b]
            out[..., b] = np.clip((dst[b] - lo) / (hi - lo) * 255, 0, 255)
    out[..., 3] = np.where(good, 255, 0)
    return out


def draw_map(p, layers, crs, ext, w, h, k=1.0, selection=True):
    """Katman listesi üstten alta sıralıdır; alttan üste çizilir. Hatalı katmanların iletilerini döndürür."""
    errors, failed = [], []
    p.setRenderHint(QPainter.Antialiasing)
    mid = (ext[1] + ext[3]) / 2
    scale = (ext[2] - ext[0]) / w * metres_per_unit(crs, mid) * 96 * k / 0.0254
    shown = [l for l in layers if l.visible and l.kind != "table" and l.in_scale(scale)]
    for layer in reversed(shown):
        p.save()
        p.setOpacity(layer.opacity)
        try:
            if layer.raster:
                draw_raster(p, layer, crs, ext, w, h)
            else:
                draw_vector(p, layer, crs, ext, w, h, k, selection)
        except Exception as exc:  # bir katman bozuksa diğerleri yine çizilsin
            errors.append(f"{layer.name}: {exc}")
            failed.append(layer)
        p.restore()
    # etiketler bütün çizimlerin üstünde; yer kalmazsa üstteki katmanınki yazılır
    used = []
    for layer in shown:
        if layer.raster or layer in failed:
            continue
        p.save()
        p.setOpacity(layer.opacity)
        try:
            draw_labels(p, layer, crs, ext, w, h, k, used)
        except Exception as exc:
            errors.append(f"{layer.name}: {exc}")
        p.restore()
    return errors


def nice_length(metres):
    base = 10 ** math.floor(math.log10(metres))
    return max(m * base for m in (1, 2, 5) if m * base <= metres)


def length_text(m):
    return f"{m / 1000:g} km".replace(".", ",") if m >= 1000 else f"{m:g} m".replace(".", ",")


def draw_attribution(p, layers, w, h, k=1.0):
    """Çevrimiçi kaynakların istediği kaynak bilgisi."""
    text = " | ".join(dict.fromkeys(l.attribution for l in layers if l.visible and l.attribution))
    if not text:
        return
    font = QFont()
    font.setPixelSize(max(1, round(10 * k)))
    p.setFont(font)
    fm = p.fontMetrics()
    text = fm.elidedText(text, Qt.ElideRight, max(1, int(w - 12 * k)))
    box = QRectF(w - fm.horizontalAdvance(text) - 8 * k, h - fm.height() - 4 * k,
                 fm.horizontalAdvance(text) + 8 * k, fm.height() + 4 * k)
    p.fillRect(box, QColor(255, 255, 255, 215))
    p.setPen(QColor("#1c2430"))
    p.drawText(box, Qt.AlignCenter, text)


def swatch(p, layer, color, size, rect, k=1.0):
    """Lejant ve katman listesi için sembol örneği."""
    c = QColor(color)
    kind = layer.geometry_name()
    mid = rect.center()
    if kind == "Çizgi":
        width = layer.width * 1.6 if size is None else size / 5
        p.setPen(QPen(c, min(width * k, rect.height()), LINE_STYLES[layer.line_style]))
        p.drawLine(QPointF(rect.left(), mid.y()), QPointF(rect.right(), mid.y()))
    elif kind == "Nokta":
        p.setPen(QPen(QColor("white"), 0.8 * k))
        p.setBrush(c)
        draw_marker(p, layer.marker, mid.x(), mid.y(), min((size or layer.size) * k / 2, rect.height() * (0.75 if size else 0.5)))
    else:
        p.setPen(QPen(c.darker(150), max(0.6, layer.width) * k, LINE_STYLES[layer.line_style]))
        p.setBrush(fill_brush(layer, c, k))
        p.drawRect(rect)
