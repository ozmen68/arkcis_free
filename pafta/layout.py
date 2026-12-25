"""Sayfa düzeni: ölçüler milimetredir. Ekran tasarımcısı, PDF ve PNG aynı çizimi kullanır."""
import base64
import re
from datetime import date

import numpy as np
from PySide6.QtCore import QByteArray, QMarginsF, QPointF, QRectF, QSizeF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPageLayout, QPageSize, QPainter, QPainterPath, QPdfWriter, QPen

from . import diagrams, pdfmap, render
from .core import PaftaError

PAGES = {"A5": (210, 148), "A4": (297, 210), "A3": (420, 297), "A2": (594, 420), "A1": (841, 594), "A0": (1189, 841)}
KINDS = {"map": "Harita", "text": "Metin", "legend": "Lejant", "scalebar": "Ölçek çubuğu", "north": "Kuzey oku",
         "image": "Resim", "box": "Çerçeve", "table": "Tablo"}
INK = QColor("#1c2430")


def page_size(layout):
    w, h = PAGES[layout["page"]]
    return (h, w) if layout["portrait"] else (w, h)


def item(kind, x, y, w, h, **extra):
    base = {"map": {"extent": None, "scale": 0, "hidden": [], "frame": True},
            "text": {"text": "Metin", "size": 5, "bold": False, "align": "sol", "color": "#1c2430"},
            "legend": {"title": "Lejant", "size": 3}, "scalebar": {"map": 0}, "north": {}, "image": {"data": ""},
            "box": {"color": "#1c2430", "fill": ""}, "table": {"layer": "", "fields": [], "size": 3}}[kind]
    return {"kind": kind, "x": x, "y": y, "w": w, "h": h, **base, **extra}


def default(name, title="", extent=None, page="A4", portrait=False, source=""):
    """`source`: projedeki haritanın adı; boşsa ilk harita."""
    layout = {"name": name, "page": page, "portrait": portrait, "items": [], "series": None}
    W, H = page_size(layout)
    m, side = 10, 0 if portrait else 58
    top = m + (12 if title else 0)
    foot = 45 if portrait else 0
    add = layout["items"].append
    ext = list(map(float, extent)) if extent else None
    if portrait:
        add(item("map", m, top, W - 2 * m, H - top - m - foot, extent=ext))
        y = H - m - foot + 4
        add(item("legend", m, y, W - 2 * m - 65, foot - 4))
        add(item("scalebar", W - m - 60, y, 60, 14))
        add(item("text", W - m - 60, y + 16, 40, 8, text="Ölçek {ölçek}\n{koordinat}", size=2.6))
        add(item("north", W - m - 16, y + 18, 16, 20))
    else:
        x = W - m - side
        add(item("map", m, top, W - 2 * m - side - 5, H - top - m, extent=ext))
        add(item("north", x + side / 2 - 8, top, 16, 21))
        add(item("legend", x, top + 25, side, H - top - m - 60))
        add(item("scalebar", x, H - m - 30, side, 14))
        add(item("text", x, H - m - 13, side, 13, text="Ölçek {ölçek}\n{koordinat}", size=2.8))
    if title:
        add(item("text", m, m - 2, W - 2 * m, 11, text=title, size=7, bold=True))
    for it in layout["items"]:
        if source and it["kind"] in ("map", "legend"):
            it["source"] = source
    return layout


class Context:
    """Çizim için gereken proje bilgisi; seri paftada her sayfa için yenilenir."""

    def __init__(self, layers, crs, project="", extent=None, series_name="", page=1, pages=1, fallback=None, sources=None):
        self.layers, self.crs, self.project = layers, crs, project
        self.extent, self.series_name = extent, series_name
        self.page, self.pages, self.fallback = page, pages, fallback
        self.sources = sources or {}  # harita adı -> (katmanlar, koordinat sistemi, görünüm)
        self.errors = []

    def of(self, it):
        """Öğenin gösterdiği proje haritası: (katmanlar, koordinat sistemi, görünüm)"""
        found = self.sources.get((it or {}).get("source"))
        # eski düzenlerde harita adı yok: projenin ilk haritası
        return found or next(iter(self.sources.values()), (self.layers, self.crs, self.fallback))

    def map_extent(self, layout, it, first=True):
        _, crs, fallback = self.of(it)
        ext = (self.extent if first and self.extent else it["extent"]) or fallback or (0, 0, 1, 1)
        cx, cy = (ext[0] + ext[2]) / 2, (ext[1] + ext[3]) / 2
        res = max((ext[2] - ext[0]) / it["w"], (ext[3] - ext[1]) / it["h"])  # harita birimi / mm
        if it["scale"]:
            res = it["scale"] / 1000 / render.metres_per_unit(crs, cy)
        return (cx - res * it["w"] / 2, cy - res * it["h"] / 2, cx + res * it["w"] / 2, cy + res * it["h"] / 2)

    def maps(self, layout):
        return [i for i in layout["items"] if i["kind"] == "map"]

    def scale_of(self, layout, index=0):
        maps = self.maps(layout)
        if not maps:
            return None
        index = min(index, len(maps) - 1)
        ext = self.map_extent(layout, maps[index], index == 0)
        return (ext[2] - ext[0]) / maps[index]["w"] * 1000 * render.metres_per_unit(self.of(maps[index])[1], (ext[1] + ext[3]) / 2)

    def visible(self, layout, it=None):
        maps = self.maps(layout)
        if it is None or it["kind"] != "map":  # lejant, aynı haritayı gösteren ilk öğeye uyar
            name = (it or {}).get("source")
            it = next((m for m in maps if name and m.get("source") == name), it if name else maps[0] if maps else None)
        hidden = set((it or {}).get("hidden", ()))
        return [l for l in self.of(it)[0] if l.visible and l.name not in hidden]

    def fill(self, layout, text):
        scale = self.scale_of(layout)
        crs = self.of((self.maps(layout) or [None])[0])[1]
        values = {"ölçek": f"1:{round(scale):,}".replace(",", ".") if scale else "", "tarih": date.today().strftime("%d.%m.%Y"),
                  "proje": self.project, "koordinat": crs.name if crs else "Koordinat sistemi tanımsız",
                  "pafta": self.series_name, "sayfa": str(self.page), "sayfa_sayısı": str(self.pages)}
        return re.sub(r"\{(\w+)\}", lambda m: values.get(m[1], m[0]), text)


def _font(size, mm, bold=False):
    f = QFont()
    f.setPixelSize(max(1, round(size * mm)))
    f.setBold(bold)
    return f


def draw_item(p, layout, it, ctx, mm, dpi):
    """Öğeyi (0, 0) noktasından başlayarak çizer; `mm` bir milimetrenin piksel karşılığıdır."""
    w, h = it["w"] * mm, it["h"] * mm
    kind = it["kind"]
    if kind == "map":
        first = ctx.maps(layout) and it is ctx.maps(layout)[0]
        ext = ctx.map_extent(layout, it, first)
        layers = ctx.visible(layout, it)
        p.save()
        p.setClipRect(QRectF(0, 0, w, h), Qt.IntersectClip)
        ctx.errors += render.draw_map(p, layers, ctx.of(it)[1], ext, w, h, dpi / 96, selection=False)
        render.draw_attribution(p, layers, w, h, dpi / 96)
        p.restore()
        if it["frame"]:
            p.setPen(QPen(INK, 0.35 * mm))
            p.setBrush(Qt.NoBrush)
            p.drawRect(QRectF(0, 0, w, h))
    elif kind == "text":
        p.setFont(_font(it["size"], mm, it["bold"]))
        p.setPen(QColor(it["color"]))
        align = {"sol": Qt.AlignLeft, "orta": Qt.AlignHCenter, "sağ": Qt.AlignRight}[it["align"]]
        p.drawText(QRectF(0, 0, w, h), int(align | Qt.AlignTop | Qt.TextWordWrap), ctx.fill(layout, it["text"]))
    elif kind == "legend":
        _legend(p, it, ctx.visible(layout, it), w, h, mm, dpi)
    elif kind == "scalebar":
        _scalebar(p, it, ctx.scale_of(layout, it["map"]), w, mm)
    elif kind == "north":
        s = min(w / 16, h / 21)
        path = QPainterPath(QPointF(8 * s, 6 * s))
        for x, y in ((12.5, 20.5), (8, 16.5), (3.5, 20.5)):
            path.lineTo(x * s, y * s)
        path.closeSubpath()
        p.fillPath(path, INK)
        f = QFont()
        f.setPixelSize(max(1, round(5 * s)))
        f.setBold(True)
        p.setFont(f)
        p.setPen(INK)
        p.drawText(QRectF(0, -0.5 * s, 16 * s, 6 * s), Qt.AlignCenter, "K")
    elif kind == "image":
        img = QImage.fromData(QByteArray(base64.b64decode(it["data"])))
        if not img.isNull():
            size = QSizeF(img.size()).scaled(w, h, Qt.KeepAspectRatio)
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            p.drawImage(QRectF((w - size.width()) / 2, (h - size.height()) / 2, size.width(), size.height()), img)
    elif kind == "box":
        p.setPen(QPen(QColor(it["color"]), 0.35 * mm))
        p.setBrush(QColor(it["fill"]) if it["fill"] else Qt.NoBrush)
        p.drawRect(QRectF(0, 0, w, h))
    elif kind == "table":
        _table(p, it, [*ctx.of(it)[0], *(l for s in ctx.sources.values() for l in s[0])], w, h, mm)


def _legend(p, it, layers, w, h, mm, dpi):
    size = it["size"]
    row, y = size * 2 * mm, 0.0

    def text(x, s, bold=False, big=1.0):
        p.setFont(_font(size * big, mm, bold))
        p.setPen(INK)
        s = p.fontMetrics().elidedText(s, Qt.ElideRight, max(1, int(w - x)))
        p.drawText(QRectF(x, y, w - x, row), int(Qt.AlignLeft | Qt.AlignVCenter), s)

    if it["title"]:
        text(0, it["title"], True, 1.4)
        y += row * 1.4
    left = [l for l in layers if l.kind != "table" and not l.online]
    for n, layer in enumerate(left):
        rows = layer.legend()
        if layer.symbol and layer.symbol["kind"] == diagrams.TWO:
            side = row * 3
            if y + row + side > h:
                break
            text(0, layer.name)
            y += row

            def note(x, top, s, base=y):
                p.setPen(INK)
                p.drawText(QRectF(x + 2 * mm, top, max(1, w - x), row), int(Qt.AlignLeft | Qt.AlignVCenter), s)
            diagrams.draw_pair_legend(p, layer, 0, y, side, note)
            y += side + row * .3
            continue
        if layer.raster and not layer.raster_classes and layer.water is None:
            if y + row * 2 > h:
                break
            text(0, layer.name)
            y += row
            bands, limits = layer.raster_stretch()
            if len(bands) == 1:
                lut = render.symbology.ramp_colors(layer.raster_ramp, 64, layer.raster_reverse)
                for i, c in enumerate(lut):
                    p.fillRect(QRectF(i * w * 0.7 / 64, y, w * 0.7 / 64 + 1, row * 0.5), QColor(*map(int, c)))
                y += row * 0.55
                text(0, f"{render.format_value(round(limits[0][0], 2))} – {render.format_value(round(limits[0][1], 2))}")
                y += row
            continue
        for name, color, dim in ([(layer.name, None, None), *rows] if rows else [(layer.name, layer.color, None)]):
            step = max(row, (dim or 0) * dpi / 96 * 1.15 if layer.geometry_name() == "Nokta" else 0)
            if y + step > h:
                text(0, "…") if y + row * 0.5 <= h else None
                return
            if color is None:
                text(0, name)
            else:
                x = 0 if not rows else 3 * mm
                render.swatch(p, layer, color, dim, QRectF(x, y + step / 2 - size * 0.6 * mm, 2 * size * mm, size * 1.2 * mm), dpi / 96)
                y += (step - row) / 2
                text(x + (2 * size + 2) * mm, name)
                y -= (step - row) / 2
            y += step


def _scalebar(p, it, scale, w, mm):
    if not scale or not np.isfinite(scale):
        return
    per_px = scale / 1000 / mm
    metres = render.nice_length(per_px * w * 0.85)
    px = metres / per_px
    p.setFont(_font(3, mm))
    p.setPen(INK)
    for x, label, align in ((0, "0", Qt.AlignLeft), (px, render.length_text(metres), Qt.AlignHCenter)):
        box = QRectF(x, 0, w, 5 * mm) if align == Qt.AlignLeft else QRectF(x - 20 * mm, 0, 40 * mm, 5 * mm)
        p.drawText(box, int(align | Qt.AlignVCenter), label)
    p.setPen(QPen(INK, 0.25 * mm))
    for i in range(4):
        p.setBrush(INK if i % 2 == 0 else QColor("white"))
        p.drawRect(QRectF(i * px / 4, 5.5 * mm, px / 4, 1.8 * mm))


def _cell(v, digits):
    """Hücre yazısı; ondalık sayısı verilmişse sondaki sıfırlar kalır."""
    return f"{v:.{digits}f}".replace(".", ",") if digits is not None and isinstance(v, (float, np.floating)) and np.isfinite(v) else render.format_value(v)


def _table(p, it, layers, w, h, mm):
    layer = next((l for l in layers if l.name == it["layer"] and l.gdf is not None), None)
    if layer is None:
        return
    fields = [f for f in it["fields"] if f in layer.gdf] or layer.fields[:4]
    if not fields:
        return
    row, col = it["size"] * 1.9 * mm, w / len(fields)
    data = layer.subset()
    n = min(len(data), max(0, int(h / row) - 1))
    for r in range(n + 1):
        for c, f in enumerate(fields):
            box = QRectF(c * col, r * row, col, row)
            p.setPen(QPen(QColor("#9aa5b1"), 0.15 * mm))
            p.setBrush(QColor("#e6edf3") if r == 0 else QColor("white"))
            p.drawRect(box)
            p.setFont(_font(it["size"], mm, r == 0))
            p.setPen(INK)
            s = str(f) if r == 0 else _cell(data[f].iat[r - 1], (it.get("digits") or {}).get(f))
            p.drawText(box.adjusted(mm, 0, -mm, 0), int(Qt.AlignLeft | Qt.AlignVCenter),
                       p.fontMetrics().elidedText(s, Qt.ElideRight, max(1, int(col - 2 * mm))))


def draw_page(p, layout, ctx, dpi):
    mm = dpi / 25.4
    W, H = page_size(layout)
    p.fillRect(QRectF(0, 0, W * mm, H * mm), Qt.white)
    p.setRenderHint(QPainter.Antialiasing)
    for it in layout["items"]:
        p.save()
        p.translate(it["x"] * mm, it["y"] * mm)
        draw_item(p, layout, it, ctx, mm, dpi)
        p.restore()


def series_pages(layout, layers, crs, sources=None):
    """Seri paftanın sayfaları: (ad, görünüm)."""
    s = layout["series"]
    first = next((i for i in layout["items"] if i["kind"] == "map"), {})
    sources = sources or {}
    layers, crs, _ = sources.get(first.get("source")) or next(iter(sources.values()), (layers, crs, None))
    layer = next((l for l in layers if l.name == s["layer"]), None)
    if layer is None or layer.kind != "vector":
        raise PaftaError(f"Seri paftanın katmanı projede yok: {s['layer']}")
    bounds = layer.geoms(crs)[2]
    names = layer.gdf[s["field"]].map(render.format_value) if s["field"] in layer.gdf else [str(i + 1) for i in range(len(bounds))]
    out = []
    for name, b in zip(names, bounds):
        if np.isfinite(b).all():
            pad = max(b[2] - b[0], b[3] - b[1]) * s["margin"] / 100
            if pad == 0 and b[2] == b[0]:
                pad = 500 / render.metres_per_unit(crs, b[1])
            out.append((name, (b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad)))
    if s["field"] in layer.gdf:
        # "Pafta 2", "Pafta 10"dan önce gelsin
        out.sort(key=lambda v: [(0, int(t), "") if t.isdigit() else (1, 0, t) for t in re.split(r"(\d+)", v[0]) if t])
    if not out:
        raise PaftaError("Seri pafta katmanında nesne yok.")
    return out


def export(layout, path, layers, crs, project="", fallback=None, dpi=200, progress=None, sources=None):
    """Sayfayı ya da seri paftayı yazar; çizim uyarılarını döndürür."""
    pages = series_pages(layout, layers, crs, sources) if layout["series"] else [("", None)]
    pdf = path.lower().endswith(".pdf")
    if not pdf and len(pages) > 1:
        raise PaftaError("Seri pafta tek dosyada yalnızca PDF olarak alınır.")
    W, H = page_size(layout)
    if pdf:
        dev = QPdfWriter(path)
        dev.setResolution(dpi)
        dev.setTitle(layout["name"])
        dev.setCreator("Pafta")
        dev.setPageLayout(QPageLayout(QPageSize(QSizeF(min(W, H), max(W, H)), QPageSize.Millimeter),
                                      QPageLayout.Portrait if W <= H else QPageLayout.Landscape, QMarginsF(0, 0, 0, 0)))
    else:
        dev = QImage(round(W / 25.4 * dpi), round(H / 25.4 * dpi), QImage.Format_RGB32)
        dev.setDotsPerMeterX(round(dpi / 0.0254))
        dev.setDotsPerMeterY(round(dpi / 0.0254))
    p = QPainter()
    if not p.begin(dev):
        raise PaftaError("Dosya yazılamadı. Başka bir programda açık olabilir.")
    errors, frames = [], []
    try:
        for n, (name, ext) in enumerate(pages, 1):
            if n > 1:
                dev.newPage()
            ctx = Context(layers, crs, project, ext, name, n, len(pages), fallback, sources)
            draw_page(p, layout, ctx, dpi)
            errors += ctx.errors
            frames.append([(it.get("source") or f"Harita {i + 1}", (it["x"], it["y"], it["w"], it["h"]), H, ctx.map_extent(layout, it, i == 0), ctx.of(it)[1])
                           for i, it in enumerate(ctx.maps(layout))])
            if progress:
                progress(n, len(pages))
    finally:
        p.end()
    if pdf:
        del p, dev                                  # dosya kapansın
        pdfmap.mark(path, frames)
    elif not dev.save(path):
        raise PaftaError("Dosya yazılamadı. Klasöre yazma iznini kontrol et.")
    return list(dict.fromkeys(errors))
