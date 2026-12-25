"""Grafik penceresi: çizim, üzerine gelince değer, haritayla ortak seçim, resim ve tablo çıktısı."""
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFormLayout, QFrame, QLabel, QMainWindow, QPushButton, QScrollArea,
                               QSpinBox, QSplitter, QToolTip, QVBoxLayout, QWidget)

from . import charts, core, timestat
from .core import PaftaError
from .timeui import FORMATS, _combo, suggest

SURFACE, INK, SOFT, GRID = QColor("#ffffff"), QColor("#1c2430"), QColor("#5a6570"), QColor("#e6e9ec")
SELECT = QColor("#00c8e6")          # haritadaki seçim rengi
ROW = 24                            # kategori başına en az yükseklik
MAX_DOTS = 60_000


def _ticks(axis, room):
    """(değer, metin) işaretleri. room: sığabilecek işaret sayısı."""
    kind, low, high = axis
    if kind == "time":
        a, b = pd.Timestamp(low, unit="s"), pd.Timestamp(high, unit="s")
        for step, every in (("Saat", 1), ("Saat", 6), ("Gün", 1), ("Hafta", 1), ("Ay", 1), ("Üç ay", 1), ("Yıl", 1), ("Yıl", 2), ("Yıl", 5), ("Yıl", 10), ("Yıl", 25), ("Yıl", 100)):
            try:
                e = timestat.steps(a, b, step, every)
            except PaftaError:
                continue
            e = [t for t in e if a <= t <= b]
            if len(e) <= max(2, room):
                return [(t.timestamp(), t.strftime(FORMATS[step])) for t in e]
        return []
    step = core.round_step((high - low) / max(1, room)) if high > low else 1.0
    while (high - low) / step > max(2, room):
        step = core.round_step(step * 2.5)
    digits = int(max(0, np.ceil(-np.log10(step) - 1e-9)))
    return [(v, core.fmt(v + 0.0, digits)) for v in np.arange(np.ceil(low / step - 1e-9), np.floor(high / step + 1e-9) + 1) * step]


class ChartView(QWidget):
    picked = Signal(object, object)     # satır numaraları, klavye

    def __init__(self):
        super().__init__()
        self.plot, self.error, self.selected = None, "", np.zeros(0, bool)
        self.setMouseTracking(True)
        self.setMinimumSize(360, 260)
        self._start = self._end = self._hover = None

    def show_plot(self, plot, selected, error=""):
        self.plot, self.error, self.selected, self._hover = plot, error, selected, None
        rows = len(plot.y[1]) if plot and plot.y[0] == "cat" else 0
        self.setMinimumHeight(max(260, rows * ROW + 130))
        self.update()

    # --- yerleşim
    def _layout(self, fm, w, h):
        """Çizim alanı ve veri -> ekran dönüşümleri."""
        plot, line = self.plot, fm.height()
        if plot.y[0] == "cat":
            left = min(max([fm.horizontalAdvance(str(n)) for n in plot.y[1]] + [20]) + 14, int(w * .32))
        else:
            left = max([fm.horizontalAdvance(t) for _, t in _ticks(plot.y, 8)] + [20]) + 14
        top = line * 2 + 18 + (line + 8 if plot.legend else 0)
        low = line * 2 + 18
        box = QRectF(left + line + 6, top, max(20, w - left - line - 6 - 24), max(20, h - top - low))
        if plot.kind == "bar":      # uçtaki sayıya yer
            box.setWidth(max(20, box.width() - 40))

        def scale(axis, a, b):
            if axis[0] == "cat":
                return lambda v: a + np.asarray(v, float) / len(axis[1]) * (b - a)
            return lambda v: a + (np.asarray(v, float) - axis[1]) / ((axis[2] - axis[1]) or 1) * (b - a)
        fy = scale(plot.y, box.top(), box.bottom()) if plot.y[0] == "cat" else scale(plot.y, box.bottom(), box.top())
        return box, scale(plot.x, box.left(), box.right()), fy

    def _bar(self, m, fx, fy):
        """İşaretin ekrandaki kutusu; komşularla arasında 2 piksel boşluk kalır."""
        x0, x1, y0, y1 = m.box
        r = QRectF(QPointF(float(fx(x0)), float(fy(y0))), QPointF(float(fx(x1)), float(fy(y1)))).normalized()
        if self.plot.kind in ("bar", "box"):
            thick = min(24.0, r.height() * .72)
            r = QRectF(r.left(), r.center().y() - thick / 2, r.width(), thick)
            return r.adjusted(0, 0, -2 if self.plot.legend and r.width() > 4 else 0, 0)
        if self.plot.kind == "line":        # görünmez dokunma alanı: bütün dilim
            return r
        gap = 1 if r.width() > 4 else 0
        return r.adjusted(gap, gap if self.plot.kind == "heat" else 0, -gap, -gap if self.plot.kind == "heat" else 0)

    # --- çizim
    def paint(self, p, w, h, live=True):
        p.fillRect(QRectF(0, 0, w, h), SURFACE)
        p.setRenderHint(QPainter.Antialiasing)
        plot = self.plot
        if plot is None:
            p.setPen(SOFT)
            p.drawText(QRectF(20, 20, w - 40, h - 40), Qt.AlignCenter | Qt.TextWordWrap, self.error or "Alan seç.")
            return
        fm, line = p.fontMetrics(), p.fontMetrics().height()
        box, fx, fy = self._layout(fm, w, h)
        strong = QFont(p.font())
        strong.setBold(True)
        plain = p.font()
        p.setFont(strong)
        p.setPen(INK)
        p.drawText(QRectF(12, 8, w - 24, line + 4), Qt.AlignLeft | Qt.AlignVCenter, QFontMetrics(strong).elidedText(plot.title, Qt.ElideRight, int(w - 24)))
        p.setFont(plain)
        if plot.legend:
            self._legend(p, 12, line + 16, w - 24)
        self._axes(p, box, fx, fy, w, h)
        p.save()
        p.setClipRect(box.adjusted(-6, -6, 6 + (60 if plot.kind == "bar" else 0), 6))
        sel = self.selected
        for m in plot.marks if plot.kind in ("hist", "bar", "heat") else []:
            self._draw_mark(p, m, self._bar(m, fx, fy), sel)
        for b in plot.boxes:
            self._draw_box(p, b, fx, fy, sel)
        for name, colour, x, y in plot.lines:
            self._draw_line(p, colour, fx(x), fy(y))
        if plot.kind == "line":
            for m in plot.marks:
                if sel[m.rows].any():
                    self._dot(p, float(fx(m.box[0])), float(fy(m.box[2])), SELECT, 5)
        if plot.points:
            self._draw_points(p, fx, fy, sel)
        p.restore()
        self._refs(p, box, fx, fy)
        if live and plot.kind == "line" and self._hover is not None:
            x = float(fx(self._hover.box[0]))
            p.setPen(QPen(SOFT, 1))
            p.drawLine(QPointF(x, box.top()), QPointF(x, box.bottom()))
            self._dot(p, x, float(fy(self._hover.box[2])), QColor(self._hover.color), 5)
        if live and self._start and self._end:
            p.setPen(QPen(SOFT, 1, Qt.DashLine))
            p.setBrush(QColor(0, 200, 230, 40))
            p.drawRect(QRectF(self._start, self._end).normalized())

    def _legend(self, p, x, y, room):
        fm, at = p.fontMetrics(), x
        for i, (name, colour) in enumerate(self.plot.legend):
            text = fm.elidedText(str(name), Qt.ElideRight, 150)
            wide = fm.horizontalAdvance(text) + 34
            if at + wide > x + room:
                p.setPen(SOFT)
                p.drawText(QPointF(at, y + fm.ascent()), "…")
                break
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(colour))
            p.drawRoundedRect(QRectF(at, y + (fm.height() - 11) / 2, 11, 11), 2, 2)
            p.setPen(SOFT)
            p.drawText(QPointF(at + 17, y + fm.ascent()), text)
            at += wide

    def _axes(self, p, box, fx, fy, w, h):
        plot, fm = self.plot, p.fontMetrics()
        line = fm.height()
        p.setBrush(Qt.NoBrush)
        if plot.x[0] == "cat":
            slot = box.width() / len(plot.x[1])
            skip = int(np.ceil((max(fm.horizontalAdvance(str(n)) for n in plot.x[1][:200]) + 6) / slot))
            if skip > 3 and not all(str(n).isdigit() for n in plot.x[1]):       # uzun adlar: seyreltmek yerine kısalt
                skip = max(1, int(np.ceil(34 / slot)))
            for i in range(0, len(plot.x[1]), skip):
                p.setPen(SOFT)
                p.drawText(QRectF(box.left() + i * slot, box.bottom() + 5, slot * skip if skip > 1 else slot, line), (Qt.AlignLeft if skip > 1 else Qt.AlignHCenter) | Qt.AlignVCenter,
                           fm.elidedText(str(plot.x[1][i]), Qt.ElideRight, int(slot * skip - 4)))
        else:
            room = box.width() / (max(fm.horizontalAdvance(t) for _, t in (_ticks(plot.x, 6) or [(0, "00.0000")])) + 26)
            for v, text in _ticks(plot.x, max(2, int(room))):
                x = float(fx(v))
                p.setPen(QPen(GRID, 1))
                p.drawLine(QPointF(x, box.top()), QPointF(x, box.bottom()))
                p.setPen(SOFT)
                wide = fm.horizontalAdvance(text) + 4
                p.drawText(QRectF(min(max(x - wide / 2, 0), w - wide), box.bottom() + 5, wide, line), Qt.AlignCenter, text)
        if plot.y[0] == "cat":
            slot = box.height() / len(plot.y[1])
            skip = max(1, int(np.ceil(line / slot)))
            for i in range(0, len(plot.y[1]), skip):
                p.setPen(INK)
                p.drawText(QRectF(line + 6, box.top() + i * slot, box.left() - line - 14, slot), Qt.AlignRight | Qt.AlignVCenter,
                           fm.elidedText(str(plot.y[1][i]), Qt.ElideRight, int(box.left() - line - 14)))
        else:
            for v, text in _ticks(plot.y, max(2, int(box.height() / (line * 2.4)))):
                y = float(fy(v))
                p.setPen(QPen(GRID, 1))
                p.drawLine(QPointF(box.left(), y), QPointF(box.right(), y))
                p.setPen(SOFT)
                p.drawText(QRectF(0, y - line / 2, box.left() - 8, line), Qt.AlignRight | Qt.AlignVCenter, text)
        p.setPen(SOFT)
        p.drawText(QRectF(box.left(), h - line - 6, box.width(), line), Qt.AlignCenter, fm.elidedText(plot.x_name, Qt.ElideRight, int(box.width())))
        p.save()
        p.translate(4, box.center().y())
        p.rotate(-90)
        p.drawText(QRectF(-box.height() / 2, 0, box.height(), line), Qt.AlignCenter, fm.elidedText(plot.y_name, Qt.ElideRight, int(box.height())))
        p.restore()

    def _draw_mark(self, p, m, r, sel):
        share = sel[m.rows].mean() if len(m.rows) else 0
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(m.color))
        kind = self.plot.kind
        if kind == "heat":
            p.drawRect(r)
            if share:
                p.setPen(QPen(SELECT, 3))
                p.setBrush(Qt.NoBrush)
                p.drawRect(r.adjusted(1.5, 1.5, -1.5, -1.5))
            if p.fontMetrics().horizontalAdvance(m.label) + 8 < r.width() and p.fontMetrics().height() < r.height():
                p.setPen(QColor("white") if m.color in charts.RAMP[6:] else INK)
                p.drawText(r, Qt.AlignCenter, m.label)
            return
        if kind == "bar":
            path, k = QPainterPath(), min(4.0, r.width())
            back = m.box[1] < m.box[0]
            path.addRoundedRect(r, k, k)
            square = r.adjusted(k, 0, 0, 0) if back else r.adjusted(0, 0, -k, 0)
            if m.label or back:
                path.addRect(square)
            else:           # yığının iç parçaları köşesiz
                path = QPainterPath()
                path.addRect(r)
            path.setFillRule(Qt.WindingFill)
            p.drawPath(path)
        else:
            p.drawRect(r)
        if share:
            p.setBrush(SELECT)
            p.drawRect(QRectF(r.left(), r.top(), r.width() * share, r.height()) if kind == "bar" else QRectF(r.left(), r.bottom() - r.height() * share, r.width(), r.height() * share))
        if kind == "bar" and m.label:
            wide = p.fontMetrics().horizontalAdvance(m.label)
            p.setPen(SOFT)
            p.drawText(QRectF(r.left() - wide - 6 if m.box[1] < m.box[0] else r.right() + 6, r.top(), wide + 2, r.height()), Qt.AlignLeft | Qt.AlignVCenter | Qt.TextDontClip, m.label)

    def _draw_box(self, p, b, fx, fy, sel):
        i, *v = b
        low, q1, mid, q3, high = (float(fx(q)) for q in v)
        y, m = float(fy(i + .5)), self.plot.marks[i]
        half = min(12.0, (float(fy(1)) - float(fy(0))) * .36)
        p.setPen(QPen(SOFT, 1.5))
        for a, c in ((low, q1), (q3, high)):
            p.drawLine(QPointF(a, y), QPointF(c, y))
        for a in (low, high):
            p.drawLine(QPointF(a, y - half / 2), QPointF(a, y + half / 2))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(m.color))
        p.drawRect(QRectF(q1, y - half, max(q3 - q1, 1), half * 2))
        share = sel[m.rows].mean()
        if share:
            p.setBrush(SELECT)
            p.drawRect(QRectF(q1, y + half - half * 2 * share, max(q3 - q1, 1), half * 2 * share))
        p.setPen(QPen(SURFACE, 2.5))
        p.drawLine(QPointF(mid, y - half), QPointF(mid, y + half))

    def _draw_line(self, p, colour, x, y):
        p.setPen(QPen(QColor(colour), 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        ok = np.isfinite(y)
        for run in np.split(np.arange(len(x)), np.flatnonzero(np.diff(ok.astype(int))) + 1):
            if ok[run[0]]:
                if len(run) > 1:
                    p.drawPolyline(QPolygonF([QPointF(a, b) for a, b in zip(x[run], y[run])]))
                else:
                    self._dot(p, x[run[0]], y[run[0]], QColor(colour), 4)

    def _dot(self, p, x, y, colour, r):
        p.setPen(QPen(SURFACE, 1.5))
        p.setBrush(colour)
        p.drawEllipse(QPointF(x, y), r, r)

    def _draw_points(self, p, fx, fy, sel):
        x, y, rows, group, colours = self.plot.points
        sx, sy = fx(x), fy(y)
        hit = sel[rows]
        n = len(rows)
        r = 4.5 if n < 2000 else 3 if n < 20000 else 2
        show = np.arange(n)
        if n > MAX_DOTS:        # aynı piksele düşenler bir kez çizilir
            _, show = np.unique((sx.round().astype("int64") << 20) + sy.round().astype("int64") + (group.astype("int64") << 42), return_index=True)
        for g, colour in enumerate(colours):
            c = QColor(colour)
            c.setAlpha(255 if n < 2000 else 150)
            p.setPen(QPen(SURFACE, 1) if n < 2000 else Qt.NoPen)
            p.setBrush(c)
            for i in show[(group[show] == g) & ~hit[show]]:
                p.drawEllipse(QPointF(sx[i], sy[i]), r, r)
        p.setPen(QPen(INK, .8))
        p.setBrush(SELECT)
        for i in np.flatnonzero(hit)[:MAX_DOTS]:
            p.drawEllipse(QPointF(sx[i], sy[i]), r + 1, r + 1)

    def _refs(self, p, box, fx, fy):
        fm, taken = p.fontMetrics(), []
        for ref in self.plot.refs:
            p.setPen(self._dash())
            text = ref[-1]
            wide = fm.horizontalAdvance(text) + 8
            if ref[0] == "x":
                x = float(fx(ref[1]))
                p.drawLine(QPointF(x, box.top()), QPointF(x, box.bottom()))
                left = x + 4 if x + wide < box.right() else x - wide
                spot = QRectF(left, box.top() + 2, wide, fm.height())
            else:
                xs, ys = fx(ref[1]), fy(ref[2])
                p.save()
                p.setClipRect(box)
                p.drawLine(QPointF(xs[0], ys[0]), QPointF(xs[1], ys[1]))
                p.restore()
                up = ys[1] < box.top() + box.height() * .15
                spot = QRectF(box.right() - wide, min(max(ys[1] + (fm.height() * .6 if up else -fm.height() * 1.6), box.top()), box.bottom() - fm.height()), wide, fm.height())
            while any(spot.intersects(o) for o in taken):
                spot.translate(0, fm.height() + 1)
            taken.append(QRectF(spot))
            p.fillRect(spot, QColor(255, 255, 255, 215))
            p.setPen(INK)
            p.drawText(spot, Qt.AlignCenter, text)

    def _dash(self):
        pen = QPen(SOFT, 1.5)
        pen.setDashPattern([4, 2.7])
        return pen

    def paintEvent(self, _):
        self.paint(QPainter(self), self.width(), self.height())

    # --- fare
    def _find(self, area):
        """Kutunun içindeki işaretlerin satırları."""
        plot = self.plot
        _, fx, fy = self._layout(self.fontMetrics(), self.width(), self.height())
        found = [m for m in plot.marks if self._touch(m, fx, fy).intersects(area)]
        dots = np.zeros(0, "int64")
        if plot.points:
            x, y = fx(plot.points[0]), fy(plot.points[1])
            near = 5 if area.width() < 3 and area.height() < 3 else 0
            dots = np.flatnonzero((x >= area.left() - near) & (x <= area.right() + near) & (y >= area.top() - near) & (y <= area.bottom() + near))
            if near and len(dots):
                dots = dots[[np.argmin(np.hypot(x[dots] - area.center().x(), y[dots] - area.center().y()))]]
        return found, dots

    def _touch(self, m, fx, fy):
        r = self._bar(m, fx, fy)
        if self.plot.kind == "line":
            half = (float(fx(m.box[1])) - float(fx(m.box[0]))) / 2
            return QRectF(float(fx(m.box[0])) - half, float(fy(m.box[2])) - 7, max(2 * half, 8), 14)
        return r.adjusted(0, -2, 0, 2) if self.plot.kind == "bar" else r

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self.plot:
            self._start = self._end = e.position()

    def mouseMoveEvent(self, e):
        if self.plot is None:
            return
        if self._start:
            self._end = e.position()
            return self.update()
        q = e.position()
        found, dots = self._find(QRectF(q.x() - .5, q.y() - .5, 1, 1))
        if len(dots):
            x, y, rows, *_ = self.plot.points
            i = dots[0]
            text = f"{self.plot.x_name}: {charts._num(x[i])}" + (f"\n{self.plot.y_name}: {charts._num(y[i])}" if self.plot.y[0] != "cat" else "") + f"\nKayıt {rows[i] + 1}"
            found = []
        else:
            text = found[-1].tip if found else ""
        old, self._hover = self._hover, found[-1] if found else None
        if old is not self._hover:
            self.update()
        QToolTip.showText(e.globalPosition().toPoint(), text, self) if text else QToolTip.hideText()

    def leaveEvent(self, _):
        self._hover = None
        self.update()

    def mouseReleaseEvent(self, e):
        if e.button() != Qt.LeftButton or not self._start or self.plot is None:
            return
        area = QRectF(self._start, e.position()).normalized()
        click = area.width() < 4 and area.height() < 4
        if click:
            area = QRectF(e.position().x() - .5, e.position().y() - .5, 1, 1)
        self._start = self._end = None
        found, dots = self._find(area)
        if click and len(dots):
            rows = self.plot.points[2][dots]
        elif self.plot.points and self.plot.kind != "box":
            rows = self.plot.points[2][dots]
        else:
            parts = [m.rows for m in (found[-1:] if click else found)]
            rows = np.concatenate([*parts, self.plot.points[2][dots] if self.plot.points else np.zeros(0, "int64")]) if parts or len(dots) else np.zeros(0, "int64")
        self.update()
        self.picked.emit(rows.astype("int64"), e.modifiers())


# tür: (başlık, denetimler)
KINDS = {"hist": ("Dağılım (histogram)", ("x", "bins")), "bar": ("Çubuk", ("cat", "how", "value", "split", "order")),
         "scatter": ("Saçılım", ("x", "y", "split", "trend")), "line": ("Zaman çizgisi", ("time", "step", "how", "value", "split")),
         "box": ("Kutu", ("x", "cat0")), "heat": ("Isı tablosu ve takvim", ("cat", "part", "down", "part2", "how", "value")),
         "qq": ("Normal dağılım denetimi", ("x",))}
NAMES = {"x": "Alan", "y": "Dikey alan", "cat": "Kategori", "cat0": "Gruplar", "down": "Satırlar", "time": "Tarih", "part": "Tarih parçası", "part2": "Tarih parçası",
         "how": "Ölçü", "value": "Değer alanı", "split": "Renge göre böl", "bins": "Aralık sayısı", "order": "Sıra", "trend": "", "step": "Adım"}


class ChartWindow(QMainWindow):
    def __init__(self, host, layer):
        super().__init__(host)
        self.host, self.layer, self.plot, self._seen, self._quiet = host, layer, None, None, True
        self.resize(940, 560)
        self.view = ChartView()
        self.view.picked.connect(self.pick)
        self.scroll = QScrollArea(widgetResizable=True, frameShape=QFrame.NoFrame)
        self.scroll.setWidget(self.view)
        self.kind = _combo(wide=16)
        for key, (title, _) in KINDS.items():
            self.kind.addItem(title, key)
        w = self.w = {k: _combo(wide=14) for k in ("x", "y", "cat", "cat0", "down", "time", "part", "part2", "how", "value", "split", "order", "step")}
        w["bins"], w["trend"] = QSpinBox(minimum=0, maximum=200, specialValueText="Kendiliğinden"), QCheckBox("Eğilim çizgisi", checked=True)
        for text, how in charts.MEASURES.items():
            w["how"].addItem(text, how)
        for k in ("part", "part2"):
            w[k].addItem("Yok", None)
            for part in charts.PARTS:
                w[k].addItem(part.capitalize(), part)
        w["order"].addItem("Değere göre", False)
        w["order"].addItem("Ada göre", True)
        w["step"].addItems(timestat.STEPS)
        self.only_seen, self.only_picked = QCheckBox("Yalnızca haritada görünenler"), QCheckBox("Yalnızca seçili kayıtlar")
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.WrapAllRows)
        form.addRow("Grafik", self.kind)
        for k, one in w.items():
            form.addRow(NAMES[k], one)
        self.form = form
        self.info = QLabel(wordWrap=True, textInteractionFlags=Qt.TextSelectableByMouse)
        side = QWidget()
        box = QVBoxLayout(side)
        box.addLayout(form)
        for one in (self.only_seen, self.only_picked, self.info):
            box.addWidget(one)
        box.addStretch()
        for text, fn in (("Resim kaydet…", self.save_image), ("Tabloyu haritaya ekle", self.add_table), ("Tabloyu kaydet…", self.save_table)):
            box.addWidget(QPushButton(text, clicked=lambda _=False, f=fn: f()))
        panel = QScrollArea(widgetResizable=True, frameShape=QFrame.NoFrame)
        panel.setWidget(side)
        split = QSplitter()
        split.addWidget(self.scroll)
        split.addWidget(panel)
        split.setStretchFactor(0, 1)
        split.setSizes([660, 270])
        self.setCentralWidget(split)
        self._fields()
        for one in (self.kind, *w.values()):
            if isinstance(one, QComboBox):
                one.currentIndexChanged.connect(self.draw)
        w["bins"].valueChanged.connect(self.draw)
        for one in (w["trend"], self.only_seen, self.only_picked):
            one.toggled.connect(self.draw)
        self.wait = QTimer(self, singleShot=True, interval=120)
        self.wait.timeout.connect(self.follow)
        host.canvas.refreshed.connect(self.wait.start)
        self._quiet = False
        self.draw()

    def preset(self, kind, **picked):
        self._quiet = True
        self.kind.setCurrentIndex(self.kind.findData(kind))
        for k, v in picked.items():
            i = self.w[k].findText(v) if k == "step" else self.w[k].findData(v)
            self.w[k].setCurrentIndex(max(0, i))
        self._quiet = False
        self.draw()

    def closeEvent(self, e):
        self.host.canvas.refreshed.disconnect(self.wait.start)
        self.wait.stop()
        super().closeEvent(e)

    def _fields(self):
        """Alan listelerini doldurur; önceki seçimler korunur."""
        from pandas.api.types import is_bool_dtype, is_numeric_dtype
        g, self._names = self.layer.gdf, list(self.layer.fields)
        num = [f for f in self.layer.fields if is_numeric_dtype(g[f].dtype) and not is_bool_dtype(g[f].dtype)]
        few = sorted(self.layer.fields, key=lambda f: (g[f].nunique() > 50, f in num))
        when = timestat.time_fields(self.layer)
        was, self._quiet = self._quiet, True
        for k, names, empty in (("x", num, None), ("y", num[1:] + num[:1], None), ("value", num, None), ("cat", few, None), ("down", few[1:] + few[:1], None),
                                ("cat0", few, "Yok"), ("split", few, "Yok"), ("time", when, None)):
            box, keep = self.w[k], self.w[k].currentData()
            box.clear()
            if empty:
                box.addItem(empty, None)
            for f in names:
                box.addItem(str(f), f)
            if keep in names:
                box.setCurrentIndex(box.findData(keep))
        if when and self._seen is None:
            t = timestat.times(g[when[0]])
            self.w["step"].setCurrentText(suggest(t.min(), t.max()))
        if self._seen is None:
            self.kind.setCurrentIndex(self.kind.findData("hist" if num else "bar"))
        self._quiet = was

    def rows(self):
        """Grafiğe giren satırlar: zaman çubuğu her zaman, görünüm ve seçim istenirse."""
        ok = np.ones(len(self.layer.gdf), bool)
        if self.layer.window is not None and self.layer.time_field in self.layer.gdf.columns:
            ok &= self.layer.in_window()
        if self.only_picked.isChecked():
            ok &= self.layer.selected
        if self.only_seen.isChecked() and self.layer.kind == "vector" and self.host.crs is not None:
            b, (x0, y0, x1, y1) = self.layer.geoms(self.host.crs)[2], self.host.canvas.extent()
            with np.errstate(invalid="ignore"):
                ok &= (b[:, 0] <= x1) & (b[:, 2] >= x0) & (b[:, 1] <= y1) & (b[:, 3] >= y0)
        return np.flatnonzero(ok)

    def _state(self):
        view = tuple(self.host.canvas.extent()) if self.only_seen.isChecked() else None
        picked = self.layer.selected.tobytes() if self.only_picked.isChecked() else None
        return id(self.layer.gdf), self.layer.window, view, picked

    def follow(self):
        """Harita değişince: veri aynıysa yalnızca seçim boyanır."""
        if not any(l is self.layer for l in self.host.all_layers()):
            return self.close()
        if self._state() != self._seen:
            if list(self.layer.fields) != self._names:
                self._fields()
            return self.draw()
        self.view.selected = self.layer.selected
        return self.view.update()

    def draw(self, *_):
        if self._quiet:
            return
        key, w = self.kind.currentData(), {k: (b.currentData() if isinstance(b, QComboBox) else None) for k, b in self.w.items()}
        shown = set(KINDS[key][1])
        dates = {self.w["time"].itemData(i) for i in range(self.w["time"].count())}
        if w["how"] == "count":
            shown.discard("value")
        if key == "bar" and w["how"] not in ("count", "sum"):
            shown.discard("split")
        shown -= {p for p, f in (("part", "cat"), ("part2", "down")) if w[f] not in dates}
        for k, one in self.w.items():
            self.form.setRowVisible(one, k in shown)
        value, split = w["value"] if "value" in shown else None, w["split"] if "split" in shown else None
        self.form.labelForField(self.w["cat"]).setText("Sütunlar" if key == "heat" else "Kategori")
        self.form.labelForField(self.w["x"]).setText("Yatay alan" if key == "scatter" else "Alan")
        self.setWindowTitle(f"Grafik: {self.layer.name}")
        self._seen = self._state()
        rows = self.rows()
        g = pd.DataFrame(self.layer.gdf[self.layer.fields]).iloc[rows].reset_index(drop=True)
        self.plot, error = None, ""
        try:
            need = {"hist": "x", "qq": "x", "box": "x", "scatter": "y", "bar": "cat", "heat": "down", "line": "time"}[key]
            if w[need] is None:
                raise PaftaError("Bu grafik için uygun alan yok: " + ("tarih alanı gerekir." if need == "time" else "sayısal alan gerekir." if need in "xy" else "alan gerekir."))
            if not len(g):
                raise PaftaError("Gösterilecek kayıt yok.")
            if key == "hist":
                self.plot = charts.histogram(g, w["x"], self.w["bins"].value())
            elif key == "bar":
                self.plot = charts.bars(g, w["cat"], w["how"], value, split, w["order"])
            elif key == "scatter":
                self.plot = charts.scatter(g, w["x"], w["y"], split, self.w["trend"].isChecked())
            elif key == "line":
                self.plot = charts.over_time(g, w["time"], self.w["step"].currentText(), 1, w["how"], value, split)
            elif key == "box":
                self.plot = charts.box_plot(g, w["x"], w["cat0"])
            elif key == "qq":
                self.plot = charts.normal_qq(g, w["x"])
            else:
                self.plot = charts.heat(g, w["cat"], w["down"], w["part"] if "part" in shown else None, w["part2"] if "part2" in shown else None, w["how"], value)
        except PaftaError as exc:
            error = str(exc)
        if self.plot:           # süzülmüş sıra numaraları katmanın satırlarına çevrilir
            for m in self.plot.marks:
                m.rows = rows[m.rows]
            if self.plot.points:
                x, y, r, *rest = self.plot.points
                self.plot.points = (x, y, rows[r], *rest)
        self.info.setText(self.plot.note if self.plot else "")
        self.view.show_plot(self.plot, self.layer.selected, error)

    def pick(self, rows, keys):
        hit = np.zeros(len(self.layer.gdf), bool)
        hit[rows] = True
        old = self.layer.selected
        self.layer.selected = old | hit if keys & Qt.ShiftModifier else old & ~hit if keys & Qt.ControlModifier else hit
        self.host.selection_from(self.layer)
        self.view.selected = self.layer.selected
        self.view.update()

    # --- çıktı
    def save_image(self, path=None):
        path = path or QFileDialog.getSaveFileName(self, "Resim kaydet", "grafik.png", "PNG (*.png);;SVG (*.svg)")[0]
        if not path or self.plot is None:
            return
        size = QSize(max(700, self.view.width()), max(420, self.view.height()))
        if Path(path).suffix.lower() == ".svg":
            from PySide6.QtSvg import QSvgGenerator
            out = QSvgGenerator()
            out.setFileName(path)
            out.setSize(size)
            out.setViewBox(QRectF(0, 0, size.width(), size.height()))
            p = QPainter(out)
            ok = p.isActive()
        else:
            path = path if path.lower().endswith(".png") else path + ".png"
            out = QImage(size * 2, QImage.Format_RGB32)
            out.setDevicePixelRatio(2)
            p, ok = QPainter(out), True
        if ok:
            p.setFont(self.view.font())
            self.view.paint(p, size.width(), size.height(), False)
        p.end()
        if not ok or isinstance(out, QImage) and not out.save(path):
            return self.host.error(f"Resim yazılamadı: {path}")
        self.host.message.setText(f"Grafik kaydedildi: {path}")

    def add_table(self):
        if self.plot is not None:
            self.host.add_layers([core.Layer(self.plot.title[:60], gpd.GeoDataFrame(self.plot.table.copy(), geometry=[None] * len(self.plot.table)))])

    def save_table(self, path=None):
        path = path or QFileDialog.getSaveFileName(self, "Tabloyu kaydet", "grafik.csv", "CSV (*.csv)")[0]
        if path and self.plot is not None:
            try:
                self.plot.table.to_csv(path, index=False, encoding="utf-8-sig")
            except OSError as exc:
                self.host.error(f"Tablo yazılamadı: {exc}")
