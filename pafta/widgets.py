"""Harita tuvali, öznitelik tablosu ve ortak pencereler."""

import numpy as np
import pandas as pd
import shapely
from pyproj import Geod, Transformer
from PySide6.QtCore import QAbstractTableModel, QItemSelection, QItemSelectionModel, QModelIndex, QPoint, QPointF, QRect, QRectF, QRunnable, QObject, QSize, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QPainterPath, QColor, QIcon, QImage, QKeySequence, QPainter, QPen, QPixmap, QPolygonF, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QColorDialog, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem, QPlainTextEdit, QPushButton, QSpinBox, QStyledItemDelegate, QTableView, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from . import core, diagrams, edit, gdb, render, symbology, topology


class _DrawSignals(QObject):
    done = Signal(int, object, object, object)


class _Draw(QRunnable):
    """Haritayı arka planda çizer; arayüz bu sırada donmaz."""

    def __init__(self, number, layers, crs, ext, size, ratio, other=None):
        super().__init__()
        self.args, self.other, self.signals = (number, layers, crs, ext, size, ratio), other, _DrawSignals()
        self.setAutoDelete(False)

    def run(self):
        number, layers, crs, ext, size, ratio = self.args
        img, errors = self._paint(layers, crs, ext, size, ratio)
        if self.other is not None:                  # kaydırmalı karşılaştırmanın sağ yanı
            second, more = self._paint(self.other, crs, ext, size, ratio)
            img, errors = (img, second), [*errors, *(e for e in more if e not in errors)]
        self.signals.done.emit(number, img, ext, errors)

    @staticmethod
    def _paint(layers, crs, ext, size, ratio):
        w, h = size
        img = QImage(w, h, QImage.Format_ARGB32_Premultiplied)
        img.fill(QColor("#ffffff"))
        p = QPainter(img)
        try:
            errors = render.draw_map(p, layers, crs, ext, w, h, ratio)
        except Exception as exc:
            errors = [str(exc)]
        p.end()
        return img, errors


FREE = ("zone", "cutline")                          # araç pencereleri için serbest alan ve iki noktalı hat; yakalama yapmaz
DRAWING = ("draw", "split", "profile", *FREE)


class MapCanvas(QWidget):
    moved = Signal(object)          # (x, y) ya da None
    viewChanged = Signal()
    picked = Signal(object, object)  # (xmin, ymin, xmax, ymax), Qt.KeyboardModifiers
    identified = Signal(float, float, float)
    measured = Signal(str)
    failed = Signal(str)
    drawn = Signal(str, object)       # mod, harita noktaları
    vertexPicked = Signal(float, float, float)
    vertexMoved = Signal(int, float, float)
    vertexAdded = Signal(float, float)
    vertexDeleted = Signal(int)
    dragged = Signal(object, object)  # başlangıç, bitiş
    stopAdded = Signal(float, float)
    pointed = Signal(float, float, bool)    # akıllı çizim: yer, dahil mi
    outlineKey = Signal(str)
    modeChanged = Signal(str)
    refreshed = Signal()            # katman, seçim ya da görünüm değişti

    def __init__(self):
        super().__init__()
        self.layers, self.crs = [], None
        self.centre, self.res = (0.0, 0.0), 1.0
        self.mode = "pan"
        self._img = self._img_view = self._img2 = None
        self.swipe, self.curtain, self._pull = None, .5, False      # karşılaştırılan (sol, sağ) katmanlar ve perdenin yeri
        self._drag = self._box = self._drag_from = None
        self._line = []
        self.snapper = None      # (x, y, tolerans) -> (x, y) ya da None
        self.draw_kind = "Polygon"
        self.handles, self.links = np.empty((0, 2)), {}
        self.ghost = None        # taşınan seçimin sınırı
        self.preview, self.dots = None, []  # önerilen sınır ve tıklanan yerler
        self.found = None                   # aranan yer, kısa süre işaretli
        self.track, self.stops = [], []     # rota paneli: çizgiler ve duraklar
        self._grab = self._hover = self._cursor = self._snap = None
        self._timer = QTimer(self, singleShot=True, interval=90)
        self._timer.timeout.connect(self.redraw)
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._pool.setExpiryTimeout(-1)  # açık çevrimiçi bağlantılar iş parçacığında yaşar
        self._job, self._again, self._number = None, False, 0
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(320, 240)
        self.set_mode("pan")

    def _cursor_of(self):
        return {"pan": Qt.OpenHandCursor, "identify": Qt.WhatsThisCursor}.get(self.mode, Qt.CrossCursor)

    def set_mode(self, mode):
        self.mode = mode
        self._line, self._box = [], None
        self._grab = self._hover = self._cursor = self._snap = None
        if mode != "vertex":
            self.set_handles(None)
        self.setCursor(self._cursor_of())
        self.update()
        self.modeChanged.emit(mode)

    def set_swipe(self, pair):
        """İki katmanı perdeyle karşılaştırır; None kapatır."""
        self.swipe, self.curtain, self._pull = pair, .5, False
        if pair is None:
            self._img2 = None
        self.refresh()

    def _on_curtain(self, pos):
        return self.swipe is not None and abs(pos.x() - self.curtain * self.width()) <= 9

    def set_track(self, lines, stops):
        self.track, self.stops = list(lines or []), list(stops)
        self.update()

    def set_preview(self, geom, dots):
        self.preview, self.dots = geom, list(dots)
        self.update()

    def set_handles(self, xy, links=None):
        self.handles = np.empty((0, 2)) if xy is None else np.asarray(xy, float)
        self.links = links or {}
        self._grab = self._hover = None
        self.update()

    def snapped(self, pos):
        xy = self.to_map(pos)
        self._snap = self.snapper(*xy, 10 * self.res) if self.snapper else None
        return self._snap or xy

    def points(self):
        """Çizilmekte olan şeklin köşeleri."""
        return self._line[:-1]

    def set_points(self, pts, done=False):
        """Köşeleri sayıyla girilenlerle değiştirir; yeni köşe görünmüyorsa haritayı oraya kaydırır."""
        self._line = [*pts, pts[-1]] if pts else []
        if pts and not done:
            ext = self.extent()
            if not (ext[0] <= pts[-1][0] <= ext[2] and ext[1] <= pts[-1][1] <= ext[3]):
                self.centre = tuple(pts[-1])
                self.refresh()
        self.update()
        if done:
            self.finish()

    def _near_handle(self, pos):
        if not len(self.handles):
            return None
        x, y = self.to_map(pos)
        d = np.hypot(self.handles[:, 0] - x, self.handles[:, 1] - y)
        i = int(np.nanargmin(d))
        return i if d[i] <= 8 * self.res else None

    def finish(self):
        """Çizimi tamamlar (Enter ya da çift tık)."""
        pts, self._line = self._line[:-1], []
        self._snap = None
        self.update()
        if self.mode in DRAWING and pts:
            self.drawn.emit(self.mode, pts)
        elif self.mode in ("measure", "area") and pts:
            self._line = [*pts, pts[-1]]
            self.measured.emit(self.measure_text())
            self._line = []

    # --- görünüm
    def extent(self):
        w, h = self.width() * self.res / 2, self.height() * self.res / 2
        return (self.centre[0] - w, self.centre[1] - h, self.centre[0] + w, self.centre[1] + h)

    def set_extent(self, ext, pad=1.08):
        if not ext or not np.isfinite(ext).all():
            return
        dx, dy = ext[2] - ext[0], ext[3] - ext[1]
        self.centre = ((ext[0] + ext[2]) / 2, (ext[1] + ext[3]) / 2)
        res = max(dx / max(1, self.width()), dy / max(1, self.height())) * pad
        if res <= 0:  # tek nokta
            res = 1e-5 if self.crs is not None and self.crs.is_geographic else 1.0
        self.res = res
        self.refresh()

    def scale(self):
        return self.res * render.metres_per_unit(self.crs, self.centre[1]) * self.logicalDpiX() / 0.0254

    def set_scale(self, value):
        self.res *= value / self.scale()
        self.refresh()

    def zoom(self, factor, at=None):
        at = at or QPointF(self.width() / 2, self.height() / 2)
        x, y = self.to_map(at)
        self.res = min(1e7, max(1e-10, self.res * factor))
        self.centre = (x - (at.x() - self.width() / 2) * self.res, y + (at.y() - self.height() / 2) * self.res)
        self.refresh(delay=True)

    def to_map(self, pos):
        return (self.centre[0] + (pos.x() - self.width() / 2) * self.res,
                self.centre[1] - (pos.y() - self.height() / 2) * self.res)

    def to_screen(self, x, y):
        return QPointF((x - self.centre[0]) / self.res + self.width() / 2,
                       self.height() / 2 - (y - self.centre[1]) / self.res)

    # --- çizim
    def refresh(self, delay=False):
        self.refreshed.emit()
        self.viewChanged.emit()
        self._timer.start(90 if delay else 0)
        self.update()

    def redraw(self):
        if self.width() < 2 or self.height() < 2:
            return
        if self._job:  # süren çizim bitince güncel görünümle yeniden çizilir
            self._again = True
            return
        ratio = self.devicePixelRatioF()
        self._number += 1
        size = (round(self.width() * ratio), round(self.height() * ratio))
        if self.swipe and not all(any(l is s for l in self.layers) for s in self.swipe):
            self.swipe = self._img2 = None
        sides = [[l.snapshot() for l in self.layers if l is not hide] for hide in ((self.swipe[1], self.swipe[0]) if self.swipe else (None,))]
        self._job = _Draw(self._number, sides[0], self.crs, self.extent(), size, ratio, *sides[1:])
        self._job.signals.done.connect(self._drawn, Qt.QueuedConnection)
        self._pool.start(self._job)

    def _drawn(self, _number, img, ext, errors):
        self._job = None
        self._img, self._img2 = img if isinstance(img, tuple) else (img, None)
        self._img_view = ext
        self.update()
        if errors:
            self.failed.emit("; ".join(errors))
        if self._again:
            self._again = False
            self.redraw()

    @property
    def busy(self):
        return self._job is not None or self._timer.isActive()

    def flash(self, x, y):
        """Bulunan yeri kısa süre işaretler."""
        self.found = (x, y)
        self.update()
        QTimer.singleShot(6000, self, self._unflash)

    def _unflash(self):
        self.found = None
        self.update()

    def _paint_found(self, p):
        c = self.to_screen(*self.found)
        p.setRenderHint(QPainter.Antialiasing)
        p.setBrush(Qt.NoBrush)
        for colour, width in (("#ffffff", 6), ("#d7301f", 3)):
            p.setPen(QPen(QColor(colour), width))
            p.drawEllipse(c, 13, 13)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#d7301f"))
        p.drawEllipse(c, 3, 3)

    def stop(self):
        self._timer.stop()
        self._again = False
        self._pool.waitForDone(30000)

    def _paint_track(self, p):
        for xy in self.track:
            line = QPolygonF([self.to_screen(*q) for q in xy])
            for colour, width in (("#ffffff", 8), ("#1f6fb2", 5)):
                p.setPen(QPen(QColor(colour), width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                p.drawPolyline(line)
        for n, q in enumerate(self.stops, 1):
            c = self.to_screen(*q)
            p.setPen(QPen(QColor("#ffffff"), 2))
            p.setBrush(QColor("#c2410c"))
            p.drawEllipse(c, 10, 10)
            p.drawText(QRectF(c.x() - 12, c.y() - 10, 24, 20), Qt.AlignCenter, str(n))
        p.setBrush(Qt.NoBrush)

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#ffffff"))
        if self._img:
            a = self.to_screen(self._img_view[0], self._img_view[3])
            b = self.to_screen(self._img_view[2], self._img_view[1])
            where = QRect(a.toPoint(), QPoint(round(b.x()) - 1, round(b.y()) - 1))
            p.drawImage(where, self._img)
            if self._img2 is not None and self.swipe:
                self._paint_curtain(p, where)
        render.draw_attribution(p, self.layers, self.width(), self.height())
        if self.found:
            self._paint_found(p)
        if not self.layers:
            p.setPen(QColor("#5b6675"))
            p.drawText(self.rect(), Qt.AlignCenter, "Başlamak için Dosya menüsünden veri aç\nya da dosyayı buraya sürükle.")
        p.setRenderHint(QPainter.Antialiasing)
        self._paint_track(p)
        self._paint_preview(p)
        if self._box:
            p.setPen(QPen(render.SELECT, 1.5))
            p.setBrush(QColor(0, 200, 230, 40))
            p.drawRect(self._box)
        if self._line:
            p.setPen(QPen(QColor("#d0342c"), 2))
            p.setBrush(QColor(208, 52, 44, 30))
            pts = QPolygonF([self.to_screen(*q) for q in self._line])
            filled = self.mode in ("area", "zone") or (self.mode == "draw" and self.draw_kind == "Polygon")
            p.drawPolygon(pts) if filled else p.drawPolyline(pts)
        if self._drag_from and self.ghost and self._cursor:
            dx, dy = np.subtract(self._cursor, self._drag_from)
            a = self.to_screen(self.ghost[0] + dx, self.ghost[3] + dy)
            b = self.to_screen(self.ghost[2] + dx, self.ghost[1] + dy)
            p.setPen(QPen(QColor("#d0342c"), 1.5, Qt.DashLine))
            p.setBrush(Qt.NoBrush)
            p.drawRect(QRectF(a, b))
            p.drawLine(self.to_screen(*self._drag_from), self.to_screen(*self._cursor))
        if self._grab is not None and self._cursor:
            p.setPen(QPen(QColor("#d0342c"), 1.5, Qt.DashLine))
            for j in self.links.get(self._grab, ()):
                p.drawLine(self.to_screen(*self.handles[j]), self.to_screen(*self._cursor))
        if len(self.handles):
            ext = self.extent()
            seen = np.flatnonzero((self.handles[:, 0] >= ext[0]) & (self.handles[:, 0] <= ext[2])
                                  & (self.handles[:, 1] >= ext[1]) & (self.handles[:, 1] <= ext[3]))
            for i in seen[:5000]:
                q = self.to_screen(*self.handles[i])
                p.setPen(QPen(QColor("#1c2430"), 1))
                p.setBrush(QColor("#d0342c") if i == self._hover else QColor("#ffffff"))
                p.drawRect(QRectF(q.x() - 3.5, q.y() - 3.5, 7, 7))
        if self._snap:
            p.setPen(QPen(QColor("#e000c0"), 2))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(self.to_screen(*self._snap), 7, 7)

    def _paint_curtain(self, p, where):
        x = round(self.curtain * self.width())
        p.save()
        p.setClipRect(QRect(x, 0, self.width() - x, self.height()))
        p.drawImage(where, self._img2)
        p.restore()
        for colour, width in (("#1c2430", 5), ("#ffffff", 3)):
            p.setPen(QPen(QColor(colour), width))
            p.drawLine(x, 0, x, self.height())
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        y = self.height() // 2
        p.setPen(QPen(QColor("#1c2430"), 1.5))
        p.setBrush(QColor("#ffffff"))
        p.drawEllipse(QPoint(x, y), 13, 13)
        p.setBrush(QColor("#1c2430"))
        for side in (-1, 1):
            p.drawPolygon(QPolygonF([QPointF(x + side * 9, y), QPointF(x + side * 4, y - 5), QPointF(x + side * 4, y + 5)]))
        fm = p.fontMetrics()
        for layer, right in zip(self.swipe, (False, True)):
            room = (self.width() - x if right else x) - 24
            text = fm.elidedText(layer.name, Qt.ElideRight, max(0, room - 12))
            if room > 50:
                w = fm.horizontalAdvance(text) + 12
                box = QRectF(x + 12 if right else x - 12 - w, 8, w, fm.height() + 6)
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(255, 255, 255, 225))
                p.drawRoundedRect(box, 4, 4)
                p.setPen(QColor("#1c2430"))
                p.drawText(box, Qt.AlignCenter, text)
        p.restore()
        p.setBrush(Qt.NoBrush)

    def _paint_preview(self, p):
        if self.preview is not None:
            path = QPainterPath()
            path.setFillRule(Qt.OddEvenFill)
            for part in shapely.get_parts(self.preview):
                if part.geom_type == "Polygon":
                    for ring in (part.exterior, *part.interiors):
                        path.addPolygon(QPolygonF([self.to_screen(*q) for q in shapely.get_coordinates(ring)]))
                        path.closeSubpath()
            p.setBrush(QColor(224, 0, 192, 70))
            p.setPen(QPen(QColor("#ffffff"), 4))
            p.drawPath(path)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor("#e000c0"), 2))
            p.drawPath(path)
        for x, y, on in self.dots:
            p.setPen(QPen(QColor("#ffffff"), 2))
            p.setBrush(QColor("#1a8f3c" if on else "#d0342c"))
            p.drawEllipse(self.to_screen(x, y), 6, 6)

    def resizeEvent(self, _):
        self.refresh(delay=True)

    # --- fare ve klavye
    def wheelEvent(self, e):
        self.zoom(0.8 ** (e.angleDelta().y() / 120), e.position())

    def mousePressEvent(self, e):
        pos = e.position()
        if e.button() == Qt.LeftButton and self._on_curtain(pos):
            self._pull = True
        elif e.button() == Qt.MiddleButton or (e.button() == Qt.LeftButton and self.mode == "pan"):
            self._drag = (pos, self.centre)
            self.setCursor(Qt.ClosedHandCursor)
        elif e.button() == Qt.LeftButton and self.mode in ("select", "zoom"):
            self._box = QRect(pos.toPoint(), pos.toPoint())
        elif e.button() == Qt.LeftButton and self.mode == "identify":
            self.identified.emit(*self.to_map(pos), 5 * self.res)
        elif e.button() == Qt.LeftButton and self.mode in ("measure", "area"):
            self._line = [*self._line[:-1], self.to_map(pos), self.to_map(pos)]
            self.measured.emit(self.measure_text())
        elif e.button() == Qt.LeftButton and self.mode in DRAWING:
            xy = self.to_map(pos) if self.mode in FREE else self.snapped(pos)
            self._line = [*self._line[:-1], xy, xy]
            if (self.mode == "draw" and self.draw_kind == "Point") or (self.mode == "cutline" and len(self._line) == 3):
                self.finish()
            self.update()
        elif e.button() in (Qt.LeftButton, Qt.RightButton) and self.mode == "outline":
            self.pointed.emit(*self.to_map(pos), e.button() == Qt.LeftButton and not e.modifiers() & Qt.ShiftModifier)
        elif e.button() == Qt.LeftButton and self.mode == "route":
            self.stopAdded.emit(*self.to_map(pos))
        elif e.button() == Qt.LeftButton and self.mode == "vertex":
            self._grab = self._near_handle(pos)
            if self._grab is None:
                self.vertexPicked.emit(*self.to_map(pos), 6 * self.res)
        elif e.button() == Qt.LeftButton and self.mode == "move":
            self._drag_from = self._cursor = self.snapped(pos)
        elif e.button() == Qt.RightButton:
            self._line, self._snap = [], None
            self.update()

    def mouseMoveEvent(self, e):
        pos = e.position()
        self.moved.emit(self.to_map(pos))
        if self._pull:
            self.curtain = min(.99, max(.01, pos.x() / max(1, self.width())))
            self.update()
            return
        if self.swipe is not None and not e.buttons():
            self.setCursor(Qt.SplitHCursor if self._on_curtain(pos) else self._cursor_of())
        if self._drag:
            start, c = self._drag
            self.centre = (c[0] - (pos.x() - start.x()) * self.res, c[1] + (pos.y() - start.y()) * self.res)
            self.update()
        elif self._box:
            self._box.setBottomRight(pos.toPoint())
            self.update()
        elif self.mode in ("measure", "area") and self._line:
            self._line[-1] = self.to_map(pos)
            self.measured.emit(self.measure_text())
            self.update()
        elif self.mode in DRAWING:
            xy = self.to_map(pos) if self.mode in FREE else self.snapped(pos)
            if self._line:
                self._line[-1] = xy
            self.update()
        elif self.mode == "vertex":
            if self._grab is not None:
                self._cursor = self.snapped(pos)
            else:
                self._hover = self._near_handle(pos)
            self.update()
        elif self._drag_from:
            self._cursor = self.snapped(pos)
            self.update()

    def mouseReleaseEvent(self, e):
        if self._pull:
            self._pull = False
        elif self._drag:
            self._drag = None
            self.setCursor(self._cursor_of())
            self.refresh()
        elif self._box:
            box, self._box = self._box.normalized(), None
            if box.width() < 4 and box.height() < 4:
                box = QRect(box.center() - QPoint(4, 4), box.center() + QPoint(4, 4))
                click = True
            else:
                click = False
            a, b = self.to_map(QPointF(box.bottomLeft())), self.to_map(QPointF(box.topRight()))
            if self.mode == "select":
                self.picked.emit((*a, *b), e.modifiers())
            elif click:
                self.zoom(0.5, e.position())
            else:
                self.set_extent((*a, *b), 1.0)
            self.update()
        elif self._grab is not None:
            i, self._grab = self._grab, None
            xy, self._cursor, self._snap = self._cursor, None, None
            self._hover = i
            if xy:
                self.vertexMoved.emit(i, *xy)
            self.update()
        elif self._drag_from:
            start, end = self._drag_from, self._cursor
            self._drag_from = self._cursor = self._snap = None
            if np.hypot(*np.subtract(end, start)) > 2 * self.res:
                self.dragged.emit(start, end)
            self.update()

    def mouseDoubleClickEvent(self, e):
        if e.button() != Qt.LeftButton:
            return
        if self.mode == "vertex":
            if self._near_handle(e.position()) is None and len(self.handles):
                self.vertexAdded.emit(*self.to_map(e.position()))
        elif self._line:
            self.finish()

    def leaveEvent(self, _):
        self.moved.emit(None)

    def keyPressEvent(self, e):
        step = {Qt.Key_Left: (-1, 0), Qt.Key_Right: (1, 0), Qt.Key_Up: (0, 1), Qt.Key_Down: (0, -1)}.get(e.key())
        smart = {Qt.Key_Escape: "cancel", Qt.Key_Return: "accept", Qt.Key_Enter: "accept", Qt.Key_Backspace: "undo", Qt.Key_S: "size"}.get(e.key())
        if smart and self.mode == "outline" and not e.modifiers() & Qt.ControlModifier:
            self.outlineKey.emit(smart)
        elif step:
            self.centre = (self.centre[0] + step[0] * self.width() * self.res / 5,
                           self.centre[1] + step[1] * self.height() * self.res / 5)
            self.refresh(delay=True)
        elif e.key() in (Qt.Key_Plus, Qt.Key_Equal):
            self.zoom(0.8)
        elif e.key() == Qt.Key_Minus:
            self.zoom(1.25)
        elif e.key() == Qt.Key_Escape:
            self._line, self._snap = [], None
            self._grab = self._drag_from = self._cursor = None
            self.update()
        elif e.key() in (Qt.Key_Return, Qt.Key_Enter) and self._line:
            self.finish()
        elif e.key() == Qt.Key_Backspace and len(self._line) > 1:
            self._line = [*self._line[:-2], self._line[-1]] if len(self._line) > 2 else []
            self.update()
        elif e.key() == Qt.Key_Delete and self.mode == "vertex" and self._hover is not None:
            self.vertexDeleted.emit(self._hover)
        else:
            super().keyPressEvent(e)

    def measure_text(self):
        pts = np.array(self._line)
        if self.crs is None:
            d = float(np.hypot(*np.diff(pts, axis=0).T).sum())
            a = shapely.area(shapely.polygons(pts)) if len(pts) > 2 else 0.0
            unit = " birim"
        else:
            lon, lat = Transformer.from_crs(self.crs, 4326, always_xy=True).transform(pts[:, 0], pts[:, 1])
            geod = Geod(ellps="GRS80")
            if not (np.isfinite(lon).all() and np.isfinite(lat).all()):
                return "Bu noktalarda ölçüm yapılamıyor"
            d = geod.line_length(lon, lat)
            a = abs(geod.polygon_area_perimeter(lon, lat)[0]) if len(pts) > 2 else 0.0
            unit = " m"
        fmt = lambda v, n: f"{v:,.{n}f}".replace(",", "\0").replace(".", ",").replace("\0", ".")
        if self.mode == "area":
            return f"Alan: {fmt(a, 1)}{unit}²" + (f" ({fmt(a / 10000, 3)} ha)" if unit == " m" else "")
        return f"Uzunluk: {fmt(d, 2)}{unit}"


class AttributeModel(QAbstractTableModel):
    problem = Signal(str)
    changed = Signal()

    def __init__(self, layer):
        super().__init__()
        self.layer, self.only_selected = layer, False
        self.sort_by = None
        self.rebuild()

    def rebuild(self):
        self.beginResetModel()
        rows = np.arange(len(self.layer.gdf))
        if self.sort_by:
            field, asc = self.sort_by
            col = self.layer.gdf[field]
            try:
                rows = col.sort_values(ascending=asc, kind="stable").index.to_numpy()
            except TypeError:
                rows = col.astype(str).sort_values(ascending=asc, kind="stable").index.to_numpy()
        if self.layer.passed() is not None:
            rows = rows[self.layer.passed()[rows]]
        if self.only_selected:
            rows = rows[self.layer.selected[rows]]
        self.rows, self.fields = rows, self.layer.fields
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.fields)

    def headerData(self, i, orient, role=Qt.DisplayRole):
        if role == Qt.DisplayRole:
            return str(self.fields[i]) if orient == Qt.Horizontal else str(self.rows[i] + 1)

    def data(self, idx, role=Qt.DisplayRole):
        if role in (Qt.DisplayRole, Qt.EditRole):
            row, name = int(self.rows[idx.row()]), self.fields[idx.column()]
            value = self.layer.gdf[name].iat[row]
            if role == Qt.DisplayRole and self.layer.rules and not pd.isna(value):
                rule = self.layer.domain(row, name)
                if rule and rule.codes and value in rule.codes:
                    return str(rule.codes[value])
            return render.format_value(value)
        if role == Qt.TextAlignmentRole and self.layer.gdf[self.fields[idx.column()]].dtype.kind in "iuf":
            return int(Qt.AlignRight | Qt.AlignVCenter)

    def flags(self, idx):
        return super().flags(idx) | Qt.ItemIsEditable

    def setData(self, idx, value, role=Qt.EditRole):
        if role != Qt.EditRole or value == self.data(idx, Qt.EditRole):
            return False
        try:
            self.layer.set_value(int(self.rows[idx.row()]), self.fields[idx.column()], value)
        except core.PaftaError as exc:
            self.problem.emit(str(exc))
            return False
        self.dataChanged.emit(self.index(idx.row(), 0), self.index(idx.row(), len(self.fields) - 1))
        self.changed.emit()
        return True

    def sort(self, col, order=Qt.AscendingOrder):
        if 0 <= col < len(self.fields):
            self.sort_by = (self.fields[col], order == Qt.AscendingOrder)
            self.rebuild()


class CodeDelegate(QStyledItemDelegate):
    """Değer listesi olan hücrelerde açılır liste gösterir."""

    def createEditor(self, parent, option, index):
        m = index.model()
        rule = m.layer.domain(int(m.rows[index.row()]), m.fields[index.column()])
        if not rule or not rule.codes:
            return super().createEditor(parent, option, index)
        box = QComboBox(parent)
        box.addItem("(boş)", "")
        for code, text in rule.codes.items():
            box.addItem(str(text) if str(text) == str(code) else f"{text} ({code})", str(code))
        return box

    def setEditorData(self, editor, index):
        if isinstance(editor, QComboBox):
            editor.setCurrentIndex(max(0, editor.findData(str(index.data(Qt.EditRole) or ""))))
        else:
            super().setEditorData(editor, index)

    def setModelData(self, editor, model, index):
        if isinstance(editor, QComboBox):
            model.setData(index, editor.currentData())
        else:
            super().setModelData(editor, model, index)


class AttributeTable(QWidget):
    selectionEdited = Signal()
    edited = Signal()
    problem = Signal(str)

    def __init__(self):
        super().__init__()
        self.layer = self.model = None
        self._syncing = False
        self.info = QLabel()
        self.only = QCheckBox("Yalnızca seçili satırlar")
        self.only.toggled.connect(self._toggle)
        self.view = QTableView()
        self.view.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.view.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.view.setAlternatingRowColors(True)
        self.view.setItemDelegate(CodeDelegate(self.view))
        self.view.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed)
        head = QHBoxLayout()
        head.addWidget(self.info, 1)
        head.addWidget(self.only)
        box = QVBoxLayout(self)
        box.setContentsMargins(6, 6, 6, 6)
        box.addLayout(head)
        box.addWidget(self.view)

    def set_layer(self, layer):
        self.layer = layer
        if layer is None or layer.gdf is None:
            self.model = None
            self.view.setModel(None)
            self.info.setText("Tablo için bir katman seç.")
            return
        self.view.setSortingEnabled(False)
        self.model = AttributeModel(layer)
        self.model.only_selected = self.only.isChecked()
        self.model.rebuild()
        self.model.problem.connect(self.problem)
        self.model.changed.connect(self.edited)
        self.model.modelReset.connect(self.sync)
        self.view.setModel(self.model)
        self.view.selectionModel().selectionChanged.connect(self._picked)
        self.view.horizontalHeader().setSortIndicator(-1, Qt.AscendingOrder)
        self.view.setSortingEnabled(True)
        self.sync()

    def _toggle(self, on):
        if self.model:
            self.model.only_selected = on
            self.model.rebuild()

    def sync(self):
        """Haritadaki seçimi tabloya yansıtır."""
        if not self.model:
            return
        if self.model.only_selected and not self._syncing:
            want = int(self.layer.selected.sum())
            if want != len(self.model.rows) or not self.layer.selected[self.model.rows].all():
                self.model.rebuild()  # modelReset yeniden buraya döner
                return
        self._syncing = True
        rows = np.flatnonzero(self.layer.selected[self.model.rows]) if len(self.model.rows) else []
        sel, last = QItemSelection(), self.model.columnCount() - 1
        if len(rows) and last >= 0:
            for run in np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1):
                sel.select(self.model.index(int(run[0]), 0), self.model.index(int(run[-1]), last))
        self.view.selectionModel().select(sel, QItemSelectionModel.ClearAndSelect)
        if len(rows) and last >= 0:
            self.view.scrollTo(self.model.index(int(rows[0]), 0))
        self._syncing = False
        self._count()

    def _picked(self, *_):
        if self._syncing or self.model.only_selected:
            return
        mask = np.zeros(len(self.layer.gdf), dtype=bool)
        for r in self.view.selectionModel().selection():
            mask[self.model.rows[r.top():r.bottom() + 1]] = True
        self.layer.selected = mask
        self._count()
        self.selectionEdited.emit()

    def _count(self):
        seen = "" if self.layer.passed() is None else f"{int(self.layer.passed().sum())} / "
        self.info.setText(f"{self.layer.name}: {seen}{len(self.layer.gdf)} kayıt{' (süzülmüş)' if seen else ''}, {int(self.layer.selected.sum())} seçili. "
                          "Değiştirmek için hücreye çift tıkla.")


class ColorButton(QPushButton):
    def __init__(self, color):
        super().__init__()
        self.set(color)
        self.clicked.connect(self._pick)

    def set(self, color):
        self.color = color
        self.setText(color)
        self.setStyleSheet(f"background:{color};color:{'#000' if QColor(color).lightness() > 130 else '#fff'};")

    def _pick(self):
        c = QColorDialog.getColor(QColor(self.color), self, "Renk seç")
        if c.isValid():
            self.set(c.name())


class NumberBox(QDoubleSpinBox):
    """Derece cinsinden küçük değerleri de alan, sondaki sıfırları göstermeyen sayı kutusu."""

    def __init__(self, value):
        super().__init__(decimals=8, minimum=-1e12, maximum=1e12, value=value)

    def textFromValue(self, value):
        text = super().textFromValue(value)
        point = self.locale().decimalPoint()
        return text.rstrip("0").rstrip(point) if point in text else text


class CheckList(QListWidget):
    """İşaretlenen öğelerin sıralı listesi. Sıra sürükleyerek değişir. `items`: (metin, veri, işaretli)"""

    def __init__(self, items):
        super().__init__()
        self.setDragDropMode(QListWidget.InternalMove)
        self.setMaximumHeight(130)
        self.setToolTip("Sırayı değiştirmek için sürükle")
        self.fill(items)

    def fill(self, items):
        self.clear()
        self.data_ = [d for _, d, _ in items]
        for n, (text, _, on) in enumerate(items):
            item = QListWidgetItem(text)
            item.setData(Qt.UserRole, n)  # sürüklerken veri kopyalanmasın diye sıra numarası tutulur
            item.setFlags((item.flags() | Qt.ItemIsUserCheckable) & ~Qt.ItemIsDropEnabled)
            item.setCheckState(Qt.Checked if on else Qt.Unchecked)
            self.addItem(item)

    def chosen(self):
        rows = (self.item(i) for i in range(self.count()))
        return [self.data_[r.data(Qt.UserRole)] for r in rows if r.checkState() == Qt.Checked]


class SaveBox(QWidget):
    """Dosya yolu ve “Gözat” düğmesi."""

    def __init__(self, path, pattern, how="save"):
        super().__init__()
        self.how = how
        self.edit, self.pattern = QLineEdit(path), pattern
        self.confirmed = None
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.edit)
        button = QPushButton("Gözat…", clicked=self.browse)
        button.setAutoDefault(False)
        row.addWidget(button)

    def browse(self):
        if self.how == "folder":
            path = QFileDialog.getExistingDirectory(self, "Klasör", self.edit.text())
        elif self.how == "open":
            path, _ = QFileDialog.getOpenFileName(self, "Dosya seç", self.edit.text(), self.pattern)
        else:
            path, _ = QFileDialog.getSaveFileName(self, "Çıktı dosyası", self.edit.text(), self.pattern)
        if path:
            self.edit.setText(path)
            self.confirmed = path  # üzerine yazma sorusunu dosya penceresi sordu


class FormDialog(QDialog):
    """Alan tanımlarından form kurar: (anahtar, etiket, tür, seçenekler/varsayılan)."""

    helper = None       # ana pencere verir: helper(form) kılavuzda formun konusunu açar
    beside = None       # açık bir kılavuz penceresi var mı
    topic = None        # araç formunda aracın kılavuz sayfası

    def __init__(self, parent, title, fields, note="", ok="Çalıştır"):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(420)
        self.widgets = {}
        form = QFormLayout()
        for key, label, kind, arg in fields:
            if kind == "choice":
                w = QComboBox()
                for text, data in arg:
                    w.addItem(text, data)
            elif kind == "number":
                w = NumberBox(arg)
            elif kind == "check":
                w = QCheckBox(checked=arg)
            elif kind == "password":
                w = QLineEdit(echoMode=QLineEdit.Password)
            elif kind == "color":
                w = ColorButton(arg)
            elif kind == "save":
                w = SaveBox(*arg)
            elif kind == "open":
                w = SaveBox(*arg, how="open")
            elif kind == "folder":
                w = SaveBox(arg, "", how="folder")
            elif kind == "checks":
                w = CheckList(arg)
            elif kind == "lines":
                w = QPlainTextEdit(arg)
                w.setMaximumHeight(90)
            else:
                w = QLineEdit(str(arg or ""))
            self.widgets[key] = w
            form.addRow(label, w)
        box = QVBoxLayout(self)
        if note:
            lab = QLabel(note, wordWrap=True)
            box.addWidget(lab)
        box.addLayout(form)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText(ok)
        buttons.button(QDialogButtonBox.Cancel).setText("Vazgeç")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        if FormDialog.helper:
            buttons.addButton(QDialogButtonBox.Help).setText("Nasıl yapılır?")
            buttons.helpRequested.connect(self.help)
            QShortcut(QKeySequence("F1"), self, activated=self.help)
        box.addWidget(buttons)

    def help(self):
        FormDialog.helper(self)

    def exec(self):
        if FormDialog.beside and FormDialog.beside():      # kılavuz açıkken yalnızca ana pencere kilitlenir; adımlar okunabilir
            self.setWindowModality(Qt.WindowModal)
        return super().exec()

    def values(self):
        out = {}
        for key, w in self.widgets.items():
            if isinstance(w, QComboBox):
                out[key] = w.currentData()
            elif isinstance(w, QDoubleSpinBox):
                out[key] = w.value()
            elif isinstance(w, QCheckBox):
                out[key] = w.isChecked()
            elif isinstance(w, ColorButton):
                out[key] = w.color
            elif isinstance(w, QPlainTextEdit):
                out[key] = w.toPlainText()
            elif isinstance(w, CheckList):
                out[key] = w.chosen()
            elif isinstance(w, SaveBox):
                out[key] = w.edit.text().strip()
            else:
                out[key] = w.text()
        return out


class StyleDialog(QDialog):
    """Sembol, sınıflandırma, etiket ve görünürlük ayarları. Değişiklikler apply() ile yazılır."""

    def __init__(self, parent, layer):
        super().__init__(parent)
        self.setWindowTitle(f"Görünüm: {layer.name}")
        self.resize(480, 560)
        self.layer = layer
        self.vector = layer.kind == "vector"
        tabs = QTabWidget()
        self._general(tabs)
        if self.vector:
            self._symbols(tabs)
            self._labels(tabs)
        elif layer.raster and not layer.online:
            self._raster(tabs)
        box = QVBoxLayout(self)
        box.addWidget(tabs)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Uygula")
        buttons.button(QDialogButtonBox.Cancel).setText("Vazgeç")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        box.addWidget(buttons)
        if self.vector:
            self._mode_changed()

    @staticmethod
    def _combo(items, current=None):
        w = QComboBox()
        for i in items:
            text, data = i if isinstance(i, tuple) else (str(i), i)
            w.addItem(text, data)
        w.setCurrentIndex(max(0, w.findData(current)))
        return w

    def _page(self, tabs, title):
        page = QWidget()
        form = QFormLayout(page)
        tabs.addTab(page, title)
        return form

    def _general(self, tabs):
        l, form = self.layer, self._page(tabs, "Genel")
        self.name = QLineEdit(l.name)
        self.opacity = QDoubleSpinBox(minimum=0, maximum=100, decimals=0, value=l.opacity * 100, suffix=" %")
        big = dict(minimum=0, maximum=1e9, decimals=0, singleStep=1000)
        self.min_scale, self.max_scale = QDoubleSpinBox(**big, value=l.min_scale), QDoubleSpinBox(**big, value=l.max_scale)
        form.addRow("Ad", self.name)
        form.addRow("Görünürlük", self.opacity)
        form.addRow("Bundan uzakta gizle 1:", self.min_scale)
        form.addRow("Bundan yakında gizle 1:", self.max_scale)
        form.addRow(QLabel("0: ölçek sınırı yok"))

    def _symbols(self, tabs):
        l, form = self.layer, self._page(tabs, "Sembol")
        g = l.grad or {}
        numeric = [f for f in l.fields if pd.api.types.is_numeric_dtype(l.gdf[f].dtype) and not pd.api.types.is_bool_dtype(l.gdf[f].dtype)]
        modes = [("Tek sembol", "single")]
        if l.fields:
            modes.append(("Her değere ayrı renk", "category"))
        if numeric:
            modes.append(("Dereceli renk", "color"))
            if l.geometry_name() in ("Nokta", "Çizgi"):
                modes.append(("Dereceli boyut", "size"))
            modes += [(diagrams.TITLES[d], d) for d in (diagrams.PIE, diagrams.BARS)]
            if l.geometry_name() == "Alan":
                modes.append((diagrams.TITLES[diagrams.DOTS], diagrams.DOTS))
        if len(numeric) > 1:
            modes.append((diagrams.TITLES[diagrams.TWO], diagrams.TWO))
        if l.geometry_name() == "Nokta":
            modes.append((diagrams.TITLES[diagrams.HEAT], diagrams.HEAT))
        if l.fields:
            modes.append((diagrams.TITLES[diagrams.RULES], diagrams.RULES))
        s = l.symbol or {}
        chart, colored = {diagrams.PIE, diagrams.BARS}, {diagrams.PIE, diagrams.BARS, diagrams.DOTS}
        self.mode = self._combo(modes, s.get("kind") or ("category" if l.cat_field else g.get("kind", "single")))
        chosen = dict(s["fields"]) if s.get("kind") in colored else {}
        self.parts = QTableWidget(len(numeric), 2)
        self.parts.setHorizontalHeaderLabels(["Alan", "Renk"])
        self.parts.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.parts.setColumnWidth(1, 90)
        for i, f in enumerate(numeric):
            cell = QTableWidgetItem(str(f))
            cell.setData(Qt.UserRole, f)
            cell.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
            cell.setCheckState(Qt.Checked if f in chosen else Qt.Unchecked)
            self.parts.setItem(i, 0, cell)
            self.parts.setCellWidget(i, 1, ColorButton(chosen.get(f, core.PALETTE[i % len(core.PALETTE)])))
        self.chart_size = QDoubleSpinBox(minimum=8, maximum=300, decimals=0, value=s.get("size", 40))
        self.scaled = QCheckBox("Büyüklük değere göre değişsin", checked=s.get("scaled", True))
        self.per = NumberBox(s.get("per", self._dot_value(numeric)))
        self.dot = QDoubleSpinBox(minimum=1, maximum=20, decimals=1, value=s.get("dot", 2.5))
        two = s["fields"] if s.get("kind") == diagrams.TWO else [None, numeric[1] if len(numeric) > 1 else None]
        self.first, self.second = self._combo(numeric, two[0]), self._combo(numeric, two[1])
        self.pair = self._combo(diagrams.PAIRS, s.get("pair"))
        self.radius = QDoubleSpinBox(minimum=2, maximum=200, decimals=0, value=s.get("radius", 25))
        self.weight = self._combo([("Hepsi eşit", None), *[(str(f), f) for f in numeric]], s.get("field"))
        self.rules = QTableWidget(0, 3)
        self.rules.setHorizontalHeaderLabels(["Ad", "Koşul", "Renk"])
        self.rules.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.rules.setColumnWidth(0, 85)
        self.rules.setColumnWidth(2, 90)
        for r in s.get("rules", []):
            self._add_rule(*r)
        add, drop = QPushButton("Kural ekle"), QPushButton("Seçili kuralı sil")
        add.clicked.connect(lambda: self._add_rule())
        drop.clicked.connect(lambda: self.rules.removeRow(self.rules.currentRow()))
        self.rule_buttons = QWidget()
        line = QHBoxLayout(self.rule_buttons)
        line.setContentsMargins(0, 0, 0, 0)
        line.addWidget(add)
        line.addWidget(drop)
        self.rule_note = QLabel('İlk uyan kural geçerlidir. Örnek: [nüfus] > 10000 and [tür] == "il"', wordWrap=True)
        self.others = QCheckBox("Hiçbirine uymayanlar da gri görünsün", checked=s.get("others", True))
        self.cat = self._combo(l.fields, l.cat_field)
        self.field = self._combo(numeric, g.get("field"))
        self.method = self._combo(symbology.METHODS, g.get("method"))
        self.classes = QSpinBox(minimum=2, maximum=12, value=g.get("n", 5))
        self.ramp = QComboBox()
        for name in symbology.RAMPS:
            self.ramp.addItem(ramp_icon(name), name, name)
        self.ramp.setIconSize(QSize(90, 14))
        self.ramp.setCurrentIndex(max(0, self.ramp.findData(g.get("ramp") or s.get("ramp"))))
        self.reverse = QCheckBox("Ters çevir", checked=g.get("reverse", s.get("reverse", False)))
        sizes = g.get("sizes") or [4, 24]
        self.size0 = QDoubleSpinBox(minimum=1, maximum=100, decimals=1, value=sizes[0])
        self.size1 = QDoubleSpinBox(minimum=1, maximum=100, decimals=1, value=sizes[-1])
        self.color = ColorButton(l.color)
        self.width = QDoubleSpinBox(minimum=0, maximum=30, singleStep=0.5, decimals=1, value=l.width)
        self.line_style = self._combo(render.LINE_STYLES, l.line_style)
        self.size = QDoubleSpinBox(minimum=1, maximum=60, decimals=0, value=l.size)
        self.marker = self._combo(render.MARKERS, l.marker)
        self.pattern = self._combo(render.PATTERNS, l.pattern)
        self.fill = QDoubleSpinBox(minimum=0, maximum=100, decimals=0, value=l.fill * 100, suffix=" %")
        kind = l.geometry_name()
        self.rows = {}
        for key, label, w, modes_, when in (
                ("mode", "Gösterim", self.mode, None, True), ("cat", "Alan", self.cat, {"category"}, True),
                ("field", "Sayısal alan", self.field, {"color", "size"}, True),
                ("first", "Birinci alan", self.first, {diagrams.TWO}, True), ("second", "İkinci alan", self.second, {diagrams.TWO}, True),
                ("pair", "Renkler", self.pair, {diagrams.TWO}, True),
                ("radius", "Etki yarıçapı", self.radius, {diagrams.HEAT}, True), ("weight", "Ağırlık", self.weight, {diagrams.HEAT}, True),
                ("chart_size", "En büyük boyut", self.chart_size, chart, True), ("scaled", "", self.scaled, chart, True),
                ("per", "Bir noktanın değeri", self.per, {diagrams.DOTS}, True), ("dot", "Nokta çapı", self.dot, {diagrams.DOTS}, True),
                ("parts", "Alanlar", self.parts, colored, bool(numeric)),
                ("rules", "Kurallar", self.rules, {diagrams.RULES}, True), ("rule_buttons", "", self.rule_buttons, {diagrams.RULES}, True),
                ("rule_note", "", self.rule_note, {diagrams.RULES}, True), ("others", "", self.others, {diagrams.RULES}, True),
                ("method", "Sınıflandırma", self.method, {"color", "size"}, True),
                ("classes", "Sınıf sayısı", self.classes, {"color", "size"}, True),
                ("ramp", "Renk rampası", self.ramp, {"color", diagrams.HEAT}, True), ("reverse", "", self.reverse, {"color", diagrams.HEAT}, True),
                ("size0", "En küçük boyut", self.size0, {"size"}, True), ("size1", "En büyük boyut", self.size1, {"size"}, True),
                ("color", "Renk", self.color, {"single", "size", *colored}, True),
                ("width", "Çizgi kalınlığı", self.width, None, kind != "Nokta"),
                ("line", "Çizgi biçimi", self.line_style, None, kind != "Nokta"),
                ("size", "Nokta boyutu", self.size, {"single", "category", "color", diagrams.RULES, diagrams.TWO, *chart}, kind in ("Nokta", "Karışık")),
                ("marker", "Nokta biçimi", self.marker, None, kind in ("Nokta", "Karışık")),
                ("pattern", "Dolgu", self.pattern, None, kind in ("Alan", "Karışık")),
                ("fill", "Dolgu yoğunluğu", self.fill, None, kind in ("Alan", "Karışık"))):
            if when:
                form.addRow(label, w)
                self.rows[key] = (form, w, modes_)
        self.values = QTableWidget(0, 2)
        self.values.setHorizontalHeaderLabels(["Değer", "Renk"])
        self.values.horizontalHeader().setStretchLastSection(True)
        self.values.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.values.cellDoubleClicked.connect(self._recolor)
        form.addRow(self.values)
        self.cats = [list(c) for c in l.cats]
        self._fill_values()
        self.cat.currentIndexChanged.connect(self._new_categories)
        self.mode.currentIndexChanged.connect(self._mode_changed)

    def _mode_changed(self, *_):
        mode = self.mode.currentData()
        for form, w, modes in self.rows.values():
            form.setRowVisible(w, modes is None or mode in modes)
        self.values.setVisible(mode == "category")
        if mode == "category" and not self.cats:
            self._new_categories()

    def _dot_value(self, numeric):
        """Yaklaşık 5000 nokta çıkaran yuvarlak değer."""
        total = max((float(np.nansum(np.clip(diagrams.numbers(self.layer, f), 0, None))) for f in numeric), default=0)
        return core.round_step(total / 5000) if total > 0 else 1.0

    def _add_rule(self, name=None, text="", color=None):
        n = self.rules.rowCount()
        self.rules.insertRow(n)
        self.rules.setItem(n, 0, QTableWidgetItem(name or f"Kural {n + 1}"))
        self.rules.setItem(n, 1, QTableWidgetItem(text))
        self.rules.setCellWidget(n, 2, ColorButton(color or core.PALETTE[n % len(core.PALETTE)]))

    def _symbol(self, mode):
        """Formdaki özel gösterim ayarı; öbür gösterimlerde None."""
        if mode not in diagrams.TITLES:
            return None
        s = {"kind": mode}
        if mode == diagrams.RULES:
            t = self.rules
            text = lambda r, c: t.item(r, c).text().strip() if t.item(r, c) else ""
            s |= {"rules": [[text(r, 0) or f"Kural {r + 1}", text(r, 1), t.cellWidget(r, 2).color] for r in range(t.rowCount())], "others": self.others.isChecked()}
        elif mode == diagrams.HEAT:
            s |= {"radius": self.radius.value(), "field": self.weight.currentData(), "ramp": self.ramp.currentData(), "reverse": self.reverse.isChecked()}
        elif mode == diagrams.TWO:
            s |= {"fields": [self.first.currentData(), self.second.currentData()], "pair": self.pair.currentData()}
        else:
            t = self.parts
            s["fields"] = [[t.item(r, 0).data(Qt.UserRole), t.cellWidget(r, 1).color] for r in range(t.rowCount()) if t.item(r, 0).checkState() == Qt.Checked]
            s |= {"per": self.per.value(), "dot": self.dot.value()} if mode == diagrams.DOTS else {"size": self.chart_size.value(), "scaled": self.scaled.isChecked()}
        return diagrams.check(self.layer, s)

    def _new_categories(self, *_):
        twin = self.layer.snapshot()
        twin.categorize(self.cat.currentData())
        self.cats = twin.cats
        self._fill_values()

    def _fill_values(self):
        self.values.setRowCount(len(self.cats))
        for i, (v, c) in enumerate(self.cats):
            self.values.setItem(i, 0, QTableWidgetItem(str(v)))
            cell = QTableWidgetItem("çift tıkla")
            cell.setBackground(QColor(c))
            cell.setForeground(QColor("#000" if QColor(c).lightness() > 130 else "#fff"))
            self.values.setItem(i, 1, cell)

    def _recolor(self, row, _col):
        c = QColorDialog.getColor(QColor(self.cats[row][1]), self, "Renk seç")
        if c.isValid():
            self.cats[row][1] = c.name()
            self._fill_values()

    def _labels(self, tabs):
        l, form = self.layer, self._page(tabs, "Etiket")
        self.label = self._combo([("Etiket yok", None), *[(str(f), f) for f in l.fields]], l.label_field)
        self.label_expr = QLineEdit(l.label_expr, placeholderText='[ad] + " (" + metin([kat]) + ")"')
        self.label_size = QDoubleSpinBox(minimum=5, maximum=72, decimals=0, value=l.label_size)
        self.label_color = ColorButton(l.label_color)
        form.addRow("Alan", self.label)
        form.addRow("ya da ifade", self.label_expr)
        form.addRow("Yazı boyu", self.label_size)
        form.addRow("Renk", self.label_color)
        self.label_along = QCheckBox("Çizgi boyunca yaz", checked=l.label_along)
        self.label_along.setVisible(l.geometry_name() == "Çizgi")
        form.addRow(self.label_along)
        form.addRow(QLabel(edit.HELP, wordWrap=True))

    def _raster(self, tabs):
        l, form = self.layer, self._page(tabs, "Renk")
        bands, limits = l.raster_stretch()
        self.single = len(bands) == 1
        with core.rasterio.open(l.raster) as src:
            count, names = src.count, src.descriptions
        self.band_boxes, self.class_table = [], None
        if l.raster_classes:
            self._classes_page(form)
            return
        if count > 1:
            self.bands_mode = QComboBox()
            self.bands_mode.addItem("Üç bant (renkli)", 3)
            self.bands_mode.addItem("Tek bant (renk rampası)", 1)
            if count < 3:
                self.bands_mode.removeItem(0)
            self.bands_mode.setCurrentIndex(max(0, self.bands_mode.findData(len(bands))))
            form.addRow("Gösterim", self.bands_mode)
            for n, text in enumerate(("Kırmızı / tek bant", "Yeşil", "Mavi")):
                w = QComboBox()
                for b in range(1, count + 1):
                    w.addItem(f"{b}. bant" + (f": {names[b - 1]}" if names[b - 1] else ""), b)
                w.setCurrentIndex(w.findData(bands[n]) if n < len(bands) else min(n, count - 1))
                self.band_boxes.append(w)
                form.addRow(text, w)
            self.cut = QDoubleSpinBox(minimum=0, maximum=20, decimals=1, value=2, suffix=" %")
            self.recut = QCheckBox("Kontrastı yeniden hesapla")
            form.addRow("Uçlardan atılan pay", self.cut)
            form.addRow("", self.recut)
        else:
            self.as_classes = QCheckBox("Her değeri ayrı renkle göster (sınıflı veri)")
            form.addRow("", self.as_classes)
        self.ramp = QComboBox()
        for name in symbology.RAMPS:
            self.ramp.addItem(ramp_icon(name), name, name)
        self.ramp.setIconSize(QSize(90, 14))
        self.ramp.setCurrentIndex(max(0, self.ramp.findData(l.raster_ramp)))
        self.reverse = QCheckBox("Ters çevir", checked=l.raster_reverse)
        big = dict(minimum=-1e12, maximum=1e12, decimals=3)
        self.low, self.high = QDoubleSpinBox(**big, value=limits[0][0]), QDoubleSpinBox(**big, value=limits[0][1])
        form.addRow("Renk rampası", self.ramp)
        form.addRow("", self.reverse)
        form.addRow("En düşük değer", self.low)
        form.addRow("En yüksek değer", self.high)

    def _classes_page(self, form):
        self.class_table = t = QTableWidget(len(self.layer.raster_classes), 3)
        t.setHorizontalHeaderLabels(["Değer", "Ad", "Renk"])
        for r, (value, name, color) in enumerate(self.layer.raster_classes):
            cell = QTableWidgetItem(f"{value:g}")
            cell.setFlags(cell.flags() & ~Qt.ItemIsEditable)
            t.setItem(r, 0, cell)
            t.setItem(r, 1, QTableWidgetItem(name))
            t.setCellWidget(r, 2, ColorButton(color))
        t.setColumnWidth(1, 220)
        form.addRow(t)
        self.no_classes = QCheckBox("Renk rampasıyla göster (sınıfları kaldır)")
        form.addRow(self.no_classes)

    def _apply_raster(self, l):
        if self.class_table is not None:
            t = self.class_table
            l.raster_classes = None if self.no_classes.isChecked() else [
                [l.raster_classes[r][0], t.item(r, 1).text(), t.cellWidget(r, 2).color] for r in range(t.rowCount())]
            return
        if self.band_boxes:
            bands = [w.currentData() for w in self.band_boxes[:self.bands_mode.currentData()]]
            if bands != list(l.raster_stretch()[0]) or self.recut.isChecked():
                l.raster_stretch(bands, self.cut.value())
                if len(bands) == 1:
                    l.raster_ramp, l.raster_reverse = self.ramp.currentData(), self.reverse.isChecked()
                return
        elif self.as_classes.isChecked():
            l.raster_classes = core.value_classes(l.raster)
            return
        if len(l.raster_stretch()[0]) == 1:
            if self.high.value() <= self.low.value():
                raise core.PaftaError("En yüksek değer en düşükten büyük olmalı.")
            l.raster_ramp, l.raster_reverse = self.ramp.currentData(), self.reverse.isChecked()
            l.stretch = [list(l.raster_stretch()[0]), [[self.low.value(), self.high.value()]]]

    def apply(self):
        l = self.layer
        if self.vector:
            text = self.label_expr.text().strip()
            if text:
                edit.evaluate(l.gdf.iloc[:50], text)  # hatalı ifade kaydedilmesin
            mode = self.mode.currentData()
            l.symbol = self._symbol(mode)
            if mode in ("color", "size"):
                l.graduate(self.field.currentData(), mode, self.method.currentData(), self.classes.value(),
                           self.ramp.currentData(), self.reverse.isChecked(), (self.size0.value(), self.size1.value()))
            else:
                l.grad = None
                l.cat_field = self.cat.currentData() if mode == "category" else None
                l.cats = self.cats if mode == "category" else []
            l.color, l.width, l.size = self.color.color, self.width.value(), self.size.value()
            l.line_style, l.marker, l.pattern = (w.currentData() for w in (self.line_style, self.marker, self.pattern))
            l.fill = self.fill.value() / 100
            l.label_field, l.label_expr = self.label.currentData(), text
            l.label_along = self.label_along.isChecked()
            l.label_size, l.label_color = int(self.label_size.value()), self.label_color.color
        elif l.raster and not l.online:
            self._apply_raster(l)
        l.name = self.name.text().strip() or l.name
        l.opacity = self.opacity.value() / 100
        l.min_scale, l.max_scale = self.min_scale.value(), self.max_scale.value()


class TopologyDialog(QDialog):
    """Denetlenecek katmanı ve kuralları seçtirir."""

    def __init__(self, parent, layers, current):
        super().__init__(parent)
        self.setWindowTitle("Topoloji denetimi")
        self.setMinimumWidth(460)
        self.layer, self.other = QComboBox(), QComboBox()
        for l in layers:
            self.layer.addItem(l.name, l)
            self.other.addItem(l.name, l)
        self.layer.setCurrentIndex(layers.index(current) if current in layers else 0)
        self.other.setCurrentIndex(1 if len(layers) > 1 and self.layer.currentIndex() == 0 else 0)
        self.boxes = {}
        form = QFormLayout(self)
        form.addRow("Katman", self.layer)
        for key, (title, _dims, _other) in topology.RULES.items():
            self.boxes[key] = QCheckBox(title)
            form.addRow("", self.boxes[key])
        form.addRow("Diğer katman", self.other)
        self.tol = QLineEdit()
        form.addRow("Tolerans", self.tol)
        note = QLabel("Tolerans katmanın birimindedir. Bundan ince örtüşme ve boşluklar hata sayılmaz.", wordWrap=True)
        form.addRow(note)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Denetle")
        buttons.button(QDialogButtonBox.Cancel).setText("Vazgeç")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self.layer.currentIndexChanged.connect(self._refresh)
        for b in self.boxes.values():
            b.toggled.connect(self._need_other)
        self._refresh()

    def _refresh(self):
        l = self.layer.currentData()
        fit = topology.rules_for(l)
        for key, b in self.boxes.items():
            b.setVisible(key in fit)
            b.setChecked(False)
        self.tol.setText(f"{topology.default_tolerance(l.gdf.crs):g}")
        self._need_other()

    def _need_other(self):
        self.other.setEnabled(any(topology.RULES[r][2] for r in self.rules()))

    def rules(self):
        return [k for k, b in self.boxes.items() if b.isChecked()]


class DomainDialog(QDialog):
    """Veritabanındaki değer listelerini düzenler ve seçili katmanın alanlarına bağlar."""
    KINDS = (("Metin", gdb.STRING), ("Tamsayı", gdb.INTEGER), ("Ondalık", gdb.REAL))

    def __init__(self, parent, layer, known):
        super().__init__(parent)
        self.setWindowTitle("Değer listeleri")
        self.resize(560, 520)
        self.layer, self.known = layer, known
        self.pick = QComboBox()
        self.pick.addItem("Yeni liste", None)
        for n in known:
            self.pick.addItem(n, n)
        self.name, self.desc = QLineEdit(), QLineEdit()
        self.kind = QComboBox()
        for text, k in self.KINDS:
            self.kind.addItem(text, k)
        self.text = QPlainTextEdit()
        self.text.setPlaceholderText("Her satıra bir kod:\n1 = Beton\n2 = Ahşap\n\nSayı aralığı için tek satır:\n0 .. 100")
        self.remove = QCheckBox("Bu listeyi veritabanından sil")
        self.links = QTableWidget(len(layer.fields), 2)
        self.links.setHorizontalHeaderLabels(["Alan", "Değer listesi"])
        self.links.horizontalHeader().setStretchLastSection(True)
        self.links.verticalHeader().hide()
        form = QFormLayout()
        for label, w in (("Liste", self.pick), ("Ad", self.name), ("Açıklama", self.desc), ("Tür", self.kind),
                         ("Değerler", self.text), ("", self.remove)):
            form.addRow(label, w)
        one, two = QWidget(), QWidget()
        one.setLayout(form)
        box = QVBoxLayout(two)
        box.addWidget(QLabel(f"“{layer.name}” katmanının alanları hangi listeyi kullansın?", wordWrap=True))
        box.addWidget(self.links)
        tabs = QTabWidget()
        tabs.addTab(one, "Listeler")
        tabs.addTab(two, "Alanlara bağla")
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Uygula")
        buttons.button(QDialogButtonBox.Cancel).setText("Vazgeç")
        buttons.accepted.connect(self._check)
        buttons.rejected.connect(self.reject)
        main = QVBoxLayout(self)
        main.addWidget(tabs)
        main.addWidget(buttons)
        current = layer.rules.fields if layer.rules else {}
        self.start = {}
        for i, f in enumerate(layer.fields):
            item = QTableWidgetItem(str(f))
            item.setFlags(Qt.ItemIsEnabled)
            self.links.setItem(i, 0, item)
            combo = QComboBox()
            combo.addItem("(yok)", "")
            for n in known:
                combo.addItem(n, n)
            self.start[f] = current[f].name if f in current else ""
            combo.setCurrentIndex(max(0, combo.findData(self.start[f])))
            self.links.setCellWidget(i, 1, combo)
        self.pick.currentIndexChanged.connect(self._load)
        self._load()

    def _load(self):
        d = self.known.get(self.pick.currentData())
        for w in (self.name, self.kind):
            w.setEnabled(d is None)
        self.remove.setVisible(d is not None)
        self.remove.setChecked(False)
        self.name.setText(d.name if d else "")
        self.desc.setText(d.description if d else "")
        self.kind.setCurrentIndex(max(0, self.kind.findData(d.type if d else gdb.STRING)))
        lines = [] if d is None else [f"{d.low} .. {d.high}"] if d.is_range else [f"{k} = {v}" for k, v in d.codes.items()]
        self.text.setPlainText("\n".join(lines))
        self._loaded = (self.desc.text(), self.text.toPlainText())

    def domain(self):
        """Formdaki liste; değişiklik yoksa None."""
        old = self.known.get(self.pick.currentData())
        raw = self.text.toPlainText().strip()
        if old and (self.desc.text(), self.text.toPlainText()) == self._loaded or not old and not self.name.text().strip() and not raw:
            return None
        kind = old.type if old else self.kind.currentData()
        cast = {gdb.STRING: str, gdb.REAL: core.to_float}.get(kind, int)
        d = gdb.Domain(self.name.text().strip(), self.desc.text().strip(), kind)
        if not d.name:
            raise core.PaftaError("Listeye bir ad ver.")
        if not old and d.name in self.known:
            raise core.PaftaError(f"“{d.name}” adında bir liste zaten var.")
        try:
            if ".." in raw and "=" not in raw:
                lo, hi = raw.split("..")
                if kind == gdb.STRING:
                    raise core.PaftaError("Aralık yalnızca sayı türündeki listelerde kullanılabilir.")
                d.low, d.high = cast(lo.strip()), cast(hi.strip())
                if d.low > d.high:
                    raise core.PaftaError("Aralığın başı sonundan büyük olamaz.")
            else:
                for line in filter(None, map(str.strip, raw.splitlines())):
                    code, _, text = line.partition("=")
                    d.codes[cast(code.strip())] = text.strip() or code.strip()
        except ValueError as exc:
            raise core.PaftaError(f"Değerler listenin türüne uymuyor: {exc}") from exc
        if not d.codes and d.low is None:
            raise core.PaftaError("En az bir değer gir.")
        return d

    def links_changed(self):
        now = {f: self.links.cellWidget(i, 1).currentData() for i, f in enumerate(self.layer.fields)}
        return {f: n for f, n in now.items() if n != self.start[f]}

    def _check(self):
        try:
            if not self.remove.isChecked() and self.domain() is None and not self.links_changed():
                return self.reject()
            self.accept()
        except core.PaftaError as exc:
            self.parent().error(str(exc))
        return None

    def change(self):
        """Veritabanı kopyasına uygulanacak işlem."""
        gone = self.pick.currentData() if self.remove.isChecked() else None
        d, links = None if gone else self.domain(), self.links_changed()
        table = self.layer.sublayer or self.layer.name
        used = [f for f, n in self.start.items() if n and n == gone and links.get(f, gone) == gone]

        def run(path):
            if d:
                gdb.write_domain(path, d)
            for f, n in links.items():
                gdb.assign_domain(path, table, f, n)
            if gone:
                for f in used:
                    gdb.assign_domain(path, table, f, None)
                gdb.delete_domain(path, gone)
        return run


def ramp_icon(name):
    rgb = symbology.ramp_colors(name, 90)
    img = QImage(90, 14, QImage.Format_RGB32)
    for x, c in enumerate(rgb):
        for y in range(14):
            img.setPixelColor(x, y, QColor(*map(int, c)))
    return QIcon(QPixmap.fromImage(img))
