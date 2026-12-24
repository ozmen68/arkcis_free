"""Harita tuvali, öznitelik tablosu ve ortak pencereler."""

import numpy as np
import shapely
from pyproj import Geod, Transformer
from PySide6.QtCore import QAbstractTableModel, QItemSelection, QItemSelectionModel, QModelIndex, QPoint, QPointF, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFormLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QTableView, QVBoxLayout, QWidget)

from . import core, render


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

    def __init__(self):
        super().__init__()
        self.layers, self.crs = [], None
        self.centre, self.res = (0.0, 0.0), 1.0
        self.mode = "pan"
        self._img = self._img_view = None
        self._drag = self._box = self._drag_from = None
        self._line = []
        self.snapper = None      # (x, y, tolerans) -> (x, y) ya da None
        self.draw_kind = "Polygon"
        self.handles, self.links = np.empty((0, 2)), {}
        self.ghost = None        # taşınan seçimin sınırı
        self._grab = self._hover = self._cursor = self._snap = None
        self._timer = QTimer(self, singleShot=True, interval=90)
        self._timer.timeout.connect(self.redraw)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(320, 240)
        self.set_mode("pan")

    def set_mode(self, mode):
        self.mode = mode
        self._line, self._box = [], None
        self._grab = self._hover = self._cursor = self._snap = None
        if mode != "vertex":
            self.set_handles(None)
        self.setCursor({"pan": Qt.OpenHandCursor, "identify": Qt.WhatsThisCursor}.get(mode, Qt.CrossCursor))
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
        if self.mode in ("draw", "split") and pts:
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
        self.viewChanged.emit()
        self._timer.start(90 if delay else 0)
        self.update()

    def redraw(self):
        if self.width() < 2 or self.height() < 2:
            return
        ratio = self.devicePixelRatioF()
        img = QImage(round(self.width() * ratio), round(self.height() * ratio), QImage.Format_ARGB32_Premultiplied)
        img.fill(QColor("#ffffff"))
        p = QPainter(img)
        errors = render.draw_map(p, self.layers, self.crs, self.extent(), img.width(), img.height(), ratio)
        p.end()
        self._img, self._img_view = img, self.extent()
        self.update()
        if errors:
            self.failed.emit("; ".join(errors))

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#ffffff"))
        if self._img:
            a = self.to_screen(self._img_view[0], self._img_view[3])
            b = self.to_screen(self._img_view[2], self._img_view[1])
            p.drawImage(QRect(a.toPoint(), QPoint(round(b.x()) - 1, round(b.y()) - 1)), self._img)
        if not self.layers:
            p.setPen(QColor("#5b6675"))
            p.drawText(self.rect(), Qt.AlignCenter, "Başlamak için Dosya menüsünden veri aç\nya da dosyayı buraya sürükle.")
        p.setRenderHint(QPainter.Antialiasing)
        if self._box:
            p.setPen(QPen(render.SELECT, 1.5))
            p.setBrush(QColor(0, 200, 230, 40))
            p.drawRect(self._box)
        if self._line:
            p.setPen(QPen(QColor("#d0342c"), 2))
            p.setBrush(QColor(208, 52, 44, 30))
            pts = QPolygonF([self.to_screen(*q) for q in self._line])
            filled = self.mode == "area" or (self.mode == "draw" and self.draw_kind == "Polygon")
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

    def resizeEvent(self, _):
        self.refresh(delay=True)

    # --- fare ve klavye
    def wheelEvent(self, e):
        self.zoom(0.8 ** (e.angleDelta().y() / 120), e.position())

    def mousePressEvent(self, e):
        pos = e.position()
        if e.button() == Qt.MiddleButton or (e.button() == Qt.LeftButton and self.mode == "pan"):
            self._drag = (pos, self.centre)
            self.setCursor(Qt.ClosedHandCursor)
        elif e.button() == Qt.LeftButton and self.mode in ("select", "zoom"):
            self._box = QRect(pos.toPoint(), pos.toPoint())
        elif e.button() == Qt.LeftButton and self.mode == "identify":
            self.identified.emit(*self.to_map(pos), 5 * self.res)
        elif e.button() == Qt.LeftButton and self.mode in ("measure", "area"):
            self._line = [*self._line[:-1], self.to_map(pos), self.to_map(pos)]
            self.measured.emit(self.measure_text())
        elif e.button() == Qt.LeftButton and self.mode in ("draw", "split"):
            xy = self.snapped(pos)
            self._line = [*self._line[:-1], xy, xy]
            if self.mode == "draw" and self.draw_kind == "Point":
                self.finish()
            self.update()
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
        elif self.mode in ("draw", "split"):
            xy = self.snapped(pos)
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
        if self._drag:
            self._drag = None
            mode = self.mode
            self.setCursor({"pan": Qt.OpenHandCursor, "identify": Qt.WhatsThisCursor}.get(mode, Qt.CrossCursor))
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
        if step:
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
            return render.format_value(self.layer.gdf[self.fields[idx.column()]].iat[self.rows[idx.row()]])
        if role == Qt.TextAlignmentRole and self.layer.gdf[self.fields[idx.column()]].dtype.kind in "iuf":
            return int(Qt.AlignRight | Qt.AlignVCenter)

    def flags(self, idx):
        return super().flags(idx) | Qt.ItemIsEditable

    def setData(self, idx, value, role=Qt.EditRole):
        if role != Qt.EditRole or value == self.data(idx):
            return False
        try:
            self.layer.set_value(int(self.rows[idx.row()]), self.fields[idx.column()], value)
        except core.PaftaError as exc:
            self.problem.emit(str(exc))
            return False
        self.dataChanged.emit(idx, idx)
        self.changed.emit()
        return True

    def sort(self, col, order=Qt.AscendingOrder):
        if 0 <= col < len(self.fields):
            self.sort_by = (self.fields[col], order == Qt.AscendingOrder)
            self.rebuild()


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
        self.info.setText(f"{self.layer.name}: {len(self.layer.gdf)} kayıt, {int(self.layer.selected.sum())} seçili. "
                          "Değiştirmek için hücreye çift tıkla.")


class FormDialog(QDialog):
    """Alan tanımlarından form kurar: (anahtar, etiket, tür, seçenekler/varsayılan)."""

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
                w = QDoubleSpinBox(decimals=3, minimum=-1e9, maximum=1e9, value=arg)
            elif kind == "check":
                w = QCheckBox(checked=arg)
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
        box.addWidget(buttons)

    def values(self):
        out = {}
        for key, w in self.widgets.items():
            if isinstance(w, QComboBox):
                out[key] = w.currentData()
            elif isinstance(w, QDoubleSpinBox):
                out[key] = w.value()
            elif isinstance(w, QCheckBox):
                out[key] = w.isChecked()
            else:
                out[key] = w.text()
        return out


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
        from PySide6.QtWidgets import QColorDialog
        c = QColorDialog.getColor(QColor(self.color), self, "Renk seç")
        if c.isValid():
            self.set(c.name())


class StyleDialog(QDialog):
    def __init__(self, parent, layer):
        super().__init__(parent)
        self.setWindowTitle(f"Görünüm: {layer.name}")
        self.setMinimumWidth(380)
        self.layer = layer
        form = QFormLayout()
        self.name = QLineEdit(layer.name)
        form.addRow("Ad", self.name)
        self.opacity = QDoubleSpinBox(minimum=0, maximum=100, decimals=0, value=layer.opacity * 100, suffix=" %")
        form.addRow("Görünürlük", self.opacity)
        self.vector = layer.kind == "vector"
        if self.vector:
            self.color = ColorButton(layer.color)
            self.width = QDoubleSpinBox(minimum=0, maximum=30, singleStep=0.5, decimals=1, value=layer.width)
            self.size = QDoubleSpinBox(minimum=1, maximum=60, decimals=0, value=layer.size)
            self.cat, self.label = QComboBox(), QComboBox()
            self.cat.addItem("Tek renk", None)
            self.label.addItem("Etiket yok", None)
            for f in layer.fields:
                self.cat.addItem(str(f), f)
                self.label.addItem(str(f), f)
            self.cat.setCurrentIndex(max(0, self.cat.findData(layer.cat_field)))
            self.label.setCurrentIndex(max(0, self.label.findData(layer.label_field)))
            form.addRow("Renk", self.color)
            form.addRow("Çizgi kalınlığı", self.width)
            if layer.geometry_name() in ("Nokta", "Karışık"):
                form.addRow("Nokta boyutu", self.size)
            form.addRow("Alana göre renklendir", self.cat)
            form.addRow("Etiket", self.label)
        box = QVBoxLayout(self)
        box.addLayout(form)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Uygula")
        buttons.button(QDialogButtonBox.Cancel).setText("Vazgeç")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        box.addWidget(buttons)

    def apply(self):
        l = self.layer
        l.name = self.name.text().strip() or l.name
        l.opacity = self.opacity.value() / 100
        if self.vector:
            l.color, l.width, l.size = self.color.color, self.width.value(), self.size.value()
            l.label_field = self.label.currentData()
            if self.cat.currentData() != l.cat_field:
                l.categorize(self.cat.currentData())
