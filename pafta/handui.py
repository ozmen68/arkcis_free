"""Elle düzeltme pencereleri: yükseklik modeli ve nokta bulutu."""
from pathlib import Path

import numpy as np
import shapely
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QKeySequence, QPainter, QPen, QPolygonF, QShortcut
from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QMessageBox, QPushButton, QVBoxLayout, QWidget

from . import cloud, cloudedit, core, demedit, edit


class _Tool(QWidget):
    """Haritada çizim bekleyen pencere. `take`: kip -> işlev."""

    def __init__(self, host, title):
        super().__init__(host, Qt.Tool)
        self.host = host
        self.setWindowTitle(title)
        self.setAttribute(Qt.WA_DeleteOnClose)
        for key, fn in (("Ctrl+Z", lambda: self.undo()), ("Ctrl+Y", lambda: self.redo())):
            QShortcut(QKeySequence(key), self, activated=fn)

    def ask(self, mode, fn, text):
        self.host.takers[mode] = fn
        self.host.canvas.set_mode(mode)
        self.host.message.setText(text)

    def release(self):
        mine = [m for m, fn in self.host.takers.items() if getattr(fn, "__self__", None) is self]
        for m in mine:
            self.host.takers.pop(m)
        if self.host.canvas.mode in mine:
            self.host.modes["pan"].trigger()
        self.host.canvas.set_preview(None, [])

    def save_name(self, layer, word, ext, kinds):
        """Önerilen, kullanılmayan dosya adı."""
        base = Path(layer.raster or layer.path)
        folder = base.parent if base.parent.is_dir() else Path(self.host.folder())
        name = next(p for n in range(1, 1000) if not (p := folder / f"{base.stem}_{word}{'' if n == 1 else f'_{n}'}{ext}").exists())
        return QFileDialog.getSaveFileName(self, "Düzeltilmiş dosyanın yeri", str(name), kinds)[0]


# --- yükseklik modeli ----------------------------------------------------------------------------
class DemEditor(_Tool):
    def __init__(self, host, layer):
        super().__init__(host, f"Yükseklik modelini düzelt: {layer.name}")
        self.source, self.layer, self.session = layer, None, None
        self.what = QComboBox()
        for text, key in demedit.DO.items():
            self.what.addItem(text, key)
        self.what.currentIndexChanged.connect(lambda _: self._sync())
        self.value = QDoubleSpinBox(decimals=2, minimum=-1e4, maximum=1e4, suffix=" m")
        self.blend = QDoubleSpinBox(decimals=1, minimum=0, maximum=1e4, suffix=" m")
        self.blend.setToolTip("Değişikliğin sınırda kademeli başlaması için uzaklık")
        self.begin = QPushButton("Düzeltmeye başla…", clicked=lambda: self.start())
        self.draw = QPushButton("Haritada alan çiz", clicked=lambda: self.arm())
        self.back, self.next = QPushButton("Geri al", clicked=lambda: self.undo()), QPushButton("Yinele", clicked=lambda: self.redo())
        self.note = QLabel(wordWrap=True)
        form = QFormLayout()
        form.addRow("Yapılacak iş", self.what)
        form.addRow("Değer", self.value)
        form.addRow("Yumuşak geçiş", self.blend)
        low = QHBoxLayout()
        for w in (self.draw, self.back, self.next):
            low.addWidget(w)
        box = QVBoxLayout(self)
        box.addWidget(self.note)
        box.addWidget(self.begin)
        box.addLayout(form)
        box.addLayout(low)
        self.setMinimumWidth(400)
        self._sync()

    def _sync(self):
        on = self.session is not None
        self.begin.setVisible(not on)
        self.value.setEnabled(self.what.currentData() in demedit.NEEDS)
        self.draw.setEnabled(on)
        self.back.setEnabled(on and bool(self.session.done))
        self.next.setEnabled(on and bool(self.session.undone))
        self.note.setText(f"Değişiklikler hemen {Path(self.session.path).name} dosyasına yazılır; özgün dosya değişmez." if on else
                          "Önce düzeltilecek kopyanın yerini seç. Özgün dosyaya dokunulmaz.")

    def start(self, path=None):
        path = path or self.save_name(self.source, "duzeltilmis", ".tif", "GeoTIFF (*.tif)")
        if not path:
            return

        def done(layer):
            layer.name = f"{self.source.name} (düzeltilmiş)"
            for k in ("raster_ramp", "raster_reverse", "stretch"):
                setattr(layer, k, getattr(self.source, k))
            self.layer, self.session = layer, demedit.Session(layer.raster)
            self.host.add_layers([layer])
            self._sync()
            self.arm()
        self.host.run("Çalışma kopyası hazırlanıyor…", lambda: demedit.copy(self.source, path), done)

    def arm(self):
        self.ask("zone", self.take, "Düzeltilecek alanı tıklayarak çiz, çift tıklayarak bitir. Esc vazgeçer")

    def take(self, points):
        if len(points) < 3:
            return self.host.message.setText("Alan için en az üç köşe tıkla")

        def work():
            shape = demedit.polygon(edit.to_layer(points, self.host.crs, self.layer.crs))
            return self.session.change(shape, self.what.currentData(), self.value.value(), self.blend.value())
        ok, count = self.host._try(work)
        if ok:
            self._shown(f"{core.fmt(count, 0)} hücre değişti")

    def _shown(self, text):
        self.host.canvas.refresh()
        self.host.message.setText(text)
        self._sync()

    def undo(self):
        if self.session and self.session.undo():
            self._shown("Son düzeltme geri alındı")

    def redo(self):
        if self.session and self.session.redo():
            self._shown("Düzeltme yinelendi")

    def closeEvent(self, e):
        self.release()
        e.accept()


# --- nokta bulutu --------------------------------------------------------------------------------
PICK = {"Şekil çiz": "shape", "Çizginin üstü": "above", "Çizginin altı": "below"}


class Section(QWidget):
    """Kesitteki noktalar. Tıklayarak şekil ya da çizgi çizilir; tekerlek yakınlaştırır, orta tuş kaydırır."""

    picked = Signal(object)     # köşeler (uzaklık, yükseklik)

    def __init__(self):
        super().__init__()
        self.s = self.z = np.empty(0)
        self.kind = np.empty(0, "uint8")
        self.view, self.line, self._pan, self.closed, self.scale = None, [], None, True, 0.0
        self.setMinimumSize(560, 260)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.CrossCursor)

    def set_points(self, s, z, kind, fit=True):
        self.s, self.z, self.kind = s, z, kind
        if fit or self.view is None:
            self.fit()
        self.update()

    def fit(self):
        self.line = []
        if len(self.s):
            a, b, c, d = self.s.min(), self.s.max(), *np.quantile(self.z, (.0005, .9995))
            px, pz = max(b - a, 1) * .02, max(d - c, 1) * .08
            self.view = [a - px, c - pz, b + px, d + pz]
        self.update()

    def _box(self):
        return QRectF(58, 8, max(10, self.width() - 66), max(10, self.height() - 40))

    def to_screen(self, s, z):
        r, (a, c, b, d) = self._box(), self.view
        return r.left() + (s - a) / (b - a) * r.width(), r.bottom() - (z - c) / (d - c) * r.height()

    def to_data(self, pos):
        r, (a, c, b, d) = self._box(), self.view
        return a + (pos.x() - r.left()) / r.width() * (b - a), c + (r.bottom() - pos.y()) / r.height() * (d - c)

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#ffffff"))
        if self.view is None or not len(self.s):
            p.setPen(QColor("#5b6675"))
            p.drawText(self.rect(), Qt.AlignCenter, "Haritada iki noktaya tıklayarak kesit hattı çiz." if self.view is None else "Bu kesitte nokta yok.")
            return
        r = self._box()
        self._grid(p, r)
        W, H = int(r.width()), int(r.height())
        x, y = self.to_screen(self.s, self.z)
        x, y = (x - r.left()).astype(int), (y - r.top()).astype(int)
        size = 3 if len(x) < 60_000 else 2
        ok = (x >= 0) & (y >= 0) & (x < W - size) & (y < H - size)
        img = np.zeros((H, W, 4), "uint8")
        lut = np.zeros((256, 4), "uint8")
        for k in range(256):
            c = QColor(cloud.COLORS.get(k, "#d957b4"))
            lut[k] = c.red(), c.green(), c.blue(), 255
        for dx in range(size):
            for dy in range(size):
                img[y[ok] + dy, x[ok] + dx] = lut[self.kind[ok]]
        p.drawImage(QPointF(r.left(), r.top()), QImage(img.tobytes(), W, H, W * 4, QImage.Format_RGBA8888))
        if self.line:
            p.setRenderHint(QPainter.Antialiasing)
            p.setClipRect(r)
            p.setPen(QPen(QColor("#d0342c"), 2))
            p.setBrush(QColor(208, 52, 44, 30))
            pts = QPolygonF([QPointF(*self.to_screen(*q)) for q in self.line])
            p.drawPolygon(pts) if self.closed else p.drawPolyline(pts)

    def _grid(self, p, r):
        a, c, b, d = self.view
        ink = QColor("#4a5560")
        for low, high, across in ((a, b, True), (c, d, False)):
            step = core.round_step((high - low) / (8 if across else 5))
            digits = max(0, int(np.ceil(-np.log10(step))))
            for v in np.arange(np.ceil(low / step) * step, high, step) + 0.0:
                p.setPen(QPen(QColor("#e8ecef"), 1))
                if across:
                    x = self.to_screen(v, c)[0]
                    p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
                    p.setPen(ink)
                    p.drawText(QRectF(x - 40, r.bottom() + 3, 80, 16), Qt.AlignCenter, core.fmt(v, digits))
                else:
                    y = self.to_screen(a, v)[1]
                    p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
                    p.setPen(ink)
                    p.drawText(QRectF(0, y - 8, r.left() - 5, 16), Qt.AlignRight | Qt.AlignVCenter, core.fmt(v, digits))
        p.drawText(QRectF(r.left(), r.bottom() + 16, r.width(), 16), Qt.AlignCenter, "Uzaklık (m)")

    # --- fare
    def mousePressEvent(self, e):
        if self.view is None:
            return
        if e.button() == Qt.LeftButton:
            q = self.to_data(e.position())
            self.line = [*self.line[:-1], q, q]
        elif e.button() == Qt.MiddleButton:
            self._pan = (e.position(), list(self.view))
        elif e.button() == Qt.RightButton:
            self.line = []
        self.update()

    def mouseMoveEvent(self, e):
        if self._pan:
            at, v = self._pan
            r = self._box()
            dx, dz = (e.position().x() - at.x()) / r.width() * (v[2] - v[0]), (e.position().y() - at.y()) / r.height() * (v[3] - v[1])
            self.view = [v[0] - dx, v[1] + dz, v[2] - dx, v[3] + dz]
            self.update()
        elif self.line:
            self.line[-1] = self.to_data(e.position())
            self.update()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.MiddleButton:
            self._pan = None

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.finish()

    def finish(self):
        pts, self.line = self.line[:-1], []
        self.update()
        if len(pts) >= (3 if self.closed else 2):
            self.picked.emit(pts)

    def wheelEvent(self, e):
        if self.view is None:
            return
        f, (s, z) = .8 ** (e.angleDelta().y() / 120), self.to_data(e.position())
        a, c, b, d = self.view
        if not e.modifiers() & Qt.ShiftModifier:            # Shift: yalnızca yükseklik
            a, b = s + (a - s) * f, s + (b - s) * f
        self.view = [a, z + (c - z) * f, b, z + (d - z) * f]
        self.update()

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Return, Qt.Key_Enter):
            self.line = [*self.line, self.line[-1]] if self.line else []
            self.finish()
        elif e.key() == Qt.Key_Escape:
            self.line = []
            self.update()
        else:
            super().keyPressEvent(e)


class CloudEditor(_Tool):
    def __init__(self, host, layer):
        super().__init__(host, f"Nokta bulutunu düzenle: {layer.name}")
        self.source, self.session, self.cut, self.points = layer, None, None, np.empty(0, "int64")
        self.saved = 0
        self.plot = Section()
        self.plot.picked.connect(self.take_section)
        self.width_ = QDoubleSpinBox(decimals=1, minimum=.2, maximum=1000, value=2, suffix=" m", keyboardTracking=False)
        self.width_.valueChanged.connect(lambda _: self.show_cut())
        self.kind, self.only = QComboBox(), QComboBox()
        self.only.addItem("Bütün sınıflar", None)
        for k, name in cloud.CLASSES.items():
            for box in (self.kind, self.only):
                box.addItem(f"{k} - {name}", k)
        self.kind.insertSeparator(self.kind.count())
        self.kind.addItem("Noktaları sil", cloudedit.GONE)
        self.kind.setCurrentIndex(self.kind.findData(2))
        self.how = QComboBox()
        for text, key in PICK.items():
            self.how.addItem(text, key)
        self.how.currentIndexChanged.connect(lambda _: self._how())
        for box in (self.kind, self.only):
            box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            box.setMinimumContentsLength(15)
        self.note = QLabel(wordWrap=True)
        self.back, self.next = QPushButton("Geri al", clicked=lambda: self.undo()), QPushButton("Yinele", clicked=lambda: self.redo())
        self.write = QPushButton("Yeni dosyaya kaydet…", clicked=lambda: self.save())
        top, mid, low = QHBoxLayout(), QHBoxLayout(), QHBoxLayout()
        for w in (QPushButton("Kesit hattı çiz", clicked=lambda: self.arm()), QLabel("Genişlik"), self.width_, QPushButton("◀ Önceki şerit", clicked=lambda: self.move_cut(-1)),
                  QPushButton("Sonraki şerit ▶", clicked=lambda: self.move_cut(1)), QPushButton("Tümünü sığdır", clicked=lambda: self.plot.fit())):
            top.addWidget(w)
        top.addStretch(1)
        for w in (QLabel("Kesitte seç"), self.how, QLabel("Yeni sınıf"), self.kind, QLabel("Yalnızca"), self.only, QPushButton("Haritada alan seç", clicked=lambda: self.arm_zone())):
            mid.addWidget(w)
        mid.addStretch(1)
        low.addWidget(self.note, 1)
        for w in (self.back, self.next, self.write):
            low.addWidget(w)
        box = QVBoxLayout(self)
        box.addLayout(top)
        box.addWidget(self.plot, 1)
        box.addLayout(mid)
        box.addLayout(low)
        self.resize(980, 560)
        self._sync()
        host.run("Noktalar okunuyor…", lambda: cloudedit.Session(layer.path), self._ready)

    def _ready(self, session):
        self.session = session
        self._sync()
        self.arm()

    def _sync(self, text=None):
        s = self.session
        self.back.setEnabled(s is not None and bool(s.done))
        self.next.setEnabled(s is not None and bool(s.undone))
        n = s.changed() if s else 0
        self.write.setEnabled(n > 0)
        self.note.setText("Noktalar okunuyor…" if s is None else (text + ". " if text else "") + f"{core.fmt(len(s.kind), 0)} noktanın {core.fmt(n, 0)} tanesi değişti. Özgün dosya değişmez.")

    def _how(self):
        self.plot.closed, self.plot.line = self.how.currentData() == "shape", []
        self.plot.update()

    # --- kesit
    def arm(self):
        if self.session:
            self.ask("cutline", self.take_line, "Kesitin başına ve sonuna tıkla")

    def arm_zone(self):
        if self.session:
            self.ask("zone", self.take_zone, "Sınıfı değişecek alanı tıklayarak çiz, çift tıklayarak bitir")

    def _to_cloud(self, points):
        return edit.to_layer(points, self.host.crs, self.source.crs)

    def take_line(self, points):
        if len(points) == 2:
            a, b = self._to_cloud(points)
            self.cut = (tuple(a), tuple(b))
            self.show_cut()

    def move_cut(self, way):
        if self.cut:
            self.cut = cloudedit.step(*self.cut, self.width_.value(), way)
            self.show_cut(False)

    def show_cut(self, fit=True):
        if self.cut is None or self.session is None:
            return
        ok, got = self.host._try(lambda: self.session.section(*self.cut, self.width_.value()))
        if not ok:
            return
        self.points, s, z = got
        self.plot.set_points(s, z, self.session.kind[self.points], fit)
        shape = cloudedit.band(*self.cut, self.width_.value())
        ring = edit.to_layer(shapely.get_coordinates(shape).tolist(), self.source.crs, self.host.crs)
        self.host.canvas.set_preview(shapely.Polygon(ring), [])
        self._sync(f"Kesitte {core.fmt(len(s), 0)} nokta var")

    def _assign(self, points):
        only = self.only.currentData()
        ok, n = self.host._try(lambda: self.session.assign(points, self.kind.currentData(), None if only is None else [only]))
        if ok:
            self._changed(f"{core.fmt(n, 0)} nokta {'silindi' if self.kind.currentData() == cloudedit.GONE else 'değişti'}")

    def _changed(self, text):
        if self.cut:
            self.show_cut(False)
        self._sync(text)

    def take_section(self, pts):
        how = self.how.currentData()
        mask = cloudedit.pick(self.plot.s, self.plot.z, shape=pts) if how == "shape" else cloudedit.pick(self.plot.s, self.plot.z, line=pts, above=how == "above")
        self._assign(self.points[mask])

    def take_zone(self, points):
        if len(points) > 2:
            self._assign(self.session.inside(demedit.polygon(self._to_cloud(points))))

    def undo(self):
        if self.session and self.session.done:
            self._changed(f"{core.fmt(self.session.undo(), 0)} noktalık değişiklik geri alındı")

    def redo(self):
        if self.session and self.session.undone:
            self._changed(f"{core.fmt(self.session.redo(), 0)} noktalık değişiklik yinelendi")

    # --- kayıt
    def save(self, path=None):
        path = path or self.save_name(self.source, "duzenlenmis", ".laz", "Nokta bulutu (*.laz *.las)")
        if not path:
            return
        mark = self.session.kind.copy()

        def done(layer):
            self.saved = mark
            self.host.add_layers([layer])
            self._sync(f"{Path(path).name} kaydedildi")
        self.host.run("Nokta bulutu yazılıyor…", lambda: self.session.save(path), done)

    def _unsaved(self):
        s = self.session
        return s is not None and not np.array_equal(s.kind, s.first if isinstance(self.saved, int) else self.saved)

    def closeEvent(self, e):
        if self._unsaved() and QMessageBox.question(self, "Pafta", "Kaydedilmemiş nokta düzenlemeleri silinecek. Yine de kapatılsın mı?") != QMessageBox.Yes:
            return e.ignore()
        self.release()
        e.accept()
