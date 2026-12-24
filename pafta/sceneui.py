"""3B sahne ve kesit pencereleri."""
import time
from pathlib import Path

import numpy as np
import rasterio
import shapely
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QMainWindow, QPushButton,
                               QScrollArea, QSlider, QSplitter, QVBoxLayout, QWidget)

from . import cloud, core, scene3d, surface, tools
from .core import PaftaError
from .widgets import CheckList

DETAIL = {"Düşük": (256, 1024), "Orta": (512, 2048), "Yüksek": (1024, 4096)}


def heights(layers):
    """Yükseklik rasteri olabilecek katmanlar: tek bantlı ve gösterim dışı olmayanlar. Ondalıklı olanlar önde."""
    found = []
    for l in layers:
        if tools.fits(l, "raster"):
            try:
                with rasterio.open(l.raster) as src:
                    if src.count == 1:
                        found.append((src.dtypes[0] == "uint8", l))
            except rasterio.errors.RasterioError:
                continue
    return [l for _, l in sorted(found, key=lambda f: f[0])]


class View(QWidget):
    """Sahnenin göründüğü alan. Sol tuş döndürür, sağ ya da orta tuş kaydırır, tekerlek yakınlaştırır."""

    picked = Signal(object)

    def __init__(self, scene):
        super().__init__()
        self.scene, self.img, self.cost = scene, None, 0.0
        self._at = self._start = None
        self.setMinimumSize(320, 240)
        self.setFocusPolicy(Qt.StrongFocus)
        self.fine = QTimer(self, singleShot=True, interval=180, timeout=lambda: self.draw())

    def draw(self, quick=False):
        if self.scene.model is None:
            return
        k = self.devicePixelRatioF()
        if quick and self.cost > 0.06:      # yavaş ekran kartında sürüklerken kaba, durunca ince çizilir
            k *= max(0.3, (0.06 / self.cost)**0.5)
        w, h = max(2, int(self.width() * k)), max(2, int(self.height() * k))
        t = time.perf_counter()
        a = self.scene.image(w, h)
        if not quick:
            self.cost = time.perf_counter() - t
        self.img = QImage(a.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        self.update()
        if quick:
            self.fine.start()

    def paintEvent(self, _):
        p = QPainter(self)
        if self.img is None:
            p.fillRect(self.rect(), QColor("#dfe6ec"))
            p.drawText(self.rect(), Qt.AlignCenter, "Sahne hazırlanıyor…")
            return
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.drawImage(self.rect(), self.img)
        # kuzey oku
        p.setRenderHint(QPainter.Antialiasing)
        p.translate(self.width() - 36, 40)
        p.save()
        p.rotate(-self.scene.turn)
        p.setPen(QPen(QColor("#ffffff"), 1.5))
        p.setBrush(QColor("#c8372d"))
        p.drawPolygon(QPolygonF([QPointF(0, -20), QPointF(7, 6), QPointF(0, 1), QPointF(-7, 6)]))
        p.restore()
        p.setPen(QColor("#22303c"))
        p.drawText(QRectF(-20, 10, 40, 18), Qt.AlignCenter, "K")
        p.resetTransform()
        if self.scene.model.credit:
            p.drawText(self.rect().adjusted(6, 0, -6, -4), Qt.AlignRight | Qt.AlignBottom, self.scene.model.credit)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.draw(quick=True)

    def mousePressEvent(self, e):
        self._at = self._start = e.position()

    def mouseMoveEvent(self, e):
        if self._at is None or self.scene.model is None:
            return
        d = e.position() - self._at
        self._at = e.position()
        if e.buttons() & Qt.LeftButton and not e.modifiers() & Qt.ShiftModifier:
            self.scene.rotate(d.x() * 0.4, d.y() * 0.4)
        else:
            self.scene.pan(d.x(), d.y(), self.height())
        self.draw(quick=True)

    def mouseReleaseEvent(self, e):
        if self._start is not None and (e.position() - self._start).manhattanLength() < 4 and e.button() == Qt.LeftButton and self.scene.model:
            self.draw()
            k = self.img.width() / max(self.width(), 1)
            self.picked.emit(self.scene.pick(e.position().x() * k, e.position().y() * k, self.img.height()))
        self._at = self._start = None

    def wheelEvent(self, e):
        if self.scene.model is not None:
            self.scene.zoom(0.85 ** (e.angleDelta().y() / 120))
            self.draw(quick=True)

    def keyPressEvent(self, e):
        step = {Qt.Key_Left: (-8, 0), Qt.Key_Right: (8, 0), Qt.Key_Up: (0, 5), Qt.Key_Down: (0, -5)}.get(e.key())
        if self.scene.model is None or not (step or e.key() in (Qt.Key_Plus, Qt.Key_Equal, Qt.Key_Minus)):
            return super().keyPressEvent(e)
        if step:
            self.scene.rotate(*step)
        else:
            self.scene.zoom(1.2 if e.key() == Qt.Key_Minus else 0.83)
        self.draw(quick=True)


class SceneWindow(QMainWindow):
    """`host`: ana pencere. Haritanın o anki görünümünü 3B gösterir."""

    def __init__(self, host):
        super().__init__(host)
        self.host, self.scene = host, scene3d.Scene()
        self.setWindowTitle("3B sahne")
        self.resize(1200, 760)
        self.view = View(self.scene)
        self.view.picked.connect(self.show_point)
        self.hint = QLabel("Sol tuş döndürür, sağ tuş kaydırır, tekerlek yakınlaştırır. Bir yere tıklayınca koordinatı görünür.", wordWrap=True)
        self.dem, self.detail = QComboBox(), QComboBox()
        self.detail.addItems(DETAIL)
        self.detail.setCurrentIndex(1)
        self.tall = QDoubleSpinBox(minimum=0.1, maximum=50, value=1, singleStep=0.5, decimals=1, suffix=" ×")
        self.tall.valueChanged.connect(lambda v: (self.scene.exaggerate(v), self.view.draw(quick=True)))
        self.way, self.up = QSlider(Qt.Horizontal, minimum=0, maximum=359, value=315), QSlider(Qt.Horizontal, minimum=5, maximum=90, value=45)
        for s in (self.way, self.up):
            s.valueChanged.connect(lambda _: (self.scene.sun(self.way.value(), self.up.value()), self.view.draw(quick=True)))
        for w in (self.dem, self.detail):
            w.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            w.setMinimumContentsLength(8)
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        for text, w in (("Yükseklik", self.dem), ("Ayrıntı", self.detail), ("Düşey abartı", self.tall), ("Işık yönü", self.way), ("Işık yüksekliği", self.up)):
            form.addRow(text, w)
        self.rows, self.table = [], QVBoxLayout()
        panel = QWidget()
        box = QVBoxLayout(panel)
        box.addLayout(form)
        box.addWidget(QLabel("<b>Katmanlar</b>"))
        box.addLayout(self.table)
        for text, fn in (("Sahneyi yenile", self.rebuild), ("Bakışı sıfırla", self.reset), ("Kuzeye döndür", self.north), ("Tepeden bak", self.top)):
            box.addWidget(QPushButton(text, clicked=lambda _=False, f=fn: f()))
        row = QHBoxLayout()
        self.save_image, self.save_model = QPushButton("Resim kaydet…", clicked=lambda: self.export_image()), QPushButton(
            "3B dosya kaydet…", clicked=lambda: self.export_model())
        self.save_model.setToolTip("glTF: Blender, tarayıcı ve diğer 3B programlarda açılır")
        row.addWidget(self.save_image)
        row.addWidget(self.save_model)
        box.addLayout(row)
        box.addWidget(self.hint)
        box.addStretch()
        area = QScrollArea(widgetResizable=True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        area.setWidget(panel)
        split = QSplitter()
        split.addWidget(self.view)
        split.addWidget(area)
        split.setStretchFactor(0, 1)
        split.setSizes([900, 300])
        self.setCentralWidget(split)
        self.first = True
        self.fill()

    def fill(self):
        """Haritadaki katmanları listeler; önceki seçimleri korur."""
        old = {id(l): (m.currentData(), f.currentData()) for l, m, f in self.rows}
        dem, known = self.dem.currentData(), self.dem.count() > 0
        self.dem.clear()
        self.dem.addItem("Düz zemin", None)
        for l in heights(self.host.layers):
            self.dem.addItem(l.name, l)
        at = next((i for i in range(self.dem.count()) if self.dem.itemData(i) is dem), 0) if known else min(1, self.dem.count() - 1)
        self.dem.setCurrentIndex(at)
        while self.table.count():
            self.table.takeAt(0).widget().deleteLater()
        self.rows = []
        for l in self.host.layers:
            if l.kind != "vector" or not l.visible:
                continue
            mode, field = QComboBox(), QComboBox()
            for text, key in scene3d.MODES.items():
                if key not in (("solid", "off") if cloud.is_cloud(l) else ("drape", "extrude", "solid", "off") if l.geometry_name() == "Alan" else
                               ("drape", "solid", "off")):
                    continue
                mode.addItem(text, key)
            field.addItem("6 m (sabit)", 6.0)
            for f in l.fields:
                if core.is_number(l.gdf[f]):
                    field.addItem(f + (" (kat × 3 m)" if str(f).lower() in scene3d.FLOORS else ""), f)
            key, value = old.get(id(l)) or scene3d.default_mode(l)
            mode.setCurrentIndex(max(0, mode.findData(key)))
            field.setCurrentIndex(max(0, field.findData(value)))
            field.setVisible(mode.currentData() == "extrude")
            field.setToolTip("Bina yüksekliği alanı")
            mode.currentIndexChanged.connect(lambda _, m=mode, f=field: f.setVisible(m.currentData() == "extrude"))
            for w in (mode, field):
                w.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
                w.setMinimumContentsLength(8)
            part = QWidget()
            box = QVBoxLayout(part)
            box.setContentsMargins(0, 2, 0, 4)
            for w in (QLabel(l.name, wordWrap=True), mode, field):
                box.addWidget(w)
            self.table.addWidget(part)
            self.rows.append((l, mode, field))

    def rebuild(self):
        """Haritanın şimdiki görünümünü ve katmanlarını sahneye taşır."""
        self.fill()
        layers = [l.snapshot() for l in self.host.layers]
        modes = {id(new): (m.currentData(), f.currentData()) for old, new in zip(self.host.layers, layers) for l, m, f in self.rows if l is old}
        crs, extent, dem = self.host.crs, self.host.canvas.extent(), self.dem.currentData()
        detail, image = DETAIL[self.detail.currentText()]
        self.host.run("3B sahne hazırlanıyor…", lambda: scene3d.prepare(layers, crs, extent, dem, modes, detail, image), self.show_model)

    def show_model(self, model):
        self.scene.load(model)
        if self.first:
            self.scene.reset()
            self.first = False
        else:       # görünüm değiştiyse odak yeni alanın dışında kalmasın
            self.scene.pan(0, 0, 1)
            self.scene.zoom(1)
        self.view.draw()
        if model.errors:
            self.host.error("\n\n".join(model.errors))

    def reset(self):
        if self.scene.model:
            self.scene.reset()
            self.view.draw()

    def north(self):
        self.scene.turn = 0.0
        self.view.draw()

    def top(self):
        self.scene.turn, self.scene.tilt = 0.0, 89.5
        self.view.draw()

    def show_point(self, p):
        if p is None:
            return self.hint.setText("Burada zemin yok.")
        x, y, z = p
        self.hint.setText(f"X {core.fmt(x, 2)}   Y {core.fmt(y, 2)}\nYükseklik {core.fmt(z, 2)} m\n{self.scene.model.crs.name}")

    def export_image(self, path=None):
        if self.scene.model is None:
            return
        path = path or QFileDialog.getSaveFileName(self, "Resim kaydet", "sahne.png", "PNG (*.png)")[0]
        if path:
            k = max(1, 2400 / max(self.view.width(), 1))
            w, h = int(self.view.width() * k), int(self.view.height() * k)
            a = self.scene.image(w, h)
            img = QImage(a.data, w, h, 3 * w, QImage.Format_RGB888).copy()
            if self.scene.model.credit:
                p = QPainter(img)
                p.setFont(QFont(self.font().family(), 20))
                p.drawText(img.rect().adjusted(20, 0, -20, -14), Qt.AlignRight | Qt.AlignBottom, self.scene.model.credit)
                p.end()
            if not img.save(str(path)):
                self.host.error(f"Resim yazılamadı: {path}")
            self.view.draw()

    def export_model(self, path=None):
        if self.scene.model is None:
            return
        path = path or QFileDialog.getSaveFileName(self, "3B dosya kaydet", "sahne.gltf", "glTF (*.gltf)")[0]
        if path:
            path = Path(path)
            path = path if path.suffix.lower() == ".gltf" else path.with_name(path.name + ".gltf")
            self.scene.export(path)
            if not path.exists():
                self.host.error(f"Dosya yazılamadı: {path}")

    def closeEvent(self, e):
        self.view.fine.stop()
        self.scene.close()
        self.scene.model = None
        super().closeEvent(e)


# --- kesit -----------------------------------------------------------------------------
LINES = ["#1f6fb2", "#c8372d", "#3b8f4a", "#8a5bb0", "#c98a1b"]


class Chart(QWidget):
    """Uzaklık-yükseklik grafiği."""

    moved = Signal(object)

    def __init__(self):
        super().__init__()
        self.data, self.names, self.at = None, [], None
        self.setMinimumSize(420, 220)
        self.setMouseTracking(True)

    def set_data(self, d, names):
        self.data, self.names, self.at = d, names, None
        self.update()

    def _frame(self, w, h):
        z = self.data[self.names].to_numpy("float64")
        low, high = np.nanmin(z), np.nanmax(z)
        pad = max((high - low) * 0.08, 0.5)
        return QRectF(70, 34, max(10, w - 90), max(10, h - 84)), float(self.data["uzaklık_m"].max()) or 1.0, low - pad, high + pad

    def paint(self, p, w, h):
        p.fillRect(0, 0, w, h, QColor("white"))
        if self.data is None or not np.isfinite(self.data[self.names].to_numpy("float64")).any():
            p.drawText(QRectF(0, 0, w, h), Qt.AlignCenter, "Bu hat boyunca yükseklik yok.")
            return
        box, far, low, high = self._frame(w, h)
        p.setRenderHint(QPainter.Antialiasing)
        fx, fy = lambda d: box.left() + d / far * box.width(), lambda z: box.bottom() - (z - low) / (high - low) * box.height()
        grid, ink = QPen(QColor("#e2e6ea"), 1), QColor("#4a5560")
        for value, across in ((far / 8, True), ((high - low) / 6, False)):
            step = core.round_step(value)
            digits = max(0, int(np.ceil(-np.log10(step))))
            start = 0 if across else np.ceil(low / step) * step
            for v in np.arange(start, (far if across else high) + step * 1e-6, step):
                p.setPen(grid)
                if across:
                    p.drawLine(QPointF(fx(v), box.top()), QPointF(fx(v), box.bottom()))
                    p.setPen(ink)
                    p.drawText(QRectF(fx(v) - 45, box.bottom() + 5, 90, 18), Qt.AlignCenter, core.fmt(v, digits))
                else:
                    p.drawLine(QPointF(box.left(), fy(v)), QPointF(box.right(), fy(v)))
                    p.setPen(ink)
                    p.drawText(QRectF(0, fy(v) - 9, box.left() - 8, 18), Qt.AlignRight | Qt.AlignVCenter, core.fmt(v, digits))
        p.drawText(QRectF(box.left(), box.bottom() + 24, box.width(), 18), Qt.AlignCenter, "Uzaklık (m)")
        x, left = self.data["uzaklık_m"].to_numpy(), box.left()
        for n, name in enumerate(self.names):
            z = self.data[name].to_numpy("float64")
            colour = QColor(LINES[n % len(LINES)])
            ok = np.isfinite(z)
            for run in np.split(np.arange(len(z)), np.flatnonzero(np.diff(ok.astype(int))) + 1):
                if ok[run[0]] and len(run) > 1:
                    line = [QPointF(fx(a), fy(b)) for a, b in zip(x[run], z[run])]
                    if len(self.names) == 1:
                        soft = QColor(colour)
                        soft.setAlpha(40)
                        p.setPen(Qt.NoPen)
                        p.setBrush(soft)
                        p.drawPolygon(QPolygonF([QPointF(line[0].x(), box.bottom()), *line, QPointF(line[-1].x(), box.bottom())]))
                        p.setBrush(Qt.NoBrush)
                    p.setPen(QPen(colour, 2))
                    p.drawPolyline(QPolygonF(line))
            wide = p.fontMetrics().horizontalAdvance(name)
            p.setPen(QPen(colour, 3))
            p.drawLine(QPointF(left, 18), QPointF(left + 18, 18))
            p.setPen(ink)
            p.drawText(QPointF(left + 24, 23), name)
            left += wide + 48
        if self.at is not None:
            row = self.data.iloc[self.at]
            p.setPen(QPen(QColor("#22303c"), 1, Qt.DashLine))
            p.drawLine(QPointF(fx(row["uzaklık_m"]), box.top()), QPointF(fx(row["uzaklık_m"]), box.bottom()))

    def paintEvent(self, _):
        self.paint(QPainter(self), self.width(), self.height())

    def mouseMoveEvent(self, e):
        if self.data is None or not np.isfinite(self.data[self.names].to_numpy("float64")).any():
            return
        box, far, _, _ = self._frame(self.width(), self.height())
        d = (e.position().x() - box.left()) / box.width() * far
        self.at = int(np.argmin(np.abs(self.data["uzaklık_m"].to_numpy() - d)))
        self.moved.emit(self.data.iloc[self.at])
        self.update()


class ProfileWindow(QMainWindow):
    """Seçili çizginin ya da haritada tıklanarak çizilen hattın kesiti."""

    def __init__(self, host, lines):
        super().__init__(host)
        self.host, self.lines, self.table = host, lines, None
        self.setWindowTitle("Kesit")
        self.resize(900, 460)
        self.pool = heights(host.layers)
        if not self.pool:
            raise PaftaError("Kesit için haritada tek bantlı bir yükseklik rasteri olmalı.")
        self.list = CheckList([(l.name, l, i == 0) for i, l in enumerate(self.pool)])
        self.list.itemChanged.connect(lambda _: self.compute())
        self.which = QComboBox()
        self.which.currentIndexChanged.connect(lambda _: self.show_line())
        self.chart, self.info = Chart(), QLabel(wordWrap=True)
        self.chart.moved.connect(self.tell)
        self.equal = QCheckBox("İlk yüzeyin eğimini de göster")
        self.equal.toggled.connect(lambda _: self.show_line())
        side = QWidget()
        box = QVBoxLayout(side)
        for w in (QLabel("Yüzeyler"), self.list, QLabel("Hat"), self.which, self.equal, self.info):
            box.addWidget(w)
        box.addStretch()
        for text, fn in (("Haritaya ekle", self.add), ("Tabloyu kaydet…", self.save_table), ("Resim kaydet…", self.save_image)):
            box.addWidget(QPushButton(text, clicked=lambda _=False, f=fn: f()))
        split = QSplitter()
        split.addWidget(self.chart)
        split.addWidget(side)
        split.setStretchFactor(0, 1)
        split.setSizes([680, 220])
        self.setCentralWidget(split)
        self.compute()

    def compute(self):
        chosen = self.list.chosen()
        if not chosen:
            return
        self.names = [l.name for l in chosen]

        def show(table):
            self.table = table
            self.which.blockSignals(True)
            self.which.clear()
            self.which.addItems(list(dict.fromkeys(map(str, table["hat"]))))
            self.which.blockSignals(False)
            self.show_line()
        self.host.run("Kesit hesaplanıyor…", lambda: surface.profile(self.lines, chosen), show)

    def current(self):
        return self.table[self.table["hat"].astype(str) == self.which.currentText()].reset_index(drop=True)

    def show_line(self):
        if self.table is None:
            return
        d = self.current()
        self.chart.set_data(d, self.names)
        z, x = d[self.names[0]].to_numpy("float64"), d["uzaklık_m"].to_numpy()
        if not np.isfinite(z).any():
            return self.info.setText("Bu hat boyunca yükseklik yok.")
        rise = np.diff(z)
        text = (f"Uzunluk {core.fmt(x[-1], 1)} m\nEn alçak {core.fmt(np.nanmin(z), 2)} m\nEn yüksek {core.fmt(np.nanmax(z), 2)} m\n"
                f"Toplam çıkış {core.fmt(np.nansum(rise[rise > 0]), 1)} m\nToplam iniş {core.fmt(-np.nansum(rise[rise < 0]), 1)} m")
        if self.equal.isChecked() and len(z) > 1:
            grade = 100 * np.abs(rise) / np.maximum(np.diff(x), 1e-9)
            text += f"\nOrtalama eğim %{core.fmt(np.nanmean(grade), 1)}\nEn dik %{core.fmt(np.nanmax(grade), 1)}"
        self.info.setText(text)

    def tell(self, row):
        z = "   ".join(f"{n}: {core.fmt(row[n], 2)} m" if np.isfinite(row[n]) else f"{n}: yok" for n in self.names)
        self.statusBar().showMessage(f"Uzaklık {core.fmt(row['uzaklık_m'], 1)} m   {z}")

    def add(self):
        if self.table is not None:
            self.host.add_layers([core.Layer("Kesit", self.table.copy())])

    def save_table(self, path=None):
        path = path or QFileDialog.getSaveFileName(self, "Tabloyu kaydet", "kesit.csv", "CSV (*.csv)")[0]
        if path and self.table is not None:
            t = self.table.drop(columns="geometry")
            t.insert(1, "x", shapely.get_x(self.table.geometry.values))
            t.insert(2, "y", shapely.get_y(self.table.geometry.values))
            try:
                t.to_csv(path, index=False, encoding="utf-8-sig")
            except OSError as exc:
                self.host.error(f"Tablo yazılamadı: {exc}")

    def save_image(self, path=None):
        path = path or QFileDialog.getSaveFileName(self, "Resim kaydet", "kesit.png", "PNG (*.png)")[0]
        if path:
            img = QImage(self.chart.width() * 2, self.chart.height() * 2, QImage.Format_RGB32)
            img.setDevicePixelRatio(2)
            p = QPainter(img)
            self.chart.paint(p, self.chart.width(), self.chart.height())
            p.end()
            if not img.save(str(path)):
                self.host.error(f"Resim yazılamadı: {path}")
