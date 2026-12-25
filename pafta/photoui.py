"""Fotoğraf penceresi: haritada seçilen fotoğrafı gösterir; 360° görüntüde fareyle çevreye bakılır."""
import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QComboBox, QFileDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from . import core, photos


class View(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(320, 240)
        self.setCursor(Qt.OpenHandCursor)
        self.img, self.round, self.text = None, False, "Haritada bir fotoğraf noktası seç."
        self.reset()

    def reset(self):
        self.yaw = self.pitch = 0.0
        self.fov, self.zoom, self.shift, self._last, self._drawn = 90.0, 1.0, QPointF(), None, None

    def set(self, img, round_=False, text=""):
        self.reset()
        self.img, self.round, self.text = img, round_, text
        self._q = None if img is None or round_ else QImage(img.tobytes(), img.shape[1], img.shape[0], img.shape[1] * 3, QImage.Format_RGB888)
        self.update()

    def scale(self):
        return min(self.width() / self._q.width(), self.height() / self._q.height()) * self.zoom

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), Qt.black)
        if self.img is None:
            p.setPen(Qt.white)
            p.drawText(self.rect().adjusted(20, 20, -20, -20), Qt.AlignCenter | Qt.TextWordWrap, self.text)
        elif self.round:
            k = self.devicePixelRatioF()
            key = (self.yaw, self.pitch, self.fov, self.width(), self.height())
            if self._drawn is None or self._drawn[0] != key:
                out = np.ascontiguousarray(photos.look(self.img, self.yaw, self.pitch, self.fov, int(self.width() * k), int(self.height() * k)))
                self._drawn = key, QImage(out.tobytes(), out.shape[1], out.shape[0], out.shape[1] * 3, QImage.Format_RGB888)
            p.drawImage(self.rect(), self._drawn[1])
        else:
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            k = self.scale()
            p.translate(QPointF(self.width() / 2, self.height() / 2) + self.shift)
            p.scale(k, k)
            p.drawImage(QPointF(-self._q.width() / 2, -self._q.height() / 2), self._q)
        p.end()

    def mousePressEvent(self, e):
        self._last = e.position()
        self.setCursor(Qt.ClosedHandCursor)

    def mouseReleaseEvent(self, _):
        self._last = None
        self.setCursor(Qt.OpenHandCursor)

    def mouseMoveEvent(self, e):
        if self._last is None or self.img is None:
            return
        d, self._last = e.position() - self._last, e.position()
        if self.round:
            self.turn(-d.x() * self.fov / self.width(), d.y() * self.fov / self.width())
        else:
            self.shift += d
            self._hold()

    def turn(self, right, up):
        self.yaw = (self.yaw + right + 180) % 360 - 180
        self.pitch = float(np.clip(self.pitch + up, -90, 90))
        self.update()

    def _hold(self):
        """Fotoğraf pencerenin dışına kaçmasın."""
        k = self.scale()
        x, y = (max(0.0, (a * k - b) / 2) for a, b in ((self._q.width(), self.width()), (self._q.height(), self.height())))
        self.shift = QPointF(np.clip(self.shift.x(), -x, x), np.clip(self.shift.y(), -y, y))
        self.update()

    def wheelEvent(self, e):
        if self.img is None:
            return
        k = 1.0015 ** e.angleDelta().y()
        if self.round:
            self.fov = float(np.clip(self.fov / k, 20, 120))
            return self.update()
        old, self.zoom = self.zoom, float(np.clip(self.zoom * k, 1, 30))
        at = e.position() - QPointF(self.width() / 2, self.height() / 2)
        self.shift = at - (at - self.shift) * (self.zoom / old)
        self._hold()

    def resizeEvent(self, _):
        if self.img is not None and not self.round:
            self._hold()


class PhotoWindow(QWidget):
    def __init__(self, host):
        super().__init__(None)
        self.host, self.row, self.now = host, None, None
        self.setWindowTitle("Fotoğraflar")
        self.resize(820, 620)
        self.pick = QComboBox()
        self.pick.activated.connect(lambda _: self.start())
        self.view, self.info = View(), QLabel(wordWrap=True, textInteractionFlags=Qt.TextSelectableByMouse)
        top, low, box = QHBoxLayout(), QHBoxLayout(), QVBoxLayout(self)
        for w in (QLabel("Katman"), self.pick):
            top.addWidget(w)
        top.addStretch(1)
        self.back, self.next = QPushButton("Önceki", clicked=lambda: self.step(-1)), QPushButton("Sonraki", clicked=lambda: self.step(1))
        for w in (self.back, self.next, QPushButton("Haritada göster", clicked=lambda: self.show_on_map())):
            top.addWidget(w)
        low.addWidget(self.info, 1)
        box.addLayout(top)
        box.addWidget(self.view, 1)
        box.addLayout(low)
        self.fill()
        host.canvas.refreshed.connect(self.follow)
        self.start()

    def closeEvent(self, e):
        self.host.canvas.refreshed.disconnect(self.follow)
        super().closeEvent(e)

    def fill(self):
        keep = self.pick.currentData()
        self.pick.clear()
        for l in self.host.layers:
            if l.kind != "raster" and photos.FIELD in getattr(l, "gdf", ()):
                self.pick.addItem(l.name, id(l))
        self.pick.setCurrentIndex(max(0, self.pick.findData(keep)))

    def layer(self):
        return next((l for l in self.host.layers if id(l) == self.pick.currentData()), None)

    def start(self):
        l = self.layer()
        self.row = None
        if l is None or not len(l.gdf):
            return self.view.set(None, text="Projede fotoğraf katmanı yok. Saha menüsünden konumlu fotoğraf ekle.")
        on = np.flatnonzero(l.selected)
        self.show_row(int(on[0]) if len(on) else 0)

    def follow(self):
        """Haritada seçim değişince seçilen fotoğrafa geçer."""
        if self.pick.count() != sum(l.kind != "raster" and photos.FIELD in getattr(l, "gdf", ()) for l in self.host.layers) or self.layer() is None:
            self.fill()
        l = self.layer()
        if l is None:
            return self.view.set(None, text="Projede fotoğraf katmanı kalmadı.")
        on = np.flatnonzero(l.selected)
        if len(on) and self.row not in on:
            self.show_row(int(on[0]))

    def step(self, by):
        l = self.layer()
        if l is None or not len(l.gdf):
            return
        self.show_row(((self.row or 0) + by) % len(l.gdf))
        l.selected = np.arange(len(l.gdf)) == self.row
        self.host.selection_from(l)

    def show_row(self, i):
        l = self.layer()
        self.row = i
        r = l.gdf.iloc[i]
        path = r[photos.FIELD]
        words = [f"{i + 1} / {len(l.gdf)}", str(r.get("ad") or "")]
        if r.get("tarih") is not None and str(r.get("tarih")) not in ("NaT", "nan", "None"):
            words.append(str(r["tarih"])[:16])
        if isinstance(r.get("yön"), float) and np.isfinite(r["yön"]):
            words.append(f"yön {r['yön']:.0f}°")
        round_ = str(r.get("360")) == "evet"
        try:
            if not isinstance(path, str) or not path:
                raise core.PaftaError("Bu kayıtta fotoğraf yok.")
            self.view.set(photos.picture(path, 8000 if round_ else 6000), round_)
            words.append("çevreye bakmak için sürükle, yaklaşmak için tekerleği çevir" if round_ else "")
        except core.PaftaError as exc:
            self.view.set(None, text=str(exc))
        self.info.setText("  |  ".join(w for w in words if w))

    def show_on_map(self):
        l = self.layer()
        if l is None or self.row is None:
            return
        l.selected = np.arange(len(l.gdf)) == self.row
        self.host.selection_from(l)
        x, y = l.geoms(self.host.crs)[0][self.row].coords[0][:2]
        self.host.canvas.centre = (x, y)
        self.host.canvas.refresh()


def add(host, paths=None):
    """Saha menüsü: fotoğraf seç, noktaları haritaya koy, pencereyi aç."""
    if paths is None:
        paths = QFileDialog.getOpenFileNames(host, "Konumlu fotoğraflar", "", "Fotoğraf (*.jpg *.jpeg *.png *.webp *.tif *.tiff)")[0]
    if not paths:
        return

    def done(found):
        layer, left = found
        fans = photos.views(layer)
        host.add_layers([l for l in (fans, layer) if l is not None])
        host.message.setText(f"{len(layer.gdf)} fotoğraf haritaya kondu" + (f", {len(left)} fotoğrafta konum yok: {', '.join(left[:5])}" if left else ""))
        host.open_photos()
    host.run("Fotoğraflar okunuyor…", lambda: photos.load(paths, host.crs, lambda t: core.progress[0](t)), done)
