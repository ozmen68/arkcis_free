"""Zaman çubuğu: tarihli katmanları adım adım gösterir, animasyon olarak kaydeder."""
import numpy as np
import pandas as pd
from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QImage, QPainter
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLabel, QPushButton, QSlider, QSpinBox,
                               QVBoxLayout, QWidget)

from . import render, timestat
from .core import PaftaError

FORMATS = {"Saat": "%d.%m.%Y %H:%M", "Gün": "%d.%m.%Y", "Hafta": "%d.%m.%Y", "Ay": "%m.%Y", "Üç ay": "%m.%Y", "Yıl": "%Y"}
MAX_FRAMES = 300


def _combo(items=(), wide=12):
    box = QComboBox()
    box.addItems(items)
    box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)     # uzun adlar pencereyi genişletmesin
    box.setMinimumContentsLength(wide)
    return box


def suggest(low, high):
    """Aralığı 12-60 arası parçaya bölen takvim adımı."""
    days = (high - low) / pd.Timedelta(days=1)
    return next((name for name, size in (("Saat", 1 / 24), ("Gün", 1), ("Hafta", 7), ("Ay", 30.4), ("Üç ay", 91.3)) if days / size <= 60), "Yıl")


def frames(host, steps, change):
    """Haritanın her adımdaki resmini çizen işlev. steps: (yazı, değer); change(katman kopyası, asıl katmanın kimliği, değer)."""
    c = host.canvas
    crs, w, h, ext = host.crs, c.width(), c.height(), c.extent()
    layers = [(l.snapshot(), id(l)) for l in host.layers]

    def draw():
        for text, value in steps:
            for l, key in layers:
                change(l, key, value)
            img = QImage(w, h, QImage.Format_RGB888)
            img.fill(Qt.white)
            p = QPainter(img)
            render.draw_map(p, [l for l, _ in layers], crs, ext, w, h, 1.0, False)
            font = QFont(p.font())
            font.setPixelSize(20)
            p.setFont(font)
            wide = p.fontMetrics().horizontalAdvance(text) + 24
            p.fillRect(QRectF(12, 12, wide, 36), QColor(255, 255, 255, 225))
            p.setPen(QColor("#1c2430"))
            p.drawText(QRectF(12, 12, wide, 36), Qt.AlignCenter, text)
            p.end()
            yield np.frombuffer(img.constBits(), np.uint8).reshape(h, img.bytesPerLine())[:, :w * 3].reshape(h, w, 3).copy()
    return draw


def save_gif(parent, host, draw, wait, name, path=None):
    path = path or QFileDialog.getSaveFileName(parent, "Animasyonu kaydet", name, "GIF animasyonu (*.gif)")[0]
    if not path:
        return
    path = path if path.lower().endswith(".gif") else path + ".gif"

    def work():
        from PIL import Image
        try:
            shots = [Image.fromarray(a).quantize(128) for a in draw()]
            shots[0].save(path, save_all=True, append_images=shots[1:], duration=wait, loop=0)
        except OSError as exc:
            raise PaftaError(f"Animasyon yazılamadı: {exc}") from exc
    host.run("Animasyon hazırlanıyor…", work, lambda _: host.message.setText(f"Animasyon kaydedildi: {path}"))


class TimeBar(QWidget):
    def __init__(self, host):
        super().__init__()
        self.host, self.edges, self._quiet, self._started = host, None, False, False
        self.layer, self.field = _combo(wide=10), _combo(wide=8)
        self.layer.currentIndexChanged.connect(lambda _: self._fields())
        self.field.activated.connect(lambda _: self._picked())
        self.every, self.step = QSpinBox(minimum=1, maximum=999), _combo(timestat.STEPS, 6)
        self.every.valueChanged.connect(lambda _: self._rebuild())
        self.step.currentIndexChanged.connect(lambda _: self._rebuild())
        self.total = QCheckBox("Baştan biriktir")
        self.total.toggled.connect(lambda _: self.apply())
        self.play = QPushButton("Oynat", checkable=True)
        self.play.toggled.connect(self._play)
        self.save = QPushButton("Animasyonu kaydet…", clicked=lambda: self.save_gif())
        self.close_ = QPushButton("Kapat", clicked=lambda: self.toggle(False))
        self.slider = QSlider(Qt.Horizontal)
        self.slider.valueChanged.connect(lambda _: self.apply())
        self.label = QLabel(minimumWidth=150)
        self.timer = QTimer(self, interval=700)
        self.timer.timeout.connect(self._tick)
        top, low = QHBoxLayout(), QHBoxLayout()
        for w in (self.play, self.label):
            top.addWidget(w)
        top.addWidget(self.slider, 1)
        for w in (self.save, self.close_):
            top.addWidget(w)
        for w in (QLabel("Katman"), self.layer, QLabel("Tarih"), self.field, QLabel("Adım"), self.every, self.step, self.total):
            low.addWidget(w)
        low.addStretch(1)
        box = QVBoxLayout(self)
        box.setContentsMargins(8, 6, 8, 6)
        box.addLayout(top)
        box.addLayout(low)

    # --- katmanlar
    def timed(self):
        return [l for l in self.host.layers if (l.moments() is not None if l.kind == "raster" else l.kind == "vector" and l.time_field in l.gdf.columns)]

    def toggle(self, on=None):
        on = self.isHidden() if on is None else on
        self.setVisible(on)
        self.play.setChecked(False)
        if not on:
            for l in self.host.all_layers():
                l.window = None
            return self.host.canvas.refresh()
        now = self.host.current()
        self.refresh()
        if now is not None and now.kind == "vector":
            self.layer.setCurrentIndex(max(0, self.layer.findData(id(now))))
        if not self.timed():        # tarihi olan ilk katmanla başla
            pool = [now] if now is not None and now.kind == "vector" else []
            for l in pool + [l for l in self.host.layers if l.kind == "vector" and l is not now]:
                found = timestat.time_fields(l)
                if found:
                    l.time_field = found[0]
                    self.layer.setCurrentIndex(self.layer.findData(id(l)))
                    self._fields()
                    break
            self._rebuild(True)
        elif self.edges is None or not self._started:
            self._rebuild(True)
        self._started = True
        return None

    def refresh(self):
        """Katman listesi ya da veri değiştiğinde çağrılır."""
        if self.isHidden():
            return
        keep = self.layer.currentData()
        self._quiet = True
        self.layer.clear()
        for l in self.host.layers:
            if l.kind == "vector":
                self.layer.addItem(l.name, id(l))
        self.layer.setCurrentIndex(max(0, self.layer.findData(keep)))
        self._quiet = False
        self._fields()
        self._rebuild()

    def _layer(self):
        return next((l for l in self.host.layers if id(l) == self.layer.currentData()), None)

    def _fields(self):
        if self._quiet:
            return
        l = self._layer()
        self.field.clear()
        self.field.addItem("Zamansız", None)
        for f in timestat.time_fields(l) if l else []:
            self.field.addItem(str(f), f)
        self.field.setCurrentIndex(max(0, self.field.findData(l.time_field) if l else 0))

    def _picked(self):
        l = self._layer()
        if l:
            l.time_field, l.window = self.field.currentData(), None
            self.host.touch()
            self._rebuild(True)

    # --- adımlar
    def span(self):
        seen = []
        for l in self.timed():
            try:
                t = l.moments() if l.kind == "raster" else l.when()
            except PaftaError:
                continue
            seen += [t[~np.isnat(t)].min(), t[~np.isnat(t)].max()]
        return (pd.Timestamp(min(seen)), pd.Timestamp(max(seen))) if seen else None

    def _pace(self):
        """Zamanlı rasterde her adım bir tarihe denk gelsin: (adım, kaçta bir)."""
        t = next((l.moments() for l in self.timed() if l.kind == "raster"), None)
        if t is None or not 2 < len(t) <= timestat.MAX_STEPS:
            return None
        hours = float(np.median(np.diff(t)) / np.timedelta64(1, "h"))
        for name, size in (("Yıl", 8760), ("Üç ay", 2184), ("Ay", 730), ("Hafta", 168), ("Gün", 24), ("Saat", 1)):
            n = round(hours / size)
            if n >= 1 and abs(hours - n * size) <= .05 * n * size:
                return name, n
        return None

    def _rebuild(self, fresh=False):
        """Adımları yeniden kurar; olabildiğince aynı tarihte kalır."""
        if self._quiet or self.isHidden():
            return
        span = self.span()
        at = self.edges[self.slider.value()] if self.edges is not None and not fresh else None
        self.edges = None
        self._quiet = True
        if span:
            if fresh:
                step, every = self._pace() or (suggest(*span), 1)
                self.every.setValue(every)
                self.step.setCurrentText(step)
            try:
                self.edges = timestat.steps(*span, self.step.currentText(), self.every.value())
            except PaftaError as exc:
                self.label.setText(str(exc))
            else:
                self.slider.setRange(0, len(self.edges) - 2)
                self.slider.setValue(0 if at is None else int(np.clip(self.edges.searchsorted(at, "right") - 1, 0, len(self.edges) - 2)))
        else:
            self.label.setText("Bu haritada tarihli katman seçilmedi.")
        for w in (self.play, self.save, self.slider):
            w.setEnabled(self.edges is not None)
        self._quiet = False
        self.apply()

    def text(self, k):
        f = FORMATS[self.step.currentText()]
        a, b = self.edges[0 if self.total.isChecked() else k], self.edges[k + 1] - pd.Timedelta(seconds=1)
        a, b = a.strftime(f), b.strftime(f)
        return a if a == b else f"{a} - {b}"

    def window(self, k):
        return None if self.total.isChecked() else self.edges[k], self.edges[k + 1]

    def apply(self):
        if self._quiet or self.isHidden():
            return
        for l in self.host.layers:
            l.window = self.window(self.slider.value()) if self.edges is not None and l in self.timed() else None
        if self.edges is not None:
            self.label.setText(self.text(self.slider.value()))
        self.host.canvas.refresh()

    # --- oynatma ve kayıt
    def _play(self, on):
        self.play.setText("Durdur" if on else "Oynat")
        if on and self.slider.value() == self.slider.maximum():
            self.slider.setValue(0)
        self.timer.start() if on else self.timer.stop()

    def _tick(self):
        if self.host.canvas.busy:       # çizim yetişmiyorsa kare atlanmaz, beklenir
            return
        if self.slider.value() >= self.slider.maximum():
            return self.play.setChecked(False)
        self.slider.setValue(self.slider.value() + 1)

    def frames(self):
        """Her adımın resmini çizen işlev; arka planda çalışabilir."""
        timed = {id(l) for l in self.timed()}

        def change(l, key, window):
            l.window = window if key in timed else None
        return frames(self.host, [(self.text(k), self.window(k)) for k in range(len(self.edges) - 1)], change)

    def save_gif(self, path=None):
        if self.edges is None:
            return
        if len(self.edges) - 1 > MAX_FRAMES:
            return self.host.error(f"Animasyon en fazla {MAX_FRAMES} adım olabilir. Daha uzun bir adım seç.")
        self.play.setChecked(False)
        save_gif(self, self.host, self.frames(), self.timer.interval(), "zaman.gif", path)
