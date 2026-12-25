"""Su düzeyi çubuğu: baskın rasterindeki suyu kaydırarak yükseltir, alanı, hacmi ve etkilenenleri anında yazar."""
import numpy as np
import pandas as pd
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QDoubleSpinBox, QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout, QWidget

from . import core, flood
from .core import PaftaError
from .timeui import _combo, frames, save_gif

TICKS = 200


def amount(v, unit):
    """12.340.000 m³ yerine 12,34 milyon m³"""
    for size, name in ((1e9, "milyar "), (1e6, "milyon "), (1e4, "bin ")):
        if v >= size:
            return f"{core.fmt(v / (1e3 if name == 'bin ' else size), 1 if name == 'bin ' else 2)} {name}{unit}"
    return f"{core.fmt(v, 0)} {unit}"


class WaterBar(QWidget):
    def __init__(self, host):
        super().__init__()
        self.host, self._quiet, self.curve, self.hits = host, False, None, None
        self._keys = (None, None)
        self.layer, self.things, self.field = _combo(wide=14), _combo(wide=12), _combo(wide=9)
        self.layer.activated.connect(lambda _: self.load())
        self.things.activated.connect(lambda _: (self._fields(), self.load()))
        self.field.activated.connect(lambda _: self.show_numbers())
        self.level = QDoubleSpinBox(decimals=2, minimum=-1e5, maximum=1e5, singleStep=.1, suffix=" m", keyboardTracking=False)
        self.level.valueChanged.connect(lambda _: self._typed())
        self.slider = QSlider(Qt.Horizontal, minimum=0, maximum=TICKS)
        self.slider.valueChanged.connect(lambda _: self._slid())
        self.low, self.high = (QDoubleSpinBox(decimals=2, minimum=-1e5, maximum=1e5, suffix=" m", keyboardTracking=False) for _ in range(2))
        for box in (self.low, self.high):
            box.valueChanged.connect(lambda _: self._typed())
        self.play = QPushButton("Oynat", checkable=True)
        self.play.toggled.connect(self._play)
        self.save = QPushButton("Animasyonu kaydet…", clicked=lambda: self.save_gif())
        self.pick = QPushButton("Etkilenenleri seç", clicked=lambda: self.select())
        self.out = QPushButton("Su alanını katman yap", clicked=lambda: self.to_layer())
        self.close_ = QPushButton("Kapat", clicked=lambda: self.toggle(False))
        self.numbers = QLabel(textInteractionFlags=Qt.TextSelectableByMouse, wordWrap=True)
        self.timer = QTimer(self, interval=150)
        self.timer.timeout.connect(self._tick)
        rows = [QHBoxLayout() for _ in range(3)]
        for w in (self.play, QLabel("Su düzeyi"), self.level):
            rows[0].addWidget(w)
        rows[0].addWidget(self.slider, 1)
        for w in (self.save, self.close_):
            rows[0].addWidget(w)
        rows[1].addWidget(self.numbers, 1)
        for w in (self.pick, self.out):
            rows[1].addWidget(w)
        for w in (QLabel("Baskın rasteri"), self.layer, QLabel("Etkilenen"), self.things, QLabel("Topla"), self.field, QLabel("Çubuk"), self.low, QLabel("-"), self.high):
            rows[2].addWidget(w)
        rows[2].addStretch(1)
        box = QVBoxLayout(self)
        box.setContentsMargins(8, 6, 8, 6)
        for r in rows:
            box.addLayout(r)

    # --- katmanlar
    def _find(self, box):
        return next((l for l in self.host.layers if id(l) == box.currentData()), None)

    def current(self):
        return self._find(self.layer)

    def toggle(self, on=None):
        on = self.isHidden() if on is None else on
        self.play.setChecked(False)
        self.setVisible(on)
        if on:
            self._keys = (None, None)
            self.refresh()

    def refresh(self):
        """Katman listesi değişince çağrılır."""
        if self.isHidden():
            return
        keep, thing, field = self.layer.currentData(), self.things.currentData(), self.field.currentData()
        for box in (self.layer, self.things):
            box.clear()
        self.things.addItem("Yok", None)
        for l in self.host.layers:
            if flood.info(l):
                self.layer.addItem(l.name, id(l))
            elif l.kind == "vector":
                self.things.addItem(l.name, id(l))
        now = self.host.current()
        want = keep if self.layer.findData(keep) >= 0 else id(now) if now is not None else None
        self.layer.setCurrentIndex(max(0, self.layer.findData(want)))
        self.things.setCurrentIndex(max(0, self.things.findData(thing)))
        self._fields(field)
        self.load()

    def _fields(self, keep=None):
        self.field.clear()
        self.field.addItem("Yok", None)
        l = self._find(self.things)
        for f in l.fields if l else []:
            if core.is_number(l.gdf[f]):
                self.field.addItem(str(f), f)
        self.field.setCurrentIndex(max(0, self.field.findData(keep)))

    def load(self):
        """Seçilen raster ve nesneler için hesap; değişmediyse yeniden yapılmaz."""
        l, things = self.current(), self._find(self.things)
        for w in (self.play, self.save, self.slider, self.level, self.out):
            w.setEnabled(l is not None)
        self.pick.setEnabled(l is not None and things is not None)
        if l is None:
            self.curve, self._keys = None, (None, None)
            self.numbers.setText("Bu haritada su baskını rasteri yok. Önce “Su baskını hazırla” ya da “Dere taşkını hazırla” aracını çalıştır.")
            return
        keys = (l.raster, None if things is None else (id(things), id(things.gdf), things.filter, l.raster))
        if keys == self._keys or self.host._job:
            return self._range(l, False)
        fresh = keys[0] != self._keys[0]

        def work():
            return (flood.Curve(l) if fresh else self.curve), (flood.reached(l, things) if things is not None else None)

        def done(got):
            (self.curve, self.hits), self._keys = got, keys
            self._range(l, fresh)
        self.host.run("Su baskını hesaplanıyor…", work, done)

    def _range(self, l, fresh):
        if fresh:
            _, low, high, step = flood.suggest(flood.info(l))
            self._quiet = True
            self.low.setValue(low)
            self.high.setValue(max(high, l.water or low))
            self.level.setSingleStep(step)
            self._quiet = False
        self.set_level(l.water if l.water is not None else self.low.value())

    # --- düzey
    def set_level(self, v):
        self._quiet = True
        self.level.setValue(v)
        span = max(self.high.value() - self.low.value(), 1e-6)
        self.slider.setValue(int(np.clip(round((v - self.low.value()) / span * TICKS), 0, TICKS)))
        self._quiet = False
        self._apply()

    def _at(self, tick):
        return self.low.value() + (self.high.value() - self.low.value()) * tick / TICKS

    def _slid(self):
        if not self._quiet:
            self._quiet = True
            self.level.setValue(self._at(self.slider.value()))
            self._quiet = False
            self._apply()

    def _typed(self):
        if not self._quiet:
            self.set_level(self.level.value())

    def _apply(self):
        l = self.current()
        if l is None or self.curve is None:
            return
        v = round(self.level.value(), 2)
        if l.water != v:
            l.water = v
            self.host.touch()
            self.host.canvas.refresh(delay=True)
        self.show_numbers()

    def text(self, v):
        area, volume, mean = self.curve.at(v)
        parts = [f"Alan {core.fmt(area / 1e4, 2)} ha", f"Hacim {amount(volume, 'm³')}", f"Ortalama derinlik {core.fmt(mean, 2)} m"]
        if self.hits is not None:
            g, first, _ = self.hits
            hit = first <= v
            parts.append(f"Etkilenen {core.fmt(int(hit.sum()), 0)} / {core.fmt(len(g), 0)}")
            f = self.field.currentData()
            if f in g:
                parts.append(f"{f} toplamı {core.fmt(float(pd.to_numeric(g[f], errors='coerce')[hit].sum()), 0)}")
        return "   ·   ".join(parts)

    def show_numbers(self):
        if self.curve is not None and self.current() is not None:
            self.numbers.setText(self.text(self.level.value()))

    # --- işler
    def select(self):
        things = self._find(self.things)
        if things is None or self.hits is None:
            return
        mask = np.zeros(len(things.gdf), bool)
        at = np.arange(len(things.gdf)) if things.passed() is None else np.flatnonzero(things.passed())
        mask[at[self.hits[1] <= self.level.value()]] = True
        things.selected = mask
        self.host.sync(self.host.layers.index(things))
        self.host.canvas.refresh()
        self.host.message.setText(f"{int(mask.sum())} nesne seçildi")

    def to_layer(self):
        l, v = self.current(), self.level.value()
        name = f"{l.name} - {core.fmt(v, 2)} m"
        self.host.run("Su alanı çıkarılıyor…", lambda: flood.extent(l, v), lambda g: self.host.add_layers([core.Layer(name, g)]))

    def _play(self, on):
        self.play.setText("Durdur" if on else "Oynat")
        if on and self.slider.value() >= TICKS:
            self.slider.setValue(0)
        self.timer.start() if on else self.timer.stop()

    def _tick(self):
        if self.host.canvas.busy:
            return
        if self.slider.value() >= TICKS:
            return self.play.setChecked(False)
        self.slider.setValue(self.slider.value() + 2)

    def save_gif(self, path=None, count=40):
        l = self.current()
        if l is None or self.curve is None:
            return
        self.play.setChecked(False)
        steps = [self._at(TICKS * i / (count - 1)) for i in range(count)]
        key = id(l)

        def change(copy, k, v):
            if k == key:
                copy.water = v
        try:
            draw = frames(self.host, [(f"Su düzeyi {core.fmt(v, 2)} m", v) for v in steps], change)
        except PaftaError as exc:
            return self.host.error(str(exc))
        save_gif(self, self.host, draw, self.timer.interval(), "su_baskini.gif", path)
