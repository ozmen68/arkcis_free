"""Rota paneli: haritaya tıklayarak durak ekleme, anında rota ve yol tarifi."""
import html

import geopandas as gpd
import shapely
from pyproj import Transformer
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QFormLayout, QHBoxLayout, QListWidget, QListWidgetItem, QPushButton, QSizePolicy,
                               QTextBrowser, QVBoxLayout, QWidget)

from . import nettools, network
from .core import Layer, PaftaError
from .widgets import NumberBox


def distance_text(m):
    return f"{m / 1000:.1f} km".replace(".", ",") if m >= 1000 else f"{m:.0f} m"


def time_text(t):
    return f"{int(round(t)) // 60} sa {int(round(t)) % 60} dk" if t >= 59.5 else f"{t:.0f} dk" if t >= 1 else "1 dk'dan az"


class RoutePanel(QWidget):
    pick = Signal(bool)     # tıklayarak ekleme açık mı

    def __init__(self, host):
        super().__init__()
        self.host, self.net, self.key, self.result = host, None, None, None
        self.roads, self.cost = QComboBox(), QComboBox()
        for text, value in network.COSTS.items():
            self.cost.addItem(text, value)
        self.fields = {k: QComboBox() for k in nettools.GUESS}
        self.default = NumberBox(50)
        self.order = QComboBox()
        for text, value in nettools.ORDER.items():
            self.order.addItem(text, value)
        for w in (self.roads, self.cost, self.order, *self.fields.values()):    # uzun adlar paneli genişletip haritayı daraltmasın
            w.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            w.setMinimumContentsLength(10)
        self.default.setMinimumWidth(80)
        self.default.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.crossing = QCheckBox("Her kesişme kavşaktır")
        self.crossing.setToolTip("Çizgiler ortak köşesi olmadan kesişiyorsa işaretle. Köprü ve alt geçitler de kavşak sayılır.")
        self.stops = QListWidget()
        self.stops.setDragDropMode(QAbstractItemView.InternalMove)
        self.text = QTextBrowser()
        self.add = QPushButton("Haritada durak ekle", checkable=True)
        self.add.clicked.connect(lambda _=False: self.pick.emit(self.add.isChecked()))
        form = QFormLayout(rowWrapPolicy=QFormLayout.WrapLongRows)
        for label, w in (("Yol katmanı", self.roads), ("Ölçüt", self.cost), ("Hız alanı", self.fields["speed"]),
                         ("Hız boşsa (km/sa)", self.default), ("Tek yön alanı", self.fields["oneway"]), ("Yol adı", self.fields["name"]),
                         ("Sıra", self.order), ("", self.crossing)):
            form.addRow(label, w)
        row = QHBoxLayout()
        for text, fn in (("Durağı sil", self.remove), ("Temizle", self.clear), ("Katman yap", self.keep)):
            row.addWidget(QPushButton(text, clicked=lambda _=False, f=fn: f()))
        box = QVBoxLayout(self)
        box.addLayout(form)
        box.addWidget(self.add)
        box.addWidget(self.stops, 1)
        box.addLayout(row)
        box.addWidget(self.text, 2)
        self.roads.currentIndexChanged.connect(self._fields)
        for w in (self.cost, self.order, *self.fields.values()):
            w.activated.connect(lambda _: self.solve())
        self.default.editingFinished.connect(self.solve)
        self.crossing.toggled.connect(lambda _: self.solve())
        self.stops.model().rowsMoved.connect(lambda *_: self.solve())
        self.refresh()

    def layer(self):
        return next((l for l in self.host.layers if id(l) == self.roads.currentData()), None)

    def refresh(self):
        """Katman listesi değişince çizgi katmanlarını yeniler; seçim korunur."""
        now = self.roads.currentData()
        lines = [l for l in self.host.layers if l.kind == "vector" and l.geometry_name() == "Çizgi"]
        if [(id(l), l.name) for l in lines] == [(self.roads.itemData(i), self.roads.itemText(i)) for i in range(self.roads.count())]:
            return
        self.roads.blockSignals(True)
        self.roads.clear()
        for l in lines:
            self.roads.addItem(l.name, id(l))
        self.roads.setCurrentIndex(max(0, self.roads.findData(now)) if lines else -1)
        self.roads.blockSignals(False)
        if self.roads.currentData() != now:
            self._fields()

    def _fields(self):
        layer = self.layer()
        names = [str(f) for f in layer.fields] if layer else []
        for k, w in self.fields.items():
            w.clear()
            w.addItem("Yok", None)
            for n in names:
                w.addItem(n, n)
            guess = nettools.guess(k, names)
            w.setCurrentIndex(w.findData(guess) if guess else 0)

    def add_stop(self, x, y):
        """x, y: etkin haritanın sisteminde."""
        if self.host.crs is None:
            return self.host.error("Rota için haritanın koordinat sistemi tanımlı olmalı.")
        item = QListWidgetItem(f"Durak {self.stops.count() + 1}")
        lon, lat = Transformer.from_crs(self.host.crs, 4326, always_xy=True).transform(x, y)
        item.setData(256, (lon, lat))
        self.stops.addItem(item)
        return self.solve()

    def remove(self):
        for i in self.stops.selectedItems():
            self.stops.takeItem(self.stops.row(i))
        self.solve()

    def clear(self):
        self.stops.clear()
        self.solve()

    def _points(self):
        return [self.stops.item(i).data(256) for i in range(self.stops.count())]

    def show_track(self):
        """Durakları ve rotayı etkin haritanın sistemine çevirip çizdirir."""
        crs, xy = self.host.crs, self._points()
        if crs is None or not xy:
            return self.host.canvas.set_track(None, [])
        to = Transformer.from_crs(4326, crs, always_xy=True)
        lines = [] if self.result is None else [shapely.get_coordinates(g) for g in self.result[0].geometry.to_crs(crs)]
        return self.host.canvas.set_track(lines, [to.transform(*p) for p in xy])

    def solve(self):
        self.result = None
        self.show_track()
        xy, layer = self._points(), self.layer()
        if len(xy) < 2:
            return self.text.setPlainText("Rota için haritada en az iki durak seç.")
        if layer is None:
            return self.text.setPlainText("Önce bir yol (çizgi) katmanı ekle.")
        opt = (self.cost.currentData(), self.fields["speed"].currentData(), self.default.value(), self.fields["oneway"].currentData(),
               "cross" if self.crossing.isChecked() else "vertex", self.fields["name"].currentData())
        gdf, mode = layer.gdf, self.order.currentData()
        stops = gpd.GeoDataFrame(geometry=gpd.points_from_xy(*zip(*xy)), crs=4326)
        names = [self.stops.item(i).text() for i in range(len(xy))]

        def work():
            if self.key is None or self.key[0] is not gdf or self.key[1] != opt:
                self.net, self.key = network.Network(gdf, *opt), (gdf, opt)
            return network.route(self.net, stops, names, mode, 1000.0)

        def fail(text):
            self.text.setPlainText(text)
        return self.host.run("Rota hesaplanıyor…", work, self._done, fail)

    def _done(self, result):
        self.result = result
        self.show_track()
        legs, _, guide = result
        rows = "".join(f"<tr><td>{html.escape(t)}&nbsp;&nbsp;</td><td align='right'>{'' if not m else distance_text(m)}</td></tr>"
                       for t, m in zip(guide["tarif"], guide["mesafe_m"]))
        self.text.setHtml(f"<h3>{distance_text(legs['toplam_m'].iloc[-1])}, {time_text(legs['toplam_dk'].iloc[-1])}</h3><table>{rows}</table>")

    def keep(self):
        if self.result is None:
            return self.host.error("Önce bir rota oluştur.")
        legs, halts, guide = (Layer(n, d) for n, d in zip(("Rota", "Rota durakları", "Yol tarifi"), self.result))
        legs.width, legs.color, guide.visible, halts.label_field = 4.0, "#1f6fb2", False, "sıra"
        return self.host.add_layers([guide, legs, halts])
