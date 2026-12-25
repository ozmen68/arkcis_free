"""Hazır model kütüphanesi penceresi ve tıklayarak sınır çizme aracı (“Akıllı çiz”)."""
import threading

import numpy as np
import shapely
from pyproj import Transformer
from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QDialog, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget

from . import deep, deepui, edit, outline, zoo
from .imagery import COLORS

TIP = "Nesneye tıkla; sınırı kendiliğinden çizilir. Sağ tık yer çıkarır, S boyutu değiştirir, Enter ekler, Esc vazgeçer"


def install(host, key, then=lambda: None):
    e = zoo.ALL[key]
    stop = threading.Event()

    def done(_):
        host.message.setText(f"{e.title} modeli hazır")
        then()
    return host.run(f"{e.title} indiriliyor…", lambda: zoo.install(key, deepui._reporter(host, stop)), done, cancel=stop.set)


def need(host, key, then):
    """Model yoksa indirmeyi önerir; hazır olunca `then` çalışır."""
    if zoo.ready(key):
        return then()
    e = zoo.ALL[key]
    if host.confirm(f"Bu iş için “{e.title}” modeli gerekiyor ({e.size / 1e6:.0f} MB, bir kez iner).\nKaynak: {e.credit}, lisans: {e.licence}." + (f"\nLisans metni: {e.terms}" if e.terms else "") + "\n\nŞimdi indirilsin mi?"):
        return install(host, key, then)
    return None


class Library(QDialog):
    """Modeller, ne işe yaradıkları, lisansları ve indirme düğmeleri."""

    def __init__(self, host):
        super().__init__(host)
        self.host = host
        self.setWindowTitle("Hazır model kütüphanesi")
        self.resize(640, 620)
        self.body = QVBoxLayout()
        inner = QWidget()
        inner.setLayout(self.body)
        area = QScrollArea(widgetResizable=True, frameShape=QFrame.NoFrame, horizontalScrollBarPolicy=Qt.ScrollBarAlwaysOff)
        area.setWidget(inner)
        box = QVBoxLayout(self)
        box.addWidget(QLabel("Bu modeller önceden eğitilmiştir; örnek çizmeden çalışır. Bir kez iner, sonra internetsiz kullanılır. Görüntülerin bilgisayarından çıkmaz.", wordWrap=True))
        box.addWidget(area, 1)
        self.buttons = {}
        self.fill()

    def fill(self):
        while self.body.count():
            w = self.body.takeAt(0).widget()
            if w:
                w.hide()
                w.deleteLater()
        self.buttons.clear()
        for key, e in zoo.ALL.items():
            on = zoo.ready(key)
            card = QFrame(frameShape=QFrame.StyledPanel)
            col = QVBoxLayout(card)
            title = QLabel(f"<b>{e.title}</b>" + (" · hazır" if on else f" · {e.size / 1e6:.0f} MB"))
            col.addWidget(title)
            for text in (e.text, f"Sınırı: {e.limits}", f"Kaynak: {e.credit}. Lisans: {e.licence}."):
                col.addWidget(QLabel(text, wordWrap=True))
            row = QHBoxLayout()
            acts = [("Kaynak sayfası", lambda _=False, u=e.page: QDesktopServices.openUrl(QUrl(u)))]
            if e.terms:
                acts.append(("Lisans metni", lambda _=False, u=e.terms: QDesktopServices.openUrl(QUrl(u))))
            if on:
                acts += [("Sil", lambda _=False, k=key: self.drop(k)), ("Kullan…", lambda _=False, k=key: self.use(k))]
                if "model.egitim" in e.files:
                    acts.insert(-1, ("Örneklerimle eğit…", lambda _=False, k=key: self.tune(k)))
            else:
                acts.append(("İndir", lambda _=False, k=key: install(self.host, k, self.fill)))
            row.addStretch(1)
            for text, f in acts:
                b = QPushButton(text, clicked=f)
                b.setAutoDefault(False)
                row.addWidget(b)
                self.buttons[key, text] = b
            col.addLayout(row)
            self.body.addWidget(card)
        self.body.addStretch(1)

    def drop(self, key):
        if self.host.confirm(f"“{zoo.ALL[key].title}” modeli bilgisayardan silinsin mi? Gerekirse yeniden indirebilirsin."):
            zoo.remove(key)
            self.fill()

    def use(self, key):
        self.accept()
        if key == "sinir":
            return self.host.modes["outline"].trigger()
        return self.host.run_tool({"arazi": "image_land", "agac": "image_trees", "arac": "image_cars", "bina": "image_buildings"}[key])

    def tune(self, key):
        self.accept()
        return deepui.open_train(self.host, self.host.samples.layer(), str(zoo.path(key)))


class SmartDraw:
    """Haritaya tıklandıkça görüntüdeki nesnenin sınırını önerir; Enter ile katmana ekler."""

    def __init__(self, host):
        self.host, self.canvas = host, host.canvas
        self.view = self.source = None
        self.points, self.size, self.shape = [], 0, None
        c = self.canvas
        c.pointed.connect(self.click)
        c.outlineKey.connect(self.key)
        c.modeChanged.connect(lambda mode: self.clear() if mode != "outline" else None)

    def start(self):
        need(self.host, "sinir", lambda: (self.canvas.set_mode("outline"), self.canvas.setFocus(), self.host.message.setText(TIP)))
        if self.canvas.mode != "outline" and self.host._job is None:
            self.host.modes["pan"].trigger()

    def clear(self):
        self.points, self.shape = [], None
        self.canvas.set_preview(None, [])

    def image(self, x, y):
        """Tıklanan yerdeki en üst görünür görüntü; seçili katman görüntüyse o."""
        pool = [l for l in self.host.layers if l.raster and not l.online and l.visible]
        now = self.host.current()
        for l in sorted(pool, key=lambda l: l is not now):
            e = l.extent(self.host.crs)
            if e is not None and e[0] <= x <= e[2] and e[1] <= y <= e[3]:
                return l
        return None

    def click(self, x, y, on):
        layer = self.source if self.points else self.image(x, y)
        if layer is None:
            return self.host.message.setText("Burada bilgisayarındaki bir görüntü yok. Çevrimiçi altlıkta akıllı çizim yapılamaz")
        if not on and not self.points:
            return self.host.message.setText("Önce nesnenin içine sol tıkla")
        there = Transformer.from_crs(self.host.crs, layer.crs, always_xy=True) if layer.crs != self.host.crs and layer.crs and self.host.crs else None
        go = (lambda a, b: there.transform(a, b)) if there else (lambda a, b: (a, b))
        px, py = go(x, y)
        ext = self.canvas.extent()
        a, b = go(ext[0], (ext[1] + ext[3]) / 2), go(ext[2], (ext[1] + ext[3]) / 2)
        side = max(abs(b[0] - a[0]), abs(b[1] - a[1]))
        self.points.append((px, py, on))
        if self.view is not None and self.source is layer and self.stamp == self._stamp(layer) and (self.view.fits(px, py, side) or len(self.points) > 1):
            return self.draw()

        def ready(view):
            self.view, self.source, self.stamp = view, layer, self._stamp(layer)
            self.draw()

        def failed(text):
            self.clear()
            self.host.error(text)
        return self.host.run("Görüntü inceleniyor…", lambda: outline.View(layer, px, py, side), ready, failed)

    @staticmethod
    def _stamp(layer):
        import os
        try:
            return layer.raster, os.stat(layer.raster).st_mtime_ns
        except OSError:
            return layer.raster, 0

    def draw(self):
        if not self.points:
            return self.clear()
        ok, got = self.host._try(lambda: self.view.outline(self.points, size=outline.SIZES[self.size]))
        if not ok:
            return self.clear()
        self.shape, sure = got
        crs, to = self.source.crs, self.host.crs
        back = Transformer.from_crs(crs, to, always_xy=True) if crs != to and crs and to else None
        move = (lambda g: shapely.transform(g, lambda v: np.column_stack(back.transform(v[:, 0], v[:, 1])))) if back else (lambda g: g)
        self.canvas.set_preview(None if self.shape is None else move(self.shape), [(*shapely.get_coordinates(move(shapely.Point(p[:2])))[0], p[2]) for p in self.points])
        self.host.message.setText("Burada belirgin bir sınır bulunamadı; başka bir yere tıkla" if self.shape is None else
                                  f"Güven %{100 * sure:.0f}, boyut: {outline.SIZES[self.size]}. Enter ekler, S boyutu değiştirir, sağ tık yer çıkarır, Esc vazgeçer")
        return None

    def key(self, what):
        if what == "cancel":
            self.clear()
            self.host.message.setText(TIP)
        elif what == "undo" and self.points:
            self.points.pop()
            self.draw()
        elif what == "size":
            self.size = (self.size + 1) % len(outline.SIZES)
            if self.points:
                self.draw()
            else:
                self.host.message.setText(f"Boyut: {outline.SIZES[self.size]}")
        elif what == "accept" and self.shape is not None:
            self.accept()

    def target(self):
        """Seçili alan katmanı; yoksa açık örnek katmanı; o da yoksa yeni katman."""
        now = self.host.current()
        if now is not None and now.kind == "vector" and now.geometry_name() == "Alan":
            return now
        made = getattr(self, "made", None)
        if made in self.host.layers:
            return made
        used = {l.name for l in self.host.layers}
        name = next(n for n in ("Akıllı çizim", *(f"Akıllı çizim {i}" for i in range(2, 999))) if n not in used)
        self.made = edit.new_layer(name, "Polygon", self.source.crs or self.host.crs, [("ad", "metin")])
        self.made.color, self.made.opacity = COLORS[1], .5
        self.host.add_layers([self.made])
        self.canvas.set_mode("outline")
        return self.made

    def accept(self):
        shape, source = self.shape, self.source
        layer = self.target()

        def work():
            g = shape
            if source.crs and layer.crs and source.crs != layer.crs:
                t = Transformer.from_crs(source.crs, layer.crs, always_xy=True)
                g = shapely.make_valid(shapely.transform(g, lambda v: np.column_stack(t.transform(v[:, 0], v[:, 1]))))
            named = self.host.samples.name() if layer is self.host.samples.layer() else None
            edit.add_features(layer, [g], values={deepui.FIELD: named} if named else None)
            return f"{named or 'Nesne'} eklendi. Sıradakine tıkla"
        ok, text = self.host._try(work)
        if ok:
            self.clear()
            self.host._edited(text)
        return layer


def open_library(host):
    dlg = Library(host)
    dlg.exec()
    return dlg
