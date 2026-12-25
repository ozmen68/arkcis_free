"""Uydu görüntüsü bulma penceresi: alan ve tarih seç, günlere bak, indir ya da bulutsuz birleştir."""
import threading
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import shapely
from PySide6.QtCore import QDate, QObject, QRunnable, Qt, QThreadPool, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDateEdit, QDialog, QFormLayout, QHBoxLayout, QHeaderView, QLabel, QPushButton, QSpinBox,
                               QTableWidget, QTableWidgetItem, QVBoxLayout)

from . import catalog, core, deepui, tools
from .widgets import SaveBox

SCREEN = "Ekrandaki alan"


class _Signals(QObject):
    done = Signal(int, object, str)


class _Look(QRunnable):
    """Seçilen günün küçük görüntüsünü arka planda getirir."""

    def __init__(self, number, day, area):
        super().__init__()
        self.args, self.signals = (number, day, area), _Signals()

    def run(self):
        number, day, area = self.args
        try:
            self.signals.done.emit(number, catalog.preview(day, area), "")
        except Exception as exc:
            self.signals.done.emit(number, None, str(exc))


class SatelliteWindow(QDialog):
    def __init__(self, host):
        super().__init__(host)
        self.host, self.days, self.area, self._number, self._kept = host, [], None, 0, {}
        self.setWindowTitle("Uydu görüntüsü bul")
        self.resize(900, 620)
        self.where = QComboBox(sizeAdjustPolicy=QComboBox.AdjustToMinimumContentsLengthWithIcon, minimumContentsLength=22)
        self.fill_areas()
        today = date.today()
        self.start, self.end = (QDateEdit(QDate(d.year, d.month, d.day), calendarPopup=True, displayFormat="dd.MM.yyyy") for d in (today - timedelta(90), today))
        for w in (self.start, self.end):
            w.setMinimumDate(QDate(2016, 11, 1))
        self.clouds = QSpinBox(minimum=0, maximum=100, value=20, suffix=" %")
        self.clouds.setToolTip("Oran, sahnenin tamamı için değil seçtiğin alan için hesaplanır")
        form = QFormLayout()
        form.addRow("Alan", self.where)
        form.addRow("Başlangıç", self.start)
        form.addRow("Bitiş", self.end)
        form.addRow("Alanda en çok bulut", self.clouds)
        self.find = QPushButton("Ara", clicked=lambda: self.search(), default=True)
        self.table = QTableWidget(0, 4, selectionBehavior=QAbstractItemView.SelectRows, editTriggers=QAbstractItemView.NoEditTriggers)
        self.table.setHorizontalHeaderLabels(["Tarih", "Uydu", "Bulut", "Dolu"])
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.itemSelectionChanged.connect(self.look)
        self.image = QLabel("Alanı ve tarihi seçip Ara düğmesine bas.", alignment=Qt.AlignCenter, wordWrap=True)
        self.image.setMinimumSize(430, 430)
        self.image.setStyleSheet("background: #eef1f4; color: #5b6675")
        self.info = QLabel(wordWrap=True)
        self.kind = QComboBox()
        self.kind.addItems([k[0].upper() + k[1:] for k in catalog.KINDS])
        self.mask = QCheckBox("Bulutlu yerleri boş bırak", checked=True)
        self.out = SaveBox(tools.free_path(host.folder(), "sentinel2"), "GeoTIFF (*.tif)")
        save = QFormLayout()
        save.addRow("Bantlar", self.kind)
        save.addRow("", self.mask)
        save.addRow("Dosya", self.out)
        self.get = QPushButton("Seçili günü indir", clicked=lambda: self.download(), autoDefault=False)
        self.blend = QPushButton("Seçili günlerden bulutsuz görüntü yap", clicked=lambda: self.merge(), autoDefault=False)
        self.blend.setToolTip("Ctrl ya da Shift ile birkaç gün seç. Her yerin değeri, bulutsuz günlerin ortancasıdır")
        left, right, row = QVBoxLayout(), QVBoxLayout(), QHBoxLayout(self)
        left.addLayout(form)
        left.addWidget(self.find)
        left.addWidget(self.table, 1)
        left.addWidget(self.info)
        right.addWidget(self.image, 1)
        right.addLayout(save)
        right.addWidget(self.get)
        right.addWidget(self.blend)
        right.addWidget(QLabel("Kaynak: Avrupa Uzay Ajansı'nın Sentinel-2 uyduları, AWS üzerindeki herkese açık arşiv. Hücre 10 m; üyelik gerekmez.", wordWrap=True))
        row.addLayout(left, 1)
        row.addLayout(right, 1)
        self._buttons()

    def fill_areas(self):
        self.where.clear()
        self.where.addItem(SCREEN, None)
        for l in self.host.layers:
            if l.kind == "vector" and len(l.gdf) and l.gdf.crs is not None:
                self.where.addItem(f"{l.name} (seçili nesneler)" if l.selected.any() else l.name, l)

    def _area(self):
        layer = self.where.currentData()
        if layer is None:
            if self.host.crs is None:
                raise core.PaftaError("Haritanın koordinat sistemi yok. Önce bir altlık ya da veri ekle.")
            return catalog.region(shapely.box(*self.host.canvas.extent()), self.host.crs)
        g = layer.gdf[layer.selected] if layer.selected.any() else layer.gdf
        return shapely.box(*catalog.region(core.Layer("alan", g)).bounds)

    def _buttons(self):
        n = len(self.picked())
        self.get.setEnabled(n == 1)
        self.blend.setEnabled(n > 1)

    def picked(self):
        return [self.days[i] for i in sorted({x.row() for x in self.table.selectedIndexes()}) if i < len(self.days)]

    def _run(self, text, fn, then):
        stop = threading.Event()
        return self.host.run(text, lambda: fn(deepui._reporter(self.host, stop)), then, cancel=stop.set)

    def search(self):
        ok, area = self.host._try(self._area)
        if not ok:
            return
        a, b, most = self.start.date().toPython(), self.end.date().toPython(), self.clouds.value()

        def done(days):
            self.days, self.area, self._kept = days, area, {}
            self.table.setRowCount(len(days))
            for i, d in enumerate(days):
                for c, text in enumerate((f"{d.day:%d.%m.%Y}", d.platform, f"%{d.cloud:.0f}", f"%{d.cover:.0f}")):
                    self.table.setItem(i, c, QTableWidgetItem(text))
            self.info.setText(f"{len(days)} gün bulundu. Birkaçını Ctrl ile seçersen bulutsuz görüntü yapabilirsin." if days else
                              "Koşula uyan gün yok. Tarih aralığını genişlet ya da bulut oranını yükselt.")
            if days:
                self.table.selectRow(0)
            else:
                self.image.setText("Görüntü yok")
        self._run("Uydu arşivi taranıyor…", lambda say: catalog.search(area, a, b, most, 10, say), done)

    def look(self):
        self._buttons()
        rows = self.picked()
        if len(rows) != 1:
            return
        key = id(rows[0])
        self._number += 1
        if key in self._kept:
            return self._show(self._number, self._kept[key], "")
        self.image.setText("Görüntü geliyor…")
        job = _Look(self._number, rows[0], self.area)
        job.signals.done.connect(lambda n, a, e, k=key: (self._kept.__setitem__(k, a) if a is not None else None, self._show(n, a, e)), Qt.QueuedConnection)
        self._job = job
        QThreadPool.globalInstance().start(job)

    def _show(self, number, a, error):
        if number != self._number:      # bu sırada başka bir gün seçildi
            return
        if a is None:
            return self.image.setText(error)
        a = np.ascontiguousarray(a)
        img = QImage(a.data, a.shape[1], a.shape[0], 3 * a.shape[1], QImage.Format_RGB888).copy()
        self.image.setPixmap(QPixmap.fromImage(img).scaled(self.image.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def _path(self):
        path = self.out.edit.text().strip()
        if not path:
            return self.host.error("Kaydedilecek dosyayı seç.")
        if not path.lower().endswith((".tif", ".tiff")):
            path += ".tif"
        if any(l.raster and not l.online and Path(l.raster).resolve() == Path(path).resolve() for l in self.host.all_layers()):
            return self.host.error("Bu dosya projede açık bir katman. Başka bir ad seç.")
        if Path(path).exists() and self.out.confirmed != path and not self.host.confirm(f"{Path(path).name} zaten var. Üzerine yazılsın mı?"):
            return None
        return path

    def _add(self, layer):
        self.host.add_layers([layer])
        self.out.edit.setText(tools.free_path(self.host.folder(), "sentinel2"))
        self.info.setText(f"{layer.name} haritaya eklendi.")

    def download(self):
        path = self._path()
        if path:
            day, area, kind, mask = self.picked()[0], self.area, catalog.KINDS[self.kind.currentIndex()], self.mask.isChecked()
            self._run("Görüntü indiriliyor…", lambda say: catalog.fetch(day, area, path, kind, mask, report=say), self._add)

    def merge(self):
        path = self._path()
        if path:
            days, area = self.picked(), self.area

            def work(say):
                layer = catalog.composite(days, area, path, 12, report=say)
                layer.name = f"Bulutsuz görüntü {min(d.day for d in days):%d.%m.%Y} - {max(d.day for d in days):%d.%m.%Y}"
                return layer
            self._run("Bulutsuz görüntü hazırlanıyor…", work, self._add)
