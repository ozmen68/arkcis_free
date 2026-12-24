"""Coğrafi referanslama: görüntüde ve haritada aynı yerleri eşleştirme penceresi."""
import csv
import tempfile
from pathlib import Path

import numpy as np
import rasterio
import rasterio.shutil
from affine import Affine
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow, QMessageBox,
                               QPushButton, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from . import core, imagery, tools
from .core import PaftaError
from .widgets import MapCanvas

HEADS = ["Sütun", "Satır", "X (harita)", "Y (harita)", "Hata (harita birimi)"]


class GeorefWindow(QMainWindow):
    """`host`: ana pencere. Solda görüntü, sağda ana haritanın katmanları gösterilir."""

    def __init__(self, host, layer):
        super().__init__(host)
        self.host, self.source = host, layer
        self.setWindowTitle(f"Coğrafi referansla: {layer.name}")
        self.resize(1200, 760)
        self.tmp = tempfile.TemporaryDirectory(prefix="pafta_georef_", ignore_cleanup_errors=True)
        self.image, self.map = MapCanvas(), MapCanvas()
        self.image.layers, self.image.crs = [self._upright(layer)], None
        self.map.layers, self.map.crs = host.layers, host.crs
        self.saved = False
        self.pending = None  # görüntüde tıklanmış, haritada karşılığı beklenen nokta
        self.image.identified.connect(lambda x, y, _: self.pick_image(x, self.size[1] - y))
        self.map.identified.connect(lambda x, y, _: self.pick_map(x, y))
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(HEADS)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.itemChanged.connect(self.update_fit)
        self.kind = QComboBox()
        self.kind.addItems(imagery.TRANSFORMS)
        self.kind.setCurrentIndex(1)
        self.kind.currentIndexChanged.connect(self.update_fit)
        self.crs = QLineEdit(str(host.crs.to_epsg() or host.crs.to_wkt()) if host.crs else "5254")
        self.smooth = QCheckBox("Pikselleri yumuşat", checked=True)
        self.hint = QLabel(wordWrap=True)
        self.pan = QCheckBox("Kaydırma kipi (orta tuş her zaman kaydırır)")
        self.pan.toggled.connect(self._mode)
        maps = QSplitter()
        for w in (self.image, self.map):
            maps.addWidget(w)
        maps.setSizes([600, 600])
        row = QHBoxLayout()
        for w in (QLabel("Dönüşüm"), self.kind, QLabel("EPSG"), self.crs, self.smooth, self.pan):
            row.addWidget(w)
        row.addStretch()
        buttons = QHBoxLayout()
        for text, fn in (("Elle nokta ekle", lambda: self.add_row(0, 0, 0, 0)), ("Seçili noktayı sil", self.delete_row),
                         ("Noktaları aç…", self.open_points), ("Noktaları kaydet…", self.save_points)):
            buttons.addWidget(QPushButton(text, clicked=lambda _=False, f=fn: f()))
        buttons.addStretch()
        self.go = QPushButton("Görüntüyü oluştur…", clicked=lambda: self.create())
        buttons.addWidget(self.go)
        low = QWidget()
        box = QVBoxLayout(low)
        for part in (self.hint, row, self.table, buttons):
            box.addWidget(part) if isinstance(part, QWidget) else box.addLayout(part)
        split = QSplitter(Qt.Vertical)
        split.addWidget(maps)
        split.addWidget(low)
        split.setSizes([480, 280])
        self.setCentralWidget(split)
        self._mode()
        self.update_fit()

    def _upright(self, layer):
        """Görüntüyü piksel koordinatlarıyla gösterir: x = sütun, y = yükseklik - satır."""
        path = Path(self.tmp.name) / "goruntu.vrt"
        rasterio.shutil.copy(layer.raster, path, driver="VRT")
        with rasterio.open(path, "r+") as d:
            d.transform = Affine(1, 0, 0, 0, -1, d.height)  # kaydırma olmadan GDAL bu matrisi yok sayar
            if d.crs is not None:
                d.crs = rasterio.crs.CRS()
            self.size = d.width, d.height
        return core.open_raster(path)

    def showEvent(self, e):
        super().showEvent(e)
        self.image.set_extent((0, 0, *self.size))
        self.map.set_extent(self.host.canvas.extent(), 1)

    def _mode(self, *_):
        for c in (self.image, self.map):
            c.set_mode("pan" if self.pan.isChecked() else "identify")

    # --- noktalar
    def pick_image(self, col, row):
        if not (0 <= col <= self.size[0] and 0 <= row <= self.size[1]):
            return
        self.pending = col, row
        self.update_fit()

    def pick_map(self, x, y):
        if self.pending:
            (col, row), self.pending = self.pending, None
            self.add_row(col, row, x, y)

    def add_row(self, *values):
        self.table.blockSignals(True)
        self.saved = False
        r = self.table.rowCount()
        self.table.insertRow(r)
        for c, v in enumerate(values):
            self.table.setItem(r, c, QTableWidgetItem(f"{v:.8f}".rstrip("0").rstrip(".") if v else "0"))
        cell = QTableWidgetItem("")
        cell.setFlags(cell.flags() & ~Qt.ItemIsEditable)
        self.table.setItem(r, 4, cell)
        self.table.blockSignals(False)
        self.update_fit()

    def delete_row(self):
        for r in sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True):
            self.table.removeRow(r)
        self.update_fit()

    def points(self):
        out = []
        for r in range(self.table.rowCount()):
            try:
                out.append([core.to_float(self.table.item(r, c).text()) for c in range(4)])
            except ValueError:
                raise PaftaError(f"{r + 1}. satırda sayı olmayan bir değer var.") from None
        return np.array(out, float).reshape(-1, 4)

    def update_fit(self, *_):
        """Hataları yeniden hesaplar ve noktaları iki pencerede işaretler."""
        self.table.blockSignals(True)
        self.fit, text = None, ""
        try:
            pts = self.points()
            self.fit = imagery.Fit(pts[:, :2], pts[:, 2:], self.kind.currentText())
            exact = len(pts) == imagery.TRANSFORMS[self.kind.currentText()] or self.kind.currentText().startswith("ince")
            text = f"Ortalama hata (RMS): {self.fit.rms:.4g} harita birimi." + (
                " Bu dönüşümde hata her zaman sıfıra yakın çıkar; denetim için başka noktalarla karşılaştır." if exact else "")
        except PaftaError as exc:
            text = str(exc)
            try:
                pts = self.points()
            except PaftaError:
                pts = np.zeros((0, 4))
        for r in range(self.table.rowCount()):
            self.table.item(r, 4).setText(f"{self.fit.errors[r]:.4g}" if self.fit else "")
        self.table.blockSignals(False)
        lead = "Şimdi sağdaki haritada aynı yere tıkla." if self.pending else "Soldaki görüntüde belirgin bir yere tıkla."
        self.hint.setText(f"{lead} {text}")
        left = pts[:, :2] * [1, -1] + [0, self.size[1]]
        if self.pending:
            left = np.vstack([left, [self.pending[0], self.size[1] - self.pending[1]]])
        self.image.set_handles(left)
        self.map.set_handles(pts[:, 2:])

    def open_points(self):
        path, _ = QFileDialog.getOpenFileName(self, "Noktaları aç", "", "CSV (*.csv *.txt)")
        if path:
            try:
                self.load_points(path)
            except (OSError, ValueError, UnicodeDecodeError) as exc:
                self.host.error(f"Nokta dosyası okunamadı. Her satır: sütun, satır, x, y\n{exc}")

    def load_points(self, path):
        with open(path, encoding="utf-8-sig", newline="") as f:
            rows = [r for r in csv.reader(f) if r and any(c.strip() for c in r)]
        if rows and not rows[0][0].strip().lstrip("-").replace(".", "").isdigit():
            rows = rows[1:]
        values = [[float(c) for c in r[:4]] for r in rows]
        if any(len(v) < 4 for v in values):
            raise ValueError("Eksik sütun var.")
        self.table.setRowCount(0)
        for v in values:
            self.add_row(*v)

    def save_points(self):
        path, _ = QFileDialog.getSaveFileName(self, "Noktaları kaydet", f"{self.source.name}_noktalar.csv", "CSV (*.csv)")
        if path:
            try:
                pts = self.points()
                with open(path, "w", encoding="utf-8", newline="") as f:
                    csv.writer(f).writerows([["sutun", "satir", "x", "y"], *pts.tolist()])
            except (OSError, PaftaError) as exc:
                self.host.error(f"Noktalar kaydedilemedi.\n{exc}")

    # --- sonuç
    def create(self, path=None):
        try:
            pts, crs = self.points(), core.parse_crs(self.crs.text())
            imagery.Fit(pts[:, :2], pts[:, 2:], self.kind.currentText())
        except PaftaError as exc:
            return self.host.error(str(exc))
        if path is None:
            path, _ = QFileDialog.getSaveFileName(
                self, "Çıktı dosyası", tools.free_path(Path(self.source.raster).parent, f"{self.source.name}_konumlu"), "GeoTIFF (*.tif)")
        if not path:
            return None
        path = path if path.lower().endswith((".tif", ".tiff")) else path + ".tif"
        if any(l.raster and not l.online and Path(l.raster).resolve() == Path(path).resolve() for l in self.host.all_layers()):
            return self.host.error("Bu dosya projede açık bir katman. Başka bir ad seç.")
        kind, smooth = self.kind.currentText(), self.smooth.isChecked()

        def done(layer):
            layer.name = f"{self.source.name} (konumlu)"
            self.host.add_layers([layer])
            self.map.layers, self.map.crs = self.host.layers, self.host.crs
            self.map.refresh()
            self.saved = True
        return self.host.run("Görüntü oluşturuluyor…",
                             lambda: imagery.georeference(self.source, path, pts[:, :2], pts[:, 2:], crs, kind, smooth), done)

    def closeEvent(self, e):
        if self.table.rowCount() and not self.saved and QMessageBox.question(
                self, "Pafta", "Girilen noktalar kaybolacak. Pencere kapatılsın mı?") != QMessageBox.Yes:
            return e.ignore()
        for c in (self.image, self.map):
            c.stop()
        self.image.layers = []
        self.tmp.cleanup()
        return e.accept()
