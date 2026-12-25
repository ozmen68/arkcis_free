"""Drone fotoğraflarını işleme penceresi."""
import threading
from pathlib import Path

from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton,
                               QVBoxLayout, QWidget)

from . import core
from .core import PaftaError


class DroneDialog(QDialog):
    def __init__(self, host):
        super().__init__(host)
        self.host, self.files = host, []
        self.setWindowTitle("Drone fotoğraflarını işle")
        self.setMinimumWidth(520)
        self.info = QLabel("Fotoğraf seçilmedi", wordWrap=True)
        self.out, self.control, self.crs = QLineEdit(), QLineEdit(), QLineEdit()
        self.crs.setPlaceholderText("Boş: UTM dilimi kendiliğinden (EPSG kodu yazabilirsin)")
        self.control.setPlaceholderText("İsteğe bağlı")
        self.quality = QComboBox()
        self.quality.addItems(["Hızlı önizleme", "Normal", "Yüksek"])
        self.quality.setCurrentIndex(1)
        self.kind = QComboBox()
        self.kind.addItems(["Kendiliğinden anla", "Renkli (JPEG)", "Çok bantlı (TIFF; NDVI de üretir)"])
        self.kind.setToolTip("Çok bantlı kamera her çekimde bant başına bir dosya yazar. Hepsini birlikte seç.")
        self.dsm, self.ortho = (QDoubleSpinBox(decimals=3, maximum=100, suffix=" m", specialValueText="Kendiliğinden") for _ in range(2))
        self.cloud = QCheckBox("Nokta bulutunu da kaydet (.laz)", checked=True)
        self.solid = QCheckBox("Fotoğraf kaplamalı 3B model de üret (.glb ve .obj)")
        self.solid.setToolTip("3B sahnede açılır; Blender gibi programlar da okur. İşlem birkaç dakika uzar.")
        form = QFormLayout()
        form.addRow("Fotoğraflar", self._row(self.info, ("Dosya seç…", self.pick), ("Klasör seç…", self.pick_folder)))
        form.addRow("Sonuç klasörü", self._row(self.out, ("Seç…", self.pick_out)))
        form.addRow("Fotoğraf türü", self.kind)
        form.addRow("Kalite", self.quality)
        form.addRow("Koordinat sistemi", self.crs)
        form.addRow("Yer kontrol noktaları", self._row(self.control, ("Seç…", self.pick_control)))
        form.addRow("Yüzey modeli hücresi", self.dsm)
        form.addRow("Ortofoto hücresi", self.ortho)
        form.addRow("", self.cloud)
        form.addRow("", self.solid)
        note = QLabel("Fotoğrafların içinde GPS konumu olmalı ve komşu fotoğraflar en az %60 bindirmeli. Kontrol noktası dosyasında her satır "
                      "“X Y Z piksel_x piksel_y fotoğraf nokta_adı” biçimindedir; ilk satıra EPSG:5254 gibi bir sistem yazılabilir. "
                      "Kontrol noktası verilmezse konum, drone'un GPS'i kadar doğrudur; kotlar metrelerce kayabilir.", wordWrap=True)
        box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        box.button(QDialogButtonBox.Ok).setText("Başlat")
        box.button(QDialogButtonBox.Cancel).setText("Vazgeç")
        box.accepted.connect(self.start)
        box.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(note)
        lay.addWidget(box)

    @staticmethod
    def _row(first, *buttons):
        w = QWidget()
        row = QHBoxLayout(w)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(first, 1)
        for text, fn in buttons:
            row.addWidget(QPushButton(text, clicked=lambda _=False, f=fn: f(), autoDefault=False))
        return w

    def set_files(self, files):
        self.files = sorted(str(f) for f in files)
        self.info.setText(f"{len(self.files)} fotoğraf seçildi" if self.files else "Bu klasörde fotoğraf yok")

    def pick(self):
        files = QFileDialog.getOpenFileNames(self, "Drone fotoğrafları", "", "Fotoğraf (*.jpg *.jpeg *.tif *.tiff *.png)")[0]
        if files:
            self.set_files(files)

    def pick_folder(self):
        from .drone import EXT
        folder = QFileDialog.getExistingDirectory(self, "Fotoğrafların klasörü")
        if folder:
            self.set_files(p for p in Path(folder).iterdir() if p.suffix.lower() in EXT)

    def pick_out(self):
        folder = QFileDialog.getExistingDirectory(self, "Sonuçların yazılacağı boş klasör")
        if folder:
            self.out.setText(folder)

    def pick_control(self):
        path = QFileDialog.getOpenFileName(self, "Yer kontrol noktaları", "", "Metin (*.txt *.csv);;Tüm dosyalar (*)")[0]
        if path:
            self.control.setText(path)

    def start(self):
        if not self.files:
            return self.host.error("Önce fotoğrafları seç.")
        if not self.out.text().strip():
            return self.host.error("Sonuçların yazılacağı klasörü seç.")
        crs = self.crs.text().strip() or None
        if crs:
            try:
                crs = core.parse_crs(crs)
            except PaftaError as exc:
                return self.host.error(str(exc))
        run(self.host, self.files, self.out.text().strip(), crs=crs, quality=self.quality.currentText(), dsm_cell=self.dsm.value(), ortho_cell=self.ortho.value(),
            control=self.control.text().strip() or None, cloud=self.cloud.isChecked(), model3d=self.solid.isChecked(),
            multispectral=(None, False, True)[self.kind.currentIndex()])
        return self.accept()


def run(host, files, folder, **options):
    from . import drone
    stop = threading.Event()

    def report(text):
        if stop.is_set():
            raise PaftaError("İşlem durduruldu.")
        job = host._job
        if job is not None:
            job.signals.text.emit(text)

    def show(result):
        layers, survey = result
        host.add_layers(layers[::-1])
        host.zoom_all()
        text = f"{len(survey.used)} fotoğraf işlendi, piksel boyu {survey.ground() * 100:.1f} cm".replace(".", ",")
        host.message.setText(text)
        if survey.lost or survey.skipped:
            host.error(f"{text}. {len(survey.lost)} fotoğraf eşleşmedi, {len(survey.skipped)} fotoğrafta konum yok. Ayrıntı “Fotoğraf konumları” katmanında.")
    return host.run("Drone fotoğrafları işleniyor…", lambda: drone.process(files, folder, report=report, **options), show, cancel=stop.set)


def open_dialog(host):
    return DroneDialog(host).exec()
