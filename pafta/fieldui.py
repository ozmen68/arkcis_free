"""Telefonla veri toplama penceresi: formu kurar, adresi karekod olarak gösterir, gelen kayıtları haritaya koyar."""
import io
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtGui import QPixmap, Qt
from PySide6.QtWidgets import QComboBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QPushButton, QSpinBox, QVBoxLayout, QWidget

from . import core, field

EXAMPLE = "ad, durum: iyi/orta/kötü, adet: sayı, not"


class FieldWindow(QWidget):
    def __init__(self, host):
        super().__init__(None)
        self.host, self.site, self.layer, self.count = host, None, None, 0
        self.setWindowTitle("Telefonla veri topla")
        self.resize(620, 640)
        self.target = QComboBox()
        self.target.addItem("Yeni nokta katmanı", None)
        for l in host.layers:
            if l.kind == "vector" and l.crs is not None and l.geometry_name() == "Nokta":
                self.target.addItem(l.name, id(l))
        self.target.currentIndexChanged.connect(lambda _: self._changed())
        self.title, self.fields = QLineEdit("Saha kayıtları"), QPlainTextEdit(EXAMPLE)
        self.fields.setFixedHeight(64)
        self.folder = QLineEdit(str(Path(host.folder()) / "saha"))
        self.port = QSpinBox(minimum=1024, maximum=65535, value=8443)
        pick = QPushButton("Seç…", clicked=lambda: self._folder())
        where = QHBoxLayout()
        where.addWidget(self.folder, 1)
        where.addWidget(pick)
        self.form = QFormLayout()
        for label, w in (("Kayıtlar", self.target), ("Form adı", self.title), ("Alanlar", self.fields)):
            self.form.addRow(label, w)
        self.form.addRow("Klasör", where)
        self.form.addRow("Kapı numarası", self.port)
        self.go, self.halt = QPushButton("Toplamayı başlat", clicked=lambda: self.start()), QPushButton("Durdur", clicked=lambda: self.stop())
        self.again = QPushButton("Klasördeki kayıtları haritaya ekle", clicked=lambda: self.restore())
        self.code, self.about = QLabel(alignment=Qt.AlignCenter), QLabel(wordWrap=True, textInteractionFlags=Qt.TextSelectableByMouse)
        row = QHBoxLayout()
        for w in (self.go, self.halt, self.again):
            row.addWidget(w)
        row.addStretch(1)
        box = QVBoxLayout(self)
        box.addWidget(QLabel("Telefon ve bilgisayar aynı kablosuz ağda olmalı. Alanları virgülle ayır; tür olarak sayı, tarih, evet/hayır ya da iyi/orta/kötü gibi seçenekler yazabilirsin. "
                             "Konum, tarih ve fotoğraf forma kendiliğinden eklenir.", wordWrap=True))
        box.addLayout(self.form)
        box.addLayout(row)
        box.addWidget(self.code, 1)
        box.addWidget(self.about)
        self.timer = QTimer(self, interval=700)
        self.timer.timeout.connect(self.pull)
        self.show_state()

    def closeEvent(self, e):
        self.stop()
        super().closeEvent(e)

    def _folder(self):
        path = QFileDialog.getExistingDirectory(self, "Kayıtların ve fotoğrafların yazılacağı klasör", self.folder.text())
        if path:
            self.folder.setText(path)

    def chosen(self):
        return next((l for l in self.host.layers if id(l) == self.target.currentData()), None)

    def _changed(self):
        old = self.target.currentData() is not None
        self.fields.setEnabled(not old)
        if old and self.chosen() is not None:
            self.title.setText(self.chosen().name)

    def _setup(self):
        """-> alanlar, klasör"""
        old = self.chosen()
        if old is None and self.target.currentData() is not None:
            raise core.PaftaError("Seçtiğin katman artık projede yok.")
        folder = Path(self.folder.text().strip())
        if not folder.is_absolute():
            raise core.PaftaError("Klasörün tam yolunu yaz.")
        return field.of_layer(old) if old is not None else field.parse(self.fields.toPlainText()), folder

    def _open_layer(self, fields):
        old = self.chosen()
        if old is not None:
            return old
        if self.layer is not None and self.layer in self.host.layers and all(f["name"] in self.layer.gdf for f in fields):
            return self.layer
        layer = field.new_layer(self.title.text().strip() or "Saha kayıtları", fields, self.host.crs or core.parse_crs(4326))
        self.host.add_layers([layer])
        return layer

    def start(self):
        try:
            fields, folder = self._setup()
            self.site = field.Collector(self.title.text().strip() or "Saha kayıtları", fields, folder, self.port.value())
        except core.PaftaError as exc:
            return self.host.error(str(exc))
        self.layer, self.count, self.where = self._open_layer(fields), 0, folder
        self.timer.start()
        self.show_state()

    def stop(self):
        if self.site is None:
            return
        self.timer.stop()
        site, self.site = self.site, None
        site.stop()
        self._put(site.collect())
        self.show_state()

    def pull(self):
        if self.site is not None:
            self._put(self.site.collect())

    def _put(self, records):
        if not records:
            return
        if self.layer not in self.host.layers:
            self.layer = None
            self.layer = self._open_layer(self._setup()[0])
        self.count += field.add(self.layer, records, self.where)
        self.host.touch()
        self.host.sync()
        self.host.message.setText(f"Telefondan {len(records)} kayıt geldi")
        self.show_state()

    def restore(self):
        """Program kapandıysa ya da katman silindiyse, klasöre yazılmış kayıtları geri getirir."""
        try:
            fields, folder = self._setup()
            found = field.read_log(folder / "gelen_kayitlar.jsonl")
        except core.PaftaError as exc:
            return self.host.error(str(exc))
        self.layer, self.where = self._open_layer(fields), folder
        g = self.layer.gdf
        have = {(str(t)[:19].replace("T", " "), round(x, 6), round(y, 6)) for t, x, y in zip(g["tarih"], *(getattr(g.geometry.to_crs(4326), a) for a in "xy"))} if "tarih" in g and len(g) else set()
        fresh = [r for r in found if (r["time"][:19].replace("T", " "), round(r["lon"], 6), round(r["lat"], 6)) not in have]
        self._put(fresh)
        self.host.message.setText(f"Klasörde {len(found)} kayıt var, {len(fresh)} tanesi haritaya eklendi")

    def show_state(self):
        on = self.site is not None
        for w in (self.go, self.again, self.target, self.title, self.folder, self.port):
            w.setEnabled(not on)
        self.fields.setEnabled(not on and self.target.currentData() is None)
        self.halt.setEnabled(on)
        self.code.setVisible(on)
        if not on:
            return self.about.setText((f"Toplama durdu, {self.count} kayıt geldi. " if self.count else "") +
                                      "Başlatınca Windows güvenlik duvarı izin sorabilir; özel ağlar için izin ver.")
        import segno
        raw = io.BytesIO()
        segno.make(self.site.url, error="m", micro=False).save(raw, kind="png", scale=6, border=4)
        pix = QPixmap()
        pix.loadFromData(raw.getvalue())
        self.code.setPixmap(pix)
        self.about.setText(f"Telefonun kamerasıyla karekodu okut ya da adresi yaz: {self.site.url}\nTelefon “bağlantı gizli değil” uyarısı verir, çünkü sertifika bu bilgisayarda üretildi. "
                           f"Gelişmiş bölümünden devam et (sertifikanın SHA-256 özeti {field.fingerprint()} ile başlar).\n\nGelen kayıt: {self.count}")
