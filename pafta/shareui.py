"""Paylaş menüsü: paket, web haritası, ağda yayın, veri dönüştürme, veri kalitesi ve iş akışı pencereleri."""
import copy
from pathlib import Path

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QPlainTextEdit, QPushButton, QSpinBox, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from . import convert, core, online, package, quality, tools, webmap, workflow
from .core import PaftaError
from .timeui import _combo
from .widgets import FormDialog


def _buttons(dlg, ok):
    box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    box.button(QDialogButtonBox.Ok).setText(ok)
    box.button(QDialogButtonBox.Cancel).setText("Vazgeç")
    box.accepted.connect(dlg.accept)
    box.rejected.connect(dlg.reject)
    return box


def _with(path, ext):
    return path if path.lower().endswith(ext) else path + ext


class Sharing:
    """Menü komutları ve projeyle saklanan kurallar ile iş akışları."""

    def __init__(self, host):
        self.host, self.rules, self.flows, self.site = host, [], [], None

    def state(self):
        return {"quality": self.rules, "workflows": self.flows}

    def restore(self, extra):
        self.stop()
        self.rules, self.flows = quality.clean(extra.get("quality")), workflow.clean(extra.get("workflows"))
        self.host.flow.refresh()

    def stop(self):
        if self.site:
            self.site.stop()
            self.site = None

    def _save(self, title, name, pattern):
        path = QFileDialog.getSaveFileName(self.host, title, str(Path(self.host.folder()) / name), pattern)[0]
        return _with(path, "." + pattern.split("*.")[1].split(")")[0]) if path else ""

    # --- paket
    def pack(self, path=None):
        h = self.host
        if not h.all_layers():
            return h.error("Pakete girecek katman yok.")
        h.maps[h.map_index].view = list(map(float, h.canvas.extent()))
        if not path:
            ok, items = h._try(package.contents, h.all_layers())
            if not ok:
                return None
            size = sum(b for *_, b in items)
            text = "\n".join(f"{n}: {how}" for n, how, _ in items[:25]) + (f"\n… ve {len(items) - 25} katman daha" if len(items) > 25 else "")
            if not h.confirm(f"Pakete girecekler (sıkıştırılmadan {core.fmt(size / 1e6, 1)} MB):\n\n{text}\n\n"
                             "Aynı veritabanındaki diğer katmanlar da dosyayla birlikte gider. Devam edilsin mi?"):
                return None
            path = self._save("Proje paketini kaydet", (h.project_name() or "proje") + package.EXT, f"Pafta paketi (*{package.EXT})")
            if not path:
                return None
        maps = [(m.name, [l.snapshot() for l in m.layers], m.crs, m.view) for m in h.maps]
        args = (path, h.project_name(), maps, copy.deepcopy(h.layouts), h.map_index, list(h.log.entries), copy.deepcopy(self.state()))
        return h.run("Paket hazırlanıyor…", lambda: package.pack(*args), lambda n: h.message.setText(f"Paket hazır: {path} ({core.fmt(n / 1e6, 1)} MB)"))

    def unpack(self, path=None, folder=None):
        h = self.host
        path = path or QFileDialog.getOpenFileName(h, "Paket aç", "", f"Pafta paketi (*{package.EXT})")[0]
        if not path:
            return None
        if folder is None:
            base = QFileDialog.getExistingDirectory(h, "Paketin açılacağı yeri seç", str(Path(path).parent))
            if not base:
                return None
            folder, n = Path(base) / Path(path).stem, 2
            while folder.exists():
                folder, n = Path(base) / f"{Path(path).stem}_{n}", n + 1
        return h.run("Paket açılıyor…", lambda: package.unpack(path, folder), lambda project: h.open_project(str(project)))

    # --- web haritası ve yayın
    def _drawable(self):
        return [l for l in self.host.layers if l.kind != "table" and not l.online]

    def _bases(self):
        return [("Altlık yok", None), ("OpenStreetMap (internet ister)", (online.OSM[1], online.OSM[2], online.OSM[3]))]

    def web(self):
        h, pool = self.host, self._drawable()
        if not pool:
            return h.error("Web haritası için bir vektör ya da raster katman aç.")
        fields = [(f"{l.name}: {f}", (l.name, f), True) for l in pool if l.gdf is not None for f in l.fields]
        dlg = FormDialog(h, "Web haritası oluştur", [
            ("title", "Başlık", "text", h.project_name() or "Harita"), ("layers", "Katmanlar", "checks", [(l.name, l, l.visible) for l in pool]),
            ("fields", "Görünecek alanlar", "checks", fields), ("base", "Altlık", "choice", self._bases()), ("detail", "Sadeleştirme (m)", "number", 0.0)],
            "Tek bir HTML dosyası oluşur; çift tıklayınca tarayıcıda açılır, kurulum istemez. İşaretlediğin alanlar dosyanın içinde herkesçe okunabilir.", "Dosya seç…")
        if dlg.exec() != QDialog.Accepted:
            return None
        v = dlg.values()
        path = self._save("Web haritasını kaydet", "harita.html", "Web sayfası (*.html)")
        return self.write_web(path, v["title"], v["layers"], v["base"], v["fields"], v["detail"]) if path else None

    def write_web(self, path, title, layers, base=None, fields=None, detail=0.0):
        h = self.host
        hide = set() if fields is None else {(l.name, f) for l in layers if l.gdf is not None for f in l.fields} - set(fields)
        shots, crs, view = [l.snapshot() for l in layers], h.crs, h.canvas.extent()

        def show(size):
            h.message.setText(f"Web haritası kaydedildi: {path} ({core.fmt(size / 1e6, 1)} MB)")
        return h.run("Web haritası hazırlanıyor…", lambda: webmap.write(path, title or "Harita", shots, crs, view, base, hide, detail), show)

    def publish(self):
        return PublishDialog(self.host, self).exec()

    # --- görünüm dosyası
    def save_look(self, path=None):
        layer = self.host.need(vector=False)
        path = path or layer and self._save("Görünümü kaydet", layer.name + package.STYLE_EXT, f"Katman görünümü (*{package.STYLE_EXT})")
        if layer and path and self.host._try(package.save_style, layer, path)[0]:
            self.host.message.setText(f"Görünüm kaydedildi: {path}")

    def load_look(self, path=None):
        h = self.host
        layer = h.need(vector=False)
        path = path or layer and QFileDialog.getOpenFileName(h, "Görünüm uygula", "", f"Katman görünümü (*{package.STYLE_EXT})")[0]
        if not layer or not path:
            return
        ok, skipped = h._try(package.load_style, layer, path)
        if ok:
            h.touch()
            h.sync()
            h.message.setText("Görünüm uygulandı" + (f". Katmanda olmayan alanlar atlandı: {', '.join(skipped)}" if skipped else ""))

    # --- dönüştürme
    def batch(self):
        h = self.host
        pats = " ".join(f"*{e}" for e in sorted(core.VECTOR_EXT - {".gdb", ".glb", ".ifc"}))
        files = QFileDialog.getOpenFileNames(h, "Dönüştürülecek dosyalar", "", f"Vektör veri ({pats})")[0]
        if not files:
            return None
        formats = [(f.split(" (")[0], "." + f.split("*.")[1].rstrip(")")) for f in core.EXPORT_FILTER.split(";;")]
        dlg = FormDialog(h, "Toplu dönüştür", [
            ("ext", "Yeni biçim", "choice", formats), ("crs", "Koordinat sistemi (EPSG)", "text", ""), ("single", "Tek dosyada topla (dosya adı)", "text", "")],
            f"{len(files)} dosya seçildi. EPSG boşsa koordinat sistemi değişmez. Tek dosyada toplama GeoPackage ve .gdb içindir.", "Klasör seç…")
        if dlg.exec() != QDialog.Accepted:
            return None
        v, folder = dlg.values(), QFileDialog.getExistingDirectory(h, "Dosyaların yazılacağı klasör")
        return self.convert(files, folder, v["ext"], v["crs"].strip(), v["single"].strip()) if folder else None

    def convert(self, files, folder, ext, crs="", single=""):
        h = self.host

        def show(result):
            done, skipped = result
            h.message.setText(f"{len(done)} katman dönüştürüldü: {folder}")
            if skipped:
                h.error(f"{len(done)} katman dönüştürüldü, {len(skipped)} tanesi atlandı:\n\n" + "\n".join(skipped[:20]))
        return h.run("Dönüştürülüyor…", lambda: convert.convert_files(files, folder, ext, crs or None, single or None), show)

    def _tables(self, skip=None):
        return [l for l in self.host.layers if l.gdf is not None and l is not skip]

    def remap(self):
        h = self.host
        layer = h.need()
        if layer is None:
            return None
        dlg = MappingDialog(h, "Alanları eşleyerek dönüştür", layer)
        if dlg.exec() != QDialog.Accepted:
            return None
        rows = dlg.rows()

        def show(result):
            g, notes = result
            h.add_layers([core.Layer(f"{layer.name} (dönüştürülmüş)", g, geom_type=layer.geom_type)])
            if notes:
                h.error("Bazı değerler çevrilemedi:\n\n" + "\n".join(notes))
        return h.run("Dönüştürülüyor…", lambda: convert.build(layer, rows), show)

    def append(self):
        h = self.host
        target = h.need()
        if target is None:
            return None
        if not self._tables(target):
            return h.error("Eklenecek verinin de haritada açık olması gerekir.")
        dlg = MappingDialog(h, f"“{target.name}” katmanına veri ekle", self._tables(target), target)
        if dlg.exec() != QDialog.Accepted:
            return None
        ok, result = h._try(convert.append, target, dlg.source(), dlg.rows())
        if ok:
            h._edited(f"{result[0]} kayıt eklendi. Geri al ile vazgeçebilirsin")
            if result[1]:
                h.error("Bazı değerler çevrilemedi:\n\n" + "\n".join(result[1]))
        return None

    def check(self):
        return self.host._tool_window(lambda: QualityWindow(self.host, self))


class PublishDialog(QDialog):
    def __init__(self, host, share):
        super().__init__(host)
        self.host, self.share = host, share
        self.setWindowTitle("Ağda yayınla")
        self.setMinimumWidth(480)
        self.title, self.port = QLineEdit(host.project_name() or "Harita"), QSpinBox(minimum=1024, maximum=65535, value=8080)
        self.shared = QCheckBox("Aynı ağdaki diğer bilgisayarlar da açabilsin")
        self.base = _combo(wide=20)
        for text, data in share._bases():
            self.base.addItem(text, data)
        self.about = QLabel(wordWrap=True, textInteractionFlags=Qt.TextSelectableByMouse | Qt.LinksAccessibleByMouse, openExternalLinks=True)
        form = QFormLayout()
        for label, w in (("Başlık", self.title), ("Kapı numarası", self.port), ("Altlık", self.base), ("", self.shared)):
            form.addRow(label, w)
        self.go, self.halt = QPushButton("Yayını başlat", clicked=lambda: self.start()), QPushButton("Yayını durdur", clicked=lambda: self.stop())
        row = QHBoxLayout()
        for w in (self.go, self.halt):
            row.addWidget(w)
        row.addStretch()
        row.addWidget(QPushButton("Kapat", clicked=self.accept))
        box = QVBoxLayout(self)
        box.addWidget(QLabel("Görünür katmanlar, başlattığın andaki halleriyle yayınlanır ve yalnızca okunabilir. Pafta açık kaldıkça sürer.", wordWrap=True))
        box.addLayout(form)
        box.addWidget(self.about)
        box.addLayout(row)
        self.show_state()

    def show_state(self):
        s = self.share.site
        for w in (self.go, self.title, self.port, self.base, self.shared):
            w.setEnabled(s is None)
        self.halt.setEnabled(s is not None)
        self.about.setText("Ağa açık yayında parola yoktur; aynı ağdaki herkes bu katmanları ve bilgilerini görebilir." if s is None else
                           f'Web haritası: <a href="{s.url}">{s.url}</a><br>WMS: {s.url}wms<br>OGC API - Features: {s.url}ogc')

    def start(self):
        from .server import Publisher
        h = self.host
        layers = [l for l in self.share._drawable() if l.visible]
        if not layers:
            return h.error("Yayınlanacak görünür katman yok.")
        args = self.title.text().strip() or "Harita", [l.snapshot() for l in layers], h.crs, h.canvas.extent(), self.port.value(), self.shared.isChecked(), self.base.currentData()

        def show(site):
            self.share.site = site
            self.show_state()
            h.message.setText(f"Yayın açık: {site.url}")
        return h.run("Yayın hazırlanıyor…", lambda: Publisher(*args), show)

    def stop(self):
        self.share.stop()
        self.show_state()
        self.host.message.setText("Yayın durduruldu")


class MappingDialog(QDialog):
    """Hedef alan, tür ve kaynak ifadesi tablosu. target verilirse alanlar sabittir."""

    def __init__(self, host, title, sources, target=None):
        super().__init__(host)
        self.target, self.sources = target, sources if isinstance(sources, list) else [sources]
        self.setWindowTitle(title)
        self.resize(720, 480)
        self.pick = _combo([l.name for l in self.sources], 24)
        self.pick.currentIndexChanged.connect(lambda _: self.fill())
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Hedef alan", "Tür", "Kaynak alan ya da ifade"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        box = QVBoxLayout(self)
        box.addWidget(QLabel("Kaynak sütununda bir alan seç ya da ifade yaz; örnek: [ad] ya da [alan_m2] / 10000. Boş bırakılan alan boş kalır."
                             + (" Kaynakta seçim varsa yalnızca seçili kayıtlar eklenir." if target else ""), wordWrap=True))
        if target is not None:
            box.addWidget(self.pick)
        box.addWidget(self.table)
        if target is None:
            row = QHBoxLayout()
            row.addWidget(QPushButton("Alan ekle", clicked=lambda: self.add("yeni_alan", "metin", "")))
            row.addWidget(QPushButton("Seçili satırı çıkar", clicked=lambda: self.table.removeRow(self.table.currentRow())))
            row.addStretch()
            box.addLayout(row)
        box.addWidget(_buttons(self, "Ekle" if target else "Dönüştür"))
        self.fill()

    def source(self):
        return self.sources[self.pick.currentIndex()]

    def fill(self):
        self.table.setRowCount(0)
        for row in convert.match(self.source(), self.target):
            self.add(*row)

    def add(self, name, kind, text):
        n = self.table.rowCount()
        self.table.insertRow(n)
        item = QTableWidgetItem(name)
        if self.target is not None:
            item.setFlags(item.flags() & ~Qt.ItemIsEditable)
        self.table.setItem(n, 0, item)
        types, src = _combo(convert.TYPES, 8), _combo(wide=14)
        types.setCurrentText(kind)
        types.setEnabled(self.target is None)
        src.setEditable(True)
        src.addItems(["", *(f"[{f}]" for f in self.source().fields)])
        src.setCurrentText(text)
        self.table.setCellWidget(n, 1, types)
        self.table.setCellWidget(n, 2, src)

    def rows(self):
        t = self.table
        return [(t.item(i, 0).text(), t.cellWidget(i, 1).currentText(), t.cellWidget(i, 2).currentText()) for i in range(t.rowCount())]


class RuleDialog(QDialog):
    def __init__(self, host, layers, rule=None):
        super().__init__(host)
        self.setWindowTitle("Kural")
        self.setMinimumWidth(460)
        self.layers, self.inputs = [l for l in layers if l.gdf is not None], {}
        self.layer, self.kind, self.level = _combo(wide=24), _combo(wide=30), _combo(quality.LEVELS)
        for l in self.layers:
            self.layer.addItem(l.name)
        self.form, self.host_ = QFormLayout(), host
        self.form.addRow("Katman", self.layer)
        self.form.addRow("Kural", self.kind)
        self.form.addRow("Önem", self.level)
        self.fixed = self.form.rowCount()
        box = QVBoxLayout(self)
        box.addLayout(self.form)
        box.addStretch()
        box.addWidget(_buttons(self, "Tamam"))
        self.on = True
        if rule:
            self.layer.setCurrentText(rule["layer"])
            self.level.setCurrentText(rule["level"])
            self.on = rule["on"]
        self._kinds()
        if rule:
            self.kind.setCurrentIndex(max(0, self.kind.findData(rule["kind"])))
        self._inputs(rule["args"] if rule else {})
        self.layer.currentIndexChanged.connect(lambda _: (self._kinds(), self._inputs(self.args())))
        self.kind.currentIndexChanged.connect(lambda _: self._inputs(self.args()))

    def _layer(self):
        return self.layers[max(0, self.layer.currentIndex())]

    def _kinds(self):
        from . import topology
        l, keep = self._layer(), self.kind.currentData()
        fits = topology.rules_for(l) if l.kind == "vector" else {}
        self.kind.blockSignals(True)
        self.kind.clear()
        for key, (group, title, _) in quality.KINDS.items():
            if group == "Öznitelik" and (key != "domain" or l.rules) or group == "Geometri" and l.kind == "vector" or key.removeprefix("topo_") in fits and group == "Topoloji":
                self.kind.addItem(f"{group}: {title}", key)
        self.kind.setCurrentIndex(max(0, self.kind.findData(keep)))
        self.kind.blockSignals(False)

    def _inputs(self, old):
        while self.form.rowCount() > self.fixed:
            self.form.removeRow(self.fixed)
        self.inputs = {}
        for key, label, kind, default in quality.KINDS[self.kind.currentData()][2]:
            if kind == "text":
                w = QLineEdit(str(old.get(key, default)))
            else:
                w = _combo([str(f) for f in self._layer().fields] if kind == "field" else [l.name for l in self.layers if l is not self._layer()], 24)
                if old.get(key):
                    w.setCurrentText(str(old[key]))
            self.inputs[key] = w
            self.form.addRow(label, w)

    def args(self):
        return {k: w.text().strip() if isinstance(w, QLineEdit) else w.currentText() for k, w in self.inputs.items()}

    def rule(self):
        return quality.rule(self.layer.currentText(), self.kind.currentData(), self.level.currentText(), self.on, **self.args())


class QualityWindow(QMainWindow):
    def __init__(self, host, share):
        super().__init__(host)
        self.host, self.share, self.result = host, share, None
        self.setWindowTitle("Veri kalitesi")
        self.resize(900, 460)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Katman", "Kural", "Önem", "Hatalı", "Sonuç"])
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.verticalHeader().hide()
        head = self.table.horizontalHeader()
        head.setSectionResizeMode(QHeaderView.ResizeToContents)
        head.setSectionResizeMode(1, QHeaderView.Stretch)
        head.setSectionResizeMode(4, QHeaderView.Stretch)
        head.setStretchLastSection(False)
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.cellDoubleClicked.connect(lambda *_: self.change())
        self.table.itemChanged.connect(self._ticked)
        self.info = QLabel(wordWrap=True)
        side = QVBoxLayout()
        for text, fn in (("Kural ekle…", self.add), ("Değiştir…", self.change), ("Çıkar", self.drop), ("Denetle", self.run), ("Raporu kaydet…", self.report), ("Kuralları dosyaya yaz…", self.save),
                         ("Dosyadan ekle…", self.load)):
            side.addWidget(QPushButton(text, clicked=lambda _=False, f=fn: f()))
        side.addStretch()
        page = QWidget()
        box = QHBoxLayout(page)
        left = QVBoxLayout()
        left.addWidget(self.table)
        left.addWidget(self.info)
        box.addLayout(left, 1)
        box.addLayout(side)
        self.setCentralWidget(page)
        self.fill()

    def fill(self, summary=None):
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        done = iter(summary.itertuples(index=False)) if summary is not None else None
        for n, r in enumerate(self.share.rules):
            s = next(done) if done and r["on"] else None
            self.table.insertRow(n)
            for c, text in enumerate((r["layer"], quality.describe(r), r["level"], "" if s is None or s[4] is None or s[4] != s[4] else core._number(float(s[4])) if str(s[4]) != "<NA>" else "", s[5] if s else "")):
                item = QTableWidgetItem(str(text))
                item.setToolTip(str(text))
                if c == 0:
                    item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                    item.setCheckState(Qt.Checked if r["on"] else Qt.Unchecked)
                self.table.setItem(n, c, item)
        self.table.blockSignals(False)
        if summary is None:
            self.info.setText("Kurallar projeyle birlikte saklanır. İşareti kaldırılan kural çalışmaz." if self.share.rules else "Henüz kural yok. “Kural ekle” ile başla.")

    def _ticked(self, item):
        if item.column() == 0:
            self.share.rules[item.row()]["on"] = item.checkState() == Qt.Checked
            self.host.touch()

    def _changed(self):
        self.result = None
        self.host.touch()
        self.fill()

    def add(self):
        if not any(l.gdf is not None for l in self.host.layers):
            return self.host.error("Önce bir vektör katman ya da tablo aç.")
        dlg = RuleDialog(self, self.host.layers)
        if dlg.exec() == QDialog.Accepted:
            self.share.rules.append(dlg.rule())
            self._changed()
        return None

    def change(self):
        n = self.table.currentRow()
        if not 0 <= n < len(self.share.rules):
            return None
        if self.share.rules[n]["layer"] not in [l.name for l in self.host.layers if l.gdf is not None]:
            return self.host.error(f"“{self.share.rules[n]['layer']}” katmanı haritada yok.")
        dlg = RuleDialog(self, self.host.layers, self.share.rules[n])
        if dlg.exec() == QDialog.Accepted:
            self.share.rules[n] = dlg.rule()
            self._changed()
        return None

    def drop(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        for n in rows:
            del self.share.rules[n]
        if rows:
            self._changed()

    def run(self):
        h, rules = self.host, copy.deepcopy(self.share.rules)
        layers, crs = [l.snapshot() for l in h.layers], h.crs

        def show(result):
            self.result = errors, summary = result
            self.fill(summary)
            hard = int((errors["önem"] == "Hata").sum())
            self.info.setText(f"{len(errors)} sorun bulundu ({hard} hata, {len(errors) - hard} uyarı). “Kalite hataları” katmanından haritada görebilirsin." if len(errors) else
                              "Denetlenen kurallarda sorun bulunmadı." if not (summary["sonuç"].str.startswith("Çalışmadı")).any() else "Çalışan kurallarda sorun bulunmadı; bazı kurallar çalışmadı.")
            if len(errors):
                out = core.Layer("Kalite hataları", errors)
                out.color, out.width, out.size = "#d11f3a", 2.0, 9.0
                h.layers = [l for l in h.layers if not getattr(l, "from_quality", False)]
                out.from_quality = True
                h.add_layers([out])
        return h.run("Kurallar denetleniyor…", lambda: quality.run(layers, rules, crs), show)

    def report(self, path=None):
        if self.result is None:
            return self.host.error("Önce “Denetle” ile kuralları çalıştır.")
        path = path or self.share._save("Raporu kaydet", "kalite_raporu.html", "Web sayfası (*.html)")
        if path:
            try:
                Path(path).write_text(quality.report_html(f"Veri kalitesi: {self.host.project_name() or 'Harita'}", self.result[1], self.result[0]), encoding="utf-8")
                self.info.setText(f"Rapor kaydedildi: {path}")
            except OSError as exc:
                self.host.error(f"Rapor yazılamadı: {exc}")
        return None

    def save(self, path=None):
        path = path or self.share._save("Kuralları kaydet", "kurallar.json", "Kural listesi (*.json)")
        if path and self.host._try(quality.save, self.share.rules, path)[0]:
            self.info.setText(f"Kurallar kaydedildi: {path}")

    def load(self, path=None):
        path = path or QFileDialog.getOpenFileName(self, "Kural dosyası", "", "Kural listesi (*.json)")[0]
        ok, rules = self.host._try(quality.load, path) if path else (False, None)
        if ok:
            self.share.rules += rules
            self._changed()


class StepDialog(QDialog):
    def __init__(self, parent, step=None):
        super().__init__(parent)
        self.setWindowTitle("Adım")
        self.setMinimumWidth(460)
        self.step = step or workflow.step("")
        self.title, self.who, self.tool = QLineEdit(self.step["title"]), QLineEdit(self.step["who"]), _combo(wide=30)
        self.text = QPlainTextEdit(self.step["text"])
        self.text.setMaximumHeight(110)
        self.tool.addItem("Yok", "")
        for t in tools.ALL.values():
            self.tool.addItem(f"{t.group.split(': ')[0]}: {t.title}", t.id)
        self.tool.setCurrentIndex(max(0, self.tool.findData(self.step["tool"])))
        form = QFormLayout()
        for label, w in (("Başlık", self.title), ("Yapılacaklar", self.text), ("Açılacak araç", self.tool), ("Sorumlu", self.who)):
            form.addRow(label, w)
        box = QVBoxLayout(self)
        box.addLayout(form)
        box.addWidget(_buttons(self, "Tamam"))

    def value(self):
        return {**self.step, "title": self.title.text().strip() or "Adsız adım", "text": self.text.toPlainText().strip(), "tool": self.tool.currentData(), "who": self.who.text().strip()}


class FlowPanel(QWidget):
    """İş akışı paneli: adım listesi, açıklama ve sıradaki adımın aracı."""

    opened = Signal(str)

    def __init__(self, host):
        super().__init__()
        self.host = host
        self.pick = _combo(wide=14)
        self.pick.currentIndexChanged.connect(lambda _: self.show_flow())
        self.list = QListWidget(wordWrap=True)
        self.list.setMinimumHeight(160)
        self.list.currentRowChanged.connect(lambda _: self.show_step())
        self.list.itemDoubleClicked.connect(lambda _: self.edit())
        self.text = QLabel(wordWrap=True, textFormat=Qt.PlainText, textInteractionFlags=Qt.TextSelectableByMouse)
        self.open, self.done = QPushButton("Aracı aç", clicked=lambda: self.launch()), QPushButton("Adımı bitir", clicked=lambda: self.toggle())
        box = QVBoxLayout(self)
        box.setContentsMargins(8, 8, 8, 8)
        box.addWidget(self.pick)
        box.addWidget(self.list, 1)
        box.addWidget(self.text)
        self.more = []
        for pair in ((self.open, self.done), (("Adım ekle…", self.add), ("Düzenle…", self.edit)), (("Yukarı", lambda: self.move(-1)), ("Aşağı", lambda: self.move(1)), ("Çıkar", self.drop)),
                     (("Yeni akış…", self.new), ("Geçmişten…", self.record)), (("Dosyaya yaz…", self.save), ("Dosyadan aç…", self.load)), (("Baştan başlat", self.restart), ("Akışı sil", self.remove))):
            row = QHBoxLayout()
            for w in pair:
                row.addWidget(w if isinstance(w, QPushButton) else QPushButton(w[0], clicked=lambda _=False, f=w[1]: f()))
            box.addLayout(row)
        self.refresh()

    flows = property(lambda self: self.host.share.flows)

    def flow(self):
        i = self.pick.currentIndex()
        return self.flows[i] if 0 <= i < len(self.flows) else None

    def refresh(self, index=None):
        index = self.pick.currentIndex() if index is None else index
        self.pick.blockSignals(True)
        self.pick.clear()
        self.pick.addItems([f["name"] for f in self.flows])
        self.pick.setCurrentIndex(min(max(index, 0), len(self.flows) - 1))
        self.pick.blockSignals(False)
        self.show_flow()

    def show_flow(self, row=None):
        f = self.flow()
        self.list.blockSignals(True)
        self.list.clear()
        for n, s in enumerate(f["steps"] if f else [], 1):
            item = QListWidgetItem(f"{'✓' if s['done'] else n} {s['title']}" + (f"  ({s['done']})" if s["done"] else ""))
            item.setForeground(Qt.darkGray if s["done"] else Qt.black)
            self.list.addItem(item)
        self.list.blockSignals(False)
        now = workflow.current(f) if f else None
        self.list.setCurrentRow(row if row is not None else now if now is not None else 0)
        self.show_step()

    def _step(self):
        f, i = self.flow(), self.list.currentRow()
        return (f, i, f["steps"][i]) if f and 0 <= i < len(f["steps"]) else (f, i, None)

    def show_step(self):
        f, _, s = self._step()
        self.open.setEnabled(bool(s and s["tool"]))
        self.done.setEnabled(bool(s))
        self.done.setText("Adımı yeniden aç" if s and s["done"] else "Adımı bitir")
        if s is None:
            return self.text.setText("“Adım ekle” ile yapılacakları sırala." if f else "“Yeni akış” ile başla ya da işlem geçmişinden oluştur.")
        return self.text.setText("\n".join(t for t in (s["text"], f"Sorumlu: {s['who']}" if s["who"] else "", f"Not: {s['note']}" if s["note"] else "") if t))

    def _changed(self, row=None):
        self.host.touch()
        self.show_flow(row)

    def launch(self):
        *_, s = self._step()
        if s and s["tool"]:
            self.host.run_tool(s["tool"])

    def toggle(self):
        f, i, s = self._step()
        if s and s["done"]:
            workflow.reopen(f, i)
            return self._changed(i)
        if s:
            note, ok = QInputDialog.getText(self, "Adımı bitir", "Not (isteğe bağlı):")
            if ok:
                workflow.finish(f, i, note.strip())
                self._changed()
        return None

    def tool_ran(self, key):
        f = self.flow()
        if f and self.isVisible() and workflow.tool_ran(f, key):
            self._changed()

    def new(self):
        name, ok = QInputDialog.getText(self, "Yeni iş akışı", "Ad:")
        if ok and name.strip():
            self.put(workflow.new(name.strip()))

    def put(self, flow):
        self.flows.append(flow)
        self.host.touch()
        self.refresh(len(self.flows) - 1)

    def record(self):
        entries = self.host.log.chosen()
        if not entries:
            return self.host.error("Geçmişte başarılı işlem yok.")
        return self.put(workflow.from_history(entries))

    def add(self):
        if self.flow() is None:
            self.new()
        if self.flow() is None:
            return
        dlg = StepDialog(self)
        if dlg.exec() == QDialog.Accepted:
            self.flow()["steps"].append(dlg.value())
            self._changed(len(self.flow()["steps"]) - 1)

    def edit(self):
        f, i, s = self._step()
        if s:
            dlg = StepDialog(self, s)
            if dlg.exec() == QDialog.Accepted:
                f["steps"][i] = dlg.value()
                self._changed(i)

    def move(self, by):
        f, i, s = self._step()
        if s and 0 <= i + by < len(f["steps"]):
            f["steps"].insert(i + by, f["steps"].pop(i))
            self._changed(i + by)

    def drop(self):
        f, i, s = self._step()
        if s:
            del f["steps"][i]
            self._changed(max(0, i - 1))

    def restart(self):
        f = self.flow()
        if f and QMessageBox.question(self, "Pafta", "Bütün adımlar yeniden açılacak, notlar silinecek. Devam edilsin mi?") == QMessageBox.Yes:
            workflow.reopen(f)
            self._changed()

    def remove(self):
        f = self.flow()
        if f and QMessageBox.question(self, "Pafta", f"“{f['name']}” iş akışı silinsin mi?") == QMessageBox.Yes:
            self.flows.remove(f)
            self.host.touch()
            self.refresh(0)

    def save(self, path=None):
        f = self.flow()
        path = path or f and self.host.share._save("İş akışını kaydet", f["name"] + ".json", "İş akışı (*.json)")
        if f and path and self.host._try(workflow.save, f, path)[0]:
            self.host.message.setText(f"İş akışı kaydedildi: {path}")

    def load(self, path=None):
        path = path or QFileDialog.getOpenFileName(self, "İş akışı aç", "", "İş akışı (*.json)")[0]
        ok, flow = self.host._try(workflow.load, path) if path else (False, None)
        if ok:
            self.put(flow)
