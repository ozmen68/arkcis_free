"""Örnek alan paneli ve model eğitme penceresi."""
import threading
from pathlib import Path

import numpy as np
import shapely
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import QCheckBox, QColorDialog, QComboBox, QDialog, QHBoxLayout, QInputDialog, QLabel, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget

from . import core, deep, edit, engine, outline
from .core import PaftaError
from .imagery import COLORS
from .widgets import FormDialog

FIELD = "sınıf"


class SamplePanel(QWidget):
    """Sınıf listesi: sınıf seçilir, haritada örnek alanları çizilir. Örnekler sıradan bir alan katmanıdır."""

    def __init__(self, host):
        super().__init__()
        self.host = host
        self.pick = QComboBox()
        self.pick.currentIndexChanged.connect(lambda _: self.refresh(False))
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Sınıf", "", "Örnek", "Alan"])
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.setMinimumHeight(170)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.cellClicked.connect(lambda r, c: self.recolor(r) if c == 1 else self.retarget())
        self.table.cellDoubleClicked.connect(lambda r, c: self.rename() if c == 0 else None)
        self.draw = QPushButton("Örnek çiz", checkable=True, clicked=self.toggle)
        self.text = QLabel("Sınıf ekle, listeden seç ve görüntüde o sınıfın örneklerini çiz. Nesne algılama için her nesnenin çevresini ayrı ayrı çiz.", wordWrap=True)
        box = QVBoxLayout(self)
        box.setContentsMargins(8, 8, 8, 8)
        box.addWidget(self.pick)
        box.addWidget(self.table, 1)
        for row in ((self.draw,), (("Sınıf ekle…", self.add), ("Adını değiştir…", self.rename)), (("Sınıfı sil", self.remove), ("Yeni örnek katmanı", self.create)),
                    (("Ayrılığı incele…", lambda: self.tool("image_separability")), ("Sınıflandır…", lambda: self.tool("image_classify"))),
                    (("Model eğit…", lambda: open_train(self.host, self.layer())), ("Dışa aktar…", lambda: open_export(self.host, self.layer())))):
            line = QHBoxLayout()
            for w in row:
                line.addWidget(w if isinstance(w, QPushButton) else QPushButton(w[0], clicked=lambda _=False, f=w[1]: f()))
            box.addLayout(line)
        box.addWidget(self.text)
        self.sync()

    # --- katman
    def usable(self):
        return [l for l in self.host.layers if l.kind == "vector" and l.gdf is not None and FIELD in l.fields and l.geometry_name() in ("Alan", None, "") or
                l.kind == "vector" and FIELD in getattr(l, "fields", []) and not len(l.gdf)]

    def layer(self):
        l = self.pick.currentData()
        return l if l in self.host.layers else None

    def sync(self):
        """Haritadaki örnek katmanları değişmiş olabilir."""
        now, pool = self.layer(), self.usable()
        if [self.pick.itemData(i) for i in range(self.pick.count())] != pool or [self.pick.itemText(i) for i in range(self.pick.count())] != [l.name for l in pool]:
            self.pick.blockSignals(True)
            self.pick.clear()
            for l in pool:
                self.pick.addItem(l.name, l)
            self.pick.setCurrentIndex(pool.index(now) if now in pool else len(pool) - 1)
            self.pick.blockSignals(False)
        self.refresh(False)

    def create(self):
        crs = self.host.crs or core.parse_crs(5254)
        used = {l.name for l in self.host.layers}
        name = next(n for n in ("Örnekler", *(f"Örnekler {i}" for i in range(2, 999))) if n not in used)
        layer = edit.new_layer(name, "Polygon", crs, [(FIELD, "metin")])
        layer.cat_field, layer.cats, layer.opacity = FIELD, [], .45
        self.host.add_layers([layer])
        self.sync()
        self.pick.setCurrentIndex(self.pick.findData(layer))
        return layer

    # --- sınıflar
    def name(self):
        r = self.table.currentRow()
        return self.table.item(r, 0).text() if r >= 0 else None

    def refresh(self, touch=True):
        layer, keep = self.layer(), self.name()
        rows = []
        if layer is not None:
            seen = layer.gdf[FIELD].dropna().astype(str)
            if layer.cat_field != FIELD:
                layer.cat_field, layer.cats = FIELD, []
            known = [v for v, _ in layer.cats]
            for v in dict.fromkeys(seen):
                if v not in known:
                    layer.cats.append([v, COLORS[len(layer.cats) % len(COLORS)]])
            k = 1.0
            if layer.crs is not None and not layer.crs.is_geographic:
                k = layer.crs.axis_info[0].unit_conversion_factor
            size = shapely.area(layer.gdf.geometry.values) * k * k if layer.crs is None or not layer.crs.is_geographic else np.full(len(layer.gdf), np.nan)
            named = layer.gdf[FIELD].astype(str).to_numpy()
            for v, c in layer.cats:
                on = named == v
                a = float(np.nansum(size[on]))
                rows.append((v, c, int(on.sum()), "" if np.isnan(size).all() and on.any() else f"{a / 1e4:,.2f} ha" if a >= 5000 else f"{a:,.1f} m²"))
        self.table.blockSignals(True)
        self.table.setRowCount(len(rows))
        for r, (v, c, n, a) in enumerate(rows):
            for col, text in enumerate((v, "", str(n), a.replace(",", " ").replace(".", ","))):
                item = QTableWidgetItem(text)
                if col == 1:
                    chip = QPixmap(16, 16)
                    chip.fill(QColor(c))
                    item.setIcon(QIcon(chip))      # seçili satırda da görünür
                    item.setToolTip("Rengi değiştir")
                self.table.setItem(r, col, item)
        self.table.setColumnWidth(0, 120)
        self.table.setColumnWidth(1, 28)
        self.table.setColumnWidth(2, 52)
        at = next((r for r, row in enumerate(rows) if row[0] == keep), 0 if rows else -1)
        self.table.setCurrentCell(at, 0)
        self.table.blockSignals(False)
        if touch:
            self.host.touch()
            self.host.canvas.refresh()

    def ask(self, title, old=""):
        text, ok = QInputDialog.getText(self, title, "Sınıf adı", text=old)
        return text.strip() if ok else ""

    def add(self, name=None):
        name = name or self.ask("Sınıf ekle")
        if not name:
            return None
        layer = self.layer() or self.create()
        if name in [v for v, _ in layer.cats]:
            return self.host.error(f"“{name}” sınıfı zaten var.")
        layer.cats.append([name, COLORS[len(layer.cats) % len(COLORS)]])
        self.refresh()
        self.table.setCurrentCell(self.table.rowCount() - 1, 0)
        self.retarget()
        return name

    def rename(self, new=None):
        layer, old = self.layer(), self.name()
        if not old:
            return None
        new = new or self.ask("Sınıfın adını değiştir", old)
        if not new or new == old:
            return None
        rows = (layer.gdf[FIELD].astype(str) == old).to_numpy() & layer.gdf[FIELD].notna().to_numpy()
        color = dict(layer.cats)
        cats = [[new if v == old else v, c] for v, c in layer.cats if not (v == new)]
        if rows.any():
            gdf = layer.gdf.copy()
            gdf.loc[rows, FIELD] = new
            layer.edit(gdf)
        layer.cats = [[v, color.get(v, c)] for v, c in cats]
        self.table.item(self.table.currentRow(), 0).setText(new)    # yenilenince aynı satır seçili kalsın
        self.host._edited(f"{old} → {new}")
        self.refresh()
        return self.retarget()

    def remove(self):
        layer, name = self.layer(), self.name()
        if not name:
            return
        rows = (layer.gdf[FIELD].astype(str) == name).to_numpy()
        if rows.any():
            if not self.host.confirm(f"“{name}” sınıfı ve {int(rows.sum())} örneği silinsin mi?"):
                return
            layer.selected[:] = rows
            edit.delete_selected(layer)
        layer.cats = [c for c in layer.cats if c[0] != name]
        self.host._edited(f"{name} sınıfı silindi")
        self.refresh()

    def recolor(self, row):
        layer = self.layer()
        c = QColorDialog.getColor(QColor(layer.cats[row][1]), self, "Sınıf rengi")
        if c.isValid():
            layer.cats[row][1] = c.name()
            self.refresh()

    # --- çizim
    def toggle(self, on):
        if not on:
            return self.host.modes["pan"].trigger()
        if self.name() is None and not self.add():
            return self.draw.setChecked(False)
        layer = self.layer()
        layer.visible = True
        self.host.list.setCurrentRow(self.host.layers.index(layer))
        self.host.modes["draw"].trigger()
        self.host.message.setText(f"“{self.name()}” örneklerini çiz: köşeleri tıkla, çift tıklayarak bitir. Esc vazgeçer")
        return None

    def retarget(self):
        if self.draw.isChecked():
            self.host.message.setText(f"“{self.name()}” örneklerini çiz: köşeleri tıkla, çift tıklayarak bitir. Esc vazgeçer")

    def values(self, layer):
        """Çizilen nesneye yazılacak öznitelikler."""
        return {FIELD: self.name()} if self.draw.isChecked() and layer is self.layer() and self.name() else None

    def mode_changed(self, mode):
        self.draw.setChecked(mode == "draw" and self.draw.isChecked() and self.host.current() is self.layer())

    def tool(self, key):
        layer = self.layer()
        if layer is None or not len(layer.gdf):
            return self.host.error("Önce örnek alan çiz.")
        return self.host.run_tool(key, {"v": layer, "field": FIELD})


# --- eğitim --------------------------------------------------------------------------------------------
def _inputs(host, layer):
    images = [l for l in host.layers if l.raster and not l.online]
    marks = [l for l in host.layers if l.kind == "vector" and l.gdf is not None and len(l.gdf)]
    if not images:
        raise PaftaError("Haritada bilgisayarındaki bir görüntü (raster) olmalı.")
    if not marks:
        raise PaftaError("Önce örnek çiz: Görüntü > Örnek alanlar.")
    marks.sort(key=lambda l: (l is not layer, FIELD not in l.fields))
    return images, marks


class _Form(FormDialog):
    """Örnek katmanı değişince alan listesi yenilenen form."""

    def __init__(self, host, title, fields, note, ok):
        super().__init__(host, title, fields, note, ok)
        self.setMinimumWidth(560)
        self.widgets["labels"].currentIndexChanged.connect(lambda _: self.fill())
        self.fill()

    def fill(self):
        w, layer = self.widgets["field"], self.widgets["labels"].currentData()
        w.clear()
        for f in layer.fields:
            w.addItem(str(f), f)
        w.addItem("Hepsi tek sınıf", None)
        w.setCurrentIndex(max(0, w.findData(FIELD)))


def _bands(text):
    try:
        return [int(b) for b in text.replace(";", ",").split(",") if b.strip()] or None
    except ValueError:
        raise PaftaError("Bant numaralarını virgülle yaz. Örnek: 1, 2, 3") from None


def _common(images, marks, areas, host):
    current = host.current()
    images = sorted(images, key=lambda l: l is not current)
    n = core_bands(images[0])
    return [("layer", "Görüntü", "choice", [(l.name, l) for l in images]), ("labels", "Örnekler", "choice", [(l.name, l) for l in marks]), ("field", "Sınıf alanı", "choice", []),
            ("area", "Çalışma alanı", "choice", [("Bütün görüntü", None)] + [(l.name, l) for l in areas]),
            ("bands", "Bantlar", "text", ", ".join(str(b) for b in range(1, min(n, 3 if n in (3, 4) else n) + 1)))]


def core_bands(layer):
    import rasterio
    with rasterio.open(layer.raster) as src:
        n = src.count
        return n - 1 if n > 1 and src.colorinterp[-1].name == "alpha" else n


def open_train(host, layer=None, start=""):
    try:
        images, marks = _inputs(host, layer)
        areas = [l for l in host.layers if l.kind == "vector" and l.geometry_name() == "Alan"]
        folder = Path(host.folder() or Path.home())
        path = next(p for p in (folder / f"model{i or ''}.onnx" for i in range(9999)) if not p.exists())
        fields = [("task", "Ne öğrenecek?", "choice", [("Nesneleri bulmayı (araç, bina, ağaç…)", deep.OBJECT), ("Her pikselin sınıfını (arazi örtüsü, yol, su…)", deep.PIXEL)]),
                  *_common(images, marks, areas, host),
                  ("rest", "Etiketsiz yer", "choice", [("Arka plan say (çalışma alanındaki her şey çizildi)", True), ("Yok say (yalnızca çizdiklerimden öğren; piksel için)", False)]),
                  ("cell", "Çalışma hücresi, metre (0: görüntününki)", "number", 0.0), ("point", "Nokta ve çizgi örneklerin genişliği (m)", "number", 0.0),
                  ("size", "Model boyutu", "choice", [(k, k) for k in deep.SIZES]), ("epochs", "En çok tur", "number", 40.0),
                  ("start", "Başlangıç modeli (isteğe bağlı)", "open", (start, "Pafta modeli (*.onnx)")), ("path", "Model dosyası", "save", (str(path), "Model (*.onnx)"))]
        dlg = _Form(host, "Derin öğrenme modeli eğit", fields,
                    "Örneklerin beşte biri denetim için ayrılır; bildirilen başarı bu parçalardan ölçülür. Nesne algılamada çalışma alanındaki bütün nesneler çizilmiş olmalı; "
                    "yarısı çizildiyse çizilen bölgeyi çalışma alanı olarak seç. Eğitim işlemcide dakikalar, büyük veride saatler sürebilir; Vazgeç düğmesi o ana kadarki en iyi modeli saklar. "
                    "Başlangıç modeli olarak kütüphanedeki arazi örtüsü modeli verilirse ağ görüntüyü tanıyarak başlar; ağaç modeli verilirse o model senin ağaçlarına uyarlanır. Model boyutu o zaman kullanılmaz.", "Eğit")
        dlg.widgets["size"].setCurrentIndex(1)
        if dlg.exec() != QDialog.Accepted:
            return None
        v = dlg.values()
        v["bands"], v["start"] = _bands(v["bands"]), v["start"].strip() or None
        if not v["path"]:
            raise PaftaError("Model dosyasının yerini seç.")
        if Path(v["path"]).exists() and dlg.widgets["path"].confirmed != v["path"] and not host.confirm(f"{Path(v['path']).name} zaten var. Üzerine yazılsın mı?"):
            return None
    except PaftaError as exc:
        return host.error(str(exc))
    return run_train(host, v)


def _reporter(host, stop=None):
    def report(text):
        if stop is not None and stop.is_set():
            raise PaftaError("İşlem durduruldu.")
        job = host._job
        if job is not None:
            job.signals.text.emit(text)
    return report


def run_train(host, v):
    import geopandas as gpd
    stop = threading.Event()
    v = dict(v)
    path = v.pop("path")
    path = path if path.lower().endswith(".onnx") else path + ".onnx"

    def show(result):
        info, history = result
        score = core.Layer(f"{Path(path).stem} - başarı", gpd.GeoDataFrame(info["metrics"], geometry=[None] * len(info["metrics"])))
        turns = core.Layer(f"{Path(path).stem} - eğitim turları", gpd.GeoDataFrame(history, geometry=[None] * len(history)))
        host.add_layers([turns, score])
        text = f"Model kaydedildi: {Path(path).name}. Denetim parçalarındaki başarı %{100 * info['score']:.0f}"
        if "first" in info:     # hazır model uyarlandı
            text += f" (hazır modelin %{100 * info['first']:.0f})" if info["epochs"] else ". Eğitim hazır modeli geçemedi, hazır model saklandı; daha çok örnek çizmeyi dene"
        host.message.setText(text)
        key = "image_detect" if info["task"] == deep.OBJECT else "image_pixels"
        if host.confirm(f"{text}.\n\nModel şimdi bir görüntüde çalıştırılsın mı?"):
            host.run_tool(key, {"r": v["layer"], "model": path})
    return host.run("Eğitim hazırlanıyor…", lambda: deep.train(path=path, report=_reporter(host), stop=stop.is_set, **v), show, cancel=stop.set)


def open_export(host, layer=None):
    try:
        images, marks = _inputs(host, layer)
        areas = [l for l in host.layers if l.kind == "vector" and l.geometry_name() == "Alan"]
        dlg = _Form(host, "Eğitim örneklerini dışa aktar", [("kind", "Biçim", "choice", [(k, k) for k in deep.FORMATS]), *_common(images, marks, areas, host),
                                                         ("cell", "Hücre, metre (0: görüntününki)", "number", 0.0), ("tile", "Parça boyutu (piksel)", "number", 256.0),
                                                         ("point", "Nokta ve çizgi örneklerin genişliği (m)", "number", 0.0), ("folder", "Boş klasör", "folder", "")],
                    "Örnekleri başka yazılımlarda model eğitmek için görüntü parçaları ve etiketler olarak yazar.", "Aktar")
        if dlg.exec() != QDialog.Accepted:
            return None
        v = dlg.values()
        v["bands"], v["tile"] = _bands(v["bands"]), int(v["tile"])
        if not v["folder"]:
            raise PaftaError("Boş bir klasör seç.")
    except PaftaError as exc:
        return host.error(str(exc))
    return host.run("Parçalar yazılıyor…", lambda: deep.export_samples(report=_reporter(host), **v), lambda r: host.message.setText(f"{r[0]} görüntü parçası yazıldı"))


class CardDialog(QDialog):
    """Ekran kartı ayarı ve hız denemesi."""

    def __init__(self, host):
        super().__init__(host)
        self.host = host
        self.setWindowTitle("Ekran kartıyla hızlandırma")
        box = QVBoxLayout(self)
        box.addWidget(QLabel("Hazır modeller, nesne algılama, piksel sınıflandırma ve Akıllı çiz ekran kartında çok daha hızlı çalışabilir. "
                             "NVIDIA, AMD ve Intel kartları desteklenir. Sonuç işlemciyle tutmazsa Pafta kendiliğinden işlemciye döner. Model eğitimi işlemcide yapılır.", wordWrap=True))
        self.on = QCheckBox("Uygun ekran kartı varsa kullan", checked=engine.wanted)
        self.on.toggled.connect(self.switch)
        box.addWidget(self.on)
        self.result = QLabel("", wordWrap=True)
        box.addWidget(self.result)
        row = QHBoxLayout()
        self.go = QPushButton("Hızı dene")
        self.go.clicked.connect(self.measure)
        row.addWidget(self.go)
        row.addStretch()
        close = QPushButton("Kapat")
        close.clicked.connect(self.accept)
        row.addWidget(close)
        box.addLayout(row)
        self.resize(460, 230)

    def switch(self, on):
        engine.wanted = on
        self.host.settings.setValue("ekran_karti", "1" if on else "0")
        outline._net.clear()               # açık modeller yeni ayarla yeniden kurulur

    def measure(self):
        if self.host._job:
            self.result.setText("Başka bir iş sürüyor. Bitince yeniden dene.")
            return
        self.go.setEnabled(False)
        self.result.setText("Deneniyor…")

        def fail(text):
            self.go.setEnabled(True)
            self.result.setText(text)
        self.host.run("Hız deneniyor…", engine.measure, self.show_result, fail)

    def show_result(self, got):
        cpu, gpu, why = got
        self.go.setEnabled(True)
        if gpu is None:
            self.result.setText(f"{why} İşler işlemcide yapılacak (deneme: {cpu * 1000:.0f} ms).")
        elif gpu < cpu:
            self.result.setText(f"Ekran kartı çalışıyor ve işlemciden {cpu / gpu:.1f} kat hızlı ({gpu * 1000:.0f} ms, işlemci {cpu * 1000:.0f} ms).")
        else:
            self.result.setText(f"Ekran kartı çalışıyor ama işlemciden hızlı değil ({gpu * 1000:.0f} ms, işlemci {cpu * 1000:.0f} ms). Kutunun işaretini kaldırman daha iyi olur.")
