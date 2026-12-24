"""Sayfa düzeni tasarımcısı."""
import base64
import copy
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QAction, QColor, QImage, QKeySequence, QPainter, QPen
from PySide6.QtWidgets import (QApplication, QFileDialog, QGraphicsItem, QGraphicsObject, QGraphicsScene, QGraphicsView,
                               QLabel, QMainWindow, QMenu, QProgressDialog, QToolButton)

from . import layout as lay
from .core import PaftaError
from .widgets import FormDialog

PX = 4.0  # sahne pikseli / mm
HANDLE = 10


class PageItem(QGraphicsObject):
    def __init__(self, window, data):
        super().__init__()
        self.window, self.data_ = window, data
        self.image, self._resize = None, False
        self.setFlags(QGraphicsItem.ItemIsMovable | QGraphicsItem.ItemIsSelectable | QGraphicsItem.ItemSendsGeometryChanges)
        self._quiet = True
        self.setPos(data["x"] * PX, data["y"] * PX)
        self._quiet = False

    def boundingRect(self):
        return QRectF(-3, -3, self.data_["w"] * PX + 6, self.data_["h"] * PX + 6)

    def invalidate(self):
        self.image = None
        self.update()

    def _draw(self):
        w, h = self.data_["w"] * PX, self.data_["h"] * PX
        k = 1.5
        img = QImage(max(1, round(w * k)), max(1, round(h * k)), QImage.Format_ARGB32_Premultiplied)
        img.fill(Qt.transparent)
        p = QPainter(img)
        p.setRenderHint(QPainter.Antialiasing)
        lay.draw_item(p, self.window.layout_, self.data_, self.window.context(), PX * k, PX * k * 25.4)
        p.end()
        self.image = img

    def paint(self, p, *_):
        rect = QRectF(0, 0, self.data_["w"] * PX, self.data_["h"] * PX)
        if self.image is None and not self._resize:
            self._draw()
        if self.image is not None:
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            p.drawImage(rect, self.image)
        p.setPen(QPen(QColor("#14566b" if self.isSelected() else "#c3ccd5"), 1.5 if self.isSelected() else 0.8,
                      Qt.SolidLine if self.isSelected() else Qt.DotLine))
        p.setBrush(Qt.NoBrush)
        p.drawRect(rect)
        if self.isSelected():
            p.fillRect(QRectF(rect.right() - HANDLE, rect.bottom() - HANDLE, HANDLE, HANDLE), QColor("#14566b"))

    def itemChange(self, change, value):
        if change == QGraphicsItem.ItemPositionChange and not self._quiet:
            return QPointF(round(value.x() / PX) * PX, round(value.y() / PX) * PX)  # 1 mm ızgara
        if change == QGraphicsItem.ItemPositionHasChanged and not self._quiet:
            self.data_["x"], self.data_["y"] = self.pos().x() / PX, self.pos().y() / PX
            self.window.changed()
        return super().itemChange(change, value)

    def mousePressEvent(self, e):
        r = QRectF(0, 0, self.data_["w"] * PX, self.data_["h"] * PX)
        self._resize = self.isSelected() and e.pos().x() > r.right() - HANDLE and e.pos().y() > r.bottom() - HANDLE
        if self._resize:
            e.accept()
        else:
            super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if not self._resize:
            return super().mouseMoveEvent(e)
        self.prepareGeometryChange()
        self.data_["w"] = max(3, round(e.pos().x() / PX))
        self.data_["h"] = max(3, round(e.pos().y() / PX))
        self.update()
        return None

    def mouseReleaseEvent(self, e):
        if self._resize:
            self._resize = False
            self.window.changed()
            self.window.refresh_items()
        else:
            super().mouseReleaseEvent(e)

    def mouseDoubleClickEvent(self, _):
        self.window.edit_item(self)


class LayoutWindow(QMainWindow):
    """`owner` ana penceredir; katmanlar ve koordinat sistemi oradan okunur."""

    def __init__(self, owner, layout):
        super().__init__(owner)
        self.owner, self.layout_ = owner, layout
        self.preview = None
        self.resize(1100, 780)
        self.scene = QGraphicsScene(self)
        self.view = QGraphicsView(self.scene)
        self.view.setBackgroundBrush(QColor("#cfd6dd"))
        self.view.setDragMode(QGraphicsView.RubberBandDrag)
        self.view.setRenderHint(QPainter.Antialiasing)
        self.setCentralWidget(self.view)
        self.info = QLabel("Öğeyi sürükle; seçiliyken sağ alt köşeden boyutlandır; ayarları için çift tıkla.")
        self.statusBar().addWidget(self.info, 1)
        bar = self.addToolBar("Sayfa")
        bar.setMovable(False)
        add = QToolButton(text="Öğe ekle", popupMode=QToolButton.InstantPopup)
        menu = QMenu(add)
        for kind, label in lay.KINDS.items():
            menu.addAction(label, lambda k=kind: self.add_item(k))
        add.setMenu(menu)
        bar.addWidget(add)
        for text, fn, key in (("Ayarlar", self.edit_selected, None), ("Haritadaki görünümü al", self.take_view, None),
                              ("Öne getir", lambda: self.restack(True), None), ("Arkaya gönder", lambda: self.restack(False), None),
                              ("Sil", self.delete_selected, "Delete"), (None, None, None), ("Sayfa", self.edit_page, None),
                              ("Seri pafta", self.edit_series, None), ("Yenile", self.refresh_items, "F5"),
                              ("Dışa aktar", self.export, "Ctrl+P")):
            if text is None:
                bar.addSeparator()
                continue
            a = QAction(text, self)
            a.triggered.connect(lambda _=False, f=fn: f())
            if key:
                a.setShortcut(QKeySequence(key))
            bar.addAction(a)
        self.rebuild()

    # --- sahne
    def context(self):
        name, ext, n, total = self.preview or ("", None, 1, 1)
        o = self.owner
        return lay.Context(o.layers, o.crs, o.project_name(), ext, name, n, total, o.canvas.extent(), o.sources())

    def _load_preview(self):
        self.preview = None
        if self.layout_["series"]:
            try:
                pages = lay.series_pages(self.layout_, self.owner.layers, self.owner.crs, self.owner.sources())
                self.preview = (*pages[0], 1, len(pages))
                self.info.setText(f"Seri pafta: {len(pages)} sayfa. Önizleme ilk sayfayı gösteriyor.")
            except PaftaError as exc:
                self.info.setText(str(exc))

    def rebuild(self):
        self.setWindowTitle(f"{self.layout_['name']} - Sayfa düzeni")
        self._load_preview()
        self.scene.clear()
        w, h = lay.page_size(self.layout_)
        page = self.scene.addRect(0, 0, w * PX, h * PX, QPen(QColor("#8b97a3")), QColor("white"))
        page.setZValue(-1)
        for data in self.layout_["items"]:
            self.scene.addItem(PageItem(self, data))
        self.scene.setSceneRect(-40, -40, w * PX + 80, h * PX + 80)
        self.fit()

    def fit(self):
        self.view.fitInView(self.scene.sceneRect(), Qt.KeepAspectRatio)

    def showEvent(self, e):
        super().showEvent(e)
        self.fit()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.fit()

    def items(self):
        return [i for i in self.scene.items(Qt.AscendingOrder) if isinstance(i, PageItem)]

    def selected(self):
        return [i for i in self.scene.selectedItems() if isinstance(i, PageItem)]

    def refresh_items(self):
        self._load_preview()
        for i in self.items():
            i.invalidate()

    def changed(self):
        self.owner.touch()

    # --- öğeler
    def add_item(self, kind):
        size = {"map": (120, 90), "text": (80, 12), "legend": (55, 70), "scalebar": (58, 14), "north": (16, 21),
                "image": (50, 40), "box": (60, 40), "table": (100, 50)}[kind]
        data = lay.item(kind, 20, 20, *size)
        if kind == "map":
            data["extent"] = list(map(float, self.owner.canvas.extent()))
        if kind == "table":
            layer = self.owner.current()
            data["layer"] = layer.name if layer is not None and layer.gdf is not None else ""
        if kind == "image" and not self._choose_image(data):
            return
        self.layout_["items"].append(data)
        it = PageItem(self, data)
        self.scene.addItem(it)
        self.scene.clearSelection()
        it.setSelected(True)
        self.changed()

    def _choose_image(self, data):
        path, _ = QFileDialog.getOpenFileName(self, "Resim seç", "", "Resim (*.png *.jpg *.jpeg *.bmp)")
        if not path:
            return False
        raw = Path(path).read_bytes()
        if QImage.fromData(raw).isNull() or len(raw) > 20_000_000:
            self.owner.error("Resim okunamadı ya da 20 MB'tan büyük.")
            return False
        data["data"] = base64.b64encode(raw).decode()
        return True

    def edit_selected(self):
        if self.selected():
            self.edit_item(self.selected()[0])
        else:
            self.info.setText("Önce bir öğe seç.")

    def edit_item(self, it):
        d = it.data_
        pos = [("x", "Soldan (mm)", "number", d["x"]), ("y", "Üstten (mm)", "number", d["y"]),
               ("w", "Genişlik (mm)", "number", d["w"]), ("h", "Yükseklik (mm)", "number", d["h"])]
        sources = self.owner.sources()
        names = [l.name for l in (sources.get(d.get("source")) or next(iter(sources.values())))[0]]
        maps = sorted(((n, n) for n in sources), key=lambda t: t[1] != d.get("source"))
        spec, note = [], ""
        if d["kind"] == "map":
            spec = [("source", "Harita", "choice", maps), ("scale", "Sabit ölçek 1: (0: görünüme sığdır)", "number", d["scale"]),
                    ("frame", "Çerçeve", "check", d["frame"]),
                    ("hidden", "Gizlenecek katmanlar", "text", ", ".join(d["hidden"]))]
            note = "Katman adlarını virgülle ayır. Katmanlar: " + ", ".join(names)
        elif d["kind"] == "text":
            aligns = sorted(["sol", "orta", "sağ"], key=lambda a: a != d["align"])
            spec = [("text", "Metin", "lines", d["text"]), ("size", "Yükseklik (mm)", "number", d["size"]),
                    ("bold", "Kalın", "check", d["bold"]), ("align", "Hizalama", "choice", [(a, a) for a in aligns]),
                    ("color", "Renk", "color", d["color"])]
            note = "Kendiliğinden dolanlar: {ölçek} {tarih} {proje} {koordinat} {pafta} {sayfa} {sayfa_sayısı}"
        elif d["kind"] == "legend":
            spec = [("source", "Harita", "choice", maps), ("title", "Başlık", "text", d["title"]),
                    ("size", "Yazı boyu (mm)", "number", d["size"])]
        elif d["kind"] == "scalebar":
            n = len([i for i in self.layout_["items"] if i["kind"] == "map"])
            spec = [("map", "Harita", "choice", [(f"{i + 1}. harita", i) for i in range(max(1, n))])]
        elif d["kind"] == "box":
            spec = [("color", "Çizgi rengi", "color", d["color"])]
        elif d["kind"] == "table":
            tables = [(l.name, l.name) for l in self.owner.all_layers() if l.gdf is not None]
            spec = [("layer", "Katman", "choice", sorted(tables, key=lambda t: t[1] != d["layer"])),
                    ("fields", "Alanlar", "text", ", ".join(d["fields"])), ("size", "Yazı boyu (mm)", "number", d["size"])]
            note = "Alan adlarını virgülle ayır; boşsa ilk dört alan kullanılır. Seçim varsa yalnızca seçili kayıtlar yazılır."
        dlg = FormDialog(self, lay.KINDS[d["kind"]], spec + pos, note, "Uygula")
        if not dlg.exec():
            return
        v = dlg.values()
        for key in ("hidden", "fields"):
            if key in v:
                v[key] = [s.strip() for s in v[key].split(",") if s.strip()]
        for key, low in (("w", 1), ("h", 1), ("size", 0.5), ("scale", 0)):
            if key in v:
                v[key] = max(low, v[key])
        if v.get("source") == next(iter(sources)) and not d.get("source"):
            del v["source"]  # zaten ilk haritayı gösteriyor
        if v.get("source") and v["source"] != d.get("source") and d["kind"] == "map":
            v["extent"], v["hidden"] = list(map(float, sources[v["source"]][2])), []
        d.update(v)
        it.prepareGeometryChange()
        it._quiet = True
        it.setPos(d["x"] * PX, d["y"] * PX)
        it._quiet = False
        self.changed()
        self.refresh_items()

    def take_view(self):
        maps = [i for i in self.selected() if i.data_["kind"] == "map"] or [i for i in self.items() if i.data_["kind"] == "map"][:1]
        for i in maps:
            i.data_["extent"] = list(map(float, self.owner.canvas.extent()))
            i.data_["source"] = self.owner.maps[self.owner.map_index].name
        self.changed()
        self.refresh_items()

    def delete_selected(self):
        for i in self.selected():
            self.layout_["items"][:] = [d for d in self.layout_["items"] if d is not i.data_]
            self.scene.removeItem(i)
        self.changed()
        self.refresh_items()

    def restack(self, front):
        items = self.layout_["items"]
        for i in self.selected():
            items[:] = [d for d in items if d is not i.data_]
            items.insert(len(items) if front else 0, i.data_)
        self.changed()
        self.rebuild()

    # --- sayfa, seri, çıktı
    def edit_page(self):
        l = self.layout_
        dlg = FormDialog(self, "Sayfa", [
            ("name", "Ad", "text", l["name"]),
            ("page", "Boyut", "choice", [(k, k) for k in sorted(lay.PAGES, key=lambda k: k != l["page"])]),
            ("portrait", "Dikey", "check", l["portrait"])], "Öğelerin yeri korunur.", "Uygula")
        if dlg.exec():
            v = dlg.values()
            l.update({**v, "name": v["name"].strip() or l["name"]})
            self.changed()
            self.rebuild()

    def edit_series(self):
        first = next((i for i in self.layout_["items"] if i["kind"] == "map"), {})
        every = self.owner.sources()
        shown = every.get(first.get("source")) or next(iter(every.values()))
        vectors = [l for l in shown[0] if l.kind == "vector"]
        s = self.layout_["series"] or {"layer": "", "field": "", "margin": 10.0}
        choices = [("Seri yok", "")] + [(l.name, l.name) for l in vectors]
        choices.sort(key=lambda c: c[1] != s["layer"])
        dlg = FormDialog(self, "Seri pafta", [
            ("layer", "Pafta sınırı katmanı", "choice", choices), ("field", "Pafta adı alanı", "text", s["field"]),
            ("margin", "Kenar payı (%)", "number", s["margin"])],
            "Katmandaki her nesne için bir sayfa üretilir; ilk harita o nesneye odaklanır. "
            "Metinlerde {pafta}, {sayfa} ve {sayfa_sayısı} kullanılabilir.", "Uygula")
        if not dlg.exec():
            return
        v = dlg.values()
        layer = next((l for l in vectors if l.name == v["layer"]), None)
        if layer is not None and v["field"] and v["field"] not in layer.fields:
            return self.owner.error(f"{layer.name} katmanında “{v['field']}” alanı yok.")
        self.layout_["series"] = {**v, "margin": max(0, v["margin"])} if layer is not None else None
        self.changed()
        self.refresh_items()
        return None

    def export(self):
        path, chosen = QFileDialog.getSaveFileName(self, "Çıktıyı kaydet", f"{self.layout_['name']}.pdf",
                                                   "PDF (*.pdf);;PNG (*.png)")
        if not path:
            return
        if Path(path).suffix.lower() not in (".pdf", ".png"):
            path += ".png" if "png" in chosen else ".pdf"
        self.write(path)

    def write(self, path, dpi=200):
        dlg = QProgressDialog("Sayfalar yazılıyor…", "", 0, 0, self)
        dlg.setCancelButton(None)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(400)

        def step(n, total):
            dlg.setMaximum(total)
            dlg.setValue(n)
            QApplication.processEvents()
        o = self.owner
        try:
            errors = lay.export(copy.deepcopy(self.layout_), path, [l.snapshot() for l in o.layers], o.crs, o.project_name(),
                                o.canvas.extent(), dpi, step, o.sources(True))
        except (PaftaError, OSError) as exc:
            o.error(str(exc))
            return False
        finally:
            dlg.close()
            dlg.deleteLater()
        self.info.setText(f"Kaydedildi: {path}")
        if errors:
            o.error("Bazı katmanlar çizilemedi:\n" + "\n".join(errors))
        return True

    def keyPressEvent(self, e):
        step = {Qt.Key_Left: (-1, 0), Qt.Key_Right: (1, 0), Qt.Key_Up: (0, -1), Qt.Key_Down: (0, 1)}.get(e.key())
        if step and self.selected():
            for i in self.selected():
                i.moveBy(step[0] * PX, step[1] * PX)
        else:
            super().keyPressEvent(e)
