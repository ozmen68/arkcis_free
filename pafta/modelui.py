"""Model kurucu: girdiler ve araçlar kutularla, bağlantılar oklarla gösterilir."""
import copy
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (QDialog, QFileDialog, QGraphicsItem, QGraphicsObject, QGraphicsPathItem, QGraphicsScene,
                               QGraphicsView, QInputDialog, QLabel, QMainWindow, QMenu, QMessageBox, QVBoxLayout, QWidget)

from . import model as md
from . import tools
from .core import PaftaError
from .widgets import FormDialog

W, H, PORT = 190, 52, 6
INPUT_KINDS = [("Vektör katman", "vector"), ("Nokta katmanı", "points"), ("Çizgi katmanı", "roads"), ("Alan katmanı", "polygons"), ("Tablo", "table"), ("Nokta bulutu", "cloud"),
               ("Raster", "raster"), ("Sayı", "number"), ("Metin", "text")]
REPEATS = [("Tekrarlama yok", None), ("Alanın her değeri için (ör. her il)", "by"), ("Her nesne için", "row"), ("Klasördeki her dosya için", "folder"),
           ("Listedeki her değer için (5; 10; 20 ya da 0 - 100 : 10)", "list")]


def repeats(kind):
    """Bu türdeki girdide kullanılabilen tekrarlar."""
    fit = {"list"} if kind in md.VALUE_KINDS else {"folder"} if kind in ("raster", "cloud") else {"by", "row", "folder"}
    return [(t, k) for t, k in REPEATS if k is None or k in fit]


def repeat_of(node):
    each = node.get("each")
    return None if not each else "list" if each.get("list") else "folder" if each.get("folder") else "by" if each.get("by") else "row"


class Node(QGraphicsObject):
    """Bir girdi ya da araç kutusu. Sağdaki noktadan sürükleyerek bağlanır."""

    def __init__(self, view, data):
        super().__init__()
        self.view, self.data_ = view, data
        self.step = "tool" in data
        self.bad = ""
        self.setFlags(QGraphicsItem.ItemIsMovable | QGraphicsItem.ItemIsSelectable | QGraphicsItem.ItemSendsGeometryChanges)
        self.setPos(data.get("x", 0), data.get("y", 0))
        self.setZValue(1)

    def boundingRect(self):
        return QRectF(-PORT - 2, -2, W + 2 * PORT + 4, H + 10)

    def shape(self):
        path = QPainterPath()
        path.addRect(self.boundingRect())
        return path

    def out(self):
        return self.pos() + QPointF(W, H / 2)

    def into(self):
        return self.pos() + QPointF(0, H / 2)

    def paint(self, p, _option, _widget=None):
        p.setRenderHint(QPainter.Antialiasing)
        fill = "#ffffff" if self.step else "#e2eef3"
        edge = "#c62828" if self.bad else "#14566b" if self.isSelected() else "#9fb0bd"
        p.setBrush(QColor(fill))
        if self.data_["id"] in self.view.looped:      # üst üste kartlar: her turda yeniden çalışır
            p.setPen(QPen(QColor("#9fb0bd"), 1))
            p.drawRoundedRect(QRectF(6, 6, W, H), 6 if self.step else H / 2, 6 if self.step else H / 2)
        p.setPen(QPen(QColor(edge), 2 if self.isSelected() or self.bad else 1.2))
        p.drawRoundedRect(QRectF(0, 0, W, H), 6 if self.step else H / 2, 6 if self.step else H / 2)
        inside = QRectF(12, 6, W - 24, H - 12)
        p.setPen(QColor("#1c2430"))
        f = QFont(self.view.font())
        f.setBold(True)
        p.setFont(f)
        fm = p.fontMetrics()
        p.drawText(inside, Qt.AlignLeft | Qt.AlignTop, fm.elidedText(self.data_["label"], Qt.ElideRight, int(inside.width())))
        p.setFont(self.view.font())
        p.setPen(QColor("#5b6675"))
        if self.step:
            tool = tools.ALL.get(self.data_["tool"])
            sub = tool.title if tool else f"Araç yok: {self.data_['tool']}"
            sub = f"Koşullu: {sub}" if self.data_.get("when") else f"Turlar bitince: {sub}" if self.data_.get("after") else sub
            sub = f"{sub} (haritaya eklenir)" if self.data_.get("keep") else sub
        else:
            sub = next(t for t, k in INPUT_KINDS if k == self.data_["kind"])
            value = self.data_["value"]
            sub = f"{sub}: {f'{value:g}' if isinstance(value, float) else value}" if self.data_["kind"] in md.VALUE_KINDS else f"Girdi: {sub.lower()}"
            how = repeat_of(self.data_)
            sub = {"by": f"Her “{(self.data_.get('each') or {}).get('by')}” için", "row": "Her nesne için", "folder": "Klasördeki her dosya", "list": f"Her değer: {self.data_['value']}"}.get(how, sub)
        p.drawText(inside, Qt.AlignLeft | Qt.AlignBottom, p.fontMetrics().elidedText(sub, Qt.ElideRight, int(inside.width())))
        p.setPen(QPen(QColor("#14566b"), 1.2))
        p.setBrush(QColor("#ffffff"))
        p.drawEllipse(QPointF(W, H / 2), PORT, PORT)

    def itemChange(self, change, value):
        if change == QGraphicsItem.ItemPositionHasChanged:
            self.data_["x"], self.data_["y"] = self.x(), self.y()
            self.view.draw_links()
        return super().itemChange(change, value)

    def mouseDoubleClickEvent(self, e):
        self.view.edit.emit(self.data_["id"])
        e.accept()


class View(QGraphicsView):
    edit = Signal(str)
    link = Signal(str, str)

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHint(QPainter.Antialiasing)
        self.setBackgroundBrush(QBrush(QColor("#f4f6f8")))
        self.setDragMode(QGraphicsView.RubberBandDrag)
        self.setViewportUpdateMode(QGraphicsView.FullViewportUpdate)
        self.boxes, self.lines, self.model, self.drag, self.looped = {}, [], None, None, set()

    def show_model(self, model, bad=()):
        self.model = model
        self.lines = []
        try:
            self.looped = {k for k, on in md.loops(model)[0].items() if on}
        except PaftaError:      # yarım kalmış bağlantı ya da yüklü olmayan araç
            self.looped = {i["id"] for i in model["inputs"] if i.get("each")}
        self.scene().clear()
        self.boxes = {}
        for n in [*model["inputs"], *model["steps"]]:
            self.boxes[n["id"]] = box = Node(self, n)
            self.scene().addItem(box)
        self.mark(bad)
        self.draw_links()
        self.scene().setSceneRect(self.scene().itemsBoundingRect().adjusted(-200, -200, 400, 400))

    def mark(self, bad):
        notes = {}
        for key, text in bad:
            notes.setdefault(key, []).append(text)
        for key, box in self.boxes.items():
            box.bad = "\n".join(notes.get(key, []))
            box.setToolTip(box.bad)
            box.update()

    def draw_links(self):
        for line in self.lines:
            self.scene().removeItem(line)
        self.lines = []
        if len(self.boxes) < len(self.model["inputs"]) + len(self.model["steps"]):
            return
        for s in self.model["steps"]:
            if s["tool"] not in tools.ALL:
                continue
            for ref in md.refs(self.model, s):
                if ref in self.boxes:
                    self._arrow(self.boxes[ref].out(), self.boxes[s["id"]].into())

    def _arrow(self, a, b, color="#5b7a88"):
        path = QPainterPath(a)
        bend = max(40, abs(b.x() - a.x()) / 2)
        path.cubicTo(a + QPointF(bend, 0), b - QPointF(bend, 0), b)
        item = QGraphicsPathItem(path)
        item.setPen(QPen(QColor(color), 1.6))
        head = QGraphicsPathItem(item)
        tip = QPainterPath()
        tip.addPolygon(QPolygonF([b, b + QPointF(-9, -5), b + QPointF(-9, 5), b]))
        head.setPath(tip)
        head.setBrush(QColor(color))
        head.setPen(Qt.NoPen)
        self.scene().addItem(item)
        self.lines.append(item)
        return item

    def _box_at(self, pos):
        point = self.mapToScene(pos)
        return next((b for b in self.boxes.values() if b.sceneBoundingRect().contains(point)), None)

    def mousePressEvent(self, e):
        box = self._box_at(e.position().toPoint())
        point = self.mapToScene(e.position().toPoint())
        if e.button() == Qt.LeftButton and box and (point - box.out()).manhattanLength() < 3 * PORT:
            self.drag = [box, None]
            return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self.drag:
            if self.drag[1]:
                self.scene().removeItem(self.drag[1])
                self.lines.remove(self.drag[1])
            self.drag[1] = self._arrow(self.drag[0].out(), self.mapToScene(e.position().toPoint()), "#14566b")
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if self.drag:
            (start, line), self.drag = self.drag, None
            if line:
                self.scene().removeItem(line)
                self.lines.remove(line)
            end = self._box_at(e.position().toPoint())
            if end and end is not start and end.step:
                self.link.emit(start.data_["id"], end.data_["id"])
            return
        super().mouseReleaseEvent(e)

    def wheelEvent(self, e):
        k = 1.15 if e.angleDelta().y() > 0 else 1 / 1.15
        if 0.2 < self.transform().m11() * k < 4:
            self.scale(k, k)


def arrange(model):
    """Kutuları bağımlılık sırasına göre sütunlara dizer."""
    level = {i["id"]: 0 for i in model["inputs"]}
    try:
        for s in md.order(model):
            level[s["id"]] = 1 + max((level[r] for r in md.refs(model, s)), default=0)
    except PaftaError:
        for n, s in enumerate(model["steps"], 1):
            level.setdefault(s["id"], n)
    rows = {}
    for node in [*model["inputs"], *model["steps"]]:
        col = level[node["id"]]
        node["x"], node["y"] = float(col * (W + 70)), float(rows.get(col, 0) * (H + 34))
        rows[col] = rows.get(col, 0) + 1


class StepForm(FormDialog):
    """Model adımının parametreleri. Katmanlar düğümlerden seçilir, değerlere {girdi adı} yazılabilir."""

    def __init__(self, parent, model, step):
        self.tool = tool = tools.get(step["tool"])
        others = [n for n in md.nodes(model).values() if n["id"] != step["id"]]
        fields = [("_label", "Adımın adı", "text", step["label"])]
        self.refs = {}
        for key, label, kind, arg in tool.params:
            v = step["values"].get(key)
            if kind in tools.LAYERS:
                items = [("Seçilmedi" if not arg else arg, None)]
                for n in others:
                    outputs = 2 if n.get("tool") == "raster_cost" else 1
                    items += [(n["label"] + (" (yollar)" if o else ""), (n["id"], o)) for o in range(outputs)
                              if md._compatible(n, kind, o)]
                self.refs[key] = (v["from"], v.get("output", 0)) if isinstance(v, dict) else None
                fields.append((key, label, "choice", items))
            elif kind == "rasters":
                picked = [(x["from"], x.get("output", 0)) for x in v or []]
                pool = [(n["label"], (n["id"], 0)) for n in others if md._compatible(n, "raster")]
                pool.sort(key=lambda p: picked.index(p[1]) if p[1] in picked else len(picked))
                fields.append((key, label, "checks", [(t, d, d in picked) for t, d in pool]))
            elif kind == "choice":
                fields.append((key, label, "choice", arg))
            elif kind == "check":
                fields.append((key, label, "check", arg if v is None else bool(v)))
            else:
                text = v if v is not None else "" if arg is None else arg if not kind.startswith(("field", "number_field")) else ""
                fields.append((key, label, "lines" if kind in ("lines", "formula") else "text",
                               f"{text:g}" if isinstance(text, float) else str(text)))
        fields.append(("_keep", "Sonucu haritaya ekle", "check", bool(step.get("keep"))))
        names = [f"{{{i['label']}}}" for i in model["inputs"] if i["label"] in md._texts(model)]
        note = tool.note
        if any(p[2] == "formula" for p in tool.params):
            rasters = [f"[{n['label']}]" for n in others if md.produces(n) == "raster"]
            note = f"Kullanılabilir rasterler: {', '.join(rasters) or 'yok'}. Örnek: if([ad] > 100, 1, 0)"
        if names:
            note += f"\nDeğerlerde kullanılabilen girdiler: {', '.join(names)}"
        super().__init__(parent, tool.title, fields, note.strip(), "Tamam")
        for key, ref in self.refs.items():
            w = self.widgets[key]
            w.setCurrentIndex(next((i for i in range(w.count()) if w.itemData(i) == ref), 0))
        for key, _, kind, arg in tool.params:
            if kind == "choice" and step["values"].get(key) is not None:
                self.widgets[key].setCurrentIndex(max(0, self.widgets[key].findData(step["values"][key])))

    def store(self, model, step):
        v = self.values()
        old, label = step["label"], v.pop("_label").strip() or step["label"]
        step["keep"] = v.pop("_keep")
        values = {}
        for key, _, kind, _ in self.tool.params:
            x = v[key]
            if kind in tools.LAYERS:
                x = {"from": x[0], "output": x[1]} if x else None
            elif kind == "rasters":
                x = [{"from": a, "output": b} for a, b in x]
            elif kind in ("number", "cell", "cell_m") and "{" not in x:
                try:
                    x = tools.core.to_float(x) if x.strip() else None
                except ValueError:
                    raise PaftaError(f"“{self.tool.param(key)[1]}” sayı ya da {{girdi adı}} olmalı.") from None
            if x is not None:
                values[key] = x
        step["values"] = values
        rename(model, step, label, old)


MEASURES = [("Nesne sayısı", "count"), ("Alanın toplamı", "sum"), ("Ortalama (alan ya da raster)", "mean"), ("En küçük (alan ya da raster)", "min"), ("En büyük (alan ya da raster)", "max")]


class RuleForm(FormDialog):
    """Adımın koşulu ve turlar bitince çalışıp çalışmayacağı."""

    def __init__(self, parent, model, step):
        others = [n for n in md.nodes(model).values() if n["id"] != step["id"]]
        same = [n for n in others if md.produces(n) not in md.VALUE_KINDS and (md.produces(n) == "raster") == (md.produces(step) == "raster")]
        when = step.get("when") or {}
        fields = [("of", "Koşul neye bakacak?", "choice", [("Koşul yok, hep çalışsın", None), *((n["label"], n["id"]) for n in others)]),
                  ("measure", "Ölçü (katman ve rasterde)", "choice", MEASURES), ("field", "Alan adı (nesne sayısı ve raster dışında)", "text", when.get("field", "")),
                  ("op", "Karşılaştırma", "choice", [(o, o) for o in md.OPS]), ("value", "Değer ya da {girdi adı}", "text", when.get("value", "")),
                  ("otherwise", "Koşul sağlanmazsa", "choice", [("Bu adımı ve ona bağlı adımları atla", None), *((f"Yerine şunu kullan: {n['label']}", n["id"]) for n in same)])]
        self.loops = any(i.get("each") for i in model["inputs"])
        if self.loops:
            fields.append(("after", "Bütün turlar bitince bir kez çalışsın", "check", bool(step.get("after"))))
        super().__init__(parent, f"Koşul: {step['label']}", fields, "Örnek: Eğim, en büyük, >, 30. Raster için hücre hücre koşul gerekiyorsa raster hesaplayıcıda if(…) kullan.", "Tamam")
        for key, value in (("of", when.get("of")), ("measure", when.get("measure")), ("op", when.get("op")), ("otherwise", (step.get("otherwise") or {}).get("from"))):
            if value is not None:
                self.widgets[key].setCurrentIndex(max(0, self.widgets[key].findData(value)))

    def store(self, step):
        v = self.values()
        for key in ("when", "otherwise", "after"):
            step.pop(key, None)
        if v["of"]:
            step["when"] = {"of": v["of"], "output": 0, "measure": v["measure"], "field": v["field"].strip(), "op": v["op"], "value": v["value"].strip()}
            if v["otherwise"]:
                step["otherwise"] = {"from": v["otherwise"], "output": 0}
        if v.get("after"):
            step["after"] = True


def rename(model, node, label, old=None):
    """Adı değiştirir; adı kullanan {…} ve […] göndermelerini de günceller."""
    label = "".join(c for c in label if c not in "{}[]@").strip() or node["label"]
    old = old or node["label"]
    node["label"] = md.free_label(model, label, node["id"])
    if node["label"] == old:
        return
    for s in model["steps"]:
        if s.get("when"):
            s["when"]["value"] = str(s["when"]["value"]).replace(f"{{{old}}}", f"{{{node['label']}}}")
        for key, v in s["values"].items():
            if isinstance(v, str):
                v = v.replace(f"{{{old}}}", f"{{{node['label']}}}")
                param = tools.ALL[s["tool"]].param(key) if s["tool"] in tools.ALL else None
                if param and param[2] == "formula":
                    v = v.replace(f"[{old}]", f"[{node['label']}]").replace(f"[{old}@", f"[{node['label']}@")
                s["values"][key] = v


class ModelWindow(QMainWindow):
    """`host`: ana pencere (katmanlar, arka plan işleri, hata iletisi)."""

    def __init__(self, host, model=None):
        super().__init__(host)
        self.host, self.model, self.path = host, model or md.new(), None
        self.undo_stack, self.dirty = [], False
        self.resize(1000, 620)
        self.view = View()
        self.view.edit.connect(self.edit_node)
        self.view.link.connect(self.connect_nodes)
        self.hint = QLabel()
        body = QWidget()
        box = QVBoxLayout(body)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(self.view, 1)
        box.addWidget(self.hint)
        self.setCentralWidget(body)
        bar = self.addToolBar("Model")
        bar.setMovable(False)
        for text, fn, key in (("Girdi ekle", self.add_input, None), ("Araç ekle", self.add_tool, None), ("Düzenle", self.edit_node, "F2"), ("Koşul", self.edit_rule, "F3"),
                              ("Sil", self.delete, "Delete"), ("Geri al", self.undo, "Ctrl+Z"), ("Diz", self.tidy, None), (None,) * 3,
                              ("Çalıştır", self.run, "F5"), (None,) * 3, ("Aç", self.open, "Ctrl+O"), ("Kaydet", self.save, "Ctrl+S"),
                              ("Python'a aktar", self.export, None)):
            if text is None:
                bar.addSeparator()
                continue
            a = bar.addAction(text)
            a.triggered.connect(lambda *_, f=fn: f())
            if key:
                a.setShortcut(key)
        if not all("x" in n for n in md.nodes(self.model).values()):
            arrange(self.model)
        self.refresh()

    def _title(self):
        self.setWindowTitle(f"{'*' if self.dirty else ''}{self.model['name']} - Model kurucu")

    def remember(self):
        self.undo_stack.append(copy.deepcopy(self.model))
        del self.undo_stack[:-50]
        self.dirty = True

    def undo(self):
        if self.undo_stack:
            self.model = self.undo_stack.pop()
            self.refresh()

    def refresh(self):
        bad = md.problems(self.model)
        self.view.show_model(self.model, bad)
        texts = [t for _, t in bad]
        self.hint.setText("  " + (f"Eksik: {texts[0]}" + (f" (+{len(texts) - 1})" if len(texts) > 1 else "") if texts else
                                  "Model çalışmaya hazır. Bağlamak için bir kutunun sağındaki noktayı diğer kutuya sürükle."))
        self._title()

    def _place(self):
        c = self.view.mapToScene(self.view.viewport().rect().center())
        n = len(md.nodes(self.model))
        return {"x": float(c.x() - W / 2 + n % 5 * 22), "y": float(c.y() - H / 2 + n % 5 * 22)}

    def add_input(self):
        dlg = FormDialog(self, "Girdi ekle", [("label", "Ad", "text", "girdi"), ("kind", "Tür", "choice", INPUT_KINDS),
                                              ("value", "Varsayılan (sayı ya da metin)", "text", ""), ("repeat", "Model yeniden çalışsın", "choice", REPEATS),
                                              ("by", "Tekrar alanı (ör. il)", "text", "")],
                         "Tekrar seçersen bu girdiye bağlı adımlar her değer için yeniden çalışır; sonuçlar birleştirilir.", ok="Ekle")
        if dlg.exec() != QDialog.Accepted:
            return
        v = dlg.values()
        try:
            each = self._each(v["kind"], v["repeat"], v["by"])
            value = self._value(v["kind"], v["value"], each)
        except PaftaError as exc:
            return self.host.error(str(exc))
        self.remember()
        node = {"id": md.free_id(self.model, "girdi"), "label": "", "kind": v["kind"], "value": value, **({"each": each} if each else {}), **self._place()}
        self.model["inputs"].append(node)
        rename(self.model, node, v["label"].strip() or "girdi")
        self.refresh()

    @staticmethod
    def _each(kind, how, by):
        if how is None:
            return None
        if how not in {k for _, k in repeats(kind)}:
            raise PaftaError(f"Bu türde şu tekrarlar kullanılabilir: {'; '.join(t for t, k in repeats(kind) if k)}")
        if how == "by" and not by.strip():
            raise PaftaError("Tekrar alanının adını yaz.")
        return {"by": by.strip() if how == "by" else ""} if how in ("by", "row") else {how: True}

    @staticmethod
    def _value(kind, text, each=None):
        if kind in tools.LAYERS:
            return None
        if each and text.strip():
            md.listed(text, kind == "number")
        if kind == "text" or each:
            return text
        try:
            return tools.core.to_float(text) if text.strip() else 0.0
        except ValueError:
            raise PaftaError(f"Varsayılan sayı olmalı: {text}") from None

    def add_tool(self, key=None):
        if key is None:
            names = {f"{t.title}  ({t.group})": t.id for t in tools.ALL.values()}
            text, ok = QInputDialog.getItem(self, "Araç ekle", "Araç (yazarak arayabilirsin)", list(names), 0, True)
            key = names.get(text) or next((i for n, i in names.items() if tools.core.fold(text) in tools.core.fold(n)), None)
            if not ok or not text.strip():
                return
            if key is None:
                return self.host.error(f"“{text}” adlı araç yok.")
        self.remember()
        tool = tools.get(key)
        step = {"id": md.free_id(self.model, "adim"), "label": md.free_label(self.model, tool.title), "tool": key, "values": {},
                "keep": False, **self._place()}
        self.model["steps"].append(step)
        self.refresh()
        self.edit_node(step["id"])

    def selected(self):
        return [k for k, b in self.view.boxes.items() if b.isSelected()]

    def edit_node(self, key=None):
        key = key or next(iter(self.selected()), None)
        if key is None:
            return
        node = md.nodes(self.model)[key]
        if "tool" in node:
            if node["tool"] not in tools.ALL:
                return self.host.error(f"“{node['tool']}” aracı yüklü değil. Bir eklentiden geliyorsa önce onu etkinleştir.")
            dlg = StepForm(self, self.model, node)
            if dlg.exec() != QDialog.Accepted:
                return
            self.remember()
            try:
                dlg.store(self.model, node)
            except PaftaError as exc:
                self.undo()
                return self.host.error(str(exc))
        else:
            layer = node["kind"] in tools.LAYERS
            old = node["value"]
            fields = [("label", "Ad", "text", node["label"])] + ([] if layer else [("value", "Varsayılan", "text", f"{old:g}" if isinstance(old, float) else str(old or ""))])
            fields.append(("repeat", "Model yeniden çalışsın", "choice", repeats(node["kind"])))
            if any(k == "by" for _, k in repeats(node["kind"])):
                fields.append(("by", "Tekrar alanı (ör. il)", "text", (node.get("each") or {}).get("by", "")))
            dlg = FormDialog(self, "Girdi", fields, ok="Tamam")
            dlg.widgets["repeat"].setCurrentIndex(max(0, dlg.widgets["repeat"].findData(repeat_of(node))))
            if dlg.exec() != QDialog.Accepted:
                return
            v = dlg.values()
            try:
                each = self._each(node["kind"], v["repeat"], v.get("by", ""))
                value = self._value(node["kind"], v.get("value", ""), each)
            except PaftaError as exc:
                return self.host.error(str(exc))
            self.remember()
            node["value"] = value
            node.pop("each", None)
            if each:
                node["each"] = each
            rename(self.model, node, v["label"])
        self.refresh()

    def edit_rule(self):
        node = md.nodes(self.model).get(next(iter(self.selected()), None))
        if node is None or "tool" not in node:
            return self.host.error("Önce bir araç kutusu seç; koşul araçlara eklenir. Tekrar için girdiyi çift tıkla.")
        if node["tool"] not in tools.ALL:
            return self.host.error(f"“{node['tool']}” aracı yüklü değil.")
        dlg = RuleForm(self, self.model, node)
        if dlg.exec() != QDialog.Accepted:
            return None
        self.remember()
        dlg.store(node)
        return self._check_loop()

    def connect_nodes(self, start, end):
        known = md.nodes(self.model)
        node, step = known[start], known[end]
        if step["tool"] not in tools.ALL:
            return
        many = next((p[0] for p in tools.get(step["tool"]).params if p[2] == "rasters"), None)
        fit = [p for p in tools.get(step["tool"]).layer_params() if md._compatible(node, p[2])]
        if many and md._compatible(node, "raster"):
            self.remember()
            step["values"][many] = [*(step["values"].get(many) or []), {"from": start, "output": 0}]
            return self._check_loop()
        if not fit:
            return self.host.error(f"“{node['label']}”, “{step['label']}” adımına katman olarak bağlanamaz. "
                                   "Sayı ve metin girdilerini adımın ayarlarında {ad} biçiminde yaz.")
        free = [p for p in fit if not isinstance(step["values"].get(p[0]), dict)]
        if len(free or fit) > 1:
            menu = QMenu(self)
            for p in fit:
                menu.addAction(p[1]).setData(p[0])
            got = menu.exec(self.cursor().pos())
            if got is None:
                return
            key = got.data()
        else:
            key = (free or fit)[0][0]
        self.remember()
        step["values"][key] = {"from": start, "output": 0}
        return self._check_loop()

    def _check_loop(self):
        try:
            md.order(self.model)
        except PaftaError:
            self.undo()
            return self.host.error("Bu bağlantı kendine dönen bir zincir oluşturur.")
        self.refresh()

    def delete(self):
        gone = set(self.selected())
        if not gone:
            return
        self.remember()
        for part in ("inputs", "steps"):
            self.model[part] = [n for n in self.model[part] if n["id"] not in gone]
        for s in self.model["steps"]:
            s["values"] = {k: [x for x in v if x["from"] not in gone] if isinstance(v, list) else v
                           for k, v in s["values"].items() if not (isinstance(v, dict) and v["from"] in gone)}
            if (s.get("when") or {}).get("of") in gone:
                s.pop("when")
                s.pop("otherwise", None)
            if (s.get("otherwise") or {}).get("from") in gone:
                s.pop("otherwise")
        self.refresh()

    def tidy(self):
        self.remember()
        arrange(self.model)
        self.refresh()
        self.view.fitInView(self.view.scene().itemsBoundingRect().adjusted(-40, -40, 40, 40), Qt.KeepAspectRatio)
        if self.view.transform().m11() > 1:
            self.view.resetTransform()

    def run(self):
        bad = md.problems(self.model)
        if bad:
            self.view.mark(bad)
            return self.host.error("Model henüz çalışamaz:\n" + "\n".join(t for _, t in bad))
        return self.host.run_model(self.model, self)

    def ok_to_discard(self):
        if not self.dirty:
            return True
        got = QMessageBox.question(self, "Pafta", "Modeldeki değişiklikler kaydedilsin mi?",
                                   QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
        return self.save() if got == QMessageBox.Save else got == QMessageBox.Discard

    def open(self):
        if not self.ok_to_discard():
            return
        path, _ = QFileDialog.getOpenFileName(self, "Model aç", "", "Pafta modeli (*.paftamodel)")
        if path:
            try:
                self.model = md.load(path)
            except PaftaError as exc:
                return self.host.error(str(exc))
            self.path, self.undo_stack, self.dirty = path, [], False
            if not all("x" in n for n in md.nodes(self.model).values()):
                arrange(self.model)
            self.refresh()

    def save(self):
        path = self.path or QFileDialog.getSaveFileName(self, "Modeli kaydet", f"{self.model['name']}.paftamodel",
                                                        "Pafta modeli (*.paftamodel)")[0]
        if not path:
            return False
        path = path if path.lower().endswith(".paftamodel") else path + ".paftamodel"
        self.model["name"] = Path(path).stem
        try:
            md.save(self.model, path)
        except OSError as exc:
            self.host.error(f"Model kaydedilemedi.\n{exc}")
            return False
        self.path, self.dirty = path, False
        self._title()
        return True

    def export(self):
        try:
            text = md.to_python(self.model)
        except PaftaError as exc:
            return self.host.error(str(exc))
        self.host.show_python(text)

    def closeEvent(self, e):
        e.accept() if self.ok_to_discard() else e.ignore()
