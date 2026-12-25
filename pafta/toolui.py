"""Araç kutusu, araç formu, toplu çalıştırma, işlem geçmişi ve Python penceresi."""
import ctypes
import contextlib
import threading
from pathlib import Path

from PySide6.QtCore import QObject, QRunnable, Qt, QThread, QThreadPool, Signal
from PySide6.QtGui import QFont, QKeySequence, QShortcut, QTextCursor
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QMenu, QPlainTextEdit, QPushButton, QSplitter, QTreeWidget, QTreeWidgetItem,
                               QVBoxLayout, QWidget)

from . import core, nettools, script, tools
from .widgets import FormDialog

VECTOR_FILTER = core.EXPORT_FILTER
CLOUD_FILTER = "Sıkıştırılmış nokta bulutu (*.laz);;Nokta bulutu (*.las)"
DATA_FILTER = "Veri (*.las *.laz *.shp *.gpkg *.geojson *.json *.kml *.gml *.dxf *.csv *.xlsx *.gpx *.tif *.tiff *.img *.asc *.vrt);;Tüm dosyalar (*)"


class ToolForm(FormDialog):
    """Bir aracın parametre formu. Katman değişince alan listeleri ve hücre boyutu yenilenir."""

    def __init__(self, parent, tool, layers, current=None, folder=None, preset=None, skip=None):
        self.tool, self.skip, self.topic = tool, skip, f"arac-{tool.id}"
        preset = dict(preset or {})
        fields, note, used = [], tool.note, []
        rasters = [l for l in layers if tools.fits(l, "raster")]
        for key, label, kind, arg in tool.params:
            if key == skip:
                continue
            if kind in tools.LAYERS:
                pool = sorted((l for l in layers if tools.fits(l, kind)), key=lambda l: (l in used, label.startswith("Sınıflı") and not l.raster_classes, l is not current))
                if not pool and not arg:
                    raise core.PaftaError(f"“{tool.title}” için haritada bir {tools.WHAT[kind]} katmanı olmalı.")
                if pool and not arg:
                    if pool[0] in used and kind != "raster":
                        raise core.PaftaError(f"“{tool.title}” için haritada en az iki uygun katman olmalı.")
                    used.append(pool[0])
                fields.append((key, label, "choice", ([(arg, None)] if arg else []) + [(l.name, l) for l in pool]))
            elif kind == "rasters":
                if len(rasters) < 2:
                    raise core.PaftaError(f"“{tool.title}” için haritada en az iki raster katmanı olmalı.")
                picked = preset.pop(key, None)
                pool = [*(picked or []), *(l for l in rasters if l not in (picked or []))]
                fields.append((key, label, "checks", [(l.name, l, l in picked if picked else True) for l in pool]))
                used.append(pool[0])
            elif kind.startswith("fields"):
                fields.append((key, label, "checks", []))
            elif kind.startswith(("field", "number_field")):
                fields.append((key, label, "choice", []))
            elif kind in ("cell", "cell_m"):
                fields.append((key, label, "number", 1.0))
            elif kind == "file":
                fields.append((key, label, "save", ("", CLOUD_FILTER if arg == ".laz" else arg if arg and "(*" in arg else VECTOR_FILTER)))
            elif kind == "open":
                fields.append((key, label, "open", ("", arg)))
            elif kind == "formula":
                if not rasters:
                    raise core.PaftaError(f"“{tool.title}” için haritada bir raster katmanı olmalı.")
                note = (f"Kullanılabilir rasterler: {', '.join(f'[{l.name}]' for l in rasters)}\n"
                        "İkinci bant için [ad@2] yaz. İşlevler: if(koşul, a, b), isnull(a), nvl(a, b), abs, sqrt, min, max, "
                        "ln, sin. Örnek: if([ad] > 100, 1, 0)")
                fields.append((key, label, "lines", f"[{rasters[0].name}] * 1"))
            else:
                fields.append((key, label, kind, arg))
        if tool.suffix and not skip:
            first = next((l for l in ([current] if current in rasters else []) + rasters), None)
            wants = any(p[2] in ("raster", "rasters", "formula") for p in tool.params)
            where = Path(first.raster).parent if first and wants else Path(folder or Path.home())
            source = next((l for l in used), None)
            stem = f"{source.name}_{tool.suffix}" if source else tool.suffix
            fields.append(("cikti", "Çıktı dosyası", "save", (tools.free_path(where, stem), "GeoTIFF (*.tif)")))
        if tool.layer_params():
            note = f"{note} Seçim varsa yalnızca seçili nesneler kullanılır.".strip() if any(
                p[2] != "raster" for p in tool.layer_params()) else note
        super().__init__(parent, tool.title, fields, note)
        self._links()
        self._preset(preset)

    def _links(self):
        self.linked = {}
        for key, _, kind, arg in self.tool.params:
            if key == self.skip or not kind.startswith(("field", "number_field", "cell")):
                continue
            parent = self.tool.parent(kind)
            self.linked.setdefault(parent, []).append((key, kind, arg))
        for parent in self.linked:
            if parent in self.widgets:
                self.widgets[parent].currentIndexChanged.connect(lambda _=0, p=parent: self.refill(p))
                self.refill(parent)

    def refill(self, parent, layer=None):
        layer = layer or self.widgets[parent].currentData()
        for key, kind, arg in self.linked[parent]:
            w = self.widgets[key]
            if kind in ("cell", "cell_m"):
                w.setValue(tools.suggested_cell(layer, kind == "cell_m"))
                continue
            if kind.startswith("fields"):
                w.fill([(f, f, False) for f in (tools.field_names(layer, kind) if layer else [])])
                continue
            w.clear()
            if arg:
                w.addItem(arg, None)
            for f in tools.field_names(layer, kind) if layer else []:
                w.addItem(f, f)
            if parent == "net" and layer:       # hız, tek yön ve yol adı alanları tanınıyorsa hazır gelir
                w.setCurrentIndex(max(0, w.findData(nettools.guess(key, tools.field_names(layer, kind)))))

    def _preset(self, preset):
        order = sorted(preset, key=lambda k: (self.tool.param(k) or ("", "", ""))[2] not in tools.LAYERS)
        for key in order:
            w, v = self.widgets.get(key), preset[key]
            if w is None:
                continue
            if hasattr(w, "chosen"):
                picked = [x.strip() for x in v.split(",")] if isinstance(v, str) else list(v or [])
                w.fill([(str(d), d, d in picked) for d in sorted(w.data_, key=lambda d: picked.index(d) if d in picked else len(picked))])
            elif hasattr(w, "findData"):
                at = next((i for i in range(w.count()) if w.itemData(i) is v or (not isinstance(v, core.Layer) and w.itemData(i) == v)), -1)
                if at >= 0:
                    w.setCurrentIndex(at)
            elif hasattr(w, "setPlainText"):
                w.setPlainText(str(v))
            elif hasattr(w, "setChecked"):
                w.setChecked(bool(v))
            elif hasattr(w, "setValue"):
                w.setValue(float(v))
            elif hasattr(w, "setText"):
                w.setText(str(v))
            elif hasattr(w, "browse"):
                w.edit.setText(str(v))


class Toolbox(QWidget):
    """Aranabilir araç ağacı."""

    chosen = Signal(str)
    batched = Signal(str)

    def __init__(self):
        super().__init__()
        self.search = QLineEdit(placeholderText="Araç ara: eğim, tampon…", clearButtonEnabled=True)
        self.tree = QTreeWidget(headerHidden=True)
        box = QVBoxLayout(self)
        box.setContentsMargins(4, 4, 4, 4)
        box.addWidget(self.search)
        box.addWidget(self.tree)
        self.search.textChanged.connect(self.fill)
        self.search.returnPressed.connect(self._first)
        self.tree.itemActivated.connect(lambda i, _: i.data(0, Qt.UserRole) and self.chosen.emit(i.data(0, Qt.UserRole)))
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._menu)
        self.fill()

    def fill(self):
        words = core.fold(self.search.text()).split()
        self.tree.clear()
        groups = {}
        for t in tools.ALL.values():
            if not all(w in core.fold(f"{t.title} {t.group} {t.note}") for w in words):
                continue
            if t.group not in groups:
                groups[t.group] = QTreeWidgetItem(self.tree, [t.group])
            item = QTreeWidgetItem(groups[t.group], [t.title])
            item.setData(0, Qt.UserRole, t.id)
            item.setToolTip(0, f"{t.note}\nPython: pafta.calistir(\"{t.id}\", …)".strip())
        if words:
            self.tree.expandAll()

    def _first(self):
        if self.tree.topLevelItemCount():
            self.chosen.emit(self.tree.topLevelItem(0).child(0).data(0, Qt.UserRole))

    def _menu(self, pos):
        item = self.tree.itemAt(pos)
        key = item.data(0, Qt.UserRole) if item else None
        if key:
            m = QMenu(self)
            m.addAction("Aç…", lambda: self.chosen.emit(key))
            m.addAction("Toplu çalıştır…", lambda: self.batched.emit(key)).setEnabled(bool(tools.get(key).layer_params()))
            m.exec(self.tree.viewport().mapToGlobal(pos))


class BatchDialog(QDialog):
    """Aracı birçok katman ya da dosya için çalıştırma ayarları."""

    def __init__(self, parent, tool, layers, current, folder):
        super().__init__(parent)
        self.setWindowTitle(f"Toplu çalıştır: {tool.title}")
        self.setMinimumWidth(480)
        self.tool, self.key, _, self.kind = tool, *tool.layer_params()[0][:3]
        self.list = QListWidget()
        for l in layers:
            if tools.fits(l, self.kind):
                self._add(l.name, l)
        pick = QPushButton("Dosya ekle…", clicked=self._files)
        self.form = ToolForm(self, tool, layers, current, folder, skip=self.key)
        self.form.setWindowFlags(Qt.Widget)
        self.form.findChild(QDialogButtonBox).hide()
        if self.key in self.form.linked:
            self.list.itemChanged.connect(self._first_layer)
            self._first_layer()
        self.folder = QLineEdit(str(folder or Path.home()))
        row = QHBoxLayout()
        row.addWidget(QLabel("Çıktı klasörü"))
        row.addWidget(self.folder)
        row.addWidget(QPushButton("Gözat…", clicked=self._folder))
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Çalıştır")
        buttons.button(QDialogButtonBox.Cancel).setText("Vazgeç")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        box = QVBoxLayout(self)
        box.addWidget(QLabel(f"“{tool.param(self.key)[1]}” için kullanılacaklar"))
        box.addWidget(self.list)
        box.addWidget(pick, 0, Qt.AlignLeft)
        box.addWidget(self.form)
        if tool.suffix:
            box.addLayout(row)
        box.addWidget(buttons)

    def _add(self, text, data):
        item = QListWidgetItem(text)
        item.setData(Qt.UserRole, data)
        item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
        item.setCheckState(Qt.Checked)
        self.list.addItem(item)

    def _files(self):
        for path in QFileDialog.getOpenFileNames(self, "Dosya ekle", "", DATA_FILTER)[0]:
            self._add(path, path)

    def _folder(self):
        path = QFileDialog.getExistingDirectory(self, "Çıktı klasörü", self.folder.text())
        if path:
            self.folder.setText(path)

    def _first_layer(self, *_):
        layer = next((i for i in self.items() if isinstance(i, core.Layer)), None)
        keep = {k: (w.chosen() if hasattr(w := self.form.widgets[k], "chosen") else w.currentData()) for k, kind, _ in self.form.linked[self.key] if not kind.startswith("cell")}
        self.form.refill(self.key, layer)
        self.form._preset(keep)

    def items(self):
        rows = (self.list.item(i) for i in range(self.list.count()))
        return [r.data(Qt.UserRole) for r in rows if r.checkState() == Qt.Checked]


def _named(v):
    if isinstance(v, list):
        return ", ".join(map(_named, v))
    return v["layer"] if isinstance(v, dict) else v


class History(QWidget):
    """Çalıştırılan araçların kaydı. Projeyle birlikte saklanır."""

    repeat = Signal(dict)
    to_model = Signal(list)

    def __init__(self):
        super().__init__()
        self.entries = []
        self.list = QListWidget(selectionMode=QListWidget.ExtendedSelection)
        self.list.itemActivated.connect(lambda i: self.repeat.emit(i.data(Qt.UserRole)))
        self.list.setToolTip("Aynı ayarlarla yeniden açmak için çift tıkla")
        model = QPushButton("Seçilenlerden model oluştur", clicked=lambda: self.to_model.emit(self.chosen()))
        clear = QPushButton("Temizle", clicked=lambda: self.load([]))
        row = QHBoxLayout()
        row.addWidget(model)
        row.addWidget(clear)
        box = QVBoxLayout(self)
        box.setContentsMargins(4, 4, 4, 4)
        box.addWidget(self.list)
        box.addLayout(row)

    def chosen(self):
        """Seçili başarılı işlemler; seçim yoksa tümü. Eskiden yeniye."""
        picked = [self.list.item(i).data(Qt.UserRole) for i in range(self.list.count()) if self.list.item(i).isSelected()]
        picked = picked or [self.list.item(i).data(Qt.UserRole) for i in range(self.list.count())]
        return [e for e in reversed(picked) if not e.get("error") and e["tool"] in tools.ALL]

    def add(self, entry):
        self.entries.append(entry)
        del self.entries[:-300]
        self._row(entry)

    def _row(self, e):
        title = tools.ALL[e["tool"]].title if e["tool"] in tools.ALL else e["tool"]
        state = "hata" if e.get("error") else f"{e.get('seconds', 0):.1f} sn"
        item = QListWidgetItem(f"{e['time']}  {title}  ({state})")
        values = "\n".join(f"{k}: {_named(v)}" for k, v in e["values"].items())
        item.setToolTip(f"{values}\n{e.get('error') or 'Sonuç: ' + ', '.join(e.get('outputs', []))}")
        item.setData(Qt.UserRole, e)
        self.list.insertItem(0, item)

    def load(self, entries):
        self.entries = [e for e in entries if isinstance(e, dict) and {"tool", "values", "time"} <= set(e)]
        self.list.clear()
        for e in self.entries:
            self._row(e)


class _ScriptSignals(QObject):
    text = Signal(str)
    done = Signal(object)
    call = Signal(object)


class _Run(QRunnable):
    def __init__(self, code, space, signals, source):
        super().__init__()
        self.code, self.space, self.signals, self.source, self.thread_id = code, space, signals, source, None
        self.setAutoDelete(False)

    def write(self, text):
        self.signals.text.emit(text)

    def flush(self):
        pass

    def run(self):
        self.thread_id = threading.get_ident()
        error = None
        try:
            with contextlib.redirect_stdout(self), contextlib.redirect_stderr(self):
                exec(self.code, self.space)
        except KeyboardInterrupt:
            error = "Durduruldu."
        except SystemExit:
            pass
        except BaseException as exc:
            error = script.explain(exc, "<pencere>", self.source)
        self.thread_id = None
        self.signals.done.emit(error)


class PythonPanel(QWidget):
    """Kod penceresi. Kod arka planda çalışır; katman ekleme ana iş parçacığında yapılır."""

    busy = Signal(bool)

    def __init__(self, layers, add, folder):
        super().__init__()
        self.signals = _ScriptSignals()
        self.signals.text.connect(self.show_text)
        self.signals.done.connect(self._done)
        self.signals.call.connect(lambda box: box(), Qt.QueuedConnection)
        self._raw_add, self._folder, self.job = add, folder, None
        self.api = script.Api(layers, self._add, folder(), self._say)
        self.space = {"__name__": "__main__", "pafta": self.api}
        mono = QFont("Consolas" if __import__("sys").platform == "win32" else "DejaVu Sans Mono", 9)
        self.output, self.input = QPlainTextEdit(readOnly=True), QPlainTextEdit()
        self.output.setMaximumBlockCount(5000)
        for w in (self.output, self.input):
            w.setFont(mono)
        self.input.setPlaceholderText("Kod yaz, Ctrl+Enter ile çalıştır. Yardım: pafta.yardim()")
        self.input.setTabStopDistance(self.input.fontMetrics().horizontalAdvance(" ") * 4)
        QShortcut(QKeySequence("Ctrl+Return"), self.input, self.run, context=Qt.WidgetShortcut)
        self.start = QPushButton("Çalıştır", clicked=lambda: self.run())
        self.stop = QPushButton("Durdur", clicked=self.interrupt, enabled=False)
        row = QHBoxLayout()
        for w in (self.start, self.stop, QPushButton("Betik aç…", clicked=self.open), QPushButton("Betiği kaydet…", clicked=self.save),
                  QPushButton("Yardım", clicked=lambda: self.show_text(script.HELP + "\n"))):
            row.addWidget(w)
        row.addStretch()
        split = QSplitter(Qt.Vertical)
        split.addWidget(self.output)
        split.addWidget(self.input)
        box = QVBoxLayout(self)
        box.setContentsMargins(4, 4, 4, 4)
        box.addWidget(split)
        box.addLayout(row)

    def _say(self, text=""):
        self.signals.text.emit(f"{text}\n")

    def _add(self, layers):
        if QThread.currentThread() is self.thread():
            return self._raw_add(layers)
        ready, problem = threading.Event(), []

        def box():
            try:
                self._raw_add(layers)
            except Exception as exc:
                problem.append(exc)
            ready.set()
        self.signals.call.emit(box)
        while not ready.wait(0.05):  # Durdur düğmesi beklerken de işlesin
            pass
        if problem:
            raise problem[0]
        return None

    def show_text(self, text):
        self.output.moveCursor(QTextCursor.End)
        self.output.insertPlainText(text)
        self.output.moveCursor(QTextCursor.End)

    def run(self, text=None):
        text = self.input.toPlainText() if text is None else text
        if self.job or not text.strip():
            return
        self.show_text("".join(f">>> {line}\n" if n == 0 else f"... {line}\n" for n, line in enumerate(text.strip("\n").split("\n"))))
        try:
            try:
                code = compile(f"__sonuc = ({text.strip()}\n)\nif __sonuc is not None: print(__sonuc)", "<pencere>", "exec")
            except SyntaxError:
                code = compile(text, "<pencere>", "exec")
        except SyntaxError as exc:
            return self.show_text(script.explain(exc, "<pencere>") + "\n")
        self.api.klasor = str(self._folder())
        self.job = _Run(code, self.space, self.signals, text)
        self.start.setEnabled(False)
        self.stop.setEnabled(True)
        self.busy.emit(True)
        QThreadPool.globalInstance().start(self.job)

    def _done(self, error):
        self.job = None
        if error:
            self.show_text(error + "\n")
        self.start.setEnabled(True)
        self.stop.setEnabled(False)
        self.busy.emit(False)

    def interrupt(self):
        """Python satırları arasında durdurur; o an süren tek bir hesap bitince etkili olur."""
        ident = self.job.thread_id if self.job else None
        if ident:
            ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(ident), ctypes.py_object(KeyboardInterrupt))

    def open(self):
        path, _ = QFileDialog.getOpenFileName(self, "Betik aç", "", "Python (*.py)")
        if path:
            try:
                self.input.setPlainText(Path(path).read_text(encoding="utf-8-sig"))
            except (OSError, UnicodeDecodeError) as exc:
                self.show_text(f"Betik okunamadı: {exc}\n")

    def save(self):
        path, _ = QFileDialog.getSaveFileName(self, "Betiği kaydet", "betik.py", "Python (*.py)")
        if path:
            try:
                Path(path).write_text(self.input.toPlainText(), encoding="utf-8")
            except OSError as exc:
                self.show_text(f"Betik kaydedilemedi: {exc}\n")


class PluginDialog(QDialog):
    """Eklenti dosyalarını listeler. Yalnızca işaretlenenler çalışır; dosya değişirse yeniden onay gerekir."""

    def __init__(self, parent, folder, approved, state):
        super().__init__(parent)
        self.setWindowTitle("Eklentiler")
        self.resize(520, 380)
        self.folder, self.approved, self.state = Path(folder), approved, state
        self.list = QListWidget()
        note = QLabel("Eklentiler bilgisayarında Python kodu çalıştırır ve dosyalarına erişebilir. "
                      "Yalnızca güvendiğin eklentileri işaretle.", wordWrap=True)
        row = QHBoxLayout()
        row.addWidget(QPushButton("Dosyadan ekle…", clicked=self._install))
        row.addWidget(QPushButton("Örnek eklenti oluştur", clicked=self._example))
        row.addStretch()
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Uygula")
        buttons.button(QDialogButtonBox.Cancel).setText("Vazgeç")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        box = QVBoxLayout(self)
        box.addWidget(note)
        box.addWidget(self.list)
        box.addWidget(QLabel(f"Klasör: {self.folder}", wordWrap=True))
        box.addLayout(row)
        box.addWidget(buttons)
        self.fill()

    def fill(self):
        checked = self.checked() if self.list.count() else None
        self.list.clear()
        for path in sorted(self.folder.glob("*.py")):
            ok = self.approved.get(path.name) == script.fingerprint(path)
            changed = path.name in self.approved and not ok
            text = path.name + (f"  ({self.state[path.name]})" if path.name in self.state else "") + (
                "  (dosya değişmiş, yeniden onayla)" if changed else "")
            item = QListWidgetItem(text)
            item.setData(Qt.UserRole, path.name)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if (ok if checked is None else path.name in checked) else Qt.Unchecked)
            self.list.addItem(item)

    def checked(self):
        rows = (self.list.item(i) for i in range(self.list.count()))
        return {r.data(Qt.UserRole) for r in rows if r.checkState() == Qt.Checked}

    def _put(self, name, data):
        self.folder.mkdir(parents=True, exist_ok=True)
        target = self.folder / name
        if target.exists():
            n = 2
            while (self.folder / f"{target.stem}_{n}.py").exists():
                n += 1
            target = self.folder / f"{target.stem}_{n}.py"
        target.write_bytes(data)
        self.fill()

    def _install(self):
        path, _ = QFileDialog.getOpenFileName(self, "Eklenti seç", "", "Python (*.py)")
        if path:
            self._put(Path(path).name, Path(path).read_bytes())

    def _example(self):
        self._put("ornek.py", script.EXAMPLE.encode("utf-8"))
