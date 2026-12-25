"""Ana pencere."""
import copy
import json
import os
import sys
import threading
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import rasterio.warp
import shapely
from PySide6.QtCore import QCoreApplication, QObject, QRunnable, QSettings, QSize, QStandardPaths, Qt, QThreadPool, Signal
from PySide6.QtGui import QAction, QActionGroup, QColor, QFont, QIcon, QKeySequence, QPainter, QPixmap
from PySide6.QtWidgets import (QApplication, QComboBox, QDialog, QDockWidget, QFileDialog, QInputDialog, QLabel,
                               QListWidget, QListWidgetItem, QMainWindow, QMenu, QMessageBox, QProgressDialog,
                               QScrollArea, QTabBar, QTextBrowser, QToolBar, QVBoxLayout, QWidget)
from html import escape

from PySide6.QtWidgets import QLineEdit, QSizePolicy

from . import __version__, core, edit, gdb, imagery, online, osm, postgis, render, topology
from . import layout as lay
from . import model as mdl
from . import raster, script, tools
from .georefui import GeorefWindow
from .layoutui import LayoutWindow
from .modelui import ModelWindow
from . import catalog, climate, cogo, demedit, diagrams, flood, geocode, pdfmap, places, recovery, sketch, survey, tilepack
from . import deepui, droneui, engine, guideui, zoo, zooui
from .shareui import FlowPanel, Sharing
from .timeui import TimeBar, suggest
from .waterui import WaterBar
from .toolui import BatchDialog, History, PluginDialog, PythonPanel, Toolbox, ToolForm
from .routeui import RoutePanel
from .widgets import AttributeTable, DomainDialog, FormDialog, MapCanvas, StyleDialog, TopologyDialog

STYLE = """
QMainWindow, QDialog { background: #f4f6f8; }
QToolBar { background: #ffffff; border: 0; border-bottom: 1px solid #d5dbe2; spacing: 2px; padding: 4px; }
QToolButton { padding: 6px 10px; border-radius: 4px; color: #1c2430; }
QToolButton:hover { background: #e6edf3; }
QToolButton:checked { background: #14566b; color: #ffffff; }
QDockWidget::title { background: #e6edf3; padding: 6px 8px; }
QListWidget, QTableView, QTextBrowser { background: #ffffff; color: #1c2430; border: 1px solid #d5dbe2; }
QTableView { alternate-background-color: #f6f8fa; selection-background-color: #bfe9f2; selection-color: #1c2430; }
QListWidget::item { padding: 5px 2px; }
QListWidget::item:selected { background: #d3e6ec; color: #1c2430; }
"""


class _Signals(QObject):
    done = Signal(object, object)
    text = Signal(str)


class _Job(QRunnable):
    def __init__(self, fn):
        super().__init__()
        self.fn, self.signals = fn, _Signals()
        self.setAutoDelete(False)

    def run(self):
        try:
            result, error = self.fn(), None
        except core.PaftaError as exc:
            result, error = None, str(exc)
        except Exception as exc:
            result, error = None, f"Beklenmeyen hata: {type(exc).__name__}: {exc}"
        self.signals.done.emit(result, error)


class MapDoc:
    """Projedeki bir harita: katmanları, koordinat sistemi ve son görünümü."""

    def __init__(self, name, layers=None, crs=None, view=None):
        self.name, self.layers, self.crs, self.view = name, layers if layers is not None else [], crs, view


class MainWindow(QMainWindow):
    # katmanlar ve koordinat sistemi her zaman etkin haritanınkidir
    layers = property(lambda self: self.maps[self.map_index].layers,
                      lambda self, v: setattr(self.maps[self.map_index], "layers", v))
    crs = property(lambda self: self.maps[self.map_index].crs,
                   lambda self, v: setattr(self.maps[self.map_index], "crs", v))

    def __init__(self):
        super().__init__()
        self.maps, self.map_index = [MapDoc("Harita 1")], 0
        self.project_path, self.modified, self._job = None, False, None
        self.history = edit.History()
        self.layouts, self.layout_windows, self.model_windows = [], [], []
        self.settings = QSettings("Pafta", "Pafta")
        if "PAFTA_GPU" not in os.environ:
            engine.wanted = self.settings.value("ekran_karti", "1") != "0"
        self.plugin_folder, self.plugin_state = plugin_folder(), {}
        self.guide = None
        FormDialog.helper, FormDialog.beside = self._form_help, self.guide_visible
        self.marks, self.changes, self.autosave, self.recovered = [], 0, None, None      # yer imleri, değişiklik sayacı, otomatik kayıt
        self.target = None  # köşeleri düzenlenen (katman, satır)
        self.snap_on = True
        self.resize(1320, 820)
        self.setAcceptDrops(True)
        self.setStyleSheet(STYLE)
        self.canvas = MapCanvas()
        self.tabs = QTabBar(movable=False, expanding=False, drawBase=False)
        self.tabs.setToolTip("Haritalar. Ad değiştirmek için çift tıkla")
        self.tabs.currentChanged.connect(lambda i: i >= 0 and self.show_map(i))
        self.tabs.tabBarDoubleClicked.connect(lambda i: i >= 0 and self.rename_map())
        middle = QWidget()
        box = QVBoxLayout(middle)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        box.addWidget(self.tabs)
        box.addWidget(self.canvas, 1)
        self.time = TimeBar(self)
        self.time.hide()
        box.addWidget(self.time)
        self.water = WaterBar(self)
        self.water.hide()
        box.addWidget(self.water)
        self.takers = {}        # haritada çizim bekleyen araç pencereleri: kip -> işlev
        self.setCentralWidget(middle)
        self._docks()
        self._status()
        self._actions()
        self.canvas.picked.connect(self.select_box)
        self.canvas.identified.connect(self.identify)
        self.canvas.measured.connect(self.message.setText)
        self.canvas.failed.connect(lambda t: self.message.setText(f"Çizim hatası: {t}"))
        self.canvas.viewChanged.connect(self._show_scale)
        self.canvas.snapper = self._snap
        self.canvas.drawn.connect(self.finish_drawing)
        self.canvas.vertexPicked.connect(self.pick_vertices)
        self.canvas.vertexMoved.connect(lambda i, x, y: self._vertex(lambda g, q: edit.move_vertex(g, i, *q), (x, y)))
        self.canvas.vertexAdded.connect(lambda x, y: self._vertex(lambda g, q: edit.insert_vertex(g, *q), (x, y)))
        self.canvas.vertexDeleted.connect(lambda i: self._vertex(lambda g, q: edit.delete_vertex(g, i), (0, 0), False))
        self.canvas.dragged.connect(self.move_selection)
        self.sync()

    # --- kurulum
    def _docks(self):
        self.list = QListWidget()
        self.list.setDragDropMode(QListWidget.InternalMove)
        self.list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._layer_menu)
        self.list.currentRowChanged.connect(self._current_changed)
        self.list.itemChanged.connect(self._item_changed)
        self.list.itemDoubleClicked.connect(lambda _: self.edit_style())
        self.list.model().rowsMoved.connect(self._reordered)
        self.table = AttributeTable()
        self.table.selectionEdited.connect(self._selection_changed)
        self.table.edited.connect(self._touch_refresh)
        self.table.problem.connect(self.error)
        self.info = QTextBrowser()
        self.toolbox, self.log = Toolbox(), History()
        self.toolbox.chosen.connect(self.run_tool)
        self.toolbox.batched.connect(self.run_batch)
        self.log.repeat.connect(self.repeat_tool)
        self.log.to_model.connect(self.model_from_history)
        self.python = PythonPanel(lambda: self.layers, self.add_layers, self.folder)
        self.python.busy.connect(self._script_busy)
        self.share = Sharing(self)
        self.flow = FlowPanel(self)
        flow = QScrollArea(widgetResizable=True, frameShape=QScrollArea.NoFrame)
        flow.setWidget(self.flow)
        self.samples = deepui.SamplePanel(self)
        samples = QScrollArea(widgetResizable=True, frameShape=QScrollArea.NoFrame)
        samples.setWidget(self.samples)
        self.canvas.modeChanged.connect(self.samples.mode_changed)
        self.route = RoutePanel(self)
        scroll = QScrollArea(widgetResizable=True, frameShape=QScrollArea.NoFrame)      # yazı tipi büyükse panel haritayı itmez, kayar
        scroll.setWidget(self.route)
        self.smart = zooui.SmartDraw(self)
        self.route.pick.connect(lambda on: self.modes["route" if on else "pan"].trigger())
        self.canvas.stopAdded.connect(self.route.add_stop)
        self.canvas.modeChanged.connect(lambda mode: self.route.add.setChecked(mode == "route"))
        self.docks = {}
        for title, widget, area in (("Katmanlar", self.list, Qt.LeftDockWidgetArea),
                                    ("Öznitelik tablosu", self.table, Qt.BottomDockWidgetArea),
                                    ("Nesne bilgisi", self.info, Qt.RightDockWidgetArea),
                                    ("Araç kutusu", self.toolbox, Qt.RightDockWidgetArea),
                                    ("İşlem geçmişi", self.log, Qt.RightDockWidgetArea),
                                    ("Rota", scroll, Qt.RightDockWidgetArea),
                                    ("İş akışı", flow, Qt.RightDockWidgetArea),
                                    ("Örnek alanlar", samples, Qt.RightDockWidgetArea),
                                    ("Python", self.python, Qt.BottomDockWidgetArea)):
            dock = QDockWidget(title, self)
            dock.setObjectName(title)
            dock.setWidget(widget)
            self.addDockWidget(area, dock)
            self.docks[title] = dock
        self.tabifyDockWidget(self.docks["Araç kutusu"], self.docks["İşlem geçmişi"])
        for title in ("Öznitelik tablosu", "Nesne bilgisi", "Araç kutusu", "İşlem geçmişi", "Rota", "İş akışı", "Örnek alanlar", "Python"):
            self.docks[title].hide()
        self.resizeDocks([self.docks["Katmanlar"]], [260], Qt.Horizontal)

    def _status(self):
        self.message, self.coord = QLabel(), QLabel()
        self.scale = QComboBox(editable=True, minimumWidth=120)
        self.scale.addItems([f"1:{n:,}".replace(",", ".") for n in (500, 1000, 5000, 10000, 25000, 100000, 250000, 1000000)])
        self.scale.activated.connect(self._scale_entered)
        self.scale.lineEdit().returnPressed.connect(self._scale_entered)
        self.crs_label = QLabel()
        bar = self.statusBar()
        bar.addWidget(self.message, 1)
        for w in (self.coord, self.scale, self.crs_label):
            bar.addPermanentWidget(w)
        self.canvas.moved.connect(self._show_coord)

    def _actions(self):
        def act(menu, text, fn, key=None):
            a = QAction(text, self)
            a.triggered.connect(lambda *_: fn())
            if key:
                a.setShortcut(QKeySequence(key))
            menu.addAction(a)
            return a

        m = self.menuBar().addMenu("Dosya")
        new = act(m, "Yeni proje", self.new_project, "Ctrl+N")
        opn = act(m, "Proje aç…", self.open_project, "Ctrl+O")
        sav = act(m, "Projeyi kaydet", self.save_project, "Ctrl+S")
        act(m, "Projeyi farklı kaydet…", lambda: self.save_project(True), "Ctrl+Shift+S")
        m.addSeparator()
        add = act(m, "Veri aç…", self.choose_files, "Ctrl+D")
        gdb = act(m, "Dosya veritabanı (.gdb) aç…", self.choose_gdb, "Ctrl+G")
        m.addSeparator()
        base = act(m, "Altlık ekle: OpenStreetMap", lambda: self.add_layers([online.xyz(*online.OSM)]))
        act(m, "OpenStreetMap verisi indir…", self.download_osm)
        act(m, "XYZ karo katmanı…", self.add_xyz)
        act(m, "WMS katmanı…", self.add_wms)
        act(m, "WMTS katmanı…", self.add_wmts)
        act(m, "WFS katmanı…", self.add_wfs)
        m.addSeparator()
        out = act(m, "Hızlı harita çıktısı…", self.export_map, "Ctrl+P")
        act(m, "Karo paketi (internetsiz altlık) yap…", self.make_tiles)
        page = act(m, "Yeni sayfa düzeni…", self.new_layout, "Ctrl+L")
        self.layout_menu = m.addMenu("Sayfa düzenleri")
        self.layout_menu.aboutToShow.connect(self._fill_layouts)
        m.addSeparator()
        act(m, "Çıkış", self.close)

        m = self.menuBar().addMenu("Katman")
        act(m, "Katmana yakınlaş", self.zoom_layer)
        act(m, "Görünüm…", self.edit_style)
        tab = act(m, "Öznitelik tablosu", lambda: self.docks["Öznitelik tablosu"].setVisible(
            not self.docks["Öznitelik tablosu"].isVisible()), "F6")
        act(m, "Süzgeç…", self.edit_filter, "Ctrl+Shift+F")
        act(m, "Koordinat sistemini tanımla…", self.define_crs)
        act(m, "Dışa aktar…", self.export_layer)
        act(m, "Değişiklikleri kaynağa kaydet…", self.save_source)
        act(m, "Kaldır", self.remove_layer)

        m = self.menuBar().addMenu("PostGIS")
        act(m, "Bağlan ve tablo ekle…", self.add_postgis)
        act(m, "Katmanı PostGIS'e yükle…", self.upload_postgis)
        m.addSeparator()
        act(m, "Değişiklikleri veritabanına kaydet…", self.save_source)
        act(m, "Veritabanından yenile", self.refresh_postgis)
        act(m, "Sürümler…", self.edit_versions)

        m = self.menuBar().addMenu("Düzenle")
        undo = act(m, "Geri al", lambda: self._history("undo"), "Ctrl+Z")
        redo = act(m, "Yinele", lambda: self._history("redo"), "Ctrl+Y")
        m.addSeparator()
        fresh = act(m, "Yeni katman…", self.new_layer)
        merge = act(m, "Seçilenleri birleştir", self.merge_selection)
        delete = act(m, "Seçilenleri sil", self.delete_selection, "Ctrl+Delete")
        m.addSeparator()
        act(m, "Alan ekle…", self.add_field)
        act(m, "Alan sil…", self.delete_field)
        act(m, "Alan hesapla…", self.calculate_field)
        act(m, "Tablo birleştir…", self.join_table)
        m.addSeparator()
        act(m, "Topoloji denetimi…", self.check_topology)
        act(m, "Topoloji hatalarını düzelt", self.fix_topology)
        m.addSeparator()
        act(m, "Değer listeleri…", self.edit_domains)
        act(m, "Kurallara uymayanları seç", self.select_rule_problems)
        act(m, "İlişkiler…", self.edit_relationships)
        act(m, "İlişkili kayıtları seç", self.select_related)
        m.addSeparator()
        snap = QAction("Yakalama", self, checkable=True, checked=True)
        snap.setToolTip("Çizerken yakındaki köşe ve kenarlara tutun")
        snap.toggled.connect(lambda on: setattr(self, "snap_on", on))
        m.addAction(snap)

        m = self.menuBar().addMenu("Seçim")
        act(m, "Özniteliğe göre seç…", self.select_attribute, "Ctrl+F")
        act(m, "Konuma göre seç…", self.select_location)
        act(m, "Seçimi ters çevir", lambda: self._set_selection(lambda l: ~l.selected))
        act(m, "Seçime yakınlaş", self.zoom_selection)
        act(m, "Seçimi temizle", self.clear_selection, "Ctrl+Shift+A")

        m = self.menuBar().addMenu("Analiz")
        for group in ("Vektör analizi", "Veri"):
            for t in [t for t in tools.ALL.values() if t.group == group]:
                act(m, t.title + "…", lambda k=t.id: self.run_tool(k))
            m.addSeparator()
        for title in ("Araç kutusu", "İşlem geçmişi"):
            act(m, title, lambda t=title: (self.docks[t].show(), self.docks[t].raise_()), "Ctrl+T" if title == "Araç kutusu" else None)
        act(m, "Yeni model…", self.new_model, "Ctrl+M")
        act(m, "Model aç…", lambda: self.new_model().open())
        act(m, "Python penceresi", self.show_python, "Ctrl+Alt+P")
        act(m, "Eklentiler…", self.edit_plugins)

        m = self.menuBar().addMenu("Raster")
        groups = {}
        for family in ("Raster", "Görüntü", "Ağ ve konum", "3B", "İstatistik", "Arazi ve afet", "Ölçme ve imar", "Sektör"):
            if family != "Raster":
                m = self.menuBar().addMenu(family)
            if family == "Görüntü":
                act(m, "Uydu görüntüsü bul…", self.open_satellite, "Ctrl+Shift+U")
                act(m, "Drone fotoğraflarını işle…", lambda: droneui.open_dialog(self))
                act(m, "Coğrafi referansla…", self.georeference)
                act(m, "Hazır model kütüphanesi…", lambda: zooui.open_library(self))
                act(m, "Ekran kartıyla hızlandırma…", lambda: deepui.CardDialog(self).exec())
                act(m, "Örnek alanlar", self.show_samples)
                act(m, "Derin öğrenme modeli eğit…", lambda: deepui.open_train(self, self.samples.layer()))
                act(m, "Eğitim örneklerini dışa aktar…", lambda: deepui.open_export(self, self.samples.layer()))
            if family == "Ağ ve konum":
                act(m, "Haritada rota çiz", lambda: self.modes["route"].trigger(), "Ctrl+R")
            if family == "3B":
                act(m, "3B sahne", self.open_scene, "Ctrl+3")
                a = m.addAction("Haritada kesit çiz")
                a.setCheckable(True)
                a.triggered.connect(lambda _: (self.canvas.set_mode("profile"), self.message.setText(
                    "Kesit hattını tıklayarak çiz, çift tıklayarak bitir. Esc vazgeçer")))
                self.modes_extra = {"profile": a}
                act(m, "Çizgi katmanının kesiti", self.profile_of_layer)
            if family == "İstatistik":
                act(m, "Yeni grafik…", self.open_chart, "Ctrl+Shift+G")
                act(m, "Zaman çubuğu", self.time.toggle, "Ctrl+Shift+T")
            if family == "Arazi ve afet":
                act(m, "Su düzeyi çubuğu", self.water.toggle, "Ctrl+Shift+L")
                act(m, "Yükseklik modelini elle düzelt…", self.edit_dem)
                act(m, "Nokta bulutunu elle düzenle…", self.edit_cloud)
            for t in [t for t in tools.ALL.values() if t.group.startswith(family + ": ")]:
                if t.group not in groups:
                    groups[t.group] = m.addMenu(t.group.removeprefix(family + ": "))
                act(groups[t.group], t.title + "…", lambda k=t.id: self.run_tool(k))

        m = self.menuBar().addMenu("Saha")
        act(m, "Telefonla veri topla…", self.open_field)
        act(m, "Konumlu fotoğraf ekle…", self.add_photos)
        act(m, "Fotoğraf klasörü ekle…", lambda: self.add_photos(True))
        act(m, "Fotoğraf penceresi", self.open_photos, "Ctrl+Shift+O")

        m = self.menuBar().addMenu("Harita")
        act(m, "Yeni harita…", self.new_map)
        act(m, "Haritayı yeniden adlandır…", self.rename_map)
        act(m, "Haritayı sil", self.delete_map)
        m.addSeparator()
        act(m, "Harita koordinat sistemi…", self.choose_map_crs)
        act(m, "Kaydırmalı karşılaştırma…", self.compare, "Ctrl+Shift+Y")
        full = act(m, "Tümünü göster", self.zoom_all, "Ctrl+0")
        act(m, "Yer ara", lambda: (self.search.setFocus(), self.search.selectAll()), "Ctrl+K")
        self.mark_menu = m.addMenu("Yer imleri")
        self.mark_menu.aboutToShow.connect(self._fill_marks)
        act(m, "Bu görünümü yer imlerine ekle…", self.add_mark, "Ctrl+B")
        m = self.menuBar().addMenu("Paylaş")
        s = self.share
        act(m, "Proje paketi oluştur…", s.pack)
        act(m, "Proje paketi aç…", s.unpack)
        act(m, "Web haritası oluştur…", s.web)
        act(m, "Ağda yayınla…", s.publish)
        m.addSeparator()
        act(m, "Dosyaları toplu dönüştür…", s.batch)
        act(m, "Alanları eşleyerek dönüştür…", s.remap)
        act(m, "Katmana veri ekle…", s.append)
        m.addSeparator()
        act(m, "Katman görünümünü kaydet…", s.save_look)
        act(m, "Görünüm dosyası uygula…", s.load_look)
        m.addSeparator()
        act(m, "Veri kalitesi…", s.check, "Ctrl+Shift+K")
        act(m, "İş akışı", self.show_flow, "Ctrl+Shift+W")
        m = self.menuBar().addMenu("Yardım")
        guide = act(m, "Kullanım kılavuzu", self.open_guide, "F1")
        act(m, "Klavye kısayolları", lambda: self.open_guide("Klavye kısayolları"))
        m.addSeparator()
        act(m, "Pafta hakkında", lambda: QMessageBox.about(self, "Pafta", (
            f"Pafta {__version__}\nBağımsız masaüstü CBS uygulaması.\n\n"
            "Açık kaynak bileşenler: Qt (PySide6), GDAL, PROJ, GEOS, GeoPandas.")))

        bar = self.addToolBar("Ana araçlar")
        bar.setObjectName("bar")
        bar.setMovable(False)
        for a, text in ((add, "Veri aç"), (gdb, ".gdb aç"), (base, "Altlık"), (sav, "Kaydet")):
            a.setIconText(text)
            bar.addAction(a)
        bar.addSeparator()
        group = QActionGroup(self)
        self.modes = {}
        for mode, text, tip in (("pan", "Kaydır", "Haritayı sürükle"), ("zoom", "Yakınlaş", "Tıkla ya da kutu çiz"),
                                ("select", "Seç", "Tıkla ya da kutu çiz. Shift ekler, Ctrl çıkarır"),
                                ("identify", "Bilgi", "Bir nesneye tıkla"),
                                ("measure", "Uzunluk", "Tıklayarak ölç, çift tıklayarak bitir"),
                                ("area", "Alan", "Tıklayarak ölç, çift tıklayarak bitir"),
                                ("route", "Rota", "Durakları sırayla haritada tıkla")):
            a = QAction(text, self, checkable=True)
            a.setToolTip(tip)
            a.triggered.connect(lambda _, x=mode, t=tip: (self.canvas.set_mode(x), self.message.setText(t)))
            group.addAction(a)
            bar.addAction(a)
            self.modes[mode] = a
        for mode, a in self.modes_extra.items():
            group.addAction(a)
            self.modes[mode] = a
        self.modes["route"].triggered.connect(lambda _: self.show_route())
        self.modes["pan"].setChecked(True)
        bar.addSeparator()
        for a, text in ((full, "Tümünü göster"), (tab, "Tablo"), (out, "Çıktı al"), (page, "Sayfa düzeni")):
            a.setIconText(text)
            bar.addAction(a)

        gap = QWidget()
        gap.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        bar.addWidget(gap)
        self.search = QLineEdit(placeholderText="Yer, koordinat ya da kayıt ara", clearButtonEnabled=True, minimumWidth=150, maximumWidth=280)
        self.search.setToolTip("Koordinat (39.92, 32.85), harita bağlantısı, katmanlardaki bir kayıt ya da yer adı yaz, Enter'a bas.\n"
                               "Koordinat ya da kayıt değilse yazdığın metin OpenStreetMap'in yer arama sunucusuna gönderilir.")
        self.search.returnPressed.connect(self.find_place)
        bar.addWidget(self.search)
        guide.setIconText("?")
        guide.setToolTip("Nasıl yapılır? Kullanım kılavuzu (F1)")
        bar.addAction(guide)

        self.addToolBarBreak()
        bar = self.addToolBar("Düzenleme")
        bar.setObjectName("edit")
        bar.setMovable(False)
        for a, text in ((undo, "Geri al"), (redo, "Yinele"), (fresh, "Yeni katman")):
            a.setIconText(text)
            bar.addAction(a)
        bar.addSeparator()
        for mode, text, tip in (
                ("draw", "Çiz", "Tıklayarak çiz. Çift tık ya da Enter bitirir, Backspace son noktayı siler, Esc vazgeçer"),
                ("vertex", "Köşe düzenle", "Bir nesneye tıkla, köşeyi sürükle. Kenara çift tık köşe ekler, Delete siler"),
                ("move", "Taşı", "Seçili nesneleri sürükle"),
                ("split", "Böl", "Nesneyi boydan boya geçen bir çizgi çiz, çift tıklayarak bitir")):
            a = QAction(text, self, checkable=True)
            a.setToolTip(tip)
            a.triggered.connect(lambda _, x=mode, t=tip: self.start_edit(x, t))
            group.addAction(a)
            bar.addAction(a)
            self.modes[mode] = a
        a = QAction("Akıllı çiz", self, checkable=True)
        a.setToolTip("Görüntüde bir nesneye tıkla, sınırı kendiliğinden çizilsin")
        a.triggered.connect(lambda _: self.smart.start())
        group.addAction(a)
        bar.addAction(a)
        self.modes["outline"] = a
        bar.addSeparator()
        for a, text in ((merge, "Birleştir"), (delete, "Sil"), (snap, "Yakalama")):
            a.setIconText(text)
            bar.addAction(a)
        self.command = QLineEdit(placeholderText="Koordinat ya da kenar<semt")
        self.command.setMaximumWidth(210)
        self.command.setToolTip("Çizerken köşeyi sayıyla gir ve Enter'a bas.\n" + cogo.HELP)
        self.command.returnPressed.connect(self.draw_command)
        bar.addWidget(self.command)

    # --- kılavuz
    def open_guide(self, title=None):
        """Kılavuzu açar; başlık verilirse o konuyu gösterir."""
        if self.guide is None or self.guide.guide is not guideui.book():
            if self.guide is not None:
                self.guide.close()
            self.guide = guideui.GuideWindow(None, self.run_command, self.press_button)
            self.guide.setStyleSheet(STYLE)
        self.guide.show()
        self.guide.raise_()
        self.guide.activateWindow()
        if title:
            self.guide.show_page(self.guide.guide.by_title[title].id)
        else:
            self.guide.box.setFocus()

    def _form_help(self, form):
        """Açık formun sayfası. Form Pafta'yı kilitlediği için kılavuz formun üstünde ayrıca açılır."""
        if self.guide_visible():
            win = self.guide
        else:
            win = guideui.GuideWindow(form)
            win.setAttribute(Qt.WA_DeleteOnClose)
        win.show_page(form.topic) if form.topic in win.guide.pages else win.ask(form.windowTitle())
        win.show()
        win.raise_()

    def guide_visible(self):
        return self.guide is not None and self.guide.isVisible()

    def commands(self):
        """Menüdeki komutlar: {"Dosya > Veri aç": QAction}."""
        out = {}

        def walk(menu, path):
            for a in menu.actions():
                name = a.text().replace("&&", "&").rstrip("…")
                if a.menu():
                    walk(a.menu(), [*path, name])
                elif name:
                    out[" > ".join([*path, name])] = a
        for a in self.menuBar().actions():
            walk(a.menu(), [a.text()])
        return out

    def run_command(self, what, tool=False):
        """Kılavuzdaki bağlantı: menü komutunu ya da aracı açar."""
        self.raise_()
        self.activateWindow()
        if tool:
            return self.run_tool(what)
        self.commands()[what].trigger()

    def press_button(self, name):
        self.raise_()
        self.activateWindow()
        next(a for bar in self.findChildren(QToolBar) for a in bar.actions() if a.iconText() == name).trigger()

    # --- düzenleme
    def draw_command(self):
        """Çizilen şekle yazılan koordinat, kenar ya da açıdan köşe ekler."""
        layer = self.current()
        if self.canvas.mode not in ("draw", "split") or layer is None or layer.kind != "vector":
            return self.error("Önce düzenlenecek katmanı seçip Çiz düğmesine bas.")

        def work():
            survey._metric(layer.gdf, layer.name)
            pts = [tuple(p) for p in edit.to_layer(self.canvas.points(), self.crs, layer.crs)] if self.canvas.points() else []
            pts, end = cogo.command(self.command.text(), pts)
            one = self.canvas.mode == "draw" and self.canvas.draw_kind == "Point"
            return [tuple(p) for p in edit.to_layer(pts, layer.crs, self.crs)] if pts else [], end or one
        ok, result = self._try(work)
        if ok:
            self.command.clear()
            self.canvas.set_points(*result)
        return None

    def _number_sketch(self, layers):
        """Her krokinin katmanları ayrı ad alır; önceki krokilerin sayfalarında yenisi görünmez."""
        used, n = {l.name for l in self.all_layers()}, 1
        while any(l.name.replace("Kroki:", f"Kroki {n}:" if n > 1 else "Kroki:") in used for l in layers):
            n += 1
        for l in layers:
            l.name = l.name.replace("Kroki:", f"Kroki {n}:" if n > 1 else "Kroki:")
        for page in self.layouts:
            if any(i["kind"] == "table" and i["layer"].startswith("Kroki") for i in page["items"]):
                for i in page["items"]:
                    if i["kind"] == "map":
                        i["hidden"] = [*i["hidden"], *(l.name for l in layers)]

    def sketch_page(self, v, layers):
        """Kroki aracının katmanlarından sayfa düzeni açar."""
        hidden = [l.name for l in self.layers if l.kind == "vector" and l not in layers and l.name.startswith("Kroki")]
        page = sketch.sheet(layers, v["layer"], v["name"], v["kind"], v["place"], v["title"].strip(), self.maps[self.map_index].name, hidden)
        names = {l["name"] for l in self.layouts}
        base, n = page["name"], 2
        while page["name"] in names:
            page["name"], n = f"{base} {n}", n + 1
        self.layouts.append(page)
        self.touch()
        self.open_layout(page)

    def _snap(self, x, y, tol):
        return edit.snap(self.layers, self.crs, x, y, tol) if self.snap_on else None

    def _try(self, fn, *args):
        """Düzenlemeyi çalıştırır; hata iletisini gösterir. Başarılıysa (True, sonuç) döner."""
        if self._job or self.python.job:
            self.error("Bir işlem sürüyor. Bitince düzenleyebilirsin.")
            return False, None
        try:
            return True, fn(*args)
        except core.PaftaError as exc:
            self.error(str(exc))
        except Exception as exc:
            self.error(f"Beklenmeyen hata: {type(exc).__name__}: {exc}")
        return False, None

    def _edited(self, text=""):
        self.touch()
        self.samples.refresh(False)
        self.time.refresh()
        self.water.refresh()
        self.table.set_layer(self.current())
        self._show_handles()
        self.canvas.refresh()
        if text:
            self.message.setText(text)

    def start_edit(self, mode, tip):
        layer = self.current()
        if layer is None or layer.kind != "vector":
            self.modes["pan"].setChecked(True)
            self.canvas.set_mode("pan")
            return self.error("Önce Katmanlar listesinden bir vektör katman seç ya da Yeni katman oluştur.")
        if mode == "draw":
            kind = {"Nokta": "Point", "Çizgi": "LineString", "Alan": "Polygon"}.get(layer.geometry_name())
            if kind is None:
                self.modes["pan"].setChecked(True)
                self.canvas.set_mode("pan")
                return self.error("Bu katmanda farklı türde nesneler var. Çizim için yeni bir katman oluştur.")
            self.canvas.draw_kind = kind
        self.target = None
        self.canvas.set_mode(mode)
        self._show_handles()
        self.message.setText(tip)
        return None

    # --- 3B
    def _tool_window(self, make):
        ok, win = self._try(make)
        if ok:
            self.model_windows = [w for w in self.model_windows if w.isVisible()] + [win]
            win.show()
        return win if ok else None

    def open_chart(self):
        from .chartui import ChartWindow
        layer = self.need()
        if layer is None or not len(layer.gdf):
            return self.error("Katmanda kayıt yok.") if layer is not None else None
        return self._tool_window(lambda: ChartWindow(self, layer))

    def open_satellite(self):
        from .catalogui import SatelliteWindow
        old = next((w for w in self.model_windows if isinstance(w, SatelliteWindow) and w.isVisible()), None)
        if old:
            old.fill_areas()
            return old.raise_()
        return self._tool_window(lambda: SatelliteWindow(self))

    def open_field(self):
        from .fieldui import FieldWindow
        old = next((w for w in self.model_windows if isinstance(w, FieldWindow) and w.isVisible()), None)
        return old.raise_() if old else self._tool_window(lambda: FieldWindow(self))

    def add_photos(self, folder=False):
        from . import photoui
        if folder:
            path = QFileDialog.getExistingDirectory(self, "Fotoğraf klasörü")
            return photoui.add(self, [path]) if path else None
        return photoui.add(self)

    def open_photos(self):
        from .photoui import PhotoWindow
        old = next((w for w in self.model_windows if isinstance(w, PhotoWindow) and w.isVisible()), None)
        if old:
            old.fill()
            old.follow()
            return old.raise_()
        return self._tool_window(lambda: PhotoWindow(self))

    def compare(self):
        """İki katman arasında sürüklenen perde; açıksa kapatır."""
        if self.canvas.swipe:
            self.canvas.set_swipe(None)
            return self.message.setText("Karşılaştırma kapandı")
        pool = [l for l in self.layers if l.kind != "table"]
        pool = [l for l in pool if l.raster] + [l for l in pool if not l.raster]
        if len(pool) < 2:
            return self.error("Karşılaştırmak için haritada en az iki katman olmalı.")
        dlg = FormDialog(self, "Kaydırmalı karşılaştırma", [("left", "Solda", "choice", [(l.name, l) for l in pool]), ("right", "Sağda", "choice", [(l.name, l) for l in pool])],
                         "Haritadaki perdeyi sürükleyerek iki katmanı karşılaştır. Kapatmak için aynı menüye yeniden bas.", "Karşılaştır")
        dlg.widgets["right"].setCurrentIndex(1)
        if dlg.exec() != QDialog.Accepted:
            return None
        v = dlg.values()
        if v["left"] is v["right"]:
            return self.error("İki farklı katman seç.")
        for l in v.values():
            l.visible = True
        self.sync()
        self.canvas.set_swipe((v["left"], v["right"]))
        return self.message.setText("Perdeyi sürükle. Kapatmak için Harita > Kaydırmalı karşılaştırma")

    def open_scene(self):
        """Haritanın görünümünü 3B pencerede açar; açık pencere varsa onu öne getirir."""
        from .sceneui import SceneWindow
        old = next((w for w in self.model_windows if isinstance(w, SceneWindow) and w.isVisible()), None)
        win = old or (self._tool_window(lambda: SceneWindow(self)) if self.crs is not None else self.error(
            "3B sahne için haritanın koordinat sistemi tanımlı olmalı."))
        if win:
            win.raise_()
            win.rebuild()
        return win

    def edit_dem(self):
        from .handui import DemEditor
        layer = self.current()
        layer = layer if layer is not None and tools.fits(layer, "raster") else next((l for l in self.layers if tools.fits(l, "raster")), None)
        if layer is None:
            return self.error("Önce düzeltilecek yükseklik rasterini aç.")
        return self._tool_window(lambda: DemEditor(self, layer))

    def edit_cloud(self):
        from .handui import CloudEditor
        layer = self.current()
        layer = layer if layer is not None and tools.fits(layer, "cloud") else next((l for l in self.layers if tools.fits(l, "cloud")), None)
        if layer is None:
            return self.error("Önce düzenlenecek nokta bulutunu (.las, .laz) aç.")
        return self._tool_window(lambda: CloudEditor(self, layer))

    def open_profile(self, lines):
        from .sceneui import ProfileWindow
        return self._tool_window(lambda: ProfileWindow(self, lines))

    def profile_of_layer(self):
        layer = self.current()
        if layer is None or layer.kind != "vector" or layer.geometry_name() != "Çizgi":
            return self.error("Önce soldaki listeden bir çizgi katmanı seç. Seçili nesneler varsa yalnızca onların kesiti alınır.")
        return self.open_profile(layer)

    def finish_drawing(self, mode, points):
        if mode == "profile":
            if len(points) > 1:
                self.open_profile(core.Layer("Kesit hattı", gpd.GeoDataFrame({"ad": ["Hat"]}, geometry=[shapely.LineString(points)], crs=self.crs)))
            return
        if mode in self.takers:
            return self.takers[mode](points)
        layer = self.need()
        if layer is None:
            return

        def work():
            pts = edit.to_layer(points, self.crs, layer.crs)
            if mode == "split":
                n, total = edit.split_features(layer, edit.make_geometry("LineString", pts))
                return f"{n} nesne {total} parçaya bölündü"
            edit.add_features(layer, [edit.make_geometry(self.canvas.draw_kind, pts)], values=self.samples.values(layer))
            if self.samples.values(layer):
                return f"{self.samples.name()} örneği eklendi"
            return "Nesne eklendi. Özniteliklerini tablodan doldurabilirsin"
        ok, text = self._try(work)
        if ok:
            self._edited(text)

    def pick_vertices(self, x, y, tol):
        layer = self.current()
        if layer is None or layer.kind != "vector":
            return
        arr, tree, _ = layer.geoms(self.crs)
        hits = tree.query(shapely.box(x - tol, y - tol, x + tol, y + tol), predicate="intersects")
        self.target = (layer, int(max(hits))) if len(hits) else None
        layer.selected[:] = False
        if self.target:
            layer.selected[self.target[1]] = True
        self.table.sync()
        self._show_handles()
        self.canvas.refresh()

    def _show_handles(self):
        self.canvas.ghost = None
        layer = self.current()
        if self.canvas.mode == "move" and layer is not None and layer.kind == "vector" and layer.selected.any():
            b = layer.geoms(self.crs)[2][layer.selected]
            if not np.isnan(b).all():
                self.canvas.ghost = (*np.nanmin(b[:, :2], axis=0), *np.nanmax(b[:, 2:], axis=0))
        if self.canvas.mode != "vertex" or not self.target:
            return self.canvas.set_handles(None)
        layer, row = self.target
        if layer is not self.current() or row >= len(layer.gdf) or layer.geoms(self.crs)[0][row] is None:
            self.target = None
            return self.canvas.set_handles(None)
        geom = layer.geoms(self.crs)[0][row]
        links = {}
        for start, n, closed in edit.chains(geom):
            for j in range(n):
                if closed:
                    links[start + j] = (start + (j - 1) % (n - 1), start + (j + 1) % (n - 1))
                else:
                    links[start + j] = tuple(start + q for q in (j - 1, j + 1) if 0 <= q < n)
        return self.canvas.set_handles(shapely.get_coordinates(geom), links)

    def _vertex(self, fn, xy, convert=True):
        if not self.target:
            return
        layer, row = self.target

        def work():
            q = edit.to_layer([xy], self.crs, layer.crs)[0] if convert else xy
            geom = fn(layer.gdf.geometry.iat[row], q)
            edit.set_geometries(layer, [row], [geom])
            return geom
        ok, geom = self._try(work)
        if ok:
            self._edited("Köşe düzenlendi" if geom.is_valid else "Uyarı: nesne artık kendini kesiyor. Geri al ile düzeltebilirsin")
        else:
            self._show_handles()

    def move_selection(self, start, end):
        layer = self.need()
        if layer and self._try(edit.move_selected, layer, start, end, self.crs)[0]:
            self._edited("Seçili nesneler taşındı")

    def merge_selection(self):
        layer = self.need()
        if layer:
            ok, n = self._try(edit.merge_selected, layer)
            if ok:
                self._edited(f"{n} nesne birleştirildi; ilk nesnenin öznitelikleri korundu")

    def delete_selection(self):
        layer = self.need()
        if layer:
            ok, n = self._try(edit.delete_selected, layer)
            if ok:
                self._edited(f"{n} kayıt silindi. Geri al ile döndürebilirsin")

    def _history(self, which):
        layer = None if self._job else getattr(self.history, which)()
        if layer is None:
            return self.message.setText("Geri alınacak işlem yok" if which == "undo" else "Yinelenecek işlem yok")
        home = next((i for i, m in enumerate(self.maps) if layer in m.layers), None)
        if home is not None and home != self.map_index:  # değişiklik görünmeden geri alınmasın
            self.show_map(home)
        if layer in self.layers and layer is not self.current():
            self.list.setCurrentRow(self.layers.index(layer))
        return self._edited("Geri alındı" if which == "undo" else "Yinelendi")

    def new_layer(self):
        dlg = FormDialog(self, "Yeni katman", [
            ("name", "Ad", "text", "Yeni katman"),
            ("kind", "Tür", "choice", [("Alan", "Polygon"), ("Çizgi", "LineString"), ("Nokta", "Point")]),
            ("crs", "EPSG kodu", "text", (self.crs.to_epsg() if self.crs else None) or 5254),
            ("fields", "Alanlar", "text", "ad:metin")],
            "Alanları virgülle ayır. Türler: metin, tamsayı, ondalık, tarih. Örnek: ad:metin, kat:tamsayı", "Oluştur")
        if dlg.exec() != QDialog.Accepted:
            return
        v = dlg.values()

        def work():
            fields = []
            for part in filter(None, (p.strip() for p in v["fields"].split(","))):
                field, _, kind = part.partition(":")
                kind = kind.strip().lower() or "metin"
                if kind not in edit.FIELD_TYPES:
                    raise core.PaftaError(f"Bilinmeyen alan türü: {kind}")
                fields.append((field.strip(), kind))
            return edit.new_layer(v["name"].strip() or "Yeni katman", v["kind"], core.parse_crs(v["crs"]), fields)
        ok, layer = self._try(work)
        if ok:
            empty = all(l.extent(self.crs) is None for l in self.layers)
            self.add_layers([layer])
            if empty:  # başlangıç görünümü: sistemin kullanım alanının ortası
                area = layer.crs.area_of_use
                if area:
                    mid = edit.to_layer([((area.west + area.east) / 2, (area.south + area.north) / 2)],
                                        core.parse_crs(4326), self.crs)[0]
                    self.canvas.centre = tuple(mid)
                    self.canvas.set_scale(100000)
            self.modes["draw"].trigger()

    def add_field(self):
        layer = self.need()
        if layer is None:
            return
        dlg = FormDialog(self, "Alan ekle", [("name", "Ad", "text", ""),
                                             ("kind", "Tür", "choice", [(k, k) for k in edit.FIELD_TYPES])], ok="Ekle")
        if dlg.exec() == QDialog.Accepted:
            v = dlg.values()
            if self._try(edit.add_field, layer, v["name"], v["kind"])[0]:
                self._edited(f"{v['name']} alanı eklendi")

    def delete_field(self):
        layer = self.need()
        if layer is None or not layer.fields:
            return
        dlg = FormDialog(self, "Alan sil", [("name", "Alan", "choice", [(str(f), f) for f in layer.fields])], ok="Sil")
        if dlg.exec() == QDialog.Accepted and self._try(edit.delete_field, layer, dlg.values()["name"])[0]:
            self._edited("Alan silindi. Geri al ile döndürebilirsin")

    def calculate_field(self):
        layer = self.need()
        if layer is None or not layer.fields:
            return
        dlg = FormDialog(self, "Alan hesapla", [
            ("field", "Doldurulacak alan", "choice", [(str(f), f) for f in layer.fields]),
            ("text", "İfade", "text", "")],
            edit.HELP + "\nSeçim varsa yalnızca seçili satırlar değişir.", "Hesapla")
        if dlg.exec() == QDialog.Accepted:
            v = dlg.values()
            ok, n = self._try(edit.calculate, layer, v["field"], v["text"])
            if ok:
                self._edited(f"{n} kayıt hesaplandı")

    def join_table(self):
        layer = self.need()
        others = [(l.name, l) for l in self.layers if l.gdf is not None and l is not layer and l.fields]
        if layer is None:
            return
        if not others or not layer.fields:
            return self.error("Birleştirmek için ikinci bir tablo ya da katman aç.")
        dlg = FormDialog(self, "Tablo birleştir", [
            ("key", f"{layer.name} anahtarı", "choice", [(str(f), f) for f in layer.fields]),
            ("other", "Diğer tablo", "choice", others),
            ("okey", "Diğer tablonun anahtarı", "choice", [(str(f), f) for f in others[0][1].fields])],
            "Anahtarı eşleşen kayıtların alanları bu katmana eklenir.", "Birleştir")

        def refill():
            w = dlg.widgets["okey"]
            w.clear()
            for f in dlg.widgets["other"].currentData().fields:
                w.addItem(str(f), f)
        dlg.widgets["other"].currentIndexChanged.connect(refill)
        if dlg.exec() == QDialog.Accepted:
            v = dlg.values()
            ok, res = self._try(edit.join_table, layer, v["other"], v["key"], v["okey"])
            if ok:
                note = f". Yinelenen {res[1]} anahtarın ilk kaydı kullanıldı" if res[1] else ""
                self._edited(f"{res[0]} / {len(layer.gdf)} kayıt eşleşti{note}")

    def confirm(self, text):
        return QMessageBox.question(self, "Pafta", text) == QMessageBox.Yes

    def save_source(self):
        layer = self.need()
        if layer is None:
            return
        if layer.source is not None:
            return self.save_postgis(layer)
        if not self._try(edit.check_saveable, layer)[0]:
            return
        if not self.confirm(
                f"“{layer.name}” katmanındaki değişiklikler şu dosyaya yazılsın mı?\n{layer.path}\n\n"
                "Önce dosyanın tarihli bir yedeği alınır. " + (
                    "Yalnızca değişen kayıtlar yazılır; alt türler, ilişkiler ve diğer bilgiler korunur."
                    if layer.fids is not None else "Kayıt numaraları (FID) yeniden verilebilir.")):
            return
        self.run("Kaynağa kaydediliyor…", lambda: edit.save_to_source(layer, self.all_layers()), lambda backup: (
            self.sync(), self.message.setText(f"Kaydedildi. Yedek: {backup.name}")))

    # --- PostGIS
    def ask_server(self, server=None):
        """Bağlantı bilgilerini sorar. Parola yalnızca program açıkken bellekte tutulur."""
        saved = QSettings("Pafta", "Pafta")
        last = server or postgis.Server(saved.value("pg/host", "localhost"), int(saved.value("pg/port", 5432)),
                                        saved.value("pg/database", ""), saved.value("pg/user", ""),
                                        saved.value("pg/sslmode", "prefer"))
        modes = [("Varsa şifreli", "prefer"), ("Yalnızca şifreli", "require"),
                 ("Şifreli ve sertifika doğrulamalı", "verify-full"), ("Şifresiz", "disable")]
        dlg = FormDialog(self, "PostGIS bağlantısı", [
            ("host", "Sunucu", "text", last.host), ("port", "Kapı", "text", last.port),
            ("database", "Veritabanı", "text", last.database), ("user", "Kullanıcı", "text", last.user),
            ("password", "Parola", "password", ""),
            ("sslmode", "Bağlantı", "choice", sorted(modes, key=lambda x: x[1] != last.sslmode))],
            note="Parola kaydedilmez; program her açıldığında yeniden sorulur.", ok="Bağlan")
        if dlg.exec() != QDialog.Accepted:
            return None
        v = dlg.values()
        if not v["port"].strip().isdigit():
            self.error("Kapı bir sayı olmalı. PostgreSQL için genellikle 5432.")
            return None
        s = postgis.Server(v["host"].strip(), int(v["port"]), v["database"].strip(), v["user"].strip(), v["sslmode"])
        postgis.PASSWORDS[s] = v["password"]
        for k in ("host", "port", "database", "user", "sslmode"):
            saved.setValue(f"pg/{k}", getattr(s, k))
        return s

    def add_postgis(self):
        server = self.ask_server()
        if server is None:
            return

        def pick(result):
            tables, versions = result
            if not tables:
                return self.error("Bu veritabanında okuyabildiğin mekânsal tablo yok.")
            dlg = FormDialog(self, "PostGIS tablosu", [
                ("table", "Tablo", "choice", [(f"{s}.{t} ({k.title()})", (s, t, g)) for s, t, g, k in tables]),
                ("version", "Sürüm", "choice", [("Ana tablo", "")] + [(v[0], v[0]) for v in versions])], ok="Ekle")
            if dlg.exec() == QDialog.Accepted:
                v = dlg.values()
                self.run("Tablo okunuyor…", lambda: postgis.open_layer(server, *v["table"], version=v["version"]),
                         lambda layer: self.add_layers([layer]))
            return None
        self.run("Veritabanı sorgulanıyor…", lambda: (postgis.tables(server), postgis.versions(server)), pick)

    def save_postgis(self, layer, resolve=None):
        ok, todo = self._try(postgis.changes, layer)
        if not ok:
            return
        if not todo:
            layer.dirty = False
            self.message.setText("Kaydedilecek değişiklik yok")
            return
        where = f"“{layer.source.version}” sürümüne" if layer.source.version else "ana tabloya"
        if resolve is None and not self.confirm(f"{len(todo)} değişiklik {where} yazılsın mı?\n{layer.source.server}\n\n"
                                                "Veritabanına yazılan değişiklik diğer kullanıcılara hemen görünür."):
            return

        def work():
            try:
                return postgis.save(layer, resolve)
            except postgis.Conflict as exc:
                return exc

        def show(result):
            if isinstance(result, postgis.Conflict):
                choice = self.ask_conflict(str(result), bool(layer.source.version))
                if choice:
                    self.save_postgis(layer, choice)
                return
            self.history.drop(layer)
            self.sync(self.layers.index(layer))
            self.message.setText(f"{result[0]} değişiklik kaydedildi" + (f", {result[1]} kayıtta diğer kullanıcınınki korundu" if result[1] else ""))
        self.run("Veritabanına kaydediliyor…", work, show)

    def ask_conflict(self, text, only_info=False):
        """Çakışmada seçim: "mine", "theirs" ya da None."""
        if only_info:
            self.error(text + "\n\nHiçbir şey yazılmadı. Katmanı yenileyip değişikliğini yeniden yap.")
            return None
        box = QMessageBox(QMessageBox.Warning, "Pafta", text + "\n\nHiçbir şey yazılmadı. Bu kayıtlarda hangisi geçerli olsun?", parent=self)
        theirs = box.addButton("Diğer kullanıcınınki", QMessageBox.AcceptRole)
        mine = box.addButton("Benimki", QMessageBox.DestructiveRole)
        box.addButton("Vazgeç", QMessageBox.RejectRole)
        box.exec()
        return {theirs: "theirs", mine: "mine"}.get(box.clickedButton())

    def refresh_postgis(self):
        layer = self.need()
        if layer is None:
            return
        if layer.source is None:
            return self.error("Seçili katman PostGIS'ten açılmamış.")
        if layer.dirty and not self.confirm("Kaydedilmemiş değişikliklerin silinecek. Yine de yenilensin mi?"):
            return None
        self.run("Veritabanından okunuyor…", lambda: postgis.refresh(layer), lambda _r: (
            self.history.drop(layer), self.sync(self.layers.index(layer)), self.message.setText(f"{layer.name} yenilendi")))
        return None

    def upload_postgis(self):
        layer = self.need()
        if layer is None:
            return
        server = self.ask_server()
        if server is None:
            return
        dlg = FormDialog(self, "PostGIS'e yükle", [("schema", "Şema", "text", "public"), ("table", "Yeni tablo adı", "text", layer.name)], ok="Yükle")
        if dlg.exec() == QDialog.Accepted:
            v = dlg.values()
            self.run("Tablo yükleniyor…", lambda: postgis.upload(server, layer, v["schema"].strip(), v["table"]),
                     lambda new: self.add_layers([new]))

    def edit_versions(self):
        layer = self.current()
        server = layer.source.server if layer is not None and layer.source else self.ask_server()
        if server is not None:
            self.run("Sürümler okunuyor…", lambda: postgis.versions(server), lambda found: self._versions(server, found))

    def _versions(self, server, found):
        rows = "\n".join(f"• {n}: {c} bekleyen değişiklik ({who})" + (f". {d}" if d else "") for n, d, who, c in found)
        dlg = FormDialog(self, "Sürümler", [
            ("what", "İşlem", "choice", [("Yeni sürüm oluştur", ("new", ""))]
             + [(f"Ana tabloya aktar: {f[0]}", ("post", f[0])) for f in found]
             + [(f"Sil: {f[0]}", ("delete", f[0])) for f in found]),
            ("name", "Yeni sürümün adı", "text", ""), ("text", "Açıklama", "text", "")],
            note=(rows or "Henüz sürüm yok.") + "\n\nSürümdeki düzenlemeler aktarılana kadar ana tabloyu etkilemez.", ok="Uygula")
        if dlg.exec() != QDialog.Accepted:
            return
        v = dlg.values()
        what, name = v["what"]
        if what == "new":
            self.run("Sürüm oluşturuluyor…", lambda: postgis.create_version(server, v["name"], v["text"]),
                     lambda _r: self.message.setText(f"“{v['name'].strip()}” sürümü hazır. Tablo eklerken seçebilirsin"))
        elif what == "delete":
            count = next(f[3] for f in found if f[0] == name)
            if self.confirm(f"“{name}” sürümü ve içindeki {count} bekleyen değişiklik kalıcı olarak silinsin mi?"):
                self.run("Sürüm siliniyor…", lambda: postgis.delete_version(server, name),
                         lambda _r: self.message.setText(f"“{name}” sürümü silindi"))
        elif self.confirm(f"“{name}” sürümündeki değişiklikler ana tablolara aktarılsın mı? Diğer kullanıcılara hemen görünür."):
            self.post_version(server, name)

    def post_version(self, server, name, resolve=None):
        def work():
            try:
                return postgis.post_version(server, name, resolve)
            except postgis.Conflict as exc:
                return exc

        def show(result):
            if isinstance(result, postgis.Conflict):
                choice = self.ask_conflict(str(result))
                if choice:
                    self.post_version(server, name, choice)
                return
            self.message.setText(f"{result[0]} değişiklik ana tablolara aktarıldı. Açık katmanları yenile")
        self.run("Sürüm aktarılıyor…", work, show)

    # --- topoloji
    def check_topology(self):
        vectors = [l for l in self.layers if l.kind == "vector"]
        if not vectors:
            return self.error("Önce bir vektör katman aç.")
        dlg = TopologyDialog(self, vectors, self.current())
        if dlg.exec() != QDialog.Accepted:
            return None
        layer, other, rules = dlg.layer.currentData(), dlg.other.currentData(), dlg.rules()
        ok, tol = self._try(core.to_float, dlg.tol.text())
        if not ok or not self._try(lambda: rules or topology.check(layer, rules))[0]:
            return None

        def show(errors):
            if errors.empty:
                self.message.setText(f"{layer.name}: hata bulunmadı")
                QMessageBox.information(self, "Pafta", "Seçilen kurallarda hata bulunmadı.")
                return
            out = core.Layer(f"Topoloji hataları: {layer.name}", errors)
            out.color, out.width, out.size, out.checked_layer = "#d11f3a", 2.0, 9.0, layer
            out.checked_states = [state]
            self.add_layers([out])
            self.message.setText(f"{len(errors)} hata bulundu. Tabloda seçip yakınlaşabilir ya da düzeltebilirsin.")
        state = layer.gdf
        self.run("Topoloji denetleniyor…", lambda: topology.check(layer, rules, other, tol), show)
        return None

    def fix_topology(self):
        """Hata katmanındaki seçili (seçim yoksa tüm) hataları kaynağında düzeltir."""
        errors = self.current()
        layer = getattr(errors, "checked_layer", None)
        if layer is None or layer not in self.layers:
            return self.error("Katmanlar listesinden bir topoloji hata katmanı seç. Yoksa önce Topoloji denetimi yap.")
        if not any(layer.gdf is s for s in errors.checked_states):  # kayıt sıraları kaymış olabilir
            return self.error(f"“{layer.name}” denetimden sonra değişti. Önce yeniden denetle.")
        mask = errors.selected.copy() if errors.selected.any() else np.ones(len(errors.gdf), bool)
        mask &= (errors.gdf["durum"] == "açık").to_numpy()
        fixable = [topology.RULES[k][0] for k in topology.FIXABLE]
        mask &= errors.gdf["kural"].isin(fixable).to_numpy()
        if not mask.any():
            return self.error("Seçilenlerde kendiliğinden düzeltilebilecek açık hata yok. Bunları çizim araçlarıyla düzelt.")
        count = len(layer.gdf)
        ok, result = self._try(topology.fix, layer, errors.gdf[mask])
        if ok and result[0]:
            if len(layer.gdf) == count:
                errors.checked_states.append(layer.gdf)
            new = errors.gdf.copy()
            new.loc[mask, "durum"] = "düzeltildi" if not result[1] else "yeniden denetle"
            errors.edit(new, errors.selected)
            self._edited(f"{result[0]} hata düzeltildi, {result[1]} atlandı. Yeniden denetlemen önerilir")
        return None

    # --- veritabanı kuralları
    def _database(self):
        layer = self.need()
        if layer is None:
            return None
        if not layer.path or not gdb.supported(layer.path) or not Path(layer.path).exists():
            self.error("Bu işlem .gdb ya da GeoPackage içindeki bir katman ister.")
            return None
        return layer

    def _change_database(self, layer, change, text):
        self.run("Veritabanı güncelleniyor…", lambda: edit.change_database(layer.path, self.all_layers(), change),
                 lambda backup: (self.table.set_layer(self.current()),
                                 self.message.setText(f"{text}. Yedek: {backup.name}")))

    def edit_domains(self):
        layer = self._database()
        if layer is None:
            return
        ok, known = self._try(gdb.domains, layer.path)
        if ok:
            dlg = DomainDialog(self, layer, known)
            if dlg.exec() == QDialog.Accepted:
                self._change_database(layer, dlg.change(), "Değer listeleri güncellendi")

    def select_rule_problems(self):
        layer = self.need()
        if layer is None:
            return
        if not layer.rules:
            return self.error("Bu katmanda değer listesi ya da alt tür yok.")
        self._set_selection(lambda l: l.rule_problems())
        return None

    def edit_relationships(self):
        layer = self._database()
        if layer is None:
            return
        ok, found = self._try(gdb.relationships, layer.path)
        if not ok:
            return
        tables = [n for n, _ in core.list_sublayers(layer.path)]
        fields = sorted({str(f) for n in tables for f in pyogrio.read_info(layer.path, layer=n)["fields"]}, key=str.lower)
        rows = "\n".join(f"• {r.name}: {r.left}.{r.left_field} → {r.right}.{r.right_field}" for r in found)
        dlg = FormDialog(self, "İlişkiler", [
            ("what", "İşlem", "choice", [("Yeni ilişki ekle", None)] + [(f"Sil: {r.name}", r.name) for r in found]),
            ("name", "Yeni ilişkinin adı", "text", ""),
            ("left", "Ana tablo (bir)", "choice", [(t, t) for t in tables]),
            ("left_field", "Ana tablodaki alan", "choice", [(f, f) for f in fields]),
            ("right", "Bağlı tablo (çok)", "choice", [(t, t) for t in tables]),
            ("right_field", "Bağlı tablodaki alan", "choice", [(f, f) for f in fields])],
            note=rows or "Bu veritabanında henüz ilişki yok.", ok="Uygula")
        if dlg.exec() != QDialog.Accepted:
            return
        v = dlg.values()
        if v["what"]:
            if self.confirm(f"“{v['what']}” ilişkisi silinsin mi? Kayıtlar silinmez."):
                self._change_database(layer, lambda p: gdb.delete_relationship(p, v["what"]), "İlişki silindi")
        elif not v["name"].strip():
            self.error("İlişkiye bir ad ver.")
        else:
            r = gdb.Relationship(v["name"].strip(), v["left"], v["right"], v["left_field"], v["right_field"])
            self._change_database(layer, lambda p: gdb.add_relationship(p, r), "İlişki eklendi")

    def select_related(self):
        """Seçili kayıtlara bağlı kayıtları, projede açık olan diğer katmanlarda seçer."""
        layer = self._database()
        if layer is None:
            return
        if not layer.selected.any():
            return self.error("Önce bir ya da daha çok kayıt seç.")
        ok, found = self._try(gdb.relationships, layer.path)
        if not ok:
            return None
        counts = []
        for r in found:
            for here, mine, there, theirs in ((r.left, r.left_field, r.right, r.right_field),
                                              (r.right, r.right_field, r.left, r.left_field)):
                if here != layer.sublayer or mine not in layer.gdf:
                    continue
                keys = layer.gdf.loc[layer.selected, mine].dropna()
                for other in self.all_layers():
                    if other is not layer and other.path and Path(other.path) == Path(layer.path) \
                            and other.sublayer == there and theirs in other.gdf:
                        other.selected = other.gdf[theirs].isin(keys).to_numpy()
                        counts.append(f"{other.name}: {int(other.selected.sum())}")
        if not counts:
            return self.error("Bu katmanla ilişkili, projede açık bir katman bulunamadı.")
        self.canvas.refresh()
        self.message.setText("Bağlı kayıtlar seçildi. " + ", ".join(counts))
        return None

    # --- yardımcılar
    def error(self, text):
        QMessageBox.warning(self, "Pafta", text)

    def current(self):
        i = self.list.currentRow()
        return self.layers[i] if 0 <= i < len(self.layers) else None

    def need(self, vector=True):
        layer = self.current()
        if layer is None:
            self.error("Önce Katmanlar listesinden bir katman seç.")
        elif vector and layer.gdf is None:
            self.error("Bu işlem raster katmanda çalışmaz.")
        else:
            return layer
        return None

    def touch(self):
        self.modified = True
        self.changes += 1
        self._title()

    def _touch_refresh(self):
        self.touch()
        self.canvas.refresh()

    def _title(self):
        name = Path(self.project_path).stem if self.project_path else "Adsız proje"
        self.setWindowTitle(f"{'*' if self.modified else ''}{name} - Pafta")

    def report(self, n, total, text):
        """Arka plandaki işten ilerleme bildirir."""
        if self._job:
            self._job.signals.text.emit(f"{n} / {total}: {text}")

    def run(self, text, fn, then, fail=None, cancel=None):
        """Uzun işi arka planda çalıştırır; bitince `then(sonuç)` çağrılır.

        cancel: Vazgeç düğmesine basılınca çağrılır; işi `fn` kendisi durdurur."""
        if self._job or self.python.job:
            self.error("Başka bir işlem sürüyor. Bitmesini bekle.")
            return
        dlg = QProgressDialog(text, "Vazgeç", 0, 0, self)
        if cancel is None:
            dlg.setCancelButton(None)
        else:
            dlg.canceled.connect(lambda: (cancel(), self.message.setText("Durduruluyor…")))
        dlg.setWindowTitle("Pafta")
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(400)
        dlg.setWindowFlag(Qt.WindowCloseButtonHint, False)
        self._job = _Job(fn)

        def done(result, error):
            self._job = None
            dlg.reset()
            dlg.deleteLater()
            if error:
                (fail or self.error)(error)
            else:
                then(result)

        self._done = done
        self._job.signals.done.connect(self._finish, Qt.QueuedConnection)
        self._job.signals.text.connect(dlg.setLabelText, Qt.QueuedConnection)
        dlg.setValue(0)
        QThreadPool.globalInstance().start(self._job)

    def _finish(self, result, error):
        self._done(result, error)

    # --- katman listesi
    def sync(self, row=None):
        row = self.list.currentRow() if row is None else row
        self.list.blockSignals(True)
        self.list.clear()
        for layer in self.layers:
            item = QListWidgetItem(self._icon(layer), layer.name + (" (süzülmüş)" if layer.filter else ""))
            item.setFlags((item.flags() | Qt.ItemIsUserCheckable) & ~Qt.ItemIsDropEnabled)
            item.setCheckState(Qt.Checked if layer.visible else Qt.Unchecked)
            item.setData(Qt.UserRole, id(layer))
            where = str(layer.source.server) if layer.source else layer.path or ("Çevrimiçi" if layer.online else "Bellekte; projeyle birlikte kaydedilir")
            item.setToolTip(f"{layer.geometry_name()}\n{core.crs_label(layer.crs)}\n{where}" + (f"\nSüzgeç: {layer.filter}" if layer.filter else ""))
            self.list.addItem(item)
        self.list.setIconSize(QSize(18, 18))
        self.list.setCurrentRow(min(max(row, 0), len(self.layers) - 1))
        self.list.blockSignals(False)
        self._current_changed()
        self.canvas.layers, self.canvas.crs = self.layers, self.crs
        self.crs_label.setText(f"  {core.crs_label(self.crs)}  ")
        self._title()
        self.samples.sync()
        self.route.refresh()
        self.route.show_track()
        self.time.refresh()
        self.water.refresh()
        self.canvas.refresh()

    # --- haritalar
    def all_layers(self):
        return [l for m in self.maps for l in m.layers]

    def sources(self, snapshot=False):
        """Sayfa düzeni için: harita adı -> (katmanlar, koordinat sistemi, görünüm)"""
        self.maps[self.map_index].view = list(map(float, self.canvas.extent()))
        return {m.name: ([l.snapshot() for l in m.layers] if snapshot else m.layers, m.crs, m.view or core.DEFAULT_VIEW)
                for m in self.maps}

    def _tabs(self):
        self.tabs.blockSignals(True)
        while self.tabs.count():
            self.tabs.removeTab(0)
        for m in self.maps:
            self.tabs.addTab(m.name)
        self.tabs.setCurrentIndex(self.map_index)
        self.tabs.setVisible(len(self.maps) > 1)
        self.tabs.blockSignals(False)

    def show_map(self, index, keep=True):
        """Etkin haritayı değiştirir; önceki haritanın görünümünü saklar."""
        if self._job:
            return self._tabs()
        if keep and 0 <= self.map_index < len(self.maps):
            self.maps[self.map_index].view = list(map(float, self.canvas.extent()))
        self.target = None
        self.map_index = index
        self._tabs()
        self.sync(0)
        view = self.maps[index].view
        self.canvas.set_extent(view, 1.0) if view else self.zoom_all()
        return None

    def _free_name(self, name, skip=None):
        name = name.strip()
        if not name:
            raise core.PaftaError("Haritaya bir ad ver.")
        if any(m.name == name and m is not skip for m in self.maps):
            raise core.PaftaError(f"“{name}” adında bir harita zaten var.")
        return name

    def new_map(self):
        n = next(i for i in range(1, 9999) if f"Harita {i}" not in [m.name for m in self.maps])
        dlg = FormDialog(self, "Yeni harita", [("name", "Ad", "text", f"Harita {n}"),
                                               ("copy", "Etkin haritanın katmanlarını da ekle", "check", False)], ok="Oluştur")
        if dlg.exec() != QDialog.Accepted:
            return
        v = dlg.values()
        ok, name = self._try(self._free_name, v["name"])
        if ok:
            fresh = MapDoc(name)
            if v["copy"]:
                fresh.layers, fresh.crs = [copy_layer(l) for l in self.layers], self.crs
                fresh.view = list(map(float, self.canvas.extent()))
                for l in fresh.layers:
                    l.history = self.history
            self.maps.append(fresh)
            self.show_map(len(self.maps) - 1)
            self.touch()

    def rename_map(self):
        m = self.maps[self.map_index]
        text, ok = QInputDialog.getText(self, "Haritayı yeniden adlandır", "Ad:", text=m.name)
        if ok:
            ok, name = self._try(self._free_name, text, m)
            if ok:
                for layout in self.layouts:
                    for it in layout["items"]:
                        if it.get("source") == m.name:
                            it["source"] = name
                m.name = name
                self._tabs()
                self.touch()

    def delete_map(self):
        m = self.maps[self.map_index]
        if len(self.maps) == 1:
            return self.error("Projede en az bir harita kalmalı.")
        used = [l["name"] for l in self.layouts if any(i.get("source") == m.name for i in l["items"])]
        text = f"“{m.name}” haritası ve içindeki {len(m.layers)} katman projeden kaldırılsın mı? Kaynak dosyalar silinmez."
        if any(l.dirty for l in m.layers):
            text += "\nKaydedilmemiş veriler kaybolur."
        if used:
            text += f"\nBu haritayı gösteren sayfa düzenleri: {', '.join(used)}. Bunlar ilk haritayı gösterecek."
        if not self.confirm(text):
            return None
        for layer in m.layers:
            self.history.drop(layer)
        self.canvas.layers = []
        self.maps.pop(self.map_index)
        for layout in self.layouts:
            for it in layout["items"]:
                if it.get("source") == m.name:
                    it["source"] = self.maps[0].name
                    if it["kind"] == "map":
                        it["extent"] = None
        self.map_index = 0
        self.show_map(0, keep=False)
        self.touch()
        return None

    def _icon(self, layer):
        pix = QPixmap(18, 18)
        pix.fill(Qt.transparent)
        p = QPainter(pix)
        p.setRenderHint(QPainter.Antialiasing)
        colors = [r[1] for r in layer.legend()[:3]] or [layer.color]
        kind = layer.geometry_name()
        if kind in ("Raster", "Tablo"):
            colors = ["#5b6b7a", "#a9b4bf", "#d7dde3"]
        for i, c in enumerate(colors):
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(c))
            if kind == "Nokta":
                if len(set(colors)) == 1:
                    render.draw_marker(p, layer.marker, 9, 9, 6)
                    break
                render.draw_marker(p, layer.marker, 6 + i * 3, 9, 5)
            elif kind == "Çizgi":
                p.drawRect(1, 4 + i * 4, 16, 3)
            else:
                p.drawRect(2 + i * 5, 3, 14 - i * 5, 12)
        p.end()
        return QIcon(pix)

    def _current_changed(self, *_):
        self.table.set_layer(self.current())
        layer = self.current()
        if self.canvas.mode in ("draw", "split") and (layer is None or layer.kind != "vector" or (
                self.canvas.mode == "draw" and self.canvas.draw_kind != {
                    "Nokta": "Point", "Çizgi": "LineString", "Alan": "Polygon"}.get(layer.geometry_name()))):
            self.modes["pan"].setChecked(True)
            self.canvas.set_mode("pan")
        self._show_handles()

    def _item_changed(self, item):
        layer = self.layers[self.list.row(item)]
        layer.visible = item.checkState() == Qt.Checked
        self._touch_refresh()

    def _reordered(self, *_):
        by = {id(l): l for l in self.layers}
        self.layers[:] = [by[self.list.item(i).data(Qt.UserRole)] for i in range(self.list.count())]
        self._touch_refresh()

    def _layer_menu(self, pos):
        if self.list.itemAt(pos) is None:
            return
        menu = QMenu(self)
        for text, fn in (("Katmana yakınlaş", self.zoom_layer), ("Görünüm…", self.edit_style),
                         ("Öznitelik tablosu", self.docks["Öznitelik tablosu"].show),
                         ("Süzgeç…", self.edit_filter),
                         ("Grafik…", self.open_chart),
                         ("Koordinat sistemini tanımla…", self.define_crs),
                         ("Dışa aktar…", self.export_layer), ("Kaldır", self.remove_layer)):
            menu.addAction(text, fn)
        menu.exec(self.list.mapToGlobal(pos))

    def add_layers(self, layers):
        first = not any(l.kind != "table" and not l.online for l in self.layers)
        data = [l for l in layers if l.kind != "table" and not l.online]
        if first and data and data[0].crs is not None:
            self.crs = data[0].crs  # yalnızca altlık varken harita verinin sistemine geçer
        for layer in layers:
            if self.crs is None and layer.kind != "table":
                self.crs = layer.crs
            layer.history = self.history
            self.layers.insert(len(self.layers) if layer.online else 0, layer)
        self.touch()
        self.sync(self.layers.index(layers[-1]) if layers else 0)
        if (first and data) or len(self.layers) == len(layers):
            self.zoom_all()
        unknown = [l.name for l in layers if l.kind != "table" and l.crs is None]
        if unknown:
            self.message.setText(f"Koordinat sistemi tanımsız: {', '.join(unknown)}. Katman menüsünden tanımla.")
        elif layers:
            l = layers[0]
            self.message.setText(f"{l.name} eklendi" + (f" ({len(l.gdf)} kayıt)" if l.gdf is not None else ""))

    # --- veri açma
    def choose_files(self):
        pats = " ".join(f"*{e}" for e in sorted((core.VECTOR_EXT | core.RASTER_EXT | climate.EXT | {".pdf"}) - {".gdb"}))
        files, _ = QFileDialog.getOpenFileNames(self, "Veri aç", "", f"Coğrafi veri ({pats});;Tüm dosyalar (*)")
        if files:
            self.open_paths(files)

    def choose_gdb(self):
        path = QFileDialog.getExistingDirectory(self, "Adı .gdb ile biten klasörü seç")
        if path and not path.lower().endswith(".gdb"):
            self.error("Seçilen klasör bir .gdb değil. Adı .gdb ile biten klasörü seç.")
        elif path:
            self.open_paths([path])

    def open_paths(self, paths):
        jobs = []
        try:
            for path in paths:
                ext = Path(path).suffix.lower()
                if ext == ".pafta":
                    return self.open_project(path)
                if ext == ".paftapaket":
                    return self.share.unpack(path)
                if ext in climate.EXT:
                    if len(paths) > 1:
                        raise core.PaftaError("İklim verisi dosyalarını tek tek aç.")
                    return self.open_climate(path)
                if ext == ".pdf":
                    if len(paths) > 1:
                        raise core.PaftaError("PDF dosyalarını tek tek aç.")
                    return self.open_pdf(path)
                if core.is_raster(path):
                    jobs.append((path, None, True))
                    continue
                subs = core.list_sublayers(path)
                if not subs:
                    raise core.PaftaError(f"{Path(path).name} içinde katman yok.")
                names = [n for n, _ in subs]
                if len(names) > 1:
                    names = self.pick_sublayers(Path(path).name, subs)
                jobs += [(path, n, False) for n in names]
        except core.PaftaError as exc:
            return self.error(str(exc))
        if not jobs:
            return None

        def load():
            good, bad = [], []
            for path, sub, raster in jobs:
                try:
                    good.append(core.open_raster(path) if raster else core.open_vector(path, sub))
                except core.PaftaError as exc:
                    bad.append(str(exc))
            return good, bad

        def show(result):
            good, bad = result
            if good:
                self.add_layers(good)
            if bad:
                self.error("\n\n".join(bad))

        return self.run("Veri okunuyor…", load, show)

    def open_pdf(self, path, values=None):
        """PDF sayfasını haritaya koyar; koordinatı yoksa coğrafi referanslama penceresini açar."""
        ok, found = self._try(pdfmap.pages, path)
        if not ok:
            return None
        if values is None:
            first = next((i for i, (_, geo) in enumerate(found) if geo), 0)
            dlg = FormDialog(self, "PDF aç", [
                ("page", "Sayfa", "choice", [(name, i + 1) for i, (name, _) in enumerate(found)]), ("dpi", "Çözünürlük (dpi)", "number", 200.0),
                ("path", "Çıktı", "save", (tools.free_path(self.folder(), Path(path).stem), "GeoTIFF (*.tif)"))],
                "Sayfa görüntüye çevrilir. PDF'te koordinat varsa harita yerine oturur; yoksa birkaç nokta göstererek kendin yerleştirirsin.", "Aç")
            dlg.widgets["page"].setCurrentIndex(first)
            if dlg.exec() != QDialog.Accepted:
                return None
            values = dlg.values()

        def work():
            geo = pdfmap.convert(path, values["path"], values["page"], values["dpi"])
            return geo, core.open_raster(values["path"])

        def done(result):
            geo, layer = result
            if geo:
                return self.add_layers([layer])
            self.message.setText("Bu PDF'te koordinat yok: noktaları göstererek yerleştir")
            return self._georef(layer)
        return self.run("PDF çevriliyor…", work, done)

    def make_tiles(self, values=None):
        """Ekrandaki alanı MBTiles paketine çizer; telefon uygulamaları ve öbür CBS programları internetsiz açar."""
        if self.crs is None or not self.layers:
            return self.error("Önce bir katman aç.")
        extent = self.canvas.extent()
        if values is None:
            ok, merc = self._try(lambda: rasterio.warp.transform_bounds(self.crs, "EPSG:3857", *extent))
            if not ok:
                return None
            now = tilepack.zoom_of(merc, self.canvas.width())
            dlg = FormDialog(self, "Karo paketi yap", [
                ("low", "En uzak düzey", "number", float(max(0, now - 3))), ("high", "En yakın düzey", "number", float(min(tilepack.MAX_ZOOM, now + 3))),
                ("form", "Biçim", "choice", list(tilepack.FORMATS.items())),
                ("path", "Dosya", "save", (tools.free_path(self.folder(), "altlik", ".mbtiles"), "Karo paketi (*.mbtiles)"))],
                f"Ekrandaki alan, görünen katmanlarla karolara çizilir. Şu anki ayrıntı {now}. düzeydir; her düzey ayrıntıyı ikiye, dosyayı yaklaşık dörde katlar. "
                "Çevrimiçi altlıklar pakete girmez, çünkü sunucuların kuralları toplu indirmeyi yasaklar.", "Yap")
            if dlg.exec() != QDialog.Accepted:
                return None
            values = dlg.values()
        path = values["path"] if values["path"].lower().endswith(".mbtiles") else values["path"] + ".mbtiles"
        if any(l.raster and not l.online and Path(l.raster).resolve() == Path(path).resolve() for l in self.all_layers()):
            return self.error("Bu dosya projede açık bir katman. Başka bir ad seç.")
        layers, stop, crs, name = [l.snapshot() for l in self.layers], threading.Event(), self.crs, self.project_name() or "Pafta"

        def done(result):
            kept, errors = result
            self.message.setText(f"{kept:,} karo yazıldı: {path}".replace(",", "."))
            if errors:
                self.error("Bazı katmanlar çizilemedi:\n" + "\n".join(errors))
        return self.run("Karolar çiziliyor…", lambda: tilepack.build(layers, extent, crs, path, values["low"], values["high"], values["form"], name,
                                                                     deepui._reporter(self, stop)), done, cancel=stop.set)

    def open_climate(self, path, values=None):
        """NetCDF ya da GRIB: değişken seçilir, zamanlı rastere çevrilir ve zaman çubuğu açılır."""
        def ask(found):
            v = values
            if v is None:
                here = self.crs is not None and bool(self.layers)
                dlg = FormDialog(self, "İklim ve hava verisi aç", [
                    ("var", "Değişken", "choice", [(x.text, x) for x in found]),
                    *([("screen", "Yalnızca ekrandaki alan", "check", False)] if here else []),
                    ("celsius", "Kelvin değerlerini °C'ye çevir", "check", True),
                    ("path", "Çıktı", "save", (tools.free_path(self.folder(), Path(path).stem), "GeoTIFF (*.tif)"))],
                    "Veri, her bandı bir tarih olan GeoTIFF dosyasına çevrilir. Tarihleri zaman çubuğuyla gezebilirsin.", "Aç")
                dlg.widgets["var"].setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
                dlg.widgets["var"].setMinimumContentsLength(48)
                if dlg.exec() != QDialog.Accepted:
                    return None
                v = dlg.values()
            var = v.get("var") or found[0]
            area = self.canvas.extent() if v.get("screen") else None
            crs, stop = self.crs, threading.Event()

            def work():
                climate.convert(var, v["path"], area, crs, v.get("celsius", True), deepui._reporter(self, stop))
                layer = core.open_raster(v["path"])
                layer.name = (var.title or var.name) + (f" ({var.level})" if var.level else "")
                return layer

            def done(layer):
                self.add_layers([layer])
                if layer.moments() is not None and len(layer.moments()) > 1:
                    self.time.toggle(True)
            return self.run("Veri çevriliyor…", work, done, cancel=stop.set)
        return self.run("Değişkenler okunuyor…", lambda: climate.variables(path), ask)

    def pick_sublayers(self, name, subs):
        from PySide6.QtWidgets import QDialogButtonBox
        dlg = QDialog(self)
        dlg.setWindowTitle(f"{name}: katman seç")
        dlg.resize(420, 420)
        lst = QListWidget()
        for sub, kind in subs:
            item = QListWidgetItem(f"{sub}  ({kind or 'tablo'})")
            item.setData(Qt.UserRole, sub)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if len(subs) <= 5 else Qt.Unchecked)
            lst.addItem(item)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Aç")
        buttons.button(QDialogButtonBox.Cancel).setText("Vazgeç")
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        box = QVBoxLayout(dlg)
        box.addWidget(lst)
        box.addWidget(buttons)
        if dlg.exec() != QDialog.Accepted:
            return []
        items = [lst.item(i) for i in range(lst.count())]
        return [i.data(Qt.UserRole) for i in items if i.checkState() == Qt.Checked]

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        if paths:
            self.open_paths(paths)

    # --- katman işlemleri
    def edit_style(self):
        layer = self.need(vector=False)
        if layer:
            dlg = StyleDialog(self, layer)
            if dlg.exec() == QDialog.Accepted:
                try:
                    dlg.apply()
                except core.PaftaError as exc:
                    return self.error(str(exc))
                self.touch()
                self.sync()
        return None

    def remove_layer(self):
        layer = self.need(vector=False)
        if layer is None:
            return
        if layer.dirty and QMessageBox.question(
                self, "Pafta", f"“{layer.name}” katmanındaki veri başka bir dosyada yok. Yine de kaldırılsın mı?") != QMessageBox.Yes:
            return
        self.layers.remove(layer)
        self.history.drop(layer)
        self.touch()
        self.sync()

    def define_crs(self):
        layer = self.need()
        if layer is None:
            return
        text, ok = QInputDialog.getText(self, "Koordinat sistemini tanımla",
                                        "EPSG kodu (koordinatlar değişmez, yalnızca tanımlanır):",
                                        text=str(layer.crs.to_epsg() or "") if layer.crs else "")
        if not ok:
            return
        try:
            crs = core.parse_crs(text)
        except core.PaftaError as exc:
            return self.error(str(exc))
        layer.edit(layer.gdf.set_crs(crs, allow_override=True), layer.selected)
        if self.crs is None:
            self.crs = crs
        self.touch()
        self.sync()

    def choose_map_crs(self):
        text, ok = QInputDialog.getText(self, "Harita koordinat sistemi",
                                        "EPSG kodu (örnek: 4326 WGS 84, 5254 TUREF / TM30):",
                                        text=str(self.crs.to_epsg() or "") if self.crs else "")
        if ok:
            try:
                self.crs = core.parse_crs(text)
            except core.PaftaError as exc:
                return self.error(str(exc))
            self.touch()
            self.sync()
            self.zoom_all()

    def export_layer(self):
        layer = self.need()
        if layer is None:
            return
        path, chosen = QFileDialog.getSaveFileName(
            self, "Dışa aktar (seçim varsa yalnızca seçili kayıtlar)", f"{layer.name}.gpkg",
            core.EXPORT_FILTER,
            options=QFileDialog.DontConfirmOverwrite)
        if not path:
            return
        if Path(path).suffix.lower() not in core.EXPORT_DRIVERS:
            path += chosen.split("*")[1].rstrip(")")
        data = layer.subset().copy()
        self.run("Kaydediliyor…", lambda: core.export(data, path, layer.name if path.endswith((".gdb", ".gpkg")) else None, layer.geom_type),
                 lambda _: self.message.setText(f"{len(data)} kayıt kaydedildi: {path}"))

    # --- seçim
    def _selection_changed(self):
        self._show_handles()
        self.canvas.refresh()

    def _set_selection(self, fn):
        layer = self.need()
        if layer:
            try:
                mask = fn(layer)
                layer.selected = mask if layer.passed() is None else mask & layer.passed()
            except core.PaftaError as exc:
                return self.error(str(exc))
            self.table.sync()
            self._show_handles()
            self.canvas.refresh()
            self.message.setText(f"{int(layer.selected.sum())} nesne seçildi")

    def selection_from(self, layer):
        """Grafikte yapılan seçimi haritaya ve tabloya yansıtır."""
        if self.table.layer is layer:
            self.table.sync()
        self._show_handles()
        self.canvas.refresh()
        self.message.setText(f"{layer.name}: {int(layer.selected.sum())} nesne seçildi")

    def clear_selection(self):
        for layer in self.layers:
            layer.selected[:] = False
        self.table.sync()
        self.canvas.refresh()

    def select_box(self, box, mods):
        def pick(layer):
            if layer.kind != "vector":
                raise core.PaftaError("Bu katmanda seçilecek geometri yok.")
            arr, tree, _ = layer.geoms(self.crs)
            hit = np.zeros(len(layer.gdf), dtype=bool)
            hit[tree.query(shapely.box(*box), predicate="intersects")] = True
            if mods & Qt.ShiftModifier:
                return layer.selected | hit
            return layer.selected & ~hit if mods & Qt.ControlModifier else hit
        self._set_selection(pick)

    def select_attribute(self):
        layer = self.need()
        if layer is None or not layer.fields:
            return
        dlg = FormDialog(self, "Özniteliğe göre seç", [
            ("field", "Alan", "choice", [(str(f), f) for f in layer.fields]),
            ("op", "Koşul", "choice", [(o, o) for o in core.OPERATORS]),
            ("text", "Değer", "text", "")], f"Katman: {layer.name}", "Seç")
        if dlg.exec() == QDialog.Accepted:
            v = dlg.values()
            self._set_selection(lambda l: core.attribute_mask(l.gdf, v["field"], v["op"], v["text"]))

    def select_location(self):
        layer = self.need()
        others = [(l.name, l) for l in self.layers if l.kind == "vector" and l is not layer]
        if layer is None:
            return
        if layer.kind != "vector" or not others:
            return self.error("Konuma göre seçim için en az iki vektör katman gerekir.")
        dlg = FormDialog(self, "Konuma göre seç", [
            ("pred", "İlişki", "choice", [("kesişen", "intersects"), ("içinde kalan", "within"), ("içeren", "contains")]),
            ("other", "Diğer katman", "choice", others)],
            f"“{layer.name}” katmanından, diğer katmanla seçilen ilişkideki nesneler seçilir.", "Seç")
        if dlg.exec() == QDialog.Accepted:
            v = dlg.values()
            self._set_selection(lambda l: core.location_mask(l.gdf, v["other"].subset(), v["pred"]))

    def identify(self, x, y, tol):
        parts = []
        for layer in self.layers:
            if layer.visible and layer.raster and not layer.online:
                found = self._try(core.raster_values, layer, x, y, self.crs)[1]
                if found:
                    rows = "".join(f"<tr><td style='color:#5b6675;padding-right:10px'>{escape(n)}</td><td>{escape(v)}</td></tr>" for n, v in found)
                    parts.append(f"<h4>{escape(layer.name)}</h4><table>{rows}</table>")
                continue
            if not layer.visible or layer.kind != "vector":
                continue
            arr, tree, _ = layer.geoms(self.crs)
            for i in tree.query(shapely.box(x - tol, y - tol, x + tol, y + tol), predicate="intersects")[:5]:
                rows = "".join(f"<tr><td style='color:#5b6675;padding-right:10px'>{escape(str(f))}</td>"
                               f"<td>{escape(render.format_value(layer.gdf[f].iat[i]))}</td></tr>" for f in layer.fields)
                parts.append(f"<h4>{escape(layer.name)}, kayıt {i + 1}</h4><table>{rows}</table>")
        self.info.setHtml("".join(parts) or "<p>Bu noktada nesne yok.</p>")
        self.docks["Nesne bilgisi"].show()

    # --- analiz
    def folder(self):
        """Yeni dosyalar için varsayılan klasör."""
        return str(Path(self.project_path).parent if self.project_path else Path.home())

    def run_tool(self, key, preset=None):
        model = {"image_land": "arazi", "image_trees": "agac", "image_cars": "arac", "image_buildings": "bina", "image_building_change": "bina", "image_outline": "sinir", "image_fields": "tarla", "image_words": "sozcuk", "3d_cloud_smart": "bulut"}.get(key)
        if model and not zoo.ready(model):
            return zooui.need(self, model, lambda: self.run_tool(key, preset))
        try:
            tool = tools.get(key)
            dlg = ToolForm(self, tool, self.layers, self.current(), self.folder(), preset)
        except core.PaftaError as exc:
            return self.error(str(exc))
        if dlg.exec() != QDialog.Accepted:
            return None
        v = dlg.values()
        path = v.pop("cikti", None)
        rasters = [l for l in self.layers if tools.fits(l, "raster")]
        try:
            v = tools.check(tool, v)
        except core.PaftaError as exc:
            return self.error(str(exc))
        chosen = [v[p[0]] for p in tool.layer_params() if v[p[0]] is not None]
        if len({id(l) for l in chosen}) < len(chosen):
            return self.error("İki farklı katman seç.")
        if tool.suffix:
            if not path:
                return self.error("Çıktı dosyasını seç.")
            if not path.lower().endswith((".tif", ".tiff")):
                path += ".tif"
            if any(l.raster and not l.online and Path(l.raster).resolve() == Path(path).resolve() for l in self.all_layers()):
                return self.error("Bu dosya projede açık bir katman. Başka bir ad seç.")
            if Path(path).exists() and dlg.widgets["cikti"].confirmed != path and QMessageBox.question(
                    self, "Pafta", f"{Path(path).name} zaten var. Üzerine yazılsın mı?") != QMessageBox.Yes:
                return None
        entry = {"tool": key, "time": time.strftime("%d.%m %H:%M"),
                 "values": {k: ", ".join(x) if isinstance(x, list) and all(isinstance(a, str) for a in x) else
                            [{"layer": l.name} for l in x] if isinstance(x, list) else
                            {"layer": x.name} if isinstance(x, core.Layer) else x for k, x in v.items()}}
        if any(p[2] == "formula" for p in tool.params):
            entry["rasters"] = [l.name for l in rasters if f"[{l.name}" in v["text"]]
        start = time.monotonic()

        def done(layers):
            self.log.add({**entry, "seconds": time.monotonic() - start, "outputs": [l.name for l in layers]})
            if key == "survey_sketch":
                self._number_sketch(layers)
            self.add_layers(layers)
            self.flow.tool_ran(key)
            if key == "survey_sketch" and layers:
                self._try(self.sketch_page, v, layers)
            if key in ("image_series", "raster_climate_series") and layers:
                self.chart_series(layers[0])
            if not layers:
                self.message.setText(f"{tool.title} bitti")

        def fail(text):
            self.log.add({**entry, "seconds": time.monotonic() - start, "error": text})
            self.error(text)
        stop = threading.Event() if tool.group.endswith(("Derin öğrenme", "İklim ve hava")) else None

        def work():
            if stop is None:
                return tools.execute(key, v, path, None, rasters)
            core.progress[0] = deepui._reporter(self, stop)
            try:
                return tools.execute(key, v, path, None, rasters)
            finally:
                core.progress[0] = lambda text: None
        return self.run(f"{tool.title} çalışıyor…", work, done, fail, cancel=stop.set if stop else None)

    def chart_series(self, layer):
        """İndeks tablosunu zaman çizgisi olarak açar."""
        from .chartui import ChartWindow
        win = self._tool_window(lambda: ChartWindow(self, layer))
        if win:
            win.preset("line", time="tarih", step="Hafta" if "düzgün" in layer.gdf else suggest(layer.gdf["tarih"].min(), layer.gdf["tarih"].max()), how="mean", value="düzgün" if "düzgün" in layer.gdf else "değer", split="yer" if layer.gdf["yer"].nunique() > 1 else None)

    def show_flow(self):
        dock = self.docks["İş akışı"]
        if not dock.isVisible():
            dock.show()
            self.resizeDocks([dock], [320], Qt.Horizontal)
        dock.raise_()

    def show_samples(self):
        dock = self.docks["Örnek alanlar"]
        if not dock.isVisible():
            dock.show()
            self.resizeDocks([dock], [330], Qt.Horizontal)
        dock.raise_()
        self.samples.sync()

    def show_route(self):
        dock = self.docks["Rota"]
        if not dock.isVisible():
            dock.show()
            self.resizeDocks([dock], [330], Qt.Horizontal)
        dock.raise_()

    def repeat_tool(self, entry):
        names = {l.name: l for l in self.layers}
        preset = {k: [names[x["layer"]] for x in v if x["layer"] in names] if isinstance(v, list) else
                  names.get(v["layer"]) if isinstance(v, dict) else v for k, v in entry["values"].items()}
        self.run_tool(entry["tool"], {k: v for k, v in preset.items() if v is not None})

    def run_batch(self, key):
        tool = tools.get(key)
        try:
            dlg = BatchDialog(self, tool, self.layers, self.current(), self.folder())
        except core.PaftaError as exc:
            return self.error(str(exc))
        if dlg.exec() != QDialog.Accepted:
            return None
        items, values, folder = dlg.items(), dlg.form.values(), dlg.folder.text().strip()
        if not items:
            return self.error("En az bir katman ya da dosya işaretle.")
        if tool.suffix and not Path(folder).is_dir():
            return self.error(f"Klasör yok: {folder}")

        def done(result):
            layers, failed = result
            if layers:
                self.add_layers(layers)
            self.message.setText(f"{len(items) - len(failed)} / {len(items)} başarılı")
            if failed:
                self.error(f"{len(failed)} öğe işlenemedi:\n" + "\n".join(f"{n}: {t}" for n, t in failed[:15]))
        return self.run(f"{tool.title} çalışıyor…", lambda: tools.batch(key, values, dlg.key, items, folder, self.report), done)

    def georeference(self):
        """Seçili raster ya da dosyadan seçilen görüntü için denetim noktası penceresini açar."""
        layer = self.current()
        if layer is None or not tools.fits(layer, "raster"):
            path, _ = QFileDialog.getOpenFileName(self, "Referanslanacak görüntü", "",
                                                  "Görüntü (*.tif *.tiff *.jpg *.jpeg *.png *.bmp *.jp2 *.img);;Tüm dosyalar (*)")
            if not path:
                return None
            layer = self._try(core.open_raster, path)[1]
            if layer is None:
                return None
        return self._georef(layer)

    def _georef(self, layer):
        win = GeorefWindow(self, layer)
        self.model_windows = [w for w in self.model_windows if w.isVisible()] + [win]
        win.show()
        return win

    # --- model, Python, eklenti
    def new_model(self, model=None):
        win = ModelWindow(self, model)
        self.model_windows = [w for w in self.model_windows if w.isVisible()] + [win]
        win.show()
        return win

    def model_from_history(self, entries):
        if not entries:
            return self.error("Geçmişte başarılı işlem yok.")
        return self.new_model(mdl.from_history(entries))

    def run_model(self, model, parent=None):
        """Girdileri sorar, modeli arka planda çalıştırır."""
        model = copy.deepcopy(model)
        fields = []
        for i in model["inputs"]:
            each = i.get("each") or {}
            if each.get("folder"):
                fields.append((i["id"], f"{i['label']}: klasör", "folder", ""))
            elif each.get("list"):
                fields.append((i["id"], f"{i['label']}: değerler", "text", str(i["value"] or "")))
            elif i["kind"] in tools.LAYERS:
                pool = [l for l in self.layers if tools.fits(l, i["kind"])]
                if not pool:
                    return self.error(f"“{i['label']}” için haritada bir {tools.WHAT[i['kind']]} katmanı olmalı.")
                pool.sort(key=lambda l: l.name != i["label"])
                fields.append((i["id"], i["label"], "choice", [(l.name, l) for l in pool]))
            else:
                fields.append((i["id"], i["label"], "number" if i["kind"] == "number" else "text", i["value"]))
        writes = any(tools.get(s["tool"]).suffix for s in model["steps"])
        if writes:
            fields.append(("_folder", "Raster çıktı klasörü", "text", self.folder()))
        dlg = FormDialog(parent or self, f"Modeli çalıştır: {model['name']}", fields)
        if fields and dlg.exec() != QDialog.Accepted:
            return None
        v = dlg.values()
        folder = v.pop("_folder", "")
        if writes and not Path(folder).is_dir():
            return self.error(f"Klasör yok: {folder}")
        return self.run(f"{model['name']} çalışıyor…", lambda: mdl.run(model, v, folder, self.report), self.add_layers)

    def show_python(self, text=None):
        if not self.docks["Python"].isVisible():
            self.docks["Python"].show()
            self.resizeDocks([self.docks["Python"]], [280], Qt.Vertical)
        self.docks["Python"].raise_()
        if text is not None:
            self.python.input.setPlainText(text)
        self.python.input.setFocus()

    def _script_busy(self, on):
        """Betik çalışırken arayüzden düzenleme yapılmaz."""
        for w in (self.menuBar(), self.centralWidget(), *self.findChildren(QToolBar), *(
                d.widget() for t, d in self.docks.items() if t != "Python"), *self.model_windows, *self.layout_windows):
            w.setEnabled(not on)
        self.message.setText("Betik çalışıyor…" if on else "Betik bitti")
        if not on:
            self.sync()

    def load_plugins(self):
        """Yalnızca onaylanmış ve onaydan sonra değişmemiş eklentileri yükler."""
        approved = approved_plugins(self.settings.value("eklentiler"))
        self.plugin_state = {}
        for name, mark in approved.items():
            path = self.plugin_folder / name
            if not path.is_file():
                continue
            if script.fingerprint(path) != mark:
                self.plugin_state[name] = "değişmiş, yüklenmedi"
                continue
            try:
                self.plugin_state[name] = f"{script.load_plugin(path)} araç"
            except core.PaftaError as exc:
                self.plugin_state[name] = "hata"
                self.message.setText(str(exc).splitlines()[0])
        self.toolbox.fill()

    def edit_plugins(self):
        approved = approved_plugins(self.settings.value("eklentiler"))
        dlg = PluginDialog(self, self.plugin_folder, approved, self.plugin_state)
        if dlg.exec() != QDialog.Accepted:
            return
        for name in approved:
            script.unload_plugin(Path(name).stem)
        chosen, problems = {}, []
        self.plugin_state = {}
        for name in sorted(dlg.checked()):
            path = self.plugin_folder / name
            try:
                self.plugin_state[name] = f"{script.load_plugin(path)} araç"
                chosen[name] = script.fingerprint(path)
            except (core.PaftaError, OSError) as exc:
                problems.append(str(exc))
        self.settings.setValue("eklentiler", json.dumps(chosen))
        self.toolbox.fill()
        if problems:
            self.error("\n\n".join(problems))
        else:
            self.message.setText(f"{len(chosen)} eklenti etkin")

    # --- görünüm
    def zoom_all(self):
        layers = [l for l in self.layers if not l.online] or self.layers
        boxes = [b for b in (l.extent(self.crs) for l in layers) if b and np.isfinite(b).all()]
        if boxes:
            b = np.array(boxes)
            self.canvas.set_extent((*b[:, :2].min(axis=0), *b[:, 2:].max(axis=0)))

    def zoom_layer(self):
        layer = self.need(vector=False)
        if layer:
            self.canvas.set_extent(layer.extent(self.crs))

    def zoom_selection(self):
        layer = self.need()
        if layer and layer.kind == "vector" and layer.selected.any():
            b = layer.geoms(self.crs)[2][layer.selected]
            if not np.isnan(b).all():
                self.canvas.set_extent((*np.nanmin(b[:, :2], axis=0), *np.nanmax(b[:, 2:], axis=0)), 1.3)

    # --- arama ve yer imleri
    def find_place(self):
        """Koordinat, açık katmanlardaki kayıt ya da çevrimiçi yer adı."""
        text = self.search.text().strip()
        if not text:
            return None
        try:
            point = places.parse_point(text, self.crs)
            if point:
                return self._go_point(*point)
            found = places.in_layers(self.layers, text, self.crs)
        except core.PaftaError as exc:
            return self.error(str(exc))
        if found:
            return self._pick_place(found + [("İnternette ara…", None)])
        return self._find_online(text)

    def _go_point(self, lon, lat, text):
        if self.crs is None:
            self.crs = core.parse_crs(4326)
            self.sync()
        box, (x, y) = places.around(lon, lat, self.crs)
        self.canvas.set_extent(box)
        self.canvas.flash(x, y)
        self.message.setText(text)

    def _go_box(self, box, text=""):
        if box[2] - box[0] <= 0 and box[3] - box[1] <= 0:
            d = 200 / render.metres_per_unit(self.crs, box[1])
            box = (box[0] - d, box[1] - d, box[2] + d, box[3] + d)
        self.canvas.set_extent(box, 1.3)
        self.canvas.flash((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        self.message.setText(text)

    def _pick_place(self, found):
        if len([f for f in found if f[1] is not None]) == 1:
            return self._go_box(found[0][1], found[0][0])
        menu = QMenu(self)
        for title, box in found:
            if box is None:
                menu.addSeparator()
                menu.addAction(title, lambda: self._find_online(self.search.text().strip()))
            else:
                menu.addAction(title.replace("&", "&&")[:110], lambda b=box, t=title: self._go_box(b, t))
        self.found_menu = menu
        menu.popup(self.search.mapToGlobal(self.search.rect().bottomLeft()))
        return None

    def _find_online(self, text):
        server = self.settings.value("yer_sunucusu", geocode.SERVER)

        def show(hits):
            if not hits:
                return self.message.setText(f"“{text}” bulunamadı")
            if self.crs is None:
                self.crs = core.parse_crs(4326)
                self.sync()
            world = core.parse_crs(4326).to_wkt()
            return self._pick_place([(t, places.extent_of({"alan": b, "crs": world}, self.crs)) for t, b in hits])
        self.run("Yer aranıyor…", lambda: geocode.search(text, server), show)

    def add_mark(self):
        name, ok = QInputDialog.getText(self, "Yer imi ekle", "Bu görünümün adı:")
        if ok and name.strip():
            self.marks = [m for m in self.marks if m["ad"] != name.strip()] + [places.bookmark(name, self.canvas.extent(), self.crs)]
            self.touch()
            self.message.setText(f"Yer imi eklendi: {name.strip()}")

    def go_mark(self, mark):
        try:
            self.canvas.set_extent(places.extent_of(mark, self.crs), 1.0)
        except core.PaftaError as exc:
            self.error(str(exc))

    def drop_mark(self, mark):
        self.marks.remove(mark)
        self.touch()

    def _fill_marks(self):
        self.mark_menu.clear()
        for m in self.marks:
            self.mark_menu.addAction(m["ad"].replace("&", "&&"), lambda m=m: self.go_mark(m))
        if self.marks:
            gone = self.mark_menu.addMenu("Sil")
            for m in self.marks:
                gone.addAction(m["ad"].replace("&", "&&"), lambda m=m: self.drop_mark(m))
        else:
            self.mark_menu.addAction("Henüz yer imi yok").setEnabled(False)

    # --- süzgeç
    def edit_filter(self):
        layer = self.need(vector=False)
        if layer is None:
            return None
        if layer.gdf is None:
            return self.error("Süzgeç yalnızca vektör katman ve tabloda kullanılır.")
        dlg = FormDialog(self, f"Süzgeç: {layer.name}", [
            ("field", "Alan", "choice", [("İfadeyi kullan", None), *[(str(f), f) for f in layer.fields]]),
            ("op", "Koşul", "choice", [(o, o) for o in core.OPERATORS]), ("text", "Değer", "text", ""),
            ("expr", "ya da ifade", "text", layer.filter)],
            "Yalnızca koşula uyan kayıtlar haritada ve tabloda görünür; araçlar ve paylaşım da yalnızca onları kullanır. Veri değişmez.\n"
            "Alan ve koşul seç ya da ifade yaz: [nüfus] > 1000 and [il] == \"Ankara\". İfade boşsa süzgeç kalkar.", "Uygula")
        if dlg.exec() != QDialog.Accepted:
            return None
        v = dlg.values()
        try:
            layer.set_filter(edit.condition_text(v["field"], v["op"], v["text"]) if v["field"] is not None else v["expr"])
        except core.PaftaError as exc:
            return self.error(str(exc))
        self.touch()
        self.sync()
        mask = layer.passed()
        self.message.setText("Süzgeç kaldırıldı" if mask is None else f"{int(mask.sum())} / {len(mask)} kayıt görünüyor")
        return None

    def _show_coord(self, xy):
        if xy is None:
            return self.coord.clear()
        n = 6 if self.crs is not None and self.crs.is_geographic else 2
        self.coord.setText(f"{xy[0]:.{n}f}  {xy[1]:.{n}f}  ".replace(".", ","))

    def _show_scale(self):
        self.scale.setEditText(f"1:{round(self.canvas.scale()):,}".replace(",", "."))

    def _scale_entered(self, *_):
        digits = "".join(c for c in self.scale.currentText().split(":")[-1] if c.isdigit())
        if digits and int(digits):
            self.canvas.set_scale(int(digits))

    # --- çevrimiçi
    def ask_url(self, title, note, example=""):
        text, ok = QInputDialog.getText(self, title, note, text=example)
        return text.strip() if ok and text.strip() else None

    def add_xyz(self):
        dlg = FormDialog(self, "XYZ karo katmanı", [
            ("name", "Ad", "text", "Altlık"), ("url", "Adres", "text", "https://"),
            ("zmax", "En yüksek yakınlık", "number", 19), ("attribution", "Kaynak bilgisi", "text", "")],
            "Adreste {z}, {x} ve {y} bulunmalı. Servisin kullanım koşullarına uy ve istediği kaynak bilgisini yaz.", "Ekle")
        if dlg.exec() == QDialog.Accepted:
            v = dlg.values()
            ok, layer = self._try(lambda: online.xyz(v["name"].strip() or "Altlık", v["url"], v["zmax"], v["attribution"].strip()))
            if ok:
                self.add_layers([layer])

    def _choose(self, title, entries):
        """entries: (gösterilen ad, veri); seçilen veri ya da None."""
        dlg = FormDialog(self, title, [("pick", "Katman", "choice", entries)], ok="Ekle")
        return dlg.values()["pick"] if dlg.exec() == QDialog.Accepted else None

    def add_wms(self):
        url = self.ask_url("WMS katmanı", "WMS adresi:")
        if url:
            def pick(entries):
                e = self._choose("WMS katmanı", [(e[1], e) for e in entries])
                ok, layer = self._try(online.wms, url, e) if e else (False, None)
                if ok:
                    self.add_layers([layer])
            self.run("Sunucu sorgulanıyor…", lambda: online.wms_layers(url), pick)

    def add_wmts(self):
        url = self.ask_url("WMTS katmanı", "WMTS tanım (GetCapabilities) adresi:")
        if url:
            def pick(entries):
                e = self._choose("WMTS katmanı", [(e[1], e) for e in entries])
                if e:
                    self.add_layers([online.wmts(e, url)])
            self.run("Sunucu sorgulanıyor…", lambda: online.wmts_layers(url), pick)

    def download_osm(self, values=None):
        """Ekrandaki alanın yol, bina, iş yeri gibi verisini düzenlenebilir katmanlar olarak indirir."""
        if self.crs is None:
            return self.error("Önce haritayı veri istediğin yere getir: bir altlık ekle ve üstteki arama kutusuna yerin adını yaz.")
        if values is None:
            dlg = FormDialog(self, "OpenStreetMap verisi indir", [
                ("themes", "Konular", "checks", [(n, n, n in ("Yollar", "Binalar")) for n in osm.THEMES]),
                ("own", osm.OWN, "text", ""),
                ("path", "Dosya", "save", (tools.free_path(self.folder(), "openstreetmap", ".gpkg"), "GeoPackage (*.gpkg)"))],
                f"Ekrandaki alanın verisi iner (en fazla {osm.MAX_AREA} km²). “{osm.OWN}” için OpenStreetMap etiketini yaz; örnek: amenity=school. "
                "Alanın sınırları OpenStreetMap'in genel sunucusuna gönderilir. Veriyi gönüllüler girer; eksik ya da eski olabilir.", "İndir")
            if dlg.exec() != QDialog.Accepted:
                return None
            values = dlg.values()
        ok, box = self._try(lambda: catalog.region(shapely.box(*self.canvas.extent()), self.crs).bounds)
        if not ok:
            return None
        stop, path = threading.Event(), values["path"]

        def work():
            names = osm.download(box, values["themes"], path, values["own"], values.get("server", osm.SERVER), deepui._reporter(self, stop))
            return [core.open_vector(path, n) for n in names]

        def done(layers):
            for l in layers:
                l.attribution = "© OpenStreetMap katkıcıları"
            self.add_layers(layers)
            self.message.setText(f"{len(layers)} katman, {sum(len(l.gdf) for l in layers):,} nesne indirildi.".replace(",", "."))
        return self.run("OpenStreetMap sunucusuna soruluyor…", work, done, cancel=stop.set)

    def add_wfs(self):
        url = self.ask_url("WFS katmanı", "WFS adresi:")
        if url:
            def pick(entries):
                name = self._choose("WFS katmanı", entries)
                if name:
                    self.run("Nesneler indiriliyor…", lambda: online.wfs(url, name), done)

            def done(layer):
                self.add_layers([layer])
                if len(layer.gdf) >= 20000:
                    self.error("Yalnızca ilk 20.000 nesne indirildi.")
            self.run("Sunucu sorgulanıyor…", lambda: online.wfs_layers(url), pick)

    # --- sayfa düzeni
    def project_name(self):
        return Path(self.project_path).stem if self.project_path else ""

    def new_layout(self):
        dlg = FormDialog(self, "Yeni sayfa düzeni", [
            ("name", "Ad", "text", f"Pafta {len(self.layouts) + 1}"), ("title", "Başlık", "text", self.project_name()),
            ("page", "Sayfa", "choice", [(p, p) for p in ("A4", "A3", "A2", "A1", "A0", "A5")]),
            ("portrait", "Dikey", "check", False)], ok="Oluştur")
        if dlg.exec() == QDialog.Accepted:
            v = dlg.values()
            layout = lay.default(v["name"].strip() or "Pafta", v["title"].strip(), self.canvas.extent(), v["page"], v["portrait"],
                                 self.maps[self.map_index].name)
            self.layouts.append(layout)
            self.touch()
            self.open_layout(layout)

    def open_layout(self, layout):
        win = next((w for w in self.layout_windows if w.layout_ is layout), None)
        if win is None:
            win = LayoutWindow(self, layout)
            self.layout_windows.append(win)
        win.show()
        win.raise_()
        win.refresh_items()
        return win

    def _close_layouts(self):
        for w in self.layout_windows:
            w.close()
            w.deleteLater()
        self.layout_windows = []

    def _fill_layouts(self):
        self.layout_menu.clear()
        if not self.layouts:
            self.layout_menu.addAction("Henüz sayfa düzeni yok").setEnabled(False)
        for layout in self.layouts:
            sub = self.layout_menu.addMenu(layout["name"])
            sub.addAction("Aç", lambda l=layout: self.open_layout(l))
            sub.addAction("Sil", lambda l=layout: self.delete_layout(l))

    def delete_layout(self, layout):
        if self.confirm(f"“{layout['name']}” sayfa düzeni silinsin mi? Bu işlem geri alınamaz."):
            for w in [w for w in self.layout_windows if w.layout_ is layout]:
                w.close()
                w.deleteLater()
                self.layout_windows.remove(w)
            self.layouts[:] = [l for l in self.layouts if l is not layout]
            self.touch()

    # --- çıktı
    def export_map(self):
        if not self.layers:
            return self.error("Önce bir katman aç.")
        dlg = FormDialog(self, "Harita çıktısı al", [
            ("title", "Başlık", "text", Path(self.project_path).stem if self.project_path else ""),
            ("page", "Sayfa", "choice", [("A4 yatay", "A4"), ("A3 yatay", "A3")])],
            "Ekrandaki alan; lejant, kuzey oku ve ölçekle birlikte sayfaya yerleştirilir.", "Dosya seç…")
        if dlg.exec() != QDialog.Accepted:
            return None
        path, chosen = QFileDialog.getSaveFileName(self, "Çıktıyı kaydet", "harita.pdf", "PDF (*.pdf);;PNG (*.png)")
        if not path:
            return None
        if Path(path).suffix.lower() not in (".pdf", ".png"):
            path += ".png" if "png" in chosen else ".pdf"
        try:
            errors = self.write_map(path, **dlg.values())
        except core.PaftaError as exc:
            return self.error(str(exc))
        self.message.setText(f"Çıktı kaydedildi: {path}")
        return self.error("Bazı katmanlar çizilemedi:\n" + "\n".join(errors)) if errors else None

    def write_map(self, path, title="", page="A4"):
        layout = lay.default(title or "Harita", title, self.canvas.extent(), page)
        return lay.export(layout, path, [l.snapshot() for l in self.layers], self.crs, self.project_name(), self.canvas.extent())

    # --- proje
    def ok_to_discard(self):
        if not self.modified or not (self.all_layers() or self.layouts):
            return True
        box = QMessageBox(QMessageBox.Question, "Pafta", "Projedeki değişiklikler kaydedilsin mi?", parent=self)
        save = box.addButton("Kaydet", QMessageBox.AcceptRole)
        drop = box.addButton("Kaydetme", QMessageBox.DestructiveRole)
        box.addButton("Vazgeç", QMessageBox.RejectRole)
        box.exec()
        if box.clickedButton() is save:
            return self.save_project()
        return box.clickedButton() is drop

    def extra(self):
        """Projeyle saklanan kurallar, iş akışları ve yer imleri."""
        return self.share.state() | {"yer_imleri": self.marks}

    def _fresh(self):
        """Çalışma kaydedildi ya da bırakıldı: eski yedekler gereksiz."""
        if self.autosave:
            self.autosave.clear()
        if self.recovered:
            self.recovered.drop()
            self.recovered = None

    def start_autosave(self, root):
        """Otomatik kaydı başlatır; yarım kalmış oturum varsa geri açmayı önerir."""
        self.autosave = recovery.AutoSave(self, root)
        self.autosave.failed.connect(lambda t: self.message.setText(f"Otomatik kayıt yapılamadı: {t}"))
        found = recovery.unfinished(root, self.autosave.folder)
        if not found:
            return
        box = QMessageBox(QMessageBox.Question, "Pafta", "Pafta son kullanımda düzgün kapanmamış. Kaydedilmemiş çalışma bulundu:\n\n"
                          + "\n".join(f.text() for f in found[:5]) + "\n\nEn yenisi geri açılsın mı?", parent=self)
        yes = box.addButton("Geri aç", QMessageBox.AcceptRole)
        box.addButton("Daha sonra", QMessageBox.RejectRole)
        no = box.addButton("Hepsini sil", QMessageBox.DestructiveRole)
        box.exec()
        for f in found[1:] if box.clickedButton() is yes else found:
            f.drop() if box.clickedButton() is no else f.later()
        if box.clickedButton() is yes:
            self.open_project(str(found[0].path), found[0])

    def new_project(self):
        if self.ok_to_discard():
            self._close_layouts()
            self.maps, self.map_index = [MapDoc("Harita 1")], 0
            self.project_path, self.modified, self.layouts = None, False, []
            self.history.drop()
            self.log.load([])
            self.share.restore({})
            self.marks = []
            self._fresh()
            self._tabs()
            self.sync()

    def open_project(self, path=None, recovered=None):
        if not self.ok_to_discard():
            return
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Proje aç", "", "Pafta projesi (*.pafta)")
        if not path:
            return
        for server in core.project_servers(path):
            if server not in postgis.PASSWORDS:
                self.ask_server(server)

        def show(result):
            self._close_layouts()
            maps, missing, self.layouts, active = result
            self.maps, self.map_index = [MapDoc(*m) for m in maps], active
            self.history.drop()
            self.log.load(core.project_history(path))
            self.share.restore(core.project_extra(path))
            self.marks = places.clean(core.project_extra(path).get("yer_imleri"))
            for layer in self.all_layers():
                layer.history = self.history
            if recovered is None:
                self.project_path, self.modified = str(path), False
                self._fresh()
            else:                               # yedekten: asıl dosyaya henüz yazılmadı
                self.project_path, self.modified, self.recovered = recovered.project, True, recovered
                self.changes += 1
            self.show_map(active, keep=False)
            if missing:
                self.error("Açılamayan katmanlar var. Projeyi bu haliyle kaydedersen projeden çıkarılırlar:\n\n"
                           + "\n".join(missing))
        self.run("Proje açılıyor…", lambda: core.load_maps(path), show)

    def save_project(self, ask=False):
        path = self.project_path
        if ask or not path:
            path, _ = QFileDialog.getSaveFileName(self, "Projeyi kaydet", "proje.pafta", "Pafta projesi (*.pafta)")
            if not path:
                return False
            if not path.lower().endswith(".pafta"):
                path += ".pafta"
        try:
            self.maps[self.map_index].view = list(map(float, self.canvas.extent()))
            first, *rest = self.maps
            core.save_project(path, first.layers, first.crs, first.view, self.layouts, first.name,
                              [(m.name, m.layers, m.crs, m.view) for m in rest], self.map_index, self.log.entries, self.extra())
        except (core.PaftaError, OSError) as exc:
            self.error(f"Proje kaydedilemedi.\n{exc}")
            return False
        self.project_path, self.modified = path, False
        self._fresh()
        self._title()
        self.message.setText("Proje kaydedildi")
        return True

    def closeEvent(self, e):
        if self._job or self.python.job:
            self.error("Bir işlem sürüyor. Bitince kapatabilirsin.")
            e.ignore()
        elif self.ok_to_discard():
            self._fresh()
            if self.autosave:
                self.autosave.close()
            self.canvas.stop()
            self.share.stop()
            if self.guide is not None:
                self.guide.close()
            e.accept()
        else:
            e.ignore()


def plugin_folder():
    return Path(QStandardPaths.writableLocation(QStandardPaths.GenericDataLocation)) / "Pafta" / "eklentiler"


def approved_plugins(text):
    """Ayarlardaki {dosya adı: onaylanan içeriğin özeti}"""
    try:
        found = json.loads(text or "{}")
        return found if isinstance(found, dict) else {}
    except (TypeError, ValueError):
        return {}


def copy_layer(layer):
    """Aynı veriyi ve görünümü taşıyan bağımsız katman."""
    new = copy.copy(layer)
    new.selected, new._cache, new._drawn = layer.selected.copy(), {}, {}
    new.cats, new.grad, new.symbol = copy.deepcopy(layer.cats), copy.deepcopy(layer.grad), copy.deepcopy(layer.symbol)
    return new


def self_test():
    """Paketlenmiş uygulamanın veri, koordinat ve çizim bileşenlerini dener."""
    import tempfile

    import rasterio

    app = QApplication(sys.argv)  # noqa: F841
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp = Path(tmp)
        data = gpd.GeoDataFrame({"ad": ["Işık"], "n": [5]}, geometry=[shapely.box(5e5, 44e5, 5e5 + 100, 44e5 + 100)], crs=5254)
        for name in ("t.gdb", "t.gpkg", "t.shp"):
            core.export(data, tmp / name, "t")
        layer = core.open_vector(tmp / "t.gdb", "t")
        assert layer.gdf["ad"][0] == "Işık" and layer.gdf.to_crs(4326).crs.to_epsg() == 4326
        assert len(core.buffer(layer.gdf, 10)) == 1
        with rasterio.open(tmp / "t.tif", "w", driver="GTiff", width=20, height=20, count=1, dtype="float32",
                           crs="EPSG:5254", transform=rasterio.transform.from_origin(5e5 - 50, 44e5 + 150, 10, 10)) as dst:
            dst.write(np.ones((20, 20), "float32"), 1)
        win = MainWindow()
        win.open_guide("Tampon bölge oluşturma")
        assert win.guide.guide.search("binaların çevresine tampon")[0][0].title == "Tampon bölge oluşturma"
        guideui.save_pdf(win.guide.guide, tmp / "k.pdf")
        assert (tmp / "k.pdf").stat().st_size > 100_000
        win.guide.close()
        win.add_layers([core.open_raster(tmp / "t.tif"), layer])
        assert win.write_map(str(tmp / "t.pdf"), title="Deneme") == []
        assert (tmp / "t.pdf").stat().st_size > 5000
        layer.graduate("n")
        page = lay.default("Pafta 1", "{pafta}", win.canvas.extent())
        page["series"] = {"layer": layer.name, "field": "ad", "margin": 10}
        assert lay.export(page, str(tmp / "s.pdf"), win.layers, win.crs) == []
        assert (tmp / "s.pdf").stat().st_size > 5000
        plane = np.add.outer(np.arange(20.0), np.arange(20.0))
        with rasterio.open(tmp / "t.tif", "r+") as dst:
            dst.write(plane.astype("float32"), 1)
        dem, spots = core.open_raster(tmp / "t.tif"), core.Layer("n", core.centroid(core.buffer(data, 10)))
        for key, values in {"slope": {"unit": "derece", "z": 1.0}, "accumulation": {}, "contours": {"interval": 5.0, "base": 0.0, "smooth": 1.0},
                            "cost": {"v": spots, "t": spots}, "distance": {"v": spots, "cell": 10.0, "margin": 50.0}}.items():
            assert tools.execute("raster_" + key, values if key == "distance" else {"r": dem, **values}, str(tmp / f"{key}.tif"))
        pts = data.sample(4, replace=True).reset_index(drop=True).set_geometry(shapely.points([5e5, 5e5, 5e5 + 90, 5e5 + 80], [44e5, 44e5 + 90, 44e5, 44e5 + 80]), crs=5254)
        for method in raster.INTERPOLATION:
            raster.interpolate(core.Layer("p", pts), tmp / "i.tif", "n", 10.0, method)
        raster.density(core.Layer("p", pts), tmp / "y.tif", 10.0, 50.0)
        m = mdl.new()
        m["inputs"].append({"id": "g", "label": "g", "kind": "vector", "value": None})
        m["steps"].append({"id": "s", "label": "s", "tool": "buffer", "values": {"a": {"from": "g"}, "metres": 5.0}, "keep": True})
        ModelWindow(win, m).view.grab()
        api = script.Api(folder=tmp)
        api.ekle(copy_layer(layer), "g")
        exec(mdl.to_python(m), {"pafta": api})
        assert api.katmanlar() == ["g", "s"]
        import onnxruntime  # noqa: F401 - pakette bulunduğunu denetler
        bands = tmp / "b.tif"
        with rasterio.open(bands, "w", driver="GTiff", width=20, height=20, count=4, dtype="uint8", crs="EPSG:5254",
                           transform=rasterio.transform.from_origin(5e5, 44e5 + 200, 10, 10)) as dst:
            dst.write(np.random.default_rng(0).integers(1, 100, (4, 20, 20)).astype("uint8") + (np.arange(20) // 10 * 120).astype("uint8"))
        image = core.open_raster(bands)
        spots = core.Layer("e", gpd.GeoDataFrame({"s": ["a", "b"]}, geometry=[shapely.box(5e5, 44e5, 5e5 + 90, 44e5 + 200),
                                                                             shapely.box(5e5 + 110, 44e5, 5e5 + 200, 44e5 + 200)], crs=5254))
        for n, method in enumerate(imagery.CLASSIFIERS):
            assert len(imagery.classify(image, tmp / f"s{n}.tif", spots, "s", method).raster_classes) == 2
        imagery.cluster(image, tmp / "k.tif", 2)
        assert len(imagery.segment(image, 40))
        from . import spectrallib
        assert len(spectrallib.names()) > 200      # tayf kitaplığı pakette
        imagery.georeference(image, tmp / "g.tif", [[0, 0], [20, 0], [0, 20], [20, 20]], [[0, 20], [20, 21], [0, 0], [20, 0]], win.crs,
                             "ince levha (esnek)")
        for name, more in (("route", {"stops": "pts", "mode": "return"}), ("service", {"places": "pts", "breaks": "1; 2"}),
                           ("allocate", {"demand": "pts", "sites": "pts2", "goal": "cover", "count": 1, "limit": 5})):
            line = core.Layer("yol", gpd.GeoDataFrame({"ad": ["Uzun Cadde"]}, geometry=[shapely.LineString([(5e5, 44e5), (5e5 + 900, 44e5)])], crs=5254))
            dots = {"pts": pts.head(3), "pts2": pts.tail(2)}
            assert tools.execute("net_" + name, {"net": line, **{k: core.Layer(v, dots[v]) if v in dots else v for k, v in more.items()}})
        (tmp / "k.osm").write_text('<osm version="0.6"><node id="1" lat="39.9" lon="32.8" version="1"/><node id="2" lat="39.9" lon="32.81" version="1"/>'
                                   '<way id="3" version="1"><nd ref="1"/><nd ref="2"/><tag k="highway" v="primary"/></way></osm>')
        assert core.open_vector(tmp / "k.osm", osm.ROADS).gdf["hız"][0] == 70
        import laspy
        head = laspy.LasHeader(point_format=3, version="1.2")
        head.scales, head.offsets = [0.01] * 3, [5e5, 44e5, 0]
        las = laspy.LasData(head)
        las.x, las.y = np.meshgrid(5e5 + np.arange(40.0), 44e5 + np.arange(40.0))[0].ravel(), np.repeat(44e5 + np.arange(40.0), 40)
        las.z, las.classification = 100 + (np.arange(1600) % 40) * 0.1, np.full(1600, 2, "uint8")
        las.write(str(tmp / "n.laz"))
        points = core.open_vector(tmp / "n.laz")
        ground = tools.execute("3d_cloud_dtm", {"cloud": points, "cell": 2}, str(tmp / "n.tif"))[0]
        from . import scene3d
        block = core.Layer("b", gpd.GeoDataFrame({"kat": [5]}, geometry=[shapely.box(5e5 + 10, 44e5 + 10, 5e5 + 30, 44e5 + 30)], crs=5254))
        solid = scene3d.prepare([block], core.parse_crs(5254), (5e5, 44e5, 5e5 + 40, 44e5 + 40), None, detail=20, image=64)
        assert ground.raster and len(solid.meshes) == 1
        try:
            scene = scene3d.Scene()
        except core.PaftaError as exc:      # ekran kartı olmayan bilgisayar
            assert "--3b-zorunlu" not in sys.argv, str(exc)
        else:
            scene.load(solid)
            scene.reset()
            assert len(np.unique(scene.image(120, 90).reshape(-1, 3), axis=0)) > 5
            scene.export(tmp / "s.gltf")
            scene.close()
        from . import flight, meshmodel
        for ext in ("mp4", "gif"):
            film = flight.Film(tmp / f"uçuş.{ext}", 160, 120)
            for i in range(5):
                film.add(np.full((120, 160, 3), 40 * i, "uint8"))
            film.close()
            assert (tmp / f"uçuş.{ext}").stat().st_size > 300
        high = np.zeros((30, 30))
        high[10:20, 10:20] = 5
        v, f = meshmodel.triangulate(high, 1.0, 500)
        meshmodel.write_glb(tmp / "m.glb", [(v, f, v[:, :2] / 30, np.full((8, 8, 3), 90, "uint8"))], 5254, (5e5, 44e5, 0))
        assert meshmodel.is_model(core.open_vector(tmp / "m.glb"))
        import DracoPy
        cube = DracoPy.decode(DracoPy.encode(v, f))
        assert len(cube.faces) == len(f)
        import ifcopenshell
        import ifcopenshell.geom
        import ifcopenshell.util.element
        ifc = ifcopenshell.file(schema="IFC4")
        ifc.createIfcWall(ifcopenshell.guid.new(), None, "Duvar")
        assert ifc.by_type("IfcWall") and ifcopenshell.geom.settings() is not None
        from . import citymodel, field, photos
        house = core.Layer("ev", gpd.GeoDataFrame({"kat": [2]}, geometry=[shapely.box(5e5, 44e5, 5e5 + 9, 44e5 + 9)], crs=5254))
        assert citymodel.write(house, tmp / "ev.city.json", 6.0) == 1 and len(core.open_vector(tmp / "ev.city.json").gdf) == 3
        assert photos.look(np.zeros((40, 80, 3), "uint8"), 10, 5, 90, 32, 24).shape == (24, 32, 3)
        saha = field.Collector("Deneme", field.parse("ad, durum: iyi/kötü"), tmp / "saha", 0)
        try:
            import ssl
            import urllib.request
            loose = ssl.create_default_context(cafile=str(field.store()))
            with urllib.request.build_opener(urllib.request.ProxyHandler({}), urllib.request.HTTPSHandler(context=loose)).open(saha.url, timeout=10) as r:
                assert "Deneme" in r.read().decode()
        finally:
            saha.stop()
        import segno
        assert segno.make(saha.url).symbol_size()[0] > 20
        r = np.random.default_rng(0)
        a, b = r.normal(size=80), r.normal(size=80)
        many = core.Layer("i", gpd.GeoDataFrame({"a": a, "b": b, "y": a - b + r.normal(size=80) * .1, "s": np.where(a > 0, "x", "z"), "t": pd.Timestamp("2024-01-01") + pd.to_timedelta(np.arange(80) * 3, "D")},
                                                geometry=shapely.points(r.uniform(0, 900, (80, 2)) + [5e5, 44e5]), crs=5254))
        for name, more in (("hot", {"field": "y"}), ("lisa", {"field": "y", "tries": 99}), ("groups", {"fields": ["a", "b"], "count": 3}), ("density", {"method": "HDBSCAN", "least": 5}),
                           ("regress", {"y": "y", "fields": ["a", "b"]}), ("gwr", {"y": "y", "fields": ["a"]}), ("forest", {"y": "s", "fields": ["a"]}), ("emerging", {"time": "t", "cell": 200})):
            assert tools.execute("stat_" + name, {"layer": many, **more})
        for kind in ("ordinary", "bayes", "co"):
            assert tools.execute("stat_krige", {"v": many, "field": "y", "cell": 50, "kind": kind, "v2": many, "field2": "a"}, str(tmp / f"kr_{kind}.tif"))[0].raster
        m["inputs"][0]["each"] = {"by": "s"}
        m["steps"][0]["when"] = {"of": "g", "measure": "count", "field": "", "op": ">", "value": "0"}
        assert len(mdl.run(m, {"g": many}, str(tmp))[0].gdf) == 80
        win.layers, win.crs = [many], many.crs
        win.sync(0)
        chart = win.open_chart()
        for i in range(chart.kind.count()):
            chart.kind.setCurrentIndex(i)
            chart.view.grab()
            assert chart.plot is not None, chart.view.error
        for name in ("g.png", "g.svg"):
            chart.save_image(str(tmp / name))
            assert (tmp / name).stat().st_size > 500
        chart.close()
        win.show()
        win.time.toggle(True)
        from PIL import Image
        shots = [Image.fromarray(s) for s in win.time.frames()()]
        shots[0].save(tmp / "z.gif", save_all=True, append_images=shots[1:])
        assert len(shots) > 3 and (tmp / "z.gif").stat().st_size > 500
        win.time.toggle(False)
        from urllib.request import ProxyHandler, build_opener
        from . import convert, package, quality, server, webmap, workflow
        small = core.Layer("p", many.gdf.drop(columns="t"))
        assert webmap.write(tmp / "h.html", "Harita", [small], small.crs, small.gdf.total_bounds.tolist()) > 1000
        site = server.Publisher("Harita", [small], small.crs, small.gdf.total_bounds.tolist(), 0)
        with build_opener(ProxyHandler({})).open(site.url + "ogc/collections?f=json", timeout=20) as r:
            assert r.status == 200
        site.stop()
        flow = workflow.new("Akış")
        flow["steps"].append(workflow.step("Bir"))
        package.pack(tmp / "p.paftapaket", "p", [("Harita", [small], small.crs, None)], extra={"workflows": [flow]})
        opened = package.unpack(tmp / "p.paftapaket", tmp / "paket")
        assert workflow.clean(core.project_extra(opened)["workflows"])[0]["steps"][0]["title"] == "Bir"
        assert len(quality.run([small], [quality.rule("p", "codes", field="s", values="x")], small.crs)[0])
        for ext in (".xlsx", ".kml", ".dxf"):
            core.export(small.gdf, tmp / f"d{ext}")
        (tmp / "yeni").mkdir()
        assert not convert.convert_files([tmp / "d.kml"], tmp / "yeni", ".gpkg")[1]
        way = core.Layer("y", gpd.GeoDataFrame({"ad": ["D1"], "kat": [0]}, geometry=[shapely.LineString([(5e5, 44e5), (5e5 + 3000, 44e5)])], crs=5254))
        measured = tools.execute("sector_route_create", {"lines": way, "id": "ad"})[0]
        assert len(tools.execute("sector_route_stations", {"routes": measured, "id": "ad"})[0].gdf) == 4
        assert len(tools.execute("sector_ols", {"runway": way})[0].gdf) > 6
        assert len(tools.execute("sector_sheets", {"name": "I29-a1"})[0].gdf) == 1
        assert tools.execute("sector_seabed", {"r": core.open_raster(str(tmp / "kr_ordinary.tif")), "fine": 2, "broad": 4}, str(tmp / "taban.tif"))[0].raster_classes
        import torch
        from . import classtools, deep
        torch.set_num_threads(2)
        dots = np.full((3, 256, 256), 90, "uint8")
        squares = [(x, y) for x in range(12, 240, 36) for y in range(12, 240, 36)]
        for x, y in squares:
            dots[:, y:y + 14, x:x + 14] = 220
        with rasterio.open(tmp / "kare.tif", "w", driver="GTiff", width=256, height=256, count=3, dtype="uint8", crs="EPSG:5254", transform=rasterio.transform.from_origin(5e5, 44e5, 1, 1)) as dst:
            dst.write(dots)
        photo = core.open_raster(str(tmp / "kare.tif"))
        marks = core.Layer("k", gpd.GeoDataFrame({"s": ["kare"] * len(squares)}, geometry=[shapely.box(5e5 + x, 44e5 - y - 14, 5e5 + x + 14, 44e5 - y) for x, y in squares], crs=5254))
        for task in (deep.OBJECT, deep.PIXEL):
            deep.train(photo, marks, "s", tmp / f"{task}.onnx", task, epochs=1, size="Hafif (hızlı)", tile=64)
        tools.execute("image_detect", {"r": photo, "model": str(tmp / f"{deep.OBJECT}.onnx"), "confidence": 90})
        assert len(classtools.areas(tools.execute("image_pixels", {"r": photo, "model": str(tmp / f"{deep.PIXEL}.onnx")}, str(tmp / "dp.tif"))[0])) == 2
        import cv2
        from . import drone
        spots = (np.random.default_rng(0).random((60, 80)) * 255).astype("u1").repeat(8, 0).repeat(8, 1)
        cv2.imwrite(str(tmp / "foto.jpg"), spots)
        photo = drone.read_photo(tmp / "foto.jpg")
        drone._features(photo, 640)
        assert len(photo.keys) > 500 and np.isnan(photo.lat) and droneui.DroneDialog(win).quality.count() == len(drone.QUALITY)
        square = core.Layer("kare", data)
        for symbol in ({"kind": "yoğunluk", "fields": [["n", "#d7301f"]], "per": .01, "dot": 3}, {"kind": "pasta", "fields": [["n", "#d7301f"]], "size": 40, "scaled": True}):
            square.symbol = diagrams.check(square, symbol)
            page = lay.default("d", "", (5e5, 44e5, 5e5 + 100, 44e5 + 100))
            assert lay.export(page, str(tmp / "k.pdf"), [square], square.crs) == []
        assert pdfmap.convert(tmp / "k.pdf", tmp / "k.tif", 1, 60)      # konumlu PDF yazıldı ve geri açıldı
        assert tilepack.build([square], (5e5, 44e5, 5e5 + 100, 44e5 + 100), square.crs, tmp / "k.mbtiles", 16, 17)[0] and core.open_raster(tmp / "k.mbtiles").raster
        from scipy.io import netcdf_file
        with netcdf_file(tmp / "hava.nc", "w") as f:
            for name, values, unit in (("time", [0, 1, 2], "days since 2024-01-01"), ("lat", [38, 39, 40], "degrees_north"), ("lon", [30, 31, 32, 33], "degrees_east")):
                f.createDimension(name, len(values))
                v = f.createVariable(name, "f8", (name,))
                v[:], v.units = values, unit
            v = f.createVariable("t2m", "f4", ("time", "lat", "lon"))
            v[:], v.units = 280, "K"
        climate.convert(climate.variables(tmp / "hava.nc")[0], tmp / "hava.tif")
        lots = core.Layer("parsel", gpd.GeoDataFrame({"no": ["1", "2"]}, geometry=[shapely.box(5e5 + 50 * i, 44e5, 5e5 + 50 * i + 50, 44e5 + 40) for i in (0, 1)], crs=square.crs))
        site = core.Layer("sınır", gpd.GeoDataFrame(geometry=[shapely.box(5e5, 44e5, 5e5 + 100, 44e5 + 40)], crs=square.crs))
        block = core.Layer("ada", gpd.GeoDataFrame(geometry=[shapely.box(5e5, 44e5, 5e5 + 100, 44e5 + 30)], crs=square.crs))
        got = tools.execute("survey_zoning", {"parcels": lots, "boundary": site, "blocks": block, "name": "no"})
        assert got[0].gdf["alan"].tolist() == [1500, 1500] and len(sketch.draw(got[0], "parsel")) == 3
        assert len(core.open_raster(tmp / "hava.tif").moments()) == 3
        slope = np.add.outer(np.arange(60) * -.2, np.abs(np.arange(60) - 30) * 1.0).astype("float32") + 50
        with rasterio.open(tmp / "vadi.tif", "w", driver="GTiff", width=60, height=60, count=1, dtype="float32", crs="EPSG:5254", transform=rasterio.transform.from_origin(5e5, 44e5, 10, 10)) as dst:
            dst.write(slope, 1)
        hill = core.open_raster(str(tmp / "vadi.tif"))
        wet = tools.execute("hazard_rising", {"r": hill}, str(tmp / "su.tif"))[0]
        assert flood.extent(wet, 50).area.iloc[0] > 0 and tools.execute("hazard_landforms", {"r": hill, "reach": 150.0}, str(tmp / "yer.tif"))[0].raster_classes
        fixer = demedit.Session(demedit.copy(hill, str(tmp / "duz.tif")).raster)
        assert fixer.change(shapely.box(5e5 + 100, 44e5 - 200, 5e5 + 200, 44e5 - 100), "fill") and fixer.undo()
        import psycopg
        assert psycopg.pq.__impl__ == "binary"
        win.canvas.stop()


def self_test_models():
    """Hazır modelleri gerçekten indirir ve yapay bir görüntüde çalıştırır."""
    import tempfile
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    from . import cloudnet, outline
    QCoreApplication([])
    lines = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp = Path(tmp)
        r = np.random.default_rng(0)
        im = np.array([90, 125, 75.0])[:, None, None] + r.normal(0, 6, (3, 600, 600))
        im[:, 200:320, 240:420] = np.array([190, 90, 70])[:, None, None] + r.normal(0, 4, (3, 120, 180))
        with rasterio.open(tmp / "g.tif", "w", driver="GTiff", width=600, height=600, count=3, dtype="uint8", crs="EPSG:32635", transform=from_origin(5e5, 44e5, .1, .1)) as d:
            d.write(np.clip(im, 0, 255).astype("uint8"))
        photo = core.open_raster(tmp / "g.tif")
        for key, e in zoo.ALL.items():
            t = time.time()
            zoo.install(key)
            lines.append(f"{e.title}: indi ve hazırlandı, {time.time() - t:.0f} sn")
        tools.execute("image_land", {"r": photo}, str(tmp / "a.tif"))
        found = tools.execute("image_trees", {"r": photo})[0]
        tools.execute("image_cars", {"r": photo})
        shape, sure = outline.View(photo, 5e5 + 30, 44e5 - 30, 60).outline([(5e5 + 33, 44e5 - 26, True)])
        lines.append(f"ağaç: {len(found.gdf)}, sınır alanı: {shape.area:.0f} m² (gerçek 216), güven {sure:.2f}")
        assert abs(shape.area - 216) < 20
        try:
            got = f"{len(tools.execute('image_words', {'r': photo, 'text': 'bina, sera'})[0].gdf)} aday"
        except core.PaftaError as exc:          # yapay görüntüde aday çıkmaması hata değildir
            assert "bulunamadı" in str(exc), exc
            got = "aday yok"
        lines.append(f"yazıyla arama: çalıştı, {got}")
        import laspy
        xy = np.stack(np.meshgrid(np.arange(0, 60, .3), np.arange(0, 60, .3)), -1).reshape(-1, 2) + r.uniform(0, .2, (40000, 2))
        roof = (np.abs(xy - 30) < (10, 6)).all(1)
        las = laspy.LasData(laspy.LasHeader(point_format=6, version="1.4"))
        las.x, las.y, las.z = 5e5 + xy[:, 0], 44e5 + xy[:, 1], 100 + 7 * roof + r.normal(0, .02, 40000)
        las.return_number = las.number_of_returns = np.ones(40000, "uint8")
        las.intensity = r.integers(400, 600, 40000)
        las.write(tmp / "n.las")
        cloudnet.classify(tmp / "n.las", tmp / "s.las")
        kind = np.asarray(laspy.read(tmp / "s.las").classification)
        ground, top = (kind[~roof] == 2).mean(), (kind[roof] == 6).mean()
        lines.append(f"nokta bulutu: zeminin %{100 * ground:.0f}'i, çatının %{100 * top:.0f}'i doğru")
        assert ground > .9
    return "\n".join(lines)


def self_test_online():
    """HTTPS üzerinden tek bir altlık karosu ister."""
    from PySide6.QtGui import QImage

    app = QApplication(sys.argv)  # noqa: F841
    img = QImage(256, 256, QImage.Format_RGB32)
    img.fill(Qt.white)
    p = QPainter(img)
    size = online.WORLD / 16
    errors = render.draw_map(p, [online.xyz(*online.OSM)], core.parse_crs(3857), (size * 3, size * 4, size * 5, size * 6), 256, 256)
    p.end()
    assert errors == [] and len({img.pixel(x, y) for x in range(0, 256, 8) for y in range(0, 256, 8)}) > 5, errors


def self_test_osm():
    """OpenStreetMap'in genel sunucusundan küçük bir alanın verisini indirir."""
    import tempfile
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        path = Path(tmp) / "o.gpkg"
        names = osm.download((32.850, 39.918, 32.858, 39.923), [t for t in osm.THEMES if t != osm.OWN], path)
        return "\n".join(f"{n}: {len(core.open_vector(path, n).gdf)} nesne" for n in names)


def main():
    if "--betik" in sys.argv:
        rest = sys.argv[sys.argv.index("--betik") + 1:]
        if not rest:
            return 2
        QCoreApplication([])
        folder = plugin_folder()
        approved = approved_plugins(QSettings("Pafta", "Pafta").value("eklentiler"))
        good = [folder / n for n, mark in approved.items() if (folder / n).is_file() and script.fingerprint(folder / n) == mark]
        return script.run_file(rest[0], rest[1:], good)
    if "--3b-dene" in sys.argv:
        from . import scene3d
        QCoreApplication([])
        return 0 if scene3d.trial() else 1
    if "--hazir-model-dene" in sys.argv:
        try:
            text, code = self_test_models(), 0
        except Exception:
            import traceback
            text, code = traceback.format_exc(), 1
        Path("pafta_model_deneme.log").write_text(text, encoding="utf-8")
        return code
    if "--osm-dene" in sys.argv:
        try:
            text, code = self_test_osm(), 0
        except Exception:
            import traceback
            text, code = traceback.format_exc(), 1
        Path("pafta_osm_deneme.log").write_text(text, encoding="utf-8")
        return code
    if "--self-test-online" in sys.argv:
        self_test_online()
        return 0
    if "--self-test" in sys.argv:
        try:
            self_test()
        except Exception:       # penceresiz pakette hata kutusu açılıp beklemesin
            import traceback
            Path("pafta_deneme.log").write_text(traceback.format_exc(), encoding="utf-8")
            return 1
        return 0
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setApplicationName("Pafta")
    app.setFont(QFont("Segoe UI" if sys.platform == "win32" else "DejaVu Sans", 9))
    win = MainWindow()
    win.load_plugins()
    win.show()
    win.start_autosave(plugin_folder().with_name("kurtarma"))
    if sys.argv[1:]:
        win.open_paths(sys.argv[1:])
    return app.exec()
