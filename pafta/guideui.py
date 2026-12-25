"""Kılavuz penceresi: "nasıl yapılır" araması, içindekiler ve komutu doğrudan açan bağlantılar."""
from urllib.parse import unquote

from PySide6.QtCore import QMarginsF, QSize, Qt, QUrl, Signal
from PySide6.QtGui import QFont, QKeySequence, QPageLayout, QPageSize, QPdfWriter, QShortcut, QTextDocument
from PySide6.QtWidgets import (QApplication, QDialog, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox,
                               QPushButton, QSplitter, QStackedWidget, QTextBrowser, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from . import tools
from .guide import Guide

HOME = """<h2>Ne yapmak istiyorsun?</h2>
<p>Sol üstteki kutuya kendi sözlerinle yaz; adım adım anlatımı çıksın. Yazım yanlışı sorun değildir. Arama internet istemez.</p>
<p>Örnekler:</p><ul>%s</ul>
<p>Anlatımlardaki <span style="color:#14566b"><u>altı çizili</u></span> menü ve düğme adlarına tıklarsan Pafta o komutu açar.
Bir araç penceresi açıkken F1'e basarsan o aracın sayfası gelir.</p>"""
SAMPLES = ("dereye 100 metreden yakın binaları bulmak", "excel tablosunu haritaya bağlamak", "parseli ikiye bölmek", "haritayı pdf olarak kaydetmek",
           "uydu görüntüsü indirmek", "eğim haritası çıkarmak")

_guide = {}


def book():
    """Kılavuzun tek kopyası; eklenti araçları değişince yeniden kurulur."""
    mark = tuple(tools.ALL)
    if _guide.get("mark") != mark:
        _guide.update(mark=mark, guide=Guide())
    return _guide["guide"]


def save_pdf(guide, path):
    out = QPdfWriter(str(path))
    out.setTitle("Pafta Kullanım Kılavuzu")
    out.setPageLayout(QPageLayout(QPageSize(QPageSize.A4), QPageLayout.Portrait, QMarginsF(18, 18, 18, 18), QPageLayout.Millimeter))
    doc = QTextDocument()
    doc.setDefaultFont(QFont(QApplication.font().family(), 10))
    doc.setHtml(guide.book())
    doc.print_(out)


class GuideWindow(QDialog):
    """run ve press verilmezse bağlantılar yalnızca konular arasında gezer (açık bir araç penceresinin yardımı)."""

    closed = Signal()

    def __init__(self, parent=None, run=None, press=None):
        super().__init__(parent)
        self.setWindowTitle("Pafta kullanım kılavuzu")
        self.setWindowFlags(Qt.Window)
        self.resize(980, 680)
        self.guide, self.run, self.press = book(), run, press
        self.past, self.page = [], None
        self.box = QLineEdit(placeholderText="Nasıl yapılır? Örnek: parseli ikiye bölmek", clearButtonEnabled=True)
        self.tree = QTreeWidget(headerHidden=True)
        self.list = QListWidget(wordWrap=True)
        self.none = QLabel("Uygun bir anlatım bulunamadı. Başka sözlerle ya da tek sözle dene.", wordWrap=True, alignment=Qt.AlignTop, margin=10)
        self.side = QStackedWidget()
        for w in (self.tree, self.list, self.none):
            self.side.addWidget(w)
        left = QWidget()
        col = QVBoxLayout(left)
        col.setContentsMargins(0, 0, 0, 0)
        col.addWidget(self.box)
        col.addWidget(self.side)
        self.view = QTextBrowser(openLinks=False)
        self.view.setFont(QFont(self.font().family(), max(10, self.font().pointSize() + 1)))
        self.view.document().setDocumentMargin(16)
        self.view.document().setDefaultStyleSheet("li { margin-bottom: 5px; } p { margin-top: 6px; margin-bottom: 8px; } h2 { color: #14566b; }")
        self.back = QPushButton("Geri", clicked=self.go_back, autoDefault=False)
        self.home = QPushButton("Başa dön", clicked=self.go_home, autoDefault=False)
        self.pdf = QPushButton("PDF olarak kaydet…", clicked=self.save, autoDefault=False)
        self.open = QPushButton("Bu aracı aç", clicked=lambda: self._run(self.run, self.page.tool.id, tool=True), autoDefault=False)
        self.said = QLabel(wordWrap=True)
        bar = QHBoxLayout()
        for w in (self.back, self.home):
            bar.addWidget(w)
        bar.addWidget(self.said, 1)
        for w in (self.open, self.pdf):
            bar.addWidget(w)
        right = QWidget()
        col = QVBoxLayout(right)
        col.setContentsMargins(0, 0, 0, 0)
        col.addLayout(bar)
        col.addWidget(self.view)
        split = QSplitter()
        split.addWidget(left)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        split.setSizes([320, 660])
        QVBoxLayout(self).addWidget(split)
        self._contents()
        self.box.textChanged.connect(self.search)
        self.box.returnPressed.connect(lambda: self.list.count() and self.show_page(self.list.item(0).data(Qt.UserRole)))
        self.list.itemClicked.connect(lambda i: self.show_page(i.data(Qt.UserRole)))
        self.list.itemActivated.connect(lambda i: self.show_page(i.data(Qt.UserRole)))
        self.tree.itemClicked.connect(self._picked)
        self.tree.itemActivated.connect(self._picked)
        self.view.anchorClicked.connect(self._link)
        QShortcut(QKeySequence("Ctrl+F"), self, activated=lambda: (self.box.setFocus(), self.box.selectAll()))
        self.go_home()
        self.box.setFocus()

    def _contents(self):
        parents = {}
        for p in [*self.guide.topics, *self.guide.tools]:
            keys = [p.chapter, *([p.tool.group] if p.tool else [])]
            at = self.tree.invisibleRootItem()
            for k in keys:
                at = parents.get(k) or parents.setdefault(k, QTreeWidgetItem(at, [k]))
            QTreeWidgetItem(at, [p.title]).setData(0, Qt.UserRole, p.id)

    def _picked(self, item, *_):
        if item.data(0, Qt.UserRole):
            self.show_page(item.data(0, Qt.UserRole))
        else:
            item.setExpanded(not item.isExpanded())

    def ask(self, text):
        """Aramayı yazar ve en uygun sayfayı açar."""
        self.box.setText(text)
        if self.list.count():
            self.show_page(self.list.item(0).data(Qt.UserRole))

    def search(self, text):
        self.list.clear()
        if not text.strip():
            return self.side.setCurrentWidget(self.tree)
        for page, _ in self.guide.search(text):
            item = QListWidgetItem(f"{page.title}\n{'Araç · ' + page.tool.group if page.tool else page.chapter}", self.list)
            item.setData(Qt.UserRole, page.id)
            item.setSizeHint(QSize(0, 48))
            item.setToolTip(page.title)
        self.side.setCurrentWidget(self.list if self.list.count() else self.none)

    def show_page(self, key, remember=True):
        page = self.guide.pages.get(key)
        if page is None:
            return
        if remember and self.page is not page:
            self.past.append(self.page.id if self.page else None)
        self.page = page
        self.view.setHtml(self.guide.html(page, live=self.run is not None))
        self._state()

    def go_home(self):
        if self.page:
            self.past.append(self.page.id)
        self.page = None
        self.view.setHtml(HOME % "".join(f'<li><a href="ara:{s}" style="color:#14566b">{s}</a></li>' for s in SAMPLES))
        self._state()

    def go_back(self):
        key = self.past.pop() if self.past else None
        if key:
            self.show_page(key, remember=False)
        else:
            self.page = None
            self.go_home()

    def _state(self):
        self.said.clear()
        self.back.setEnabled(bool(self.past))
        self.open.setVisible(bool(self.page and self.page.tool and self.run))

    def _link(self, url: QUrl):
        kind, _, rest = url.toString(QUrl.FullyEncoded).partition(":")
        rest = unquote(rest)
        if kind == "konu":
            self.show_page(rest)
        elif kind == "ara":
            self.ask(rest)
        elif kind in ("menu", "dugme"):
            self._run(self.run if kind == "menu" else self.press, rest)

    def _run(self, how, what, tool=False):
        if QApplication.activeModalWidget() is not None:
            return self.said.setText("Önce Pafta'da açık olan pencereyi tamamla ya da kapat.")
        self.said.clear()
        how(what, tool) if how == self.run else how(what)

    def save(self):
        path, _ = QFileDialog.getSaveFileName(self, "Kılavuzu kaydet", "Pafta kullanım kılavuzu.pdf", "PDF (*.pdf)")
        if not path:
            return
        try:
            save_pdf(self.guide, path if path.lower().endswith(".pdf") else path + ".pdf")
        except OSError as exc:
            return QMessageBox.warning(self, "Pafta", f"Kaydedilemedi: {exc}")
        self.said.setText("Kılavuz kaydedildi")
