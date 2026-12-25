import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import re
from pathlib import Path

import geopandas as gpd
import pytest
from PySide6.QtCore import QTimer, QUrl
from PySide6.QtWidgets import QApplication, QDialogButtonBox, QToolBar
from shapely.geometry import box

from pafta import core, guide, guideui, tools, window

app = QApplication.instance() or QApplication([])
book = guide.Guide()


@pytest.fixture
def win():
    w = window.MainWindow()
    yield w
    if w.guide:
        w.guide.close()


def text(page):
    return "\n".join(page.body)


def test_every_command_and_button_in_the_guide_exists(win):
    commands = win.commands()
    buttons = {a.iconText() for bar in win.findChildren(QToolBar) for a in bar.actions()}
    for page in [*book.topics, *book.tools]:
        for m in guide.LINK.finditer(text(page)):
            assert not m[2] or m[2] in commands, (page.title, m[2])
            assert not m[3] or m[3] in buttons, (page.title, m[3])
    keys = re.findall(r"- (\S+): \[(.+?)\]", text(book.by_title["Klavye kısayolları"]))
    assert len(keys) > 20
    for key, path in keys:
        assert commands[path].shortcut().toString() == key, path


def test_quoted_labels_are_in_the_program():
    source = "\n".join(p.read_text(encoding="utf-8") for p in Path(guide.__file__).parent.glob("*.py") if not p.name.startswith("guide"))
    for page in book.topics:
        for label in re.findall("“([^”]+)”", text(page)):
            assert label in source or label in ("tekne", "tenis kortu"), (page.title, label)


def test_topics_are_complete():
    assert len(book.by_title) == len(book.topics) > 100
    for page in book.topics:
        assert page.body and page.asks and page.chapter, page.title
        assert all(t in book.by_title for t in page.near), page.title
    assert {p.tool.id for p in book.tools} == set(tools.ALL)


@pytest.mark.parametrize("ask, title", [
    ("dereye 100 metreden yakın binaları nasıl bulurum", "Konuma göre seçme"),
    ("excel tablosunu haritaya bağlamak", "İki tabloyu birleştirme (ortak sütunla)"),
    ("PARSELİ İKİYE BÖLMEK İSTİYORUM", "Nesneleri taşıma, bölme, birleştirme ve silme"),
    ("bufer", "Tampon bölge oluşturma"),
    ("uydu görüntüsü nasıl indirilir", "Uydu görüntüsü bulma ve indirme"),
    ("katmanım haritada görünmüyor", "Katman yanlış yerde görünüyor: koordinat sistemi tanımlama"),
    ("eğim haritası çıkarmak", "Eğim, bakı ve kabartma haritası"),
    ("haritayı pdf olarak kaydetmek", "Hızlı harita çıktısı (PDF, PNG)"),
    ("yanlışlıkla sildim", "Yanlış işlemi geri alma"),
    ("ncn dosyası", "Nokta listesi (NCN, TXT, CSV) açma")])
def test_search(ask, title):
    assert title in [p.title for p, _ in book.search(ask)[:2]]


def test_search_without_an_answer():
    assert book.search("") == [] and book.search("???") == [] and book.search("qwxzzk") == []


def test_markup():
    out = guide.inline("a < b `[x] > {y}` [Dosya > Veri aç] {Çiz} **kalın**")
    assert "a &lt; b" in out and "[x] &gt; {y}</code>" in out and 'href="menu:Dosya%20%3E%20Veri%20a%C3%A7"' in out and "<b>kalın</b>" in out
    assert "href" not in guide.inline("[Dosya > Veri aç] {Çiz}", live=False)


def test_window_opens_commands(win, monkeypatch):
    win.open_guide()
    g = win.guide
    g.box.setText("tampon bölge")
    assert g.list.count()
    g.box.returnPressed.emit()
    assert g.page.title == "Tampon bölge oluşturma"
    ran = []
    monkeypatch.setattr(win, "run_tool", lambda key, preset=None: ran.append(key))
    links = re.findall(r'href="(menu:[^"]+)"', book.html(g.page))
    g.view.anchorClicked.emit(QUrl(links[0]))
    g.show_page("arac-dissolve")
    assert g.open.isVisibleTo(g)
    g.open.click()
    assert ran == ["buffer", "dissolve"]
    g.view.anchorClicked.emit(QUrl("dugme:Yak%C4%B1nla%C5%9F"))
    assert win.canvas.mode == "zoom"
    g.back.click()
    assert g.page.title == "Tampon bölge oluşturma"
    g.back.click()
    assert g.page is None and not g.back.isEnabled()
    g.box.setText("qwxzzk")
    assert g.side.currentWidget() is g.none


@pytest.mark.parametrize("already", [True, False])
def test_help_beside_an_open_form(win, already):
    win.add_layers([core.Layer("alanlar", gpd.GeoDataFrame({"a": [1]}, geometry=[box(5e5, 44e5, 5e5 + 9, 44e5 + 9)], crs=5254))])
    if already:
        win.open_guide()
    seen = []

    def look():
        form = app.activeModalWidget()
        form.findChild(QDialogButtonBox).button(QDialogButtonBox.Help).click()
        found = next(w for w in app.topLevelWidgets() if isinstance(w, guideui.GuideWindow) and w.isVisible())
        seen.append((found.page.id, found is win.guide))
        found.view.anchorClicked.emit(QUrl("konu:" + book.by_title["Tampon bölge oluşturma"].id))
        seen.append(found.page.title)
        if already:
            found.view.anchorClicked.emit(QUrl("menu:Analiz%20%3E%20Kes"))      # form açıkken ikinci pencere açılmaz
            seen.append("tamamla" in found.said.text())
        form.reject()
    QTimer.singleShot(50, look)
    win.run_tool("buffer")
    assert seen[:2] == [("arac-buffer", already), "Tampon bölge oluşturma"] and all(seen)


def test_pdf(tmp_path):
    import numpy as np
    import pypdfium2
    guideui.save_pdf(book, tmp_path / "k.pdf")
    pdf = pypdfium2.PdfDocument(tmp_path / "k.pdf")
    assert 30 < len(pdf) < 200
    dark = [(np.asarray(pdf[i].render(scale=1).to_pil().convert("L")) < 128).mean() for i in range(10)]    # metin bazı bilgisayarlarda çizim olarak yazılır
    assert min(dark) > .001 and max(dark) > .01, dark
    pdf.close()
