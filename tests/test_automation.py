"""Araç kutusu, geçmiş, toplu çalıştırma, model kurucu, Python penceresi ve eklentiler (arayüzle)."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
import pytest
from PySide6.QtCore import QEventLoop, QPoint, QSettings, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog
from shapely.geometry import box

from pafta import core, model, modelui, script, tools, toolui, widgets, window
from test_raster import X, Y, dem, grid, vec

app = QApplication.instance() or QApplication([])


@pytest.fixture
def win(monkeypatch, tmp_path):
    w = window.MainWindow()
    w.errors = []
    w.settings = QSettings(str(tmp_path / "ayar.ini"), QSettings.IniFormat)
    w.plugin_folder = tmp_path / "eklenti"
    monkeypatch.setattr(w, "error", w.errors.append)
    monkeypatch.setattr(widgets.FormDialog, "exec", lambda d: QDialog.Accepted)
    w.show()
    yield w
    w._job, w.python.job, w.modified = None, None, False
    for m in w.model_windows:
        m.dirty = False
        m.close()
    w.close()


def until(test, ms=20000):
    loop, timer = QEventLoop(), QTimer()
    timer.timeout.connect(lambda: test() and loop.quit())
    timer.start(5)
    QTimer.singleShot(ms, loop.quit)
    loop.exec()
    assert test()


def idle(win):
    until(lambda: win._job is None and win.python.job is None)


@pytest.fixture
def parcels():
    layer = vec(*[box(X + i * 100, Y, X + i * 100 + 100, Y + 100) for i in range(4)], n=[1, 2, 3, 4], ad=list("abcd"))
    layer.name = "Parsel"
    return layer


def test_toolbox_search(win, monkeypatch):
    ran = []
    monkeypatch.setattr(win, "run_tool", ran.append)
    box_ = toolui.Toolbox()
    box_.chosen.connect(win.run_tool)
    assert sum(box_.tree.topLevelItem(i).childCount() for i in range(box_.tree.topLevelItemCount())) == len(tools.ALL)
    box_.search.setText("tampon bol")
    box_.search.returnPressed.emit()
    assert ran == ["buffer"]
    box_.search.setText("zzz")
    assert box_.tree.topLevelItemCount() == 0
    box_.search.returnPressed.emit()


def test_history_repeats_and_survives_the_project(win, parcels, tmp_path, monkeypatch):
    win.add_layers([parcels])
    monkeypatch.setattr(widgets.FormDialog, "exec", lambda d: (d.widgets["metres"].setValue(7), QDialog.Accepted)[1])
    win.run_tool("buffer")
    idle(win)
    assert win.log.entries[0]["values"] == {"a": {"layer": "Parsel"}, "metres": 7.0, "merge": False}
    assert win.log.entries[0]["outputs"] == ["Parsel - Tampon bölge"]
    seen = []
    monkeypatch.setattr(widgets.FormDialog, "exec", lambda d: (seen.append(d.values()), QDialog.Rejected)[1])
    win.list.setCurrentRow(0)
    win.repeat_tool(win.log.entries[0])
    assert seen[0]["a"] is parcels and seen[0]["metres"] == 7
    win.project_path = str(tmp_path / "p.pafta")
    assert win.save_project()
    win.new_project()
    assert win.log.entries == []
    win.open_project(str(tmp_path / "p.pafta"))
    idle(win)
    assert len(win.log.entries) == 1 and win.log.list.count() == 1
    made = win.model_from_history(win.log.chosen())
    assert model.problems(made.model) == [] and made.model["steps"][0]["values"]["metres"] == 7


def test_failed_tool_is_logged(win, parcels):
    parcels.gdf = parcels.gdf.set_crs(None, allow_override=True)
    win.add_layers([parcels])
    win.run_tool("buffer")
    idle(win)
    assert win.log.entries[0]["error"] and win.errors and win.log.chosen() == []


def test_batch_dialog(win, tmp_path, monkeypatch):
    x, _ = grid(20, 20)
    a, b = dem(tmp_path, x - X, "a"), dem(tmp_path, x * 0, "b")
    win.add_layers([a, b])

    def accept(d):
        d._add(a.raster, a.raster)
        d.list.item(0).setCheckState(Qt.Unchecked)
        d.form.widgets["unit"].setCurrentIndex(1)
        d.folder.setText(str(tmp_path))
        return QDialog.Accepted
    monkeypatch.setattr(toolui.BatchDialog, "exec", accept)
    win.run_batch("raster_slope")
    idle(win)
    assert win.errors == [] and len(win.layers) == 4
    monkeypatch.setattr(toolui.BatchDialog, "exec", lambda d: (d._add("yok.tif", "yok.tif"), QDialog.Accepted)[1])
    win.run_batch("raster_aspect")
    idle(win)
    assert "yok.tif" in win.errors[0] and len(win.layers) > 4


def test_batch_fields_follow_the_layers(win, parcels, monkeypatch):
    other = vec(box(X, Y, X + 1, Y + 1), yalnız=[1])
    other.name = "Diğer"
    win.add_layers([parcels, other])

    def accept(d):
        for i in range(d.list.count()):
            d.list.item(i).setCheckState(Qt.Checked if d.list.item(i).text() == "Parsel" else Qt.Unchecked)
        w = d.form.widgets["field"]
        assert [w.itemText(i) for i in range(w.count())][1:] == ["n", "ad"]
        w.setCurrentIndex(2)
        return QDialog.Accepted
    monkeypatch.setattr(toolui.BatchDialog, "exec", accept)
    win.run_batch("dissolve")
    idle(win)
    assert win.errors == [] and len(win.layers[0].gdf) == 4


def test_build_and_run_a_model(win, parcels, tmp_path, monkeypatch):
    win.add_layers([parcels])
    w = win.new_model()
    forms = []
    monkeypatch.setattr(widgets.FormDialog, "exec", lambda d: (forms.pop(0)(d), QDialog.Accepted)[1])
    forms += [lambda d: d.widgets["label"].setText("Parsel"), lambda d: (d.widgets["label"].setText("mesafe"), d.widgets["kind"].setCurrentIndex(d.widgets["kind"].findData("number")),
                                                                        d.widgets["value"].setText("12,5"))]
    w.add_input()
    w.add_input()
    forms.append(lambda d: d.widgets["metres"].setText("{mesafe}"))
    w.add_tool("buffer")
    assert "bağlı değil" in w.hint.text()
    w.run()
    assert "bağlı değil" in win.errors.pop()
    forms.append(lambda d: None)
    w.add_tool("centroid")
    ids = [n["id"] for n in w.model["steps"]]
    w.tidy()
    # kutular fareyle bağlanır
    boxes = w.view.boxes
    for start, end in (("girdi1", ids[0]), (ids[0], ids[1])):
        a, b = (w.view.mapFromScene(p) for p in (boxes[start].out(), boxes[end].into() + modelui.QPointF(20, 0)))
        QTest.mousePress(w.view.viewport(), Qt.LeftButton, Qt.NoModifier, a)
        QTest.mouseMove(w.view.viewport(), QPoint((a.x() + b.x()) // 2, a.y()))
        QTest.mouseRelease(w.view.viewport(), Qt.LeftButton, Qt.NoModifier, b)
        boxes = w.view.boxes
    assert model.problems(w.model) == [], w.model
    w.connect_nodes(ids[1], ids[0])
    assert "kendine dönen" in win.errors.pop() and model.problems(w.model) == []
    w.connect_nodes("girdi2", ids[0])
    assert "{ad}" in win.errors.pop()
    # yeniden adlandırma göndermeyi bozmaz
    forms.append(lambda d: d.widgets["label"].setText("uzaklık"))
    w.edit_node("girdi2")
    assert w.model["steps"][0]["values"]["metres"] == "{uzaklık}" and model.problems(w.model) == []
    forms.append(lambda d: d.widgets["_keep"].setChecked(True))
    w.edit_node(ids[0])
    before = len(win.layers)
    forms.append(lambda d: None)
    w.run()
    idle(win)
    assert win.errors == [] and len(win.layers) == before + 2
    assert next(l for l in win.layers if l.name == "Tampon bölge").gdf.area[0] == pytest.approx(10000 + 400 * 12.5 + np.pi * 12.5**2, rel=1e-2)
    monkeypatch.setattr(modelui.QFileDialog, "getSaveFileName", lambda *a: (str(tmp_path / "iş"), ""))
    assert w.save() and model.load(tmp_path / "iş.paftamodel")["steps"] and not w.dirty
    w.export()
    assert "pafta.calistir('buffer'" in win.python.input.toPlainText()
    w.view.boxes[ids[0]].setSelected(True)
    w.delete()
    assert len(w.model["steps"]) == 1 and model.problems(w.model)
    w.undo()
    assert model.problems(w.model) == []


def test_loop_and_condition_in_the_window(win, parcels, monkeypatch, tmp_path):
    parcels.gdf["mahalle"] = ["Yalı", "Çarşı", "Yalı", "Bağ"]
    win.add_layers([parcels])
    w = win.new_model()
    forms = []
    monkeypatch.setattr(widgets.FormDialog, "exec", lambda d: (forms.pop(0)(d), QDialog.Accepted)[1])

    def put(**values):
        def fill(d):
            for k, v in values.items():
                box_ = d.widgets[k]
                box_.setText(v) if hasattr(box_, "setText") and not hasattr(box_, "setChecked") else box_.setChecked(v) if isinstance(v, bool) else box_.setCurrentIndex(box_.findData(v))
        return fill
    forms.append(put(label="Parsel", kind="vector", repeat="list"))
    w.add_input()
    assert "Her nesne için" in win.errors.pop() and w.model["inputs"] == []
    forms.append(put(label="Parsel", kind="vector", repeat="by", by="mahalle"))
    w.add_input()
    for tool, source in (("dissolve", "girdi1"), ("buffer", "adim1"), ("centroid", "adim2")):
        forms.append(lambda d: None)
        w.add_tool(tool)
        w.connect_nodes(source, w.model["steps"][-1]["id"])
    w.edit_rule()
    assert "araç kutusu seç" in win.errors.pop()
    w.view.boxes["adim2"].setSelected(True)
    forms.append(put(of="girdi1", measure="count", op=">", value="1"))
    w.edit_rule()
    w.view.scene().clearSelection()
    w.view.boxes["adim3"].setSelected(True)
    forms.append(put(after=True))
    w.edit_rule()
    assert model.problems(w.model) == [] and w.view.looped == {"girdi1", "adim1", "adim2"}
    w.tidy()
    w.grab().save(str(tmp_path / "m.png"))
    forms.append(lambda d: None)
    w.run()
    idle(win)
    assert win.errors == []
    made = {l.name: l for l in win.layers}
    assert len(made["Merkez noktaları" if "Merkez noktaları" in made else w.model["steps"][2]["label"]].gdf) == 1       # yalnızca Yalı'da birden çok parsel var
    assert list(made["Model - çalışma özeti"].gdf["durum"]) == ["özet", "atlandı", "atlandı"]
    w.view.scene().clearSelection()
    w.view.boxes["girdi1"].setSelected(True)
    w.delete()
    assert "when" not in w.model["steps"][1]


def test_python_panel(win, parcels):
    win.add_layers([parcels])
    p = win.python

    def go(text):
        p.output.clear()
        p.run(text)
        idle(win)
        return p.output.toPlainText()
    assert "\n4\n" in go("len(pafta.katman('Parsel').gdf)")
    out = go("t = pafta.calistir('buffer', a='Parsel', metres=5)\nfor i in range(2):\n    print('tur', i)\npafta.ekle(t, 'Benim')\nprint(len(pafta.katmanlar()))")
    assert "tur 1" in out and "\n2\n" in out and win.layers[0].name == "Benim"
    assert "True" in go("t.gdf is not None")  # değişkenler korunur
    assert "satır 2: 1/0" in go("x = 1\n1/0") and "ZeroDivisionError" in p.output.toPlainText()
    assert "SyntaxError" in go("for") and "Olanlar" in go("pafta.katman('yok')")
    assert win.menuBar().isEnabled() and win.canvas.isEnabled()


def test_python_can_be_stopped(win):
    win.python.run("n = 0\nwhile True:\n    n += 1")
    until(lambda: win.python.job and win.python.job.thread_id)
    assert not win.menuBar().isEnabled()
    win.run_tool("buffer")
    QTest.qWait(50)
    win.python.interrupt()
    idle(win)
    assert "Durduruldu" in win.python.output.toPlainText() and win.menuBar().isEnabled()
    win.python.run("n > 0")
    idle(win)
    assert "True" in win.python.output.toPlainText()


def test_plugins_need_approval(win, monkeypatch):
    marker = win.plugin_folder / "calisti.txt"
    code = script.EXAMPLE + f"\nopen({str(marker)!r}, 'a').write('x')\n"
    try:
        def install(d):
            d._put("deneme.py", code.encode())
            return QDialog.Accepted
        monkeypatch.setattr(toolui.PluginDialog, "exec", install)
        win.edit_plugins()
        win.load_plugins()
        assert not marker.exists() and "deneme.dikdortgen" not in tools.ALL

        def approve(d):
            d.list.item(0).setCheckState(Qt.Checked)
            return QDialog.Accepted
        monkeypatch.setattr(toolui.PluginDialog, "exec", approve)
        win.edit_plugins()
        assert marker.exists() and "deneme.dikdortgen" in tools.ALL
        script.unload_plugin("deneme")
        win.load_plugins()
        assert "deneme.dikdortgen" in tools.ALL
        script.unload_plugin("deneme")
        (win.plugin_folder / "deneme.py").write_text(code + "\n# değişti", encoding="utf-8")
        win.load_plugins()
        assert "deneme.dikdortgen" not in tools.ALL and "değişmiş" in win.plugin_state["deneme.py"]
    finally:
        script.unload_plugin("deneme")


def test_two_layer_tool_needs_two_layers(win, parcels):
    win.add_layers([parcels])
    win.run_tool("clip")
    assert "en az iki" in win.errors.pop()
    assert isinstance(core.PaftaError(""), Exception)
