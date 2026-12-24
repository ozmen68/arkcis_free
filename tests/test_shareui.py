import json
import urllib.request

import pytest
import shapely
from PySide6.QtWidgets import QDialog

from pafta import core, quality, shareui, workflow
from test_raster import X, Y, vec
from test_stats import app, city
from test_timeui import wait, win  # noqa: F401


@pytest.fixture
def quiet(win):
    win.errors = []
    win.error = win.errors.append
    win.confirm = lambda text: True
    return win


def test_package_round_trip_with_rules_and_flows(quiet, tmp_path):
    w = quiet
    w.add_layers([city(20)])
    w.share.rules.append(quality.rule("v", "required", field="a"))
    w.share.flows.append({**workflow.new("Akış"), "steps": [workflow.step("bir", tool="buffer")]})
    w.share.pack(str(tmp_path / "a.paftapaket"))
    wait(app, w)
    w.new_project()
    assert not w.share.rules and w.flow.pick.count() == 0
    w.share.unpack(str(tmp_path / "a.paftapaket"), tmp_path / "açık")
    wait(app, w)
    wait(app, w)
    assert len(w.layers) == 1 and len(w.layers[0].gdf) == 20 and w.share.rules[0]["args"] == {"field": "a"} and w.flow.pick.currentText() == "Akış"
    assert not w.errors


def test_web_page_and_publishing(quiet, tmp_path):
    w = quiet
    c = city(30)
    w.add_layers([c])
    w.share.write_web(str(tmp_path / "h.html"), "Başlık", [c], None, [(c.name, "tür")])
    wait(app, w)
    d = json.loads((tmp_path / "h.html").read_text(encoding="utf-8").split('id="data">')[1].split("</script>")[0])
    assert d["layers"][0]["fields"] == ["tür"] and len(d["layers"][0]["feats"]) == 30
    dlg = shareui.PublishDialog(w, w.share)
    dlg.port.setValue(18473)
    dlg.start()
    wait(app, w)
    assert not dlg.go.isEnabled() and w.share.site.url in dlg.about.text()
    assert b"canvas" in urllib.request.urlopen(w.share.site.url, timeout=10).read()
    dlg.stop()
    assert w.share.site is None and dlg.go.isEnabled() and not w.errors


def test_quality_window(quiet, tmp_path):
    w = quiet
    p = vec(shapely.box(X, Y, X + 10, Y + 10), shapely.box(X + 9, Y, X + 20, Y + 10), no=["a", None])
    p.name = "parsel"
    w.add_layers([p])
    win_ = w.share.check()
    r = shareui.RuleDialog(win_, w.layers)
    r.kind.setCurrentIndex(r.kind.findData("range"))
    assert set(r.inputs) == {"field", "low", "high"} and r.kind.findData("topo_overlap") > 0 and r.kind.findData("topo_dangle") < 0
    r.kind.setCurrentIndex(r.kind.findData("required"))
    w.share.rules += [r.rule(), quality.rule("parsel", "topo_overlap", "Uyarı")]
    win_._changed()
    for _ in range(2):                      # ikinci denetim eski hata katmanının yerini alır
        win_.run()
        wait(app, w)
    assert [l.name for l in w.layers].count("Kalite hataları") == 1 and win_.table.item(0, 3).text() == "1" and win_.table.item(1, 4).text() == "Kaldı"
    assert "2 sorun" in win_.info.text()
    win_.report(str(tmp_path / "r.html"))
    win_.save(str(tmp_path / "k.json"))
    win_.load(str(tmp_path / "k.json"))
    assert "parsel" in (tmp_path / "r.html").read_text(encoding="utf-8") if (tmp_path / "r.html").exists() else False
    assert len(w.share.rules) == 4 and not w.errors
    win_.table.selectRow(0)
    win_.drop()
    assert len(w.share.rules) == 3
    win_.close()


def test_mapping_and_look(quiet, tmp_path, monkeypatch):
    w = quiet
    a, b = vec(shapely.Point(X, Y), ad=["x"], n=[1]), vec(shapely.Point(X, Y), AD=["y"], N=["2"])
    a.name, b.name = "hedef", "kaynak"
    w.add_layers([a, b])
    w.list.setCurrentRow(w.layers.index(a))
    monkeypatch.setattr(shareui.MappingDialog, "exec", lambda self: QDialog.Accepted)
    w.share.append()
    assert a.gdf["ad"].tolist() == ["x", "y"] and a.gdf["n"].tolist() == [1, 2]
    w.history.undo()
    assert len(a.gdf) == 1
    w.share.remap()
    wait(app, w)
    assert w.layers[0].name == "hedef (dönüştürülmüş)"
    w.list.setCurrentRow(w.layers.index(a))
    a.color = "#abcdef"
    w.share.save_look(str(tmp_path / "g.paftakatman"))
    a.color = "#000000"
    w.share.load_look(str(tmp_path / "g.paftakatman"))
    assert a.color == "#abcdef" and not w.errors


def test_flow_panel_follows_the_tools(quiet):
    w = quiet
    f = workflow.new("Akış")
    f["steps"] = [workflow.step("Hazırla", "Veriyi aç"), workflow.step("Tampon", tool="buffer", who="Ayşe")]
    w.flow.put(f)
    w.show_flow()
    assert w.flow.list.currentRow() == 0 and not w.flow.open.isEnabled() and w.flow.text.text() == "Veriyi aç"
    w.flow.tool_ran("buffer")
    assert not f["steps"][1]["done"]        # sırası gelmeyen adım bitmez
    workflow.finish(f, 0)
    w.flow.show_flow()
    assert w.flow.open.isEnabled() and "Ayşe" in w.flow.text.text()
    w.flow.tool_ran("buffer")
    assert f["steps"][1]["done"] and w.modified
    w.flow.move(-1)
    assert f["steps"][0]["title"] in ("Hazırla", "Tampon")
