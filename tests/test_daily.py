"""Günlük kullanım: arama kutusu, yer imleri, süzgeç, otomatik kayıt ve kurtarma (arayüzle)."""
import http.server
import json
import threading
import urllib.parse

import geopandas as gpd
import numpy as np
import pytest
from PySide6.QtWidgets import QDialog, QInputDialog, QMessageBox
from shapely.geometry import Point, box

from pafta import core, geocode, recovery, tools, webmap, widgets
from pafta.window import MainWindow
from test_automation import idle, until, win  # noqa: F401

UTM = "EPSG:32636"


def towns():
    g = gpd.GeoDataFrame({"ad": ["Kızılay", "Ulus", "Çankaya", None], "nüfus": [100, 2000, 3000, 40]},
                         geometry=[Point(486000 + i * 1000, 4420000) for i in range(4)], crs=UTM)
    return core.Layer("mahalle", g)


def centre(w):
    x0, y0, x1, y1 = w.canvas.extent()
    return (x0 + x1) / 2, (y0 + y1) / 2


def test_search_box_finds_points_records_and_places(win, monkeypatch):  # noqa: F811
    win.add_layers([towns()])
    win.search.setText("39,92 32,85")
    win.search.returnPressed.emit()
    assert win.canvas.found is not None and centre(win)[1] == pytest.approx(4418800, abs=200)
    win.search.setText("ulus")
    win.search.returnPressed.emit()
    assert centre(win) == pytest.approx((487000, 4420000), abs=1)
    seen = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)["q"][0])
            body = json.dumps([{"display_name": "Beypazarı, Ankara", "boundingbox": ["40.1", "40.2", "31.8", "32.0"]}]).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(geocode, "SERVER", f"http://127.0.0.1:{srv.server_port}")
    win.search.setText("Beypazarı")
    win.search.returnPressed.emit()
    until(lambda: win._job is None)
    srv.shutdown()
    assert seen == ["Beypazarı"] and centre(win)[0] == pytest.approx(406000, abs=3000)


def test_bookmarks_are_saved_with_the_project(win, tmp_path, monkeypatch):  # noqa: F811
    win.add_layers([towns()])
    win.canvas.set_extent((486000, 4419000, 488000, 4421000), 1)
    before = win.canvas.extent()
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("Merkez", True))
    win.add_mark()
    win.project_path = str(tmp_path / "p.pafta")
    assert win.save_project()
    win.new_project()
    assert win.marks == []
    win.open_project(tmp_path / "p.pafta")
    until(lambda: win._job is None)
    win.zoom_all()
    win._fill_marks()
    win.mark_menu.actions()[0].trigger()
    assert np.allclose(win.canvas.extent(), before, atol=1)
    win.drop_mark(win.marks[0])
    assert win.marks == [] and win.modified


def test_filter_hides_rows_everywhere(win, monkeypatch, tmp_path):  # noqa: F811
    l = towns()
    win.add_layers([l])

    def accept(d):
        d.widgets["field"].setCurrentIndex(d.widgets["field"].findText("nüfus"))
        d.widgets["op"].setCurrentIndex(d.widgets["op"].findText(">"))
        d.widgets["text"].setText("1500")
        return QDialog.Accepted
    l.selected[:] = True
    monkeypatch.setattr(widgets.FormDialog, "exec", accept)
    win.edit_filter()
    assert win.errors == [] and l.passed().tolist() == [False, True, True, False] and l.selected.tolist() == [False, True, True, False]
    assert win.table.model.rowCount() == 2 and "süzülmüş" in win.list.item(0).text()
    l.selected[:] = False
    win._set_selection(lambda x: ~x.selected)
    assert l.selected.sum() == 2
    l.selected[:] = False
    assert len(tools.execute("buffer", {"a": l, "metres": 10})[0].gdf) == 2
    page = webmap.build("x", [l], l.crs, (485000, 4419000, 490000, 4421000))
    assert "Ulus" in page and "Kızılay" not in page
    win.project_path = str(tmp_path / "p.pafta")
    win.save_project()
    maps, *_ = core.load_maps(tmp_path / "p.pafta")
    again = maps[0][1][0]
    assert len(again.gdf) == 4 and again.passed().sum() == 2         # veri tam, görünüm süzülmüş
    l.set_filter('[ad] == "Ulus" or uyar([ad], "boş")')
    assert l.passed().tolist() == [False, True, False, True]
    with pytest.raises(core.PaftaError, match="Koşul"):
        l.set_filter("[nüfus] + 1")
    with pytest.raises(core.PaftaError):
        l.set_filter("[yok] > 1")
    l.set_filter("")
    assert l.passed() is None and len(l.subset()) == 4


def test_work_comes_back_after_a_crash(win, tmp_path, monkeypatch):  # noqa: F811
    root = tmp_path / "kurtarma"
    win.start_autosave(root)
    a = win.autosave
    win.add_layers([towns()])
    win.project_path = str(tmp_path / "asıl.pafta")
    win.layers[0].edit(win.layers[0].gdf.iloc[:3])
    win.touch()
    a.tick()
    until(lambda: a.job is None)
    assert (a.folder / "bilgi.json").exists() and not (tmp_path / "asıl.pafta").exists()
    assert recovery.unfinished(root) == []              # açık oturum yarım kalmış sayılmaz
    a.timer.stop()
    a.lock.unlock()                                     # süreç öldü
    win.autosave = None

    other = MainWindow()
    errors = []
    other.error = errors.append
    monkeypatch.setattr(QMessageBox, "exec", lambda box: next(b for b in box.buttons() if b.text() == "Geri aç").click())
    other.start_autosave(root)
    until(lambda: other._job is None)
    assert errors == [] and len(other.layers[0].gdf) == 3 and other.modified and other.project_path.endswith("asıl.pafta")
    assert a.folder.exists()
    assert other.save_project()
    assert not a.folder.exists() and len(core.load_maps(tmp_path / "asıl.pafta")[0][0][1][0].gdf) == 3
    other.modified = False
    other.close()
    assert not any(root.iterdir())


def test_nothing_is_kept_after_a_clean_save(win, tmp_path):  # noqa: F811
    win.start_autosave(tmp_path / "k")
    a = win.autosave
    win.add_layers([towns()])
    a.tick()
    until(lambda: a.job is None)
    assert (a.folder / "oturum.pafta").exists()
    win.project_path = str(tmp_path / "p.pafta")
    win.save_project()
    assert not (a.folder / "oturum.pafta").exists() and not (a.folder / "oturum_veri.gpkg").exists()
    a.close()
    win.autosave = None
