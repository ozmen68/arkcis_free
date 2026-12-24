import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import geopandas as gpd
import pytest
from PySide6.QtGui import QImage
from shapely.geometry import box

from pafta import core, edit, layout, layoutui, window
from pafta.widgets import FormDialog
from test_app import wait, win  # noqa: F401


def square(name, x, color, crs=5254):
    l = core.Layer(name, gpd.GeoDataFrame({"ad": [name]}, geometry=[box(x, 4400000, x + 100, 4400100)], crs=5254).to_crs(crs))
    l.color, l.fill, l.width = color, 1.0, 0
    return l


def accept(monkeypatch, module=window, **values):
    monkeypatch.setattr(module.FormDialog, "exec", lambda self: 1)
    old = FormDialog.values
    monkeypatch.setattr(module.FormDialog, "values", lambda self: {**old(self), **values})


@pytest.fixture
def two(win, monkeypatch):
    win.add_layers([square("a", 500000, "#ff0000")])
    with monkeypatch.context() as m:
        accept(m, name="Genel")
        win.new_map()
    win.add_layers([square("b", 700000, "#0000ff", 5255)])
    wait(win)
    return win


def test_switching(two):
    win = two
    assert [m.name for m in win.maps] == ["Harita 1", "Genel"] and win.tabs.count() == 2
    assert [l.name for l in win.layers] == ["b"] and win.crs.to_epsg() == 5255
    win.canvas.set_extent((0, 0, 1000, 1000), 1.0)
    win.show_map(0)
    assert [l.name for l in win.layers] == ["a"] and win.crs.to_epsg() == 5254
    assert win.canvas.extent()[0] > 400000
    win.tabs.setCurrentIndex(1)
    assert win.map_index == 1 and win.canvas.extent()[2] < 5000
    win.layers[0].set_value(0, "ad", "x")
    win.show_map(0)
    win._history("undo")  # diğer haritadaki değişiklik: oraya geçer
    assert win.map_index == 1 and win.layers[0].gdf["ad"][0] == "b" and win.errors == []


def test_project_roundtrip(two, tmp_path):
    win = two
    win.project_path = str(tmp_path / "p.pafta")
    assert win.save_project()
    maps, missing, _, active = core.load_maps(tmp_path / "p.pafta")
    assert [(m[0], [l.name for l in m[1]], m[2].to_epsg()) for m in maps] == [("Harita 1", ["a"], 5254), ("Genel", ["b"], 5255)]
    assert missing == [] and active == 1
    win.modified = False
    win.new_project()
    assert len(win.maps) == 1 and win.tabs.isHidden() and win.layers == []
    win.open_project(str(tmp_path / "p.pafta"))
    wait(win)
    assert win.map_index == 1 and win.tabs.count() == 2 and win.layers[0].name == "b" and win.errors == []
    body = json.loads((tmp_path / "p.pafta").read_text(encoding="utf-8"))
    for k in ("maps", "name", "active"):
        del body[k]
    (tmp_path / "p.pafta").write_text(json.dumps(body), encoding="utf-8")  # 0.3 projesi
    assert [m[0] for m in core.load_maps(tmp_path / "p.pafta")[0]] == ["Harita 1"]


def test_layout_with_two_maps(two, tmp_path, monkeypatch):
    win = two
    l = layout.default("Pafta 1", "", win.canvas.extent(), source="Harita 1")
    l["items"][0].update(w=100, h=100, extent=None)
    win.layouts.append(l)
    ed = win.open_layout(l)
    ed.add_item("map")
    inset = l["items"][-1]
    item = next(i for i in ed.items() if i.data_ is inset)
    with monkeypatch.context() as m:
        accept(m, layoutui, source="Genel", x=150, y=20, w=60, h=60)
        ed.edit_item(item)
    assert inset["source"] == "Genel" and inset["extent"][0] > 100000
    win.maps[0].view = [500000, 4400000, 500100, 4400100]
    assert ed.write(str(tmp_path / "o.png"), 100)
    img, mm = QImage(str(tmp_path / "o.png")), 100 / 25.4
    first = l["items"][0]
    assert img.pixelColor(round((first["x"] + 50) * mm), round((first["y"] + 50) * mm)).name() == "#ff0000"
    assert img.pixelColor(round(180 * mm), round(50 * mm)).name() == "#0000ff"
    monkeypatch.setattr(window.QInputDialog, "getText", lambda *a, **k: ("Konum", True))
    win.rename_map()
    assert inset["source"] == "Konum" and win.tabs.tabText(1) == "Konum"
    monkeypatch.setattr(win, "confirm", lambda t: "Pafta 1" in t)
    win.delete_map()
    assert len(win.maps) == 1 and inset["source"] == "Harita 1" and win.layers[0].name == "a"
    win.delete_map()
    assert "en az bir" in win.errors.pop()
    win._close_layouts()


def test_copied_layer_is_independent(two, monkeypatch, tmp_path):
    win = two
    accept(monkeypatch, name="Kopya", copy=True)
    win.new_map()
    mine, other = win.layers[0], win.maps[1].layers[0]
    mine.color = "#00ff00"
    mine.set_value(0, "ad", "değişti")
    assert other.color == "#0000ff" and other.gdf["ad"][0] == "b"
    win.new_map()
    assert "zaten var" in win.errors.pop() and len(win.maps) == 3
