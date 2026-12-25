"""Ölçme ve imar menüsü, sayısal çizim ve kroki sayfası."""
import geopandas as gpd
import numpy as np
import pytest
import shapely
from PySide6.QtWidgets import QDialog
from shapely.geometry import LineString, Point, box

from pafta import core, layout, sketch, survey, surveytools, tools, widgets
from test_automation import win  # noqa: F401
from test_rastertools import wait_job
from test_zoning import CRS, X, Y, village


def scene():
    p, z, b = village()
    p.name, z.name, b.name = "parseller", "sınır", "adalar"
    old = core.Layer("eski", gpd.GeoDataFrame({"ad": list("abcd")}, geometry=[Point(X + a, Y + c) for a, c in ((0, 0), (400, 0), (400, 210), (0, 210))], crs=CRS))
    new = core.Layer("yeni", gpd.GeoDataFrame({"ad": list("abcd")}, geometry=[Point(q.x + 5, q.y - 3) for q in old.gdf.geometry], crs=CRS))
    poles = core.Layer("direkler", gpd.GeoDataFrame({"no": range(30)}, geometry=[Point(X + 7 + 13 * i, Y + 3 + (i * 37) % 200) for i in range(30)], crs=CRS))
    return p, z, b, old, new, poles


@pytest.mark.parametrize("key", surveytools.TOOLS)
def test_every_tool_from_the_menu(win, tmp_path, monkeypatch, key):  # noqa: F811
    p, z, b, old, new, poles = scene()
    win.add_layers([p, z, b, old, new, poles])
    p.selected[:2] = key in ("merge", "sketch", "split")
    errors = []
    monkeypatch.setattr(win, "error", errors.append)
    (tmp_path / "n.ncn").write_text("P1 500000.10 4400000.20 850.1\nP2 500010 4400000 851\n")
    want = {"read": {"file": str(tmp_path / "n.ncn")}, "write": {"layer": poles, "file": str(tmp_path / "o.ncn")}, "corners": {"layer": p}, "transform": {"old": old, "new": new, "layer": p},
            "dimension": {"layer": p}, "ties": {"points": old, "refs": poles, "reach": 150.0}, "parallel": {"layer": p}, "split": {"layer": p}, "merge": {"layer": p, "name": "no"},
            "zoning": {"parcels": p, "boundary": z, "blocks": b, "name": "no", "owner": "malik"}, "sketch": {"layer": p, "name": "no", "place": "Ankara, Çankaya, Örnek"}}[key]

    def accept(dlg):
        for k, v in want.items():
            w = dlg.widgets[k]
            if hasattr(w, "findData"):
                i = next(i for i in range(w.count()) if w.itemData(i) is v or w.itemData(i) == v)
                w.setCurrentIndex(i)
            elif hasattr(w, "setValue"):
                w.setValue(v)
            else:
                (w.edit if hasattr(w, "edit") else w).setText(v)
        return QDialog.Accepted
    monkeypatch.setattr(widgets.FormDialog, "exec", accept)
    before = len(win.all_layers())
    win.run_tool("survey_" + key)
    wait_job(win)
    assert errors == []
    if key == "write":
        assert len(survey.read_points(tmp_path / "o.ncn")) == 30
    else:
        assert len(win.all_layers()) - before == {"corners": 2, "transform": 3, "ties": 2, "merge": 2, "zoning": 4, "sketch": 3}.get(key, 1)
    if key == "transform":
        out = next(l for l in win.layers if l.name == "parseller - dönüştürülmüş")
        assert out.gdf.geometry[0].bounds[:2] == pytest.approx((X + 5, Y - 3), abs=1e-4)
    if key == "sketch":
        assert win.layouts[-1]["name"] == "Aplikasyon krokisi" and len(win.layout_windows) == 1
        assert layout.export(win.layouts[-1], str(tmp_path / "k.pdf"), win.layers, win.crs, sources=win.sources()) == []


def test_numbers_draw_a_parcel(win, monkeypatch):  # noqa: F811
    from pafta import edit
    layer = edit.new_layer("parsel", "Polygon", CRS)
    win.add_layers([layer])
    win.crs = win.canvas.crs = core.parse_crs(3857)                         # harita başka sistemdeyken de ölçü katmanınkidir
    errors = []
    monkeypatch.setattr(win, "error", errors.append)

    def type_(t):
        win.command.setText(t)
        win.command.returnPressed.emit()
    type_("1 2")
    assert "Çiz" in errors.pop()
    win.modes["draw"].trigger()
    for t in ("500000 4400000", "25,5<100", "10<-100", "@-25,5 0"):
        type_(t)
    type_("saçma")
    assert "İki sayı" in errors.pop() and win.command.text() == "saçma"
    type_("bitir")
    assert errors == [] and layer.gdf.area[0] == pytest.approx(255, abs=1e-3) and win.canvas.points() == []
    assert shapely.get_coordinates(layer.gdf.geometry[0])[:, 0].min() == pytest.approx(500000, abs=1e-5)


def test_second_sketch_leaves_the_first_alone(win, monkeypatch):  # noqa: F811
    p, *_, poles = scene()
    win.add_layers([p, poles])
    errors = []
    monkeypatch.setattr(win, "error", errors.append)
    kinds = iter(["aplikasyon", "röper"])

    def accept(dlg):
        w = dlg.widgets["kind"]
        w.setCurrentIndex(w.findData(next(kinds)))
        dlg.widgets["layer"].setCurrentIndex(dlg.widgets["layer"].findText("parseller"))
        dlg.widgets["refs"].setCurrentIndex(dlg.widgets["refs"].findText("direkler"))
        return QDialog.Accepted
    monkeypatch.setattr(widgets.FormDialog, "exec", accept)
    for i in range(2):
        p.selected[:] = False
        p.selected[i + 8] = True
        win.run_tool("survey_sketch")
        wait_job(win)
    assert errors == [] and len({l.name for l in win.layers}) == len(win.layers) == 2 + 3 + 4
    seen = [{l.name for l in layout.Context(win.layers, win.crs, sources=win.sources()).visible(x, next(i for i in x["items"] if i["kind"] == "map"))} for x in win.layouts]
    assert seen[0] == {"parseller", "direkler", "Kroki: köşeler", "Kroki: ölçüler", "Kroki: parsel"}
    assert seen[1] == {"parseller", "direkler", "Kroki 2: köşeler", "Kroki 2: röperler", "Kroki 2: ölçüler", "Kroki 2: parsel"}


def test_dimensions_and_ties():
    two = core.Layer("p", gpd.GeoDataFrame(geometry=[box(X, Y, X + 30, Y + 20), box(X + 30, Y, X + 50, Y + 20)], crs=CRS))
    d = sketch.dimensions(two, 2)
    assert len(d) == 7 and sorted(d["ölçü"]) == sorted(["30,00", "30,00", "20,00", "20,00", "20,00", "20,00", "20,00"])
    outside = shapely.union_all(two.gdf.geometry.values)
    shared = d[d.distance(LineString([(X + 30, Y), (X + 30, Y + 20)])) < 1e-6]
    assert len(shared) == 1 and d.drop(shared.index).distance(outside).to_numpy() == pytest.approx(2)
    pts = core.Layer("n", gpd.GeoDataFrame({"ad": ["A"]}, geometry=[Point(X, Y)], crs=CRS))
    refs = core.Layer("r", gpd.GeoDataFrame(geometry=[Point(X + 5, Y), Point(X + 5, Y + 1), Point(X + 6, Y), Point(X - 6, Y + 6), Point(X - 5, Y - 7), Point(X + 300, Y)], crs=CRS))
    lines, marks, short = sketch.ties(pts, "ad", refs)
    assert sorted(lines["uzunluk"].round(2)) == pytest.approx([5, 8.485, 8.602], abs=.01) and len(marks) == 3 and short == []
    assert sketch.ties(pts, "ad", refs, 3, 5.05)[2] == ["A"]


def test_parallel_and_merge():
    road = core.Layer("y", gpd.GeoDataFrame({"ad": ["yol"]}, geometry=[LineString([(X, Y), (X, Y + 100), (X + 50, Y + 100)])], crs=CRS))
    right = survey.parallel(road, 5, "right").geometry[0]                    # kuzeye giderken sağ doğudur
    assert right.bounds == pytest.approx((X + 5, Y, X + 50, Y + 95))
    assert survey.parallel(road, 5, "both", 2)["paralel_m"].tolist() == [5, -5, 10, -10]
    lot = core.Layer("p", gpd.GeoDataFrame({"no": ["1", "2"], "malik": ["a", "b"]}, geometry=[box(X, Y, X + 10, Y + 10), box(X + 10, Y, X + 30, Y + 10)], crs=CRS))
    assert survey.parallel(lot, 1, "right").geometry[0].length == pytest.approx(48)
    g, t = survey.merge_parcels(lot, "no")
    assert g["yeni_parsel"][0] == "1+2" and g["malik"][0] == "b" and g["yeni_alan"][0] == 300 and t["alan_m2"].tolist() == [100, 200, 300, 300, 0]
    lot.gdf.loc[1, "geometry"] = box(X + 11, Y, X + 30, Y + 10)
    with pytest.raises(core.PaftaError, match="bitişik"):
        survey.merge_parcels(core.Layer("p", lot.gdf), "no")
    with pytest.raises(core.PaftaError, match="Mercator"):
        survey.parallel(core.Layer("w", road.gdf.to_crs(3857)), 5)


def test_labels_run_along_lines(tmp_path):
    from PySide6.QtGui import QColor, QImage, QPainter
    from pafta import render
    l = sketch.dimension_layer("ö", sketch.dimensions(core.Layer("p", gpd.GeoDataFrame(geometry=[LineString([(X, Y), (X, Y + 100)])], crs=CRS)), side=0))
    img = QImage(200, 200, QImage.Format_RGB32)
    img.fill(QColor("white"))
    p = QPainter(img)
    render.draw_labels(p, l, CRS, (X - 100, Y - 50, X + 100, Y + 150), 200, 200, 1, [])
    p.end()
    a = np.array([[QColor(img.pixel(x, y)).lightness() < 120 for x in range(200)] for y in range(200)])
    rows, cols = np.where(a)
    assert len(rows) and np.ptp(rows) > 1.5 * np.ptp(cols) and cols.max() <= 101       # dik yazılır, çizginin solunda
    assert "label_along" in core.Layer.STYLE


def test_tool_ids_are_in_the_box():
    assert all("survey_" + k in tools.ALL for k in surveytools.TOOLS)
