import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, Point, Polygon, box

from pafta import core, edit, topology
from pafta.widgets import TopologyDialog
from test_app import wait, win  # noqa: F401

X, Y = 500000, 4400000


def layer(*geoms, name="k"):
    moved = [shapely.transform(g, lambda c: c + (X, Y)) for g in geoms]
    return core.Layer(name, gpd.GeoDataFrame({"ad": [str(i) for i in range(len(geoms))]}, geometry=moved, crs=5254))


def kinds(l, *rules, other=None):
    e = topology.check(l, rules, other)
    return [(int(r["kayıt"]), None if gpd.pd.isna(r["diğer_kayıt"]) else int(r["diğer_kayıt"]), round(r["büyüklük"], 3)) for _, r in e.iterrows()]


def test_polygons():
    l = layer(box(0, 0, 10, 10), box(9, 0, 20, 10), box(20, 0, 30, 10), box(20.0000001, 10, 30, 20))
    assert kinds(l, "overlap") == [(1, 2, 10)]  # kenar paylaşımı ve milimetrenin altı hata değil
    ring = layer(box(0, 0, 30, 10), box(0, 20, 30, 30), box(0, 10, 10, 20), box(20, 10, 30, 20))
    assert [k[2] for k in kinds(ring, "gap")] == [100]
    yard = layer(Polygon([(0, 0), (9, 0), (9, 9), (0, 9)], [[(3, 3), (6, 3), (6, 6), (3, 6)]]))
    assert kinds(yard, "gap") == []
    assert kinds(layer(box(0, 0, 10, 10)), "covered", other=layer(box(0, 0, 10, 8))) == [(1, None, 20)]
    assert kinds(layer(box(0, 0, 10, 10)), "not_over", other=layer(box(0, 8, 10, 12))) == [(1, None, 20)]
    assert [k[:2] for k in kinds(layer(box(0, 0, 1, 1), box(0, 0, 1, 1)), "duplicate")] == [(2, 1)]
    assert len(kinds(layer(Polygon([(0, 0), (2, 2), (2, 0), (0, 2)])), "valid")) == 1


def test_points_and_lines():
    pts = layer(Point(5, 5), Point(50, 5))
    assert [k[0] for k in kinds(pts, "inside", other=layer(box(0, 0, 10, 10)))] == [2]
    assert [k[0] for k in kinds(pts, "on_line", other=layer(LineString([(0, 5), (10, 5)])))] == [2]
    net = layer(LineString([(0, 0), (10, 0)]), LineString([(10, 0), (10, 10)]), LineString([(10, 10), (0, 0)]))
    assert kinds(net, "dangle", "crossing", "line_overlap", "self_cross") == []
    cross = layer(LineString([(0, 0), (10, 10)]), LineString([(0, 10), (10, 0)]))
    assert len(kinds(cross, "crossing")) == 1 and len(kinds(cross, "dangle")) == 4
    assert kinds(layer(LineString([(0, 0), (10, 0)]), LineString([(5, 0), (15, 0)])), "line_overlap") == [(1, 2, 5)]
    assert len(kinds(layer(LineString([(0, 0), (10, 10), (10, 0), (0, 10)])), "self_cross")) == 1
    tee = layer(LineString([(0, 0), (10, 0)]), LineString([(5, 0), (5, 5)]))
    assert len(kinds(tee, "dangle")) == 3  # çizginin ortasına bağlanan uç boşta değil


def test_fix():
    l = layer(box(0, 0, 30, 10), box(0, 20, 30, 30), box(0, 9, 10, 20), box(20, 10, 30, 20), box(20, 10, 30, 20),
              Polygon([(40, 0), (44, 4), (44, 0), (40, 4)]))
    l.history, l.fids = edit.History(), np.arange(1, 7)
    before = l.gdf
    errors = topology.check(l, topology.FIXABLE)
    done, left = topology.fix(l, errors)
    assert len(topology.check(l, ("valid", "duplicate", "overlap"))) == 0
    if len(topology.check(l, ("gap",))):
        topology.fix(l, topology.check(l, ("gap",)))
    assert len(topology.check(l, topology.FIXABLE)) == 0
    assert l.gdf.area[:4].sum() == pytest.approx(900) and len(l.fids) == len(l.gdf) == 5
    while l.history.undo():
        pass
    assert l.gdf is before and done >= 4 and left == 0


def test_speed():
    n = 120
    l = layer(*[box(i, j, i + 1.01, j + 1) for i in range(n) for j in range(n)])
    import time
    t = time.time()
    e = topology.check(l, ("valid", "duplicate", "overlap", "gap"))
    assert len(e) == n * (n - 1) and time.time() - t < 20


def test_window(win, monkeypatch):
    l = layer(box(0, 0, 10, 10), box(9, 0, 20, 10), name="Parsel")
    win.add_layers([l])
    monkeypatch.setattr(TopologyDialog, "exec", lambda self: (self.boxes["overlap"].setChecked(True), 1)[1])
    win.check_topology()
    wait(win)
    err = win.layers[0]
    assert err.name == "Topoloji hataları: Parsel" and len(err.gdf) == 1 and win.errors == []
    win.list.setCurrentRow(0)
    win.fix_topology()
    assert err.gdf["durum"].tolist() == ["düzeltildi"] and l.gdf.area.tolist() == [100, 100]
    win._history("undo")
    win._history("undo")
    l.selected[0] = True
    edit.delete_selected(l)  # kayıt sıraları kaydı: yanlış nesne düzeltilmemeli
    win.list.setCurrentRow(0)
    win.fix_topology()
    assert "yeniden denetle" in win.errors.pop() and l.gdf.area.tolist() == [110]
    win._history("undo")
    assert l.gdf.area.tolist() == [100, 110] and err.gdf["durum"].tolist() == ["açık"]
