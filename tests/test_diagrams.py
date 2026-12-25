"""Isı haritası, pasta, çubuk, nokta yoğunluğu, iki değişkenli ve kural tabanlı gösterim."""
import geopandas as gpd
import numpy as np
import pytest
from PySide6.QtGui import QColor, QImage, QPainter
from shapely.geometry import Point, box

from pafta import core, diagrams, render, webmap
from pafta.widgets import StyleDialog
from test_automation import win  # noqa: F401

CRS = core.parse_crs(32636)
EXT = (500000, 4400000, 500400, 4400200)


def areas(**cols):
    g = gpd.GeoDataFrame(cols, geometry=[box(500000 + i * 100, 4400000, 500100 + i * 100, 4400200) for i in range(4)], crs=CRS)
    return core.Layer("il", g)


def draw(layer, w=400, h=200):
    img = QImage(w, h, QImage.Format_RGB32)
    img.fill(QColor("white"))
    p = QPainter(img)
    errors = render.draw_map(p, [layer.snapshot()], CRS, EXT, w, h)
    p.end()
    assert errors == []
    return np.frombuffer(img.constBits(), np.uint8).reshape(h, w, 4)[..., 2::-1].astype(int)


def near(img, color, tol=6):
    c = QColor(color)
    return np.abs(img - [c.red(), c.green(), c.blue()]).max(-1) <= tol


def test_heat_is_strongest_where_points_crowd(win):  # noqa: F811
    xy = [(500100, 4400100)] * 20 + [(500300, 4400100)]
    l = core.Layer("n", gpd.GeoDataFrame({"w": [1.0] * 20 + [100.0]}, geometry=[Point(q) for q in xy], crs=CRS))
    l.symbol = diagrams.check(l, {"kind": "ısı", "radius": 20, "field": None, "ramp": "Sıcak", "reverse": False})
    a = draw(l)
    assert a[100, 100].sum() < a[100, 300].sum() < 765 and a[5, 200].sum() == 765
    l.symbol = {**l.symbol, "field": "w"}
    b = draw(l)
    assert b[100, 300].sum() < b[100, 100].sum()
    assert len(l.legend()) == 3


def test_dots_stay_inside_and_match_the_value():
    l = areas(kadın=[1000, 0, 500, None], erkek=[500, 0, 500, 0])
    l.symbol = diagrams.check(l, {"kind": "yoğunluk", "fields": [["kadın", "#d7301f"], ["erkek", "#2b6cb0"]], "per": 10, "dot": 3})
    x, y, kind = diagrams.dots(l, CRS)
    assert np.bincount(((x - 500000) // 100).astype(int), minlength=4).tolist() == [150, 0, 100, 0] and np.bincount(kind).tolist() == [150, 100]
    assert (y > 4400000).all() and (y < 4400200).all()
    again = l.snapshot()
    assert diagrams.dots(again, CRS)[0] is x                    # çizim kopyası hesabı paylaşır, noktalar yer değiştirmez
    l.color = "#ffffff"
    a = draw(l)
    assert near(a, "#d7301f")[:, :100].any() and not near(a, "#d7301f")[:, 110:190].any()
    with pytest.raises(core.PaftaError, match="en fazla"):
        diagrams.check(l, {**l.symbol, "per": .001})


def test_pie_and_bars_show_the_shares():
    l = areas(a=[1, 1, 0, 0], b=[3, 0, 0, 0])
    l.color = "#ffffff"
    l.symbol = diagrams.check(l, {"kind": "pasta", "fields": [["a", "#ff0000"], ["b", "#0000ff"]], "size": 60, "scaled": True})
    img = draw(l)
    red, blue = near(img, "#ff0000")[:, :100].sum(), near(img, "#0000ff")[:, :100].sum()
    assert blue / red == pytest.approx(3, rel=.15)
    whole = near(img, "#ff0000")[:, 100:200].sum()
    assert whole == pytest.approx((red + blue) / 4, rel=.15) and not near(img, "#ff0000")[:, 200:].any()     # alan değerle orantılı
    l.symbol = {**l.symbol, "kind": "çubuk"}
    img = draw(l)
    assert near(img, "#0000ff")[:, :100].sum() / near(img, "#ff0000")[:, :100].sum() == pytest.approx(3, rel=.2)


def test_two_fields_and_rules():
    l = areas(a=[1, 5, 9, None], b=[1, 5, 9, 2])
    l.symbol = diagrams.check(l, {"kind": "iki", "fields": ["a", "b"], "pair": "Turkuaz - Pembe"})
    c = diagrams.pair_colors("Turkuaz - Pembe")
    assert l.feature_colors().tolist() == [c[0][0], c[1][1], c[2][2], core.OTHER_COLOR]
    assert QColor(c[2][2]).lightness() < QColor(c[2][0]).lightness() < QColor(c[0][0]).lightness()
    l.symbol = diagrams.check(l, {"kind": "kural", "rules": [["büyük", "[a] > 4", "#ff0000"], ["hepsi", "[a] > 0", "#0000ff"]], "others": False})
    assert l.feature_colors()[:3].tolist() == ["#0000ff", "#ff0000", "#ff0000"] and diagrams.hidden(l).tolist() == [False, False, False, True]
    l.fill = 1.0
    img = draw(l)
    assert near(img, "#ffffff")[:, 310:].all() and near(img, "#ff0000")[100, 150]
    page = webmap.build("x", [l], CRS, EXT)
    assert "büyük" in page
    l.gdf = l.gdf.drop(columns="a")
    draw(l)                                                     # alanı silinen kural haritayı bozmaz
    with pytest.raises(core.PaftaError, match="koşulu boş"):
        diagrams.check(l, {"kind": "kural", "rules": [["x", " ", "#fff"]]})


@pytest.mark.parametrize("kind", list(diagrams.TITLES))
def test_style_window_round_trip(win, tmp_path, kind):  # noqa: F811
    l = areas(a=[1.0, 5, 9, 4], b=[1, 50, 9, 2], ad=list("abcd"))
    if kind == diagrams.HEAT:
        l.set_data(l.gdf.assign(geometry=l.gdf.centroid))
    win.add_layers([l])
    d = StyleDialog(win, l)
    d.mode.setCurrentIndex(d.mode.findData(kind))
    if kind == diagrams.RULES:
        d._add_rule("çok", "[b] > 5", "#123456")
    from PySide6.QtCore import Qt
    d.parts.item(1, 0).setCheckState(Qt.Checked)
    d.apply()
    assert l.symbol["kind"] == kind and l.legend()
    win.sync()
    win.project_path = str(tmp_path / "p.pafta")
    assert win.save_project()
    again = core.load_maps(tmp_path / "p.pafta")[0][0][1][0]
    assert again.symbol["kind"] == kind and again.legend() == l.legend()
    e = StyleDialog(win, again)
    e.apply()
    assert again.symbol == {**l.symbol} or kind == diagrams.TWO
    e = StyleDialog(win, again)
    e.mode.setCurrentIndex(0)
    e.apply()
    assert again.symbol is None and win.errors == []
