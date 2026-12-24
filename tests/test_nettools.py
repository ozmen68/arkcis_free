"""Ağ ve konum araçları menüden, rota paneli haritaya tıklayarak."""
import geopandas as gpd
import numpy as np
import pytest
import shapely
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from shapely.geometry import Point

from pafta import core, nettools, tools
from test_automation import idle, win  # noqa: F401
from test_geocode import cells
from test_network import X, Y, grid


def layer(name, gdf):
    out = core.Layer(name, gdf)
    return out


def spots(name, *xy, **cols):
    return layer(name, gpd.GeoDataFrame({"ad": [f"{name}{i}" for i in range(len(xy))], **cols},
                                        geometry=[Point(X + a, Y + b) for a, b in xy], crs=5254))


@pytest.fixture
def data(win):  # noqa: F811
    g = grid()
    g["ad"] = [f"{i + 1}. Sokak" for i in range(len(g))]
    g["ilk"], g["son"] = 1, 99
    out = {"yol": layer("yol", g), "a": spots("A", (0, 0), (500, 300), (200, 100), yük=[1, 2, 3]), "b": spots("B", (100, 0), (400, 500)),
           "alan": layer("alan", gpd.GeoDataFrame({"n": range(1, 26)}, geometry=cells(5, 5), crs=5254)),
           "tablo": layer("tablo", gpd.GeoDataFrame({"adres": ["3. Sokak No: 50", "olmayan"]}, geometry=[None, None], crs=5254))}
    win.add_layers(list(out.values()))
    return out


ARGS = {
    "route": {"stops": "a", "name": "ad", "mode": "En iyi sıra, başa dön"},
    "service": {"places": "b", "cost": "Mesafe (m)", "breaks": "100; 200"},
    "closest": {"events": "a", "places": "b", "count": 2},
    "matrix": {"origins": "a"},
    "allocate": {"demand": "a", "weight": "yük", "sites": "b", "count": 1},
    "vehicles": {"depot": "b", "orders": "a", "load": "yük", "capacity": 4},
    "inspect": {},
    "geocode": {"a": "tablo", "f1": "adres", "ref": "yol", "street": "ad", "lf": "ilk", "lt": "son"},
    "reverse": {"p": "a", "ref": "yol", "street": "ad"},
    "design": {"a": "alan", "field": "n", "count": 3},
    "huff": {"demand": "a", "weight": "yük", "stores": "b", "net": "yol"},
    "thiessen": {"p": "a"},
    "summarize": {"a": "alan", "b": "a", "field": "yük"},
}
OUT = {"route": 3, "service": 2, "closest": 1, "matrix": 1, "allocate": 2, "vehicles": 2, "inspect": 1, "geocode": 2, "reverse": 1,
       "design": 2, "huff": 2, "thiessen": 1, "summarize": 1}


@pytest.mark.parametrize("key", [k for k in nettools.TOOLS if k != "online"])
def test_every_tool_from_the_form(win, data, key):  # noqa: F811
    values = {k: data.get(v, v) if isinstance(v, str) and tools.get("net_" + key).param(k)[2] in tools.LAYERS else v
              for k, v in ARGS[key].items()}
    if any(p[0] == "net" for p in nettools.TOOLS[key][3]):
        values["net"] = data["yol"]
    before = len(win.layers)
    win.run_tool("net_" + key, values)
    idle(win)
    assert win.errors == [] and len(win.layers) - before == OUT[key]
    win.canvas.redraw()


def test_values_and_selection(data):
    data["yol"].selected[0] = True       # seçili yol ağı daraltmaz
    data["a"].selected[:2] = True        # seçili duraklar kullanılır
    guide, legs, halts = tools.execute("net_route", {"net": data["yol"], "stops": data["a"], "sname": "ad", "cost": "Mesafe (m)"})
    assert legs.gdf["toplam_m"].iloc[-1] == pytest.approx(800, rel=1e-3) and halts.gdf["durak"].tolist() == ["A0", "A1"]
    good, bad = tools.execute("net_geocode", ARGS["geocode"] | {"a": data["tablo"], "ref": data["yol"]})
    assert shapely.get_coordinates(good.gdf.geometry)[0] == pytest.approx([X + 250, Y + 205], abs=1) and bad.kind == "table"
    with pytest.raises(core.PaftaError, match="çizgi"):
        tools.execute("net_inspect", {"net": data["a"]})
    with pytest.raises(core.PaftaError, match="birlikte"):
        tools.execute("net_geocode", ARGS["geocode"] | {"a": data["tablo"], "ref": data["yol"], "lt": None})


@pytest.fixture
def big_text():
    old = QApplication.font()
    big = QApplication.font()
    big.setPointSize(18)
    QApplication.setFont(big)
    yield
    QApplication.setFont(old)


def test_route_panel_never_squeezes_the_map(big_text, win):  # noqa: F811
    win.resize(1200, 800)
    win.modes["route"].trigger()
    QTest.qWait(50)
    assert win.docks["Rota"].width() <= 340


@pytest.mark.parametrize("size", [(1200, 800), (900, 600)])
def test_route_panel_by_clicking(win, data, size):  # noqa: F811
    r = win.route
    data["yol"].name = "Çok uzun adlı bir yol katmanı, paneli genişletmemeli " * 3
    win.sync()
    win.resize(*size)
    win.modes["route"].trigger()
    QTest.qWait(50)
    assert win.docks["Rota"].width() <= 340
    win.zoom_all()
    assert win.docks["Rota"].isVisible() and r.add.isChecked() and r.layer() is data["yol"]
    assert r.fields["name"].currentData() == "ad"
    r.cost.setCurrentIndex(1)

    def click(x, y):
        QTest.mouseClick(win.canvas, Qt.LeftButton, Qt.NoModifier, win.canvas.to_screen(X + x, Y + y).toPoint())
        idle(win)
    click(0, 0)
    assert r.result is None
    click(500, 300)
    assert r.result[0]["toplam_m"].iloc[-1] == pytest.approx(800, abs=8)
    assert "Varış: Durak 2" in r.text.toPlainText() and len(win.canvas.track) == 1 and len(win.canvas.stops) == 2
    net = r.net
    click(0, 300)
    assert r.net is net and len(win.canvas.track) == 2          # ağ yeniden kurulmaz
    shot = win.canvas.grab().toImage()
    q = win.canvas.to_screen(*win.canvas.track[0][len(win.canvas.track[0]) // 2]).toPoint()
    assert shot.pixelColor(q).blue() > 150 and shot.pixelColor(q).red() < 90
    # harita sistemi değişince çizim yerinde kalır
    win.crs = core.parse_crs("4326")
    win.sync()
    assert 29.9 < win.canvas.stops[0][0] < 35 and 39 < win.canvas.stops[0][1] < 41
    before = len(win.layers)
    r.keep()
    assert len(win.layers) == before + 3 and win.errors == []
    win.modes["pan"].trigger()
    assert not r.add.isChecked()
    r.add.click()
    assert win.canvas.mode == "route"
    r.stops.setCurrentRow(1)
    r.remove()
    idle(win)
    assert len(win.canvas.stops) == 2 and len(r.result[0]) == 1
    r.clear()
    assert win.canvas.stops == [] and win.canvas.track == []
    data["yol"].gdf = data["yol"].gdf.iloc[:1]                  # veri değişince ağ yeniden kurulur
    click(0, 0)


def test_forms_and_styles_come_ready(win, data):  # noqa: F811
    from pafta.toolui import ToolForm
    data["yol"].gdf = data["yol"].gdf.assign(hız=50.0, yön="B")
    v = ToolForm(win, tools.get("net_route"), win.layers).values()
    assert (v["speed"], v["oneway"], v["name"]) == ("hız", "yön", "ad")
    area, _ = tools.execute("net_service", {"net": data["yol"], "places": data["b"], "cost": "Mesafe (m)", "breaks": "100; 200; 300"})
    assert [c[0] for c in area.cats] == ["0 - 100 m", "100 - 200 m", "200 - 300 m"] and len({c[1] for c in area.cats}) == 3
