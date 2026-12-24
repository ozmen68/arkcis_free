import http.server
import json
import os
import threading
import time
from urllib.parse import parse_qs, urlsplit

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import geopandas as gpd
import numpy as np
import pytest
import rasterio
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from shapely.geometry import Point, box

from pafta import core, layout, layoutui, online, render, symbology, window
from pafta.widgets import StyleDialog
from test_app import wait, win  # noqa: F401

app = QApplication.instance() or QApplication([])
CRS = core.parse_crs(5254)


def paint(layers, ext, w=200, h=200, crs=CRS):
    img = QImage(w, h, QImage.Format_RGB32)
    img.fill(Qt.white)
    p = QPainter(img)
    errors = render.draw_map(p, layers, crs, ext, w, h)
    p.end()
    assert errors == []
    return img


@pytest.fixture
def towns():
    n = 60
    return core.Layer("iller", gpd.GeoDataFrame(
        {"ad": [f"Yer {i + 1}" for i in range(n)], "nüfus": [i**2 for i in range(n)]},
        geometry=[box(500000 + i % 10 * 100, 4400000 + i // 10 * 100, 500090 + i % 10 * 100, 4400090 + i // 10 * 100)
                  for i in range(n)], crs=5254))


def test_breaks():
    v = np.r_[np.arange(0, 10), np.arange(100, 110), np.arange(500, 510)].astype(float)
    assert symbology.breaks(v, "Doğal kırılma", 3) == [0, 9, 109, 509]
    assert symbology.breaks(v, "Eşit aralık", 2) == [0, 254.5, 509]
    assert len(symbology.breaks(v, "Eşit adet", 3)) == 4
    assert symbology.breaks([5, 5, np.nan], "Eşit adet", 4) == [5, 5]
    assert symbology.breaks([], "Eşit adet", 4) == []
    s = symbology.breaks(np.random.default_rng(0).normal(0, 1, 5000), "Standart sapma", 4)
    assert s[1:-1] == pytest.approx([-1, 0, 1], abs=0.05)
    assert symbology.classify([0, 9, 10, 109, 200, 509, np.nan], [0, 9, 109, 509]).tolist() == [0, 0, 1, 1, 2, 2, -1]


def test_graduated_colors_are_drawn(towns):
    towns.graduate("nüfus", "color", "Eşit adet", 4, "Mavi")
    towns.fill, towns.width = 1.0, 0
    img = paint([towns], (500000, 4400000, 501000, 4401000), 500, 500)
    first, last = img.pixelColor(20, 480).name(), img.pixelColor(470, 230).name()
    assert first == towns.grad["colors"][0] and last == towns.grad["colors"][-1]
    assert len(towns.legend()) == 4
    towns.graduate("nüfus", "size", n=3, sizes=(4, 20))
    assert towns.feature_sizes()[[0, -1]].tolist() == [4, 20] and towns.feature_colors() is None
    towns.min_scale = 1000
    assert paint([towns], (500000, 4400000, 501000, 4401000)).pixelColor(20, 190).name() == "#ffffff"


def test_labels_are_above_every_layer(towns):
    big = core.Layer("b", gpd.GeoDataFrame({"ad": ["MMMM"]}, geometry=[box(500000, 4400000, 500100, 4400100)], crs=5254))
    top = core.Layer("t", gpd.GeoDataFrame(geometry=[box(500000, 4400000, 500100, 4400100)], crs=5254))
    top.color, top.fill, big.label_field, big.label_color, big.label_size = "#00ff00", 1.0, "ad", "#ff0000", 40
    img = paint([top, big], (500000, 4400000, 500100, 4400100))
    assert any(img.pixelColor(x, 100).name() == "#ff0000" for x in range(200))


@pytest.mark.parametrize("marker", render.MARKERS)
def test_markers(marker):
    l = core.Layer("n", gpd.GeoDataFrame(geometry=[Point(500050, 4400050)], crs=5254))
    l.marker, l.size, l.color = marker, 40, "#ff0000"
    assert paint([l], (500000, 4400000, 500100, 4400100)).pixelColor(100, 100).name() == "#ff0000"


def test_huge_raster_uses_little_memory(tmp_path):
    """100.000 x 100.000 piksel: tümü okunmaya kalkılırsa bellek yetmez."""
    path = tmp_path / "buyuk.tif"
    with rasterio.open(path, "w", driver="GTiff", width=100_000, height=100_000, count=1, dtype="uint8", sparse_ok=True,
                       tiled=True, compress="deflate", crs="EPSG:5254", transform=from_origin(400000, 4500000, 1, 1)) as d:
        d.write(np.full((1, 512, 512), 200, "uint8"), window=rasterio.windows.Window(50_000, 50_000, 512, 512))
        d.build_overviews([16, 64, 256])
    layer = core.open_raster(path)
    start = time.time()
    paint([layer], (400000, 4400000, 500000, 4500000))
    near = paint([layer], (450100, 4449700, 450300, 4449900))
    other = paint([layer], (30.5, 39.8, 31.5, 40.6), crs=core.parse_crs(4326))
    assert time.time() - start < 15
    assert near.pixelColor(100, 100).name() == "#c4c4c4" or near.pixelColor(100, 100).red() > 150
    assert not other.isNull()


def test_raster_position_and_nodata(tmp_path):
    data = np.full((10, 10), -9999, "float32")
    data[2, 7] = 50
    data[8, 1] = 0
    path = tmp_path / "r.tif"
    with rasterio.open(path, "w", driver="GTiff", width=10, height=10, count=1, dtype="float32", crs="EPSG:5254",
                       nodata=-9999, transform=from_origin(500000, 4400100, 10, 10)) as d:
        d.write(data, 1)
    layer = core.open_raster(path)
    img = paint([layer], (500000, 4400000, 500100, 4400100), 100, 100)
    assert img.pixelColor(75, 25).red() > 230 and img.pixelColor(75, 25) != img.pixelColor(50, 50)
    assert img.pixelColor(15, 85).red() < 30
    assert img.pixelColor(50, 50).name() == "#ffffff"
    geo = paint([layer], layer.extent(core.parse_crs(4326)), 100, 100, core.parse_crs(4326))
    assert geo.pixelColor(15, 85).red() < 60


# --- çevrimiçi servisler (yerel deneme sunucusu)
def png(rgb, palette=False):
    with MemoryFile() as m:
        with m.open(driver="PNG", width=256, height=256, count=1 if palette else 3, dtype="uint8") as d:
            if palette:
                d.write(np.zeros((1, 256, 256), "uint8"))
                d.write_colormap(1, {0: (*rgb, 255)})
            else:
                d.write(np.stack([np.full((256, 256), v, "uint8") for v in rgb]))
        return m.read()


class Handler(http.server.BaseHTTPRequestHandler):
    seen = []

    def do_GET(self):
        u = urlsplit(self.path)
        q = {k.lower(): v[0] for k, v in parse_qs(u.query).items()}
        base = f"http://127.0.0.1:{self.server.server_port}"
        kind, body = "text/xml", None
        self.seen.append((self.path, self.headers.get("User-Agent")))
        if u.path.startswith("/xyz/") or u.path.startswith("/wmts/"):
            kind, body = "image/png", png((10, 200, 30), palette=u.path.startswith("/xyz/"))
        elif u.path == "/wms" and q.get("service", "").upper() == "WMS" and q["request"] == "GetCapabilities":
            body = """<WMT_MS_Capabilities><Capability><Request><GetMap><Format>image/png</Format></GetMap></Request>
              <Layer><Title>Kök</Title><SRS>EPSG:3857 EPSG:4326</SRS><Layer><Name>orman</Name><Title>Orman</Title></Layer>
              </Layer></Capability></WMT_MS_Capabilities>"""
        elif q.get("request") == "GetMap":
            kind, body = "image/png", png((200, 10, 30))
        elif u.path == "/wmts.xml":
            body = f"""<Capabilities xmlns="http://www.opengis.net/wmts/1.0" xmlns:ows="http://www.opengis.net/ows/1.1"
              version="1.0.0"><Contents><Layer><ows:Title>Uydu</ows:Title><ows:Identifier>uydu</ows:Identifier>
              <Style isDefault="true"><ows:Identifier>default</ows:Identifier></Style><Format>image/png</Format>
              <TileMatrixSetLink><TileMatrixSet>g</TileMatrixSet></TileMatrixSetLink><ResourceURL format="image/png"
              resourceType="tile" template="{base}/wmts/{{TileMatrix}}/{{TileCol}}/{{TileRow}}.png"/></Layer>
              <TileMatrixSet><ows:Identifier>g</ows:Identifier><ows:SupportedCRS>urn:ogc:def:crs:EPSG::3857</ows:SupportedCRS>
              """ + "".join(f"""<TileMatrix><ows:Identifier>{z}</ows:Identifier><ScaleDenominator>{559082264.0287178 / 2**z}
              </ScaleDenominator><TopLeftCorner>-20037508.3427892 20037508.3427892</TopLeftCorner><TileWidth>256</TileWidth>
              <TileHeight>256</TileHeight><MatrixWidth>{2**z}</MatrixWidth><MatrixHeight>{2**z}</MatrixHeight></TileMatrix>"""
                            for z in range(12)) + "</TileMatrixSet></Contents></Capabilities>"
        if body is None:
            return self.send_error(404)
        body = body.encode() if isinstance(body, str) else body
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        return None

    def log_message(self, *_):
        pass


@pytest.fixture
def server(monkeypatch, tmp_path):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setattr(online, "CACHE", tmp_path / "karo")
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    Handler.seen.clear()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


VIEW = (400000, 4300000, 600000, 4500000)


def test_xyz(server):
    layer = online.xyz("altlık", server + "/xyz/{z}/{x}/{y}.png", 19, "© Deneme")
    c = paint([layer], VIEW).pixelColor(100, 100)
    assert (c.red(), c.green(), c.blue()) == (10, 200, 30)
    assert 1 <= len(Handler.seen) < 40 and all(a.startswith("Pafta/") for _, a in Handler.seen)
    count = len(Handler.seen)
    paint([layer], VIEW)
    assert len(Handler.seen) == count  # ikinci çizim önbellekten
    with pytest.raises(core.PaftaError):
        online.xyz("x", "file:///etc/{z}/{x}/{y}")
    with pytest.raises(core.PaftaError):
        online.xyz("x", server)


def test_wms_and_wmts(server):
    entry = online.wms_layers(server + "/wms?map=a")[0]
    assert entry[:2] == ("orman", "Orman")
    assert paint([online.wms(server + "/wms?map=a", entry)], VIEW).pixelColor(100, 100).red() == 200
    assert any("map=a" in p and "GetMap" in p for p, _ in Handler.seen)
    with online.env():
        entries = online.wmts_layers(server + "/wmts.xml")
    assert paint([online.wmts(entries[0], server)], VIEW).pixelColor(100, 100).green() == 200
    with pytest.raises(core.PaftaError):
        online.wms_layers(server + "/yok")


def test_basemap_then_data(win, server, towns, tmp_path):
    win.add_layers([online.xyz("altlık", server + "/xyz/{z}/{x}/{y}.png", 19, "© Deneme")])
    wait(win)
    assert win.crs.to_epsg() == 3857 and win.errors == []
    win.add_layers([towns])
    assert win.crs.to_epsg() == 5254 and [l.name for l in win.layers] == ["iller", "altlık"]
    assert 500 < win.canvas.scale() < 50000
    win.project_path = str(tmp_path / "p.pafta")
    assert win.save_project()
    layers = core.load_project(tmp_path / "p.pafta")[0]
    assert layers[1].online and layers[1].attribution == "© Deneme" and not layers[1].dirty


# --- sayfa düzeni
def test_layout_series(tmp_path, towns):
    l = layout.default("Pafta", "Nüfus {pafta}", (500000, 4400000, 501000, 4400600))
    l["series"] = {"layer": "iller", "field": "ad", "margin": 10}
    pages = layout.series_pages(l, [towns], CRS)
    assert [p[0] for p in pages[:3]] == ["Yer 1", "Yer 2", "Yer 3"] and len(pages) == 60
    assert layout.export(l, str(tmp_path / "s.pdf"), [towns], CRS, dpi=72) == []
    raw = (tmp_path / "s.pdf").read_bytes()
    assert raw.count(b"/Type /Page\n") + raw.count(b"/Type /Page ") == 60 or b"/Count 60" in raw
    with pytest.raises(core.PaftaError):
        layout.export(l, str(tmp_path / "s.png"), [towns], CRS)


def test_layout_scale_and_text(towns):
    l = layout.default("P", "", (500000, 4400000, 501000, 4400600))
    l["items"][0]["scale"] = 5000
    ctx = layout.Context([towns], CRS, "proje", fallback=(0, 0, 1, 1))
    assert ctx.scale_of(l) == pytest.approx(5000)
    assert ctx.fill(l, "{ölçek} {proje} {bilinmeyen}") == "1:5.000 proje {bilinmeyen}"
    ext = ctx.map_extent(l, l["items"][0])
    assert ext[2] - ext[0] == pytest.approx(l["items"][0]["w"] * 5)


def test_layout_editor(win, towns, tmp_path, monkeypatch):
    win.add_layers([towns])
    towns.graduate("nüfus")
    l = layout.default("Pafta 1", "Başlık", win.canvas.extent(), "A3", True)
    win.layouts.append(l)
    ed = win.open_layout(l)
    for kind in ("map", "text", "box", "table", "legend", "scalebar", "north"):
        ed.add_item(kind)
    app.processEvents()
    assert ed.grab().width() > 100 and len(ed.items()) == len(l["items"]) == 13
    it = next(i for i in ed.items() if i.data_["kind"] == "table")
    assert it.data_["layer"] == "iller"
    ed.scene.clearSelection()
    it.setSelected(True)
    x = it.data_["x"]
    QTest.keyClick(ed, Qt.Key_Right)
    assert it.data_["x"] == x + 1
    monkeypatch.setattr(layoutui.FormDialog, "exec", lambda self: 1)
    for i in ed.items():
        before = dict(i.data_)
        ed.edit_item(i)
        assert i.data_ == before, before["kind"]  # değiştirmeden onaylamak hiçbir şeyi bozmamalı
    assert ed.write(str(tmp_path / "l.pdf"), 72) and ed.write(str(tmp_path / "l.png"), 72)
    img = QImage(str(tmp_path / "l.png"))
    assert (img.width(), img.height()) == (round(297 / 25.4 * 72), round(420 / 25.4 * 72))
    ed.delete_selected()
    assert len(l["items"]) == 12
    win.project_path = str(tmp_path / "p.pafta")
    assert win.save_project()
    assert core.load_project(tmp_path / "p.pafta")[4] == json.loads(json.dumps([l]))
    win._close_layouts()


def test_style_dialog(win, towns):
    win.add_layers([towns])
    d = StyleDialog(win, towns)
    d.mode.setCurrentIndex(d.mode.findData("color"))
    d.label_expr.setText('[ad] + "!"')
    d.apply()
    assert towns.grad["field"] == "nüfus" and towns.label_expr
    paint([towns], (500000, 4400000, 501000, 4401000), 600, 600)
    d = StyleDialog(win, towns)
    assert d.mode.currentData() == "color"
    d.mode.setCurrentIndex(d.mode.findData("category"))
    d.apply()
    assert towns.grad is None and len(towns.cats) == core.MAX_CATEGORIES and towns.legend()[-1][0] == "Diğer"
    d.label_expr.setText("[yok]")
    with pytest.raises(core.PaftaError):
        d.apply()


def test_old_project_opens(tmp_path, towns):
    core.save_project(tmp_path / "e.pafta", [towns], CRS, None)
    body = json.loads((tmp_path / "e.pafta").read_text(encoding="utf-8"))
    del body["layouts"]
    for key in ("grad", "fill", "marker", "label_expr", "stretch"):
        del body["layers"][0][key]
    (tmp_path / "e.pafta").write_text(json.dumps(body), encoding="utf-8")
    layers, *_, layouts = core.load_project(tmp_path / "e.pafta")
    assert layouts == [] and layers[0].marker == "daire"
