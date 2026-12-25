"""OpenStreetMap verisini indirme; yerel sahte sunucuyla."""
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from PySide6.QtWidgets import QApplication

from pafta import core, osm
from test_automation import win  # noqa: F401
from test_osm import XML

BOX = (32.79, 39.89, 32.83, 39.92)
MORE = """<node id="20" lat="39.905" lon="32.805" version="1"/><node id="21" lat="39.905" lon="32.806" version="1"/><node id="22" lat="39.906" lon="32.806" version="1"/>
<node id="23" lat="39.907" lon="32.807" version="1"><tag k="amenity" v="pharmacy"/><tag k="name" v="Şifa Eczanesi"/><tag k="phone" v="0312"/></node>
<node id="24" lat="39.907" lon="32.808" version="1"><tag k="power" v="tower"/></node>"""
WAYS = """<way id="30" version="1"><nd ref="20"/><nd ref="21"/><nd ref="22"/><nd ref="20"/><tag k="building" v="school"/><tag k="amenity" v="school"/><tag k="name" v="Çınar Okulu"/><tag k="building:levels" v="3"/></way>
<way id="31" version="1"><nd ref="1"/><nd ref="20"/><tag k="waterway" v="stream"/></way>
</osm>"""
FULL = XML.replace('<way id="10"', MORE + '<way id="10"').replace("</osm>", WAYS)


@pytest.fixture
def server():
    class H(BaseHTTPRequestHandler):
        body, code, asked = FULL, 200, []

        def do_POST(self):
            H.asked.append(urllib.parse.parse_qs(self.rfile.read(int(self.headers["Content-Length"])).decode())["data"][0])
            data = H.body.encode()
            self.send_response(H.code)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass
    s = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    s.kind, s.url = H, f"http://127.0.0.1:{s.server_port}/api"
    yield s
    s.shutdown()


def test_themes_become_layers(server, tmp_path):
    path = tmp_path / "v.gpkg"
    names = osm.download(BOX, ["Yollar", "Binalar", "İş yerleri ve kurumlar", "Su", "Adresler", osm.OWN], path, "power=tower", server.url)
    assert names == ["Yollar", "Binalar", "İş yerleri ve kurumlar", "Su (çizgi)", "Adresler", "power tower (nokta)"]
    q = server.kind.asked[-1]
    assert "[bbox:39.890000,32.790000,39.920000,32.830000]" in q and 'nwr["building"];' in q and 'nwr["natural"="water"];' in q and 'nwr["power"="tower"];' in q
    get = lambda n: core.open_vector(path, n)
    b = get("Binalar").gdf
    assert b[["ad", "tür", "osm_etiketi", "kat"]].iloc[0].tolist() == ["Çınar Okulu", "okul", "building=school", "3"] and b.osm_id[0] == "30"
    shops = get("İş yerleri ve kurumlar")
    assert sorted(shops.gdf["ad"]) == ["Çınar Okulu", "Şifa Eczanesi"] and shops.geometry_name() == "Nokta"      # alan olarak çizilen okul da nokta olur
    assert get("Su (çizgi)").gdf["tür"].tolist() == ["dere"] and len(get("Yollar").gdf) == 4 and len(get("Adresler").gdf) == 1
    with pytest.raises(core.PaftaError, match="zaten var"):
        osm.download(BOX, ["Su"], path, server=server.url)


def test_partial_busy_and_bad_requests(server, tmp_path):
    get = lambda box=BOX, themes=("Su",), own="": osm.download(box, list(themes), tmp_path / "x.gpkg", own, server.url)
    server.kind.body = FULL.replace("</osm>", '<remark> runtime error: Query timed out in "query" at line 1 </remark></osm>')
    with pytest.raises(core.PaftaError, match="yarıda"):
        get()
    server.kind.body = FULL[:-200]
    with pytest.raises(core.PaftaError, match="yarıda"):
        get()
    server.kind.code = 429
    with pytest.raises(core.PaftaError, match="yoğun"):
        get()
    n = len(server.kind.asked)
    with pytest.raises(core.PaftaError, match="km²"):
        get((32, 39, 33, 40))
    for bad in ('a"];out;', "", "x=[y"):
        with pytest.raises(core.PaftaError, match="anahtar=değer"):
            get(themes=[osm.OWN], own=bad)
    assert len(server.kind.asked) == n and not (tmp_path / "x.gpkg").exists()        # geçersiz istek sunucuya hiç gitmez


def test_from_the_window(win, server, tmp_path):  # noqa: F811
    win.download_osm()
    assert "altlık" in win.errors.pop()
    win.set_crs(core.parse_crs(3857)) if hasattr(win, "set_crs") else setattr(win, "crs", core.parse_crs(3857))
    win.canvas.resize(400, 300)
    win.canvas.set_extent((3650100, 4848000, 3653700, 4850700)) if hasattr(win.canvas, "set_extent") else win.canvas.zoom_to((3650100, 4848000, 3653700, 4850700))
    win.download_osm({"themes": ["Yollar", "Binalar"], "own": "", "path": str(tmp_path / "w.gpkg"), "server": server.url})
    t = time.time()
    while win._job and time.time() - t < 20:
        QApplication.processEvents()
        time.sleep(.01)
    assert win.errors == [] and {l.name for l in win.layers} == {"Yollar", "Binalar"}
    assert all(l.attribution.startswith("©") for l in win.layers)
