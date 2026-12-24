import http.server
import json
import threading

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from shapely.geometry import LineString, Point

from pafta import geocode as gc
from pafta import territory as tr
from pafta.core import PaftaError

X, Y = 500000.0, 4400000.0


@pytest.fixture
def places():
    rows = []
    for m, mah in enumerate(["Çınar Mahallesi", "Işıklar Mahallesi"]):
        for s, yol in enumerate(["Atatürk Caddesi", "Cumhuriyet Caddesi", "Yeni Cumhuriyet Caddesi", "1453. Sokak", "Şehit Ömer Sokak"]):
            for no in range(1, 21):
                rows.append((yol, mah, "Merkez", str(no), Point(X + no * 10, Y + m * 5000 + s * 200)))
    d = pd.DataFrame(rows, columns=["yol", "mahalle", "ilçe", "no", "geometry"])
    return gpd.GeoDataFrame(d, geometry="geometry", crs=5254)


def test_parse():
    assert gc.parse("Atatürk Mah. Cumhuriyet Cad. No:12/3 Çankaya") == (["ataturk", "mahalle", "cumhuriyet", "cadde", "cankaya"], 12)
    assert gc.parse("1453. Sk. 7 Kat 2 Daire 5") == (["1453", "sokak"], 7)
    assert gc.parse("ÇINAR MH. ŞEHİT ÖMER SK. NO 4 D:3") == (["cinar", "mahalle", "sehit", "omer", "sokak"], 4)
    assert gc.parse("1453. Sokak") == (["1453", "sokak"], None)


def test_find(places):
    loc = gc.Locator(places, "yol", ["mahalle", "ilçe"], "no")

    def at(text):
        state, score, label, p = loc.find(text)
        return state, label, None if p is None else (p.x - X, p.y - Y)
    assert at("Çınar Mah. Atatürk Cad. No: 5 Merkez") == ("Eşleşti", "Atatürk Caddesi, Çınar Mahallesi, Merkez No: 5", (50, 0))
    assert at("ışıklar mh. cumhuriyet cd. 12")[0::2] == ("Eşleşti", (120, 5200))
    assert at("Işıklar Mah. Yeni Cumhuriyet Cad. No 3")[0::2] == ("Eşleşti", (30, 5400))
    assert at("Isiklar mah. Cumhuriet cad. no:8")[0::2] == ("Eşleşti", (80, 5200))          # yazım hatası
    assert at("Çınar Mah. 1453. Sok. No:2")[2] == (20, 600)
    assert at("Çınar Mah. 1454. Sok. No:2")[0] == "Bulunamadı"                              # sayı bulanık eşleşmez
    assert at("Atatürk Cad. No:5")[0] == "Belirsiz"                                          # iki mahallede de var
    assert at("Çınar Mah. Atatürk Cad. No: 24")[1].endswith("(en yakın numara)")
    assert at("Çınar Mah. Atatürk Cad.")[1].endswith("(yol ortası)")
    for bad in ("", "Gülbahçe Sokak No 3", "?!"):
        assert at(bad)[0] == "Bulunamadı"


def test_match_table_and_reverse(places):
    loc = gc.Locator(places, "yol", ["mahalle"], "no")
    t = pd.DataFrame({"ad": ["a", "b"], "adr": ["Çınar Mah. Atatürk Cad. No: 5", "yok böyle yer"], "ilce": [None, "x"]})
    good, bad = gc.match(t, ["adr", "ilce", None], loc)
    assert good["ad"].tolist() == ["a"] and good.crs == places.crs and bad["ad"].tolist() == ["b"]
    p = gpd.GeoDataFrame({"k": [1, 2]}, geometry=[Point(X + 51, Y + 3), Point(X, Y + 90000)], crs=5254).to_crs(4326)
    out = gc.nearest_address(p, loc, 100)
    assert out["adres"][0] == "Atatürk Caddesi, Çınar Mahallesi No: 5" and out["adres"][1] is None or pd.isna(out["adres"][1])
    assert out["adres_uzaklığı_m"][0] == pytest.approx(np.hypot(1, 3), rel=1e-2)


def test_ranges_put_odd_and_even_on_their_sides():
    g = gpd.GeoDataFrame({"yol": ["Uzun Cadde"], "sol1": [1], "sol2": [99], "sag1": [2], "sag2": [100]},
                         geometry=[LineString([(X, Y), (X + 980, Y)])], crs=5254)
    loc = gc.Locator(g, "yol", [], None, ["sol1", "sol2", "sag1", "sag2"])
    p = loc.find("Uzun Cad. No: 50")[3]
    q = loc.find("Uzun Cad. No: 49")[3]
    assert (p.x - X, p.y - Y) == pytest.approx((480, -5), abs=.5) and (q.x - X, q.y - Y) == pytest.approx((480, 5), abs=.5)
    assert "yol ortası" in loc.find("Uzun Cad. No: 500")[2]


def test_online_uses_server_politely():
    seen = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append((self.path, self.headers["User-Agent"]))
            body = json.dumps([] if "yok" in self.path else [{"lat": "39.9", "lon": "32.8", "display_name": "Ankara", "importance": 0.8}]).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        t = pd.DataFrame({"a": ["Ankara", "Ankara", "yok"]})
        good, bad = gc.online(t, ["a"], f"http://127.0.0.1:{s.server_port}/", gap=0.05)
        assert len(good) == 2 and len(bad) == 1 and len(seen) == 2 and "Pafta/" in seen[0][1]
        assert good.geometry[0].coords[0] == (32.8, 39.9)
        with pytest.raises(PaftaError, match="en fazla"):
            gc.online(t, ["a"], "https://x", most=1)
    finally:
        s.shutdown()


def cells(nx, ny, size=100):
    return [shapely.box(X + i * size, Y + j * size, X + (i + 1) * size, Y + (j + 1) * size) for j in range(ny) for i in range(nx)]


def test_design_is_balanced_and_contiguous():
    rng = np.random.default_rng(1)
    g = gpd.GeoDataFrame({"nüfus": rng.integers(50, 150, 400)}, geometry=cells(20, 20), crs=5254)
    zones, members = tr.design(g, "nüfus", 5)
    assert zones["dengeden_sapma_yüzde"].abs().max() < 2
    assert zones.geom_type.tolist() == ["Polygon"] * 5 and zones["nüfus_toplam"].sum() == g["nüfus"].sum()
    assert members.groupby("bölge")["nüfus"].sum().tolist() == zones["nüfus_toplam"].tolist()
    assert zones.length.sum() < 5 * 4 * 900 * 1.7        # toplu bölgeler
    # köşeden değme komşuluk sayılmaz, kopuk ada yine bir bölgeye girer
    adj, _ = tr.neighbours(np.array(cells(2, 2), object))
    assert sorted(map(len, adj)) == [2, 2, 2, 2]
    far = gpd.GeoDataFrame(geometry=[*cells(4, 1), shapely.box(X + 900, Y, X + 1000, Y + 100)], crs=5254)
    assert tr.design(far, None, 2)[1]["bölge"].notna().all()
    with pytest.raises(PaftaError):
        tr.design(g, "nüfus", 1)


def test_huff():
    d = gpd.GeoDataFrame({"n": [100, 100]}, geometry=[Point(X + 100, Y), Point(X + 200, Y)], crs=5254)
    s = gpd.GeoDataFrame({"m2": [1, 1]}, geometry=[Point(X, Y), Point(X + 300, Y)], crs=5254)
    out, shops = tr.huff(d, "n", s, ["A", "B"], "m2", 2)
    assert out["seçilen_merkez"].tolist() == ["A", "B"] and out["olasılık"].tolist() == pytest.approx([.8, .8])
    assert shops["beklenen_talep"].tolist() == pytest.approx([100, 100])
    out, _ = tr.huff(d, "n", s, ["A", "B"], "m2", 2, np.array([[1.0, np.inf], [np.inf, np.inf]]))
    assert out["olasılık"].tolist() == [1, 0]


def test_thiessen_and_summary():
    p = gpd.GeoDataFrame({"ad": ["a", "b"], "v": [10, 20]}, geometry=[Point(X, Y), Point(X + 100, Y)], crs=5254)
    v = tr.thiessen(p)
    assert v["ad"].tolist() == ["a", "b"] and v.geometry[0].contains(p.geometry[0]) and v.geometry[0].bounds[2] == pytest.approx(X + 50)
    areas = gpd.GeoDataFrame({"k": [1, 2]}, geometry=[shapely.box(X - 10, Y - 10, X + 50, Y + 10), shapely.box(X + 500, Y, X + 510, Y + 9)], crs=5254)
    out = tr.summarize(areas, p, "v")
    assert out["sayı"].tolist() == [1, 0] and out["v_toplam"].tolist() == [10, 0] and np.isnan(out["v_ortalama"][1])
    line = gpd.GeoDataFrame({"v": [8.0]}, geometry=[LineString([(X - 30, Y), (X + 50, Y)])], crs=5254)
    out = tr.summarize(areas, line, "v")
    assert out["uzunluk_m"][0] == pytest.approx(60) and out["v_toplam"][0] == pytest.approx(6)
