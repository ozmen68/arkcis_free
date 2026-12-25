"""Uydu arşivi, zaman grafiği ve tarla sınırları: küçük bir yerel sunucu, arşivin gerçek düzenini taklit eder."""
import http.server
import json
import re
import threading
from datetime import date

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
import shapely
from pyproj import Transformer
from rasterio.transform import from_origin

from pafta import catalog, core, fields, tools
from pafta.core import PaftaError
from test_app import wait, win  # noqa: F401

E0, N0, N = 500_000, 4_430_000, 200                       # 2 km'lik görüntü, 35T karosunda
T10 = from_origin(E0, N0, 10, 10)
AREA = shapely.box(E0 + 300, N0 - 1500, E0 + 1500, N0 - 300)
REFLECT = {"B02": 500, "B03": 700, "B04": 600, "B08": 3000, "B11": 2000, "B12": 1500}


def lonlat(g):
    to = Transformer.from_crs(32635, 4326, always_xy=True)
    return shapely.transform(g, lambda v: np.column_stack(to.transform(v[:, 0], v[:, 1])))


class Handler(http.server.BaseHTTPRequestHandler):
    files, asked = {}, []

    def log_message(self, *_):
        pass

    def reply(self, body=True):
        path, _, query = self.path.partition("?")
        self.asked.append(self.path)
        code = 200
        if query:
            prefix = re.search(r"prefix=([^&]+)", query).group(1)
            names = sorted({prefix + k[len(prefix) + 1:].split("/")[0] + "/" for k in self.files if k[1:].startswith(prefix)})
            data = ("<R>" + "".join(f"<CommonPrefixes><Prefix>{n}</Prefix></CommonPrefixes>" for n in names) + "</R>").encode()
        else:
            data = self.files.get(path)
            if data is None:
                self.send_error(404)
                return
        whole, m = len(data), re.match(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
        if m:
            a, b = int(m[1]), min(int(m[2] or whole - 1), whole - 1)
            data, code = data[a:b + 1], 206
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Accept-Ranges", "bytes")
        if m:
            self.send_header("Content-Range", f"bytes {a}-{b}/{whole}")
        self.end_headers()
        if body:
            self.wfile.write(data)

    do_GET = reply

    def do_HEAD(self):
        self.reply(False)


def tif(a, cell):
    a = np.atleast_3d(a.T).T if a.ndim == 2 else a
    with rasterio.MemoryFile() as mem:
        with mem.open(driver="GTiff", width=a.shape[2], height=a.shape[1], count=a.shape[0], dtype=a.dtype, crs="EPSG:32635", transform=from_origin(E0, N0, cell, cell)) as d:
            d.write(a)
        return mem.read()


def put(day, cloudy=None, nir=3000, offset=False, version="0", sat="S2A"):
    """Arşive bir sahne ekler. cloudy: 20 m'lik SCL'de bulutlu dilim."""
    name = f"{sat}_35TNE_{day:%Y%m%d}_{version}_L2A"
    home = f"/sentinel-s2-l2a-cogs/35/T/NE/{day.year}/{day.month}/{name}/"
    scl = np.full((N // 2, N // 2), 4, "uint8")
    if cloudy is not None:
        scl[cloudy] = 9
    wide = np.kron(scl == 9, np.ones((2, 2), bool))
    for band, v in (REFLECT | {"B08": nir}).items():
        k = 2 if band in ("B11", "B12") else 1
        a = np.full((N // k, N // k), v + 1000 * offset, "uint16")
        a[wide[::k, ::k]] = 9000
        Handler.files[home + band + ".tif"] = tif(a, 10 * k)
    Handler.files[home + "SCL.tif"] = tif(scl, 20)
    Handler.files[home + "TCI.tif"] = tif(np.where(wide, 255, 90).astype("uint8")[None].repeat(3, 0), 10)
    foot = lonlat(shapely.box(E0, N0 - 2000, E0 + 2000, N0))
    Handler.files[home + name + ".json"] = json.dumps({"geometry": shapely.geometry.mapping(foot), "properties": {
        "datetime": f"{day}T08:50:00Z", "s2:processing_baseline": "05.10", "earthsearch:boa_offset_applied": not offset, "proj:epsg": 32635}}).encode()


@pytest.fixture
def archive(monkeypatch):
    Handler.files, Handler.asked = {}, []
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr(catalog, "SOURCE", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setattr(catalog, "tiles", lambda area: ["35/T/NE"])
    yield Handler
    server.shutdown()
    server.server_close()


def area(shape=AREA):
    return core.Layer("alan", gpd.GeoDataFrame(geometry=[shape], crs=32635))


def test_tile_names():
    ankara, istanbul = shapely.box(32.7, 39.85, 32.95, 40.0), shapely.box(28.9, 41.0, 29.0, 41.1)
    assert "36/T/VK" in catalog.tiles(ankara) and "35/T/PF" in catalog.tiles(istanbul)
    assert "35/T/NE" in catalog.tiles(lonlat(AREA))
    assert any(t.startswith("33/H/") or t.startswith("34/H/") for t in catalog.tiles(shapely.box(18.4, -34, 18.5, -33.9)))


def test_search_measures_the_cloud_in_the_area(archive):
    put(date(2024, 5, 3))
    put(date(2024, 5, 8), np.s_[15:45, :])                  # alanın üst yarısı
    put(date(2024, 5, 13), np.s_[80:, 80:])                 # yalnızca alanın dışı bulutlu
    put(date(2024, 5, 13), np.s_[:, :], version="1")        # aynı sahnenin yeni sürümü geçerlidir
    put(date(2024, 6, 20))
    days = catalog.search(catalog.region(area()), "01.05.2024", "2024-05-31", 100)
    assert [d.day.day for d in days] == [13, 8, 3]
    assert [round(d.cloud) for d in days] == [100, 50, 0] and all(d.cover == 100 for d in days)
    assert [d.day.day for d in catalog.search(catalog.region(area()), "01.05.2024", "31.05.2024", 20)] == [3]
    assert catalog.preview(days[1], catalog.region(area())).max() == 255
    for bad, text in ((("31.05.2024", "01.05.2024"), "sonra"), (("mayıs", "01.05.2024"), "gibi yaz"), (("01.01.2010", "01.01.2011"), "2016")):
        with pytest.raises(PaftaError, match=text):
            catalog.search(catalog.region(area()), *bad)


def test_fetch_gives_reflectance_and_drops_cloud(archive, tmp_path):
    put(date(2024, 5, 3), np.s_[15:45, :], offset=True)
    region = catalog.region(area())
    got = catalog.clearest(region, "01.05.2024", "31.05.2024", tmp_path / "a.tif")
    with rasterio.open(got.raster) as d:
        a = d.read(masked=True)
        assert d.count == 6 and d.transform.a == 10 and d.descriptions[3] and "Copernicus" in d.tags()["KAYNAK"]
        assert abs(d.bounds.left - (E0 + 300)) < 11 and abs(d.bounds.top - (N0 - 300)) < 11
    assert .45 < a.mask[0].mean() < .55
    assert np.allclose([a[i].mean() for i in range(6)], [.05, .07, .06, .3, .2, .15], atol=1e-4)      # 1000'lik kayma geri alındı
    assert "2024" in core.open_raster(got.raster).attribution
    plain = catalog.fetch(catalog.search(region, "01.05.2024", "31.05.2024", 100)[0], region, tmp_path / "b.tif", catalog.KINDS[1], mask=False)
    with rasterio.open(plain.raster) as d:
        assert d.count == 3 and d.dtypes[0] == "uint8" and set(np.unique(d.read())) == {90, 255}


def test_composite_sees_under_the_clouds(archive, tmp_path):
    put(date(2024, 5, 3), np.s_[:50, :], nir=2000)
    put(date(2024, 5, 8), np.s_[50:, :], nir=3000)
    put(date(2024, 5, 13), np.s_[:, :50], nir=4000)
    region = catalog.region(area())
    got = catalog.composite(catalog.search(region, "01.05.2024", "31.05.2024", 100), region, tmp_path / "c.tif")
    with rasterio.open(got.raster) as d:
        a = d.read(4, masked=True)
    assert not a.mask.any() and a.max() < .5                 # hiç bulut kalmadı
    assert np.isclose(a[5, 5], .3) and np.isclose(a[-5, 5], .2) and np.isclose(a[5, -5], .35) and np.isclose(a[-5, -5], .3)


def test_missing_file_and_no_connection(archive, tmp_path, monkeypatch):
    put(date(2024, 5, 3))
    region = catalog.region(area())
    day = catalog.search(region, "01.05.2024", "31.05.2024")[0]
    for k in [k for k in archive.files if k.endswith("B08.tif")]:
        del archive.files[k]
    with pytest.raises(PaftaError, match="eksik"):
        catalog.fetch(day, region, tmp_path / "a.tif")
    assert not (tmp_path / "a.tif").exists()                 # yarım dosya kalmaz
    monkeypatch.setattr(catalog, "SOURCE", "http://127.0.0.1:9")
    with pytest.raises(PaftaError, match="ulaşılamadı"):
        catalog.search(region, "01.05.2024", "31.05.2024")


def test_series_follows_the_season(archive):
    season = {date(2024, m, 5): v for m, v in zip(range(3, 10), (900, 1500, 3000, 4000, 3000, 1500, 900))}
    for d, v in season.items():
        put(d, nir=v)
    put(date(2024, 6, 15), np.s_[:, :], nir=600)
    places = core.Layer("tarla", gpd.GeoDataFrame({"ad": ["A", "B"]}, geometry=[AREA, shapely.Point(E0 + 800, N0 - 800)], crs=32635))
    table, brief = catalog.series(places, "NDVI (bitki)" if "NDVI (bitki)" in catalog.INDICES else next(k for k in catalog.INDICES if k.startswith("NDVI")), "01.03.2024", "30.09.2024", "ad")[:2]
    df = table.gdf if hasattr(table, "gdf") else table
    a = df[df["yer"] == "A"].sort_values("tarih")
    assert len(a) == 7 and set(df["yer"]) == {"A", "B"}     # bulutlu gün sayılmadı
    want = np.array([(v - 600) / (v + 600) for v in season.values()])
    assert np.allclose(a["NDVI"], want, atol=1e-3) and np.abs(a["düzgün"] - want).max() < .12
    assert pd.Timestamp("2024-06-05") == a.loc[a["NDVI"].idxmax(), "tarih"]


def test_smooth_ignores_a_cloud_drop():
    days = np.arange(0, 200, 5)
    truth = .5 + .3 * np.sin(days / 40)
    v = truth.copy()
    v[[10, 25]] -= .4
    first, z = catalog.smooth(days, v, np.ones(len(days)))
    assert first == 0 and np.abs(z[days] - truth).max() < .06


class Drawn:
    """Yeşili yüksek yeri tarla, düşük yeri sınır sayan sahte model."""

    def __init__(self, *_):
        pass

    def run(self, x):
        g = x[0, 1]
        return [np.stack([np.where(g < .05, 9, 0), np.where(g > .5, 9, 0), np.where((g >= .05) & (g <= .5), 9, 0)])[None].astype("float32")]


def test_fields_are_separated_and_measured():
    stack = np.zeros((16, 120, 260), "float32")
    stack[1::4] = .06                                          # sınır
    stack[:, :5] = stack[:, -5:] = 0
    for c in (10, 90, 170):
        stack[1::4, 10:110, c:c + 78] = .3
    cls = fields.classes(stack, Drawn())
    assert cls.shape == (480, 1040) and set(np.unique(cls)) == {0, 1, 2}
    g = fields.polygons(cls, from_origin(E0, N0, 2.5, 2.5), "EPSG:32635")
    assert len(g) == 3 and np.allclose(g["alan_dekar"], 780, rtol=.03) and g.is_valid.all()
    a, b, c = g.geometry
    assert max(a.intersection(b).area, b.intersection(c).area) < 1
    with pytest.raises(PaftaError, match="bulunamadı"):
        fields.polygons(cls * 0, from_origin(E0, N0, 2.5, 2.5), "EPSG:32635")


def test_fields_from_a_year(archive, monkeypatch, tmp_path):
    for m in (2, 5, 8):                                        # 4. çeyrek eksik
        put(date(2023, m, 5))
    monkeypatch.setattr(fields.zoo, "path", lambda key: "yok")
    monkeypatch.setattr(fields.deep, "Model", Drawn)
    REFLECT["B03"] = 2500
    try:
        for m in (2, 5, 8):
            put(date(2023, m, 5))
    finally:
        REFLECT["B03"] = 700
    got = tools.execute("image_fields", {"area": area(), "year": 2023, "least": 1000.0})[0]
    assert len(got.gdf) == 1 and got.gdf.geometry.iloc[0].contains(AREA.buffer(-20))
    with pytest.raises(PaftaError, match="açık görüntü yok"):
        tools.execute("image_fields", {"area": area(), "year": 2022, "least": 1000.0})


def test_window_searches_looks_and_downloads(archive, win, tmp_path):  # noqa: F811
    from pafta.catalogui import SatelliteWindow
    from PySide6.QtCore import QDate
    put(date(2024, 5, 3))
    put(date(2024, 5, 8), np.s_[:50, :])
    win.add_layers([area()])
    dlg = SatelliteWindow(win)
    dlg.where.setCurrentIndex(1)
    dlg.start.setDate(QDate(2024, 5, 1))
    dlg.end.setDate(QDate(2024, 5, 31))
    dlg.clouds.setValue(100)
    dlg.search()
    wait(win)
    assert dlg.table.rowCount() == 2 and dlg.get.isEnabled() and not dlg.blend.isEnabled()
    dlg.table.selectAll()
    assert dlg.blend.isEnabled() and not dlg.get.isEnabled()
    dlg.out.edit.setText(str(tmp_path / "bulutsuz"))
    dlg.merge()
    wait(win)
    assert (tmp_path / "bulutsuz.tif").exists() and win.layers[-1].name.startswith("Bulutsuz") or win.layers[0].name.startswith("Bulutsuz")
    dlg.table.selectRow(0)
    dlg.out.edit.setText(str(tmp_path / "gün.tif"))
    dlg.download()
    wait(win)
    assert any(l.name == "Sentinel-2A 08.05.2024" for l in win.layers)
    dlg.close()
