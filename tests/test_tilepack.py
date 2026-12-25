"""Karo paketi (MBTiles) ve konumlu PDF: yazıp geri açma."""
import sqlite3
import time

import geopandas as gpd
import numpy as np
import pyogrio
import pytest
import rasterio
from PySide6.QtWidgets import QApplication
from rasterio.warp import transform
from shapely.geometry import Point, box

from pafta import core, layout, online, pdfmap, tilepack, tools
from test_automation import win  # noqa: F401

CRS = core.parse_crs(5254)
EXT = (400000, 4400000, 405000, 4403000)


def square():
    l = core.Layer("kare", gpd.GeoDataFrame({"a": [1]}, geometry=[box(402000, 4401000, 403000, 4402000)], crs=CRS))
    l.color, l.fill, l.width = "#ff0000", 1.0, 0
    return l


def pixel(path, x, y, crs=CRS):
    with rasterio.open(path) as s:
        (a,), (b,) = transform(crs, s.crs, [x], [y])
        return next(s.sample([(a, b)])).tolist()


def wait(win):  # noqa: F811
    t = time.time()
    while win._job and time.time() - t < 30:
        QApplication.processEvents()
        time.sleep(.01)


def test_tiles_are_in_the_right_place(tmp_path):
    out = tmp_path / "ş.mbtiles"
    kept, errors = tilepack.build([square()], EXT, CRS, out, 10, 15)
    assert errors == [] and kept < tilepack.count(rasterio.warp.transform_bounds(CRS, "EPSG:3857", *EXT), 10, 15)       # boş karolar yazılmaz
    assert not tilepack.is_vector(out) and core.is_raster(out)
    l = tools.open_any(out)
    assert l.raster and pixel(out, 402500, 4401500)[:4] == [255, 0, 0, 255]
    for x, y in ((402020, 4401020), (402980, 4401980)):
        assert pixel(out, x, y)[3] == 255
    for x, y in ((401960, 4401500), (402500, 4402040)):
        assert pixel(out, x, y)[3] == 0
    tilepack.build([square()], EXT, CRS, tmp_path / "j.mbtiles", 12, 13, "jpg")
    assert pixel(tmp_path / "j.mbtiles", 401000, 4400500)[:3] == [255, 255, 255]
    with sqlite3.connect(out) as db:
        assert dict(db.execute("select * from metadata"))["maxzoom"] == "15"


def test_online_layers_and_big_packs_are_refused(tmp_path):
    base = online.xyz(*online.OSM)
    with pytest.raises(core.PaftaError, match="konmaz"):
        tilepack.build([base], EXT, CRS, tmp_path / "a.mbtiles", 10, 12)
    with pytest.raises(core.PaftaError, match="karo gerekir"):
        tilepack.build([square()], EXT, CRS, tmp_path / "a.mbtiles", 10, 22)
    assert list(tmp_path.iterdir()) == []


def test_vector_tiles_open_as_vector(tmp_path):
    g = gpd.GeoDataFrame({"ad": ["Ankara", "İzmir"]}, geometry=[Point(32.85, 39.93), Point(27.14, 38.42)], crs=4326).to_crs(3857)
    for ext, driver in ((".mbtiles", "MBTiles"), (".pmtiles", "PMTiles")):
        p = tmp_path / f"v{ext}"
        pyogrio.write_dataframe(g, p, driver=driver, layer="iller", encoding="UTF-8", MAXZOOM="6")
        assert not core.is_raster(p)
        l = tools.open_any(p, core.list_sublayers(p)[0][0])
        assert set(l.gdf["ad"]) == {"Ankara", "İzmir"}


def test_pdf_carries_coordinates_and_reopens(tmp_path):
    other = core.Layer("nokta", gpd.GeoDataFrame({"ad": ["1", "2"]}, geometry=[box(402000, 4401000, 403000, 4402000), box(403000, 4401000, 404000, 4402000)], crs=CRS))
    other.visible = False
    lay = layout.default("Deneme", "Başlık", EXT)
    path = str(tmp_path / "harita.pdf")
    assert layout.export(lay, path, [square(), other], CRS) == []
    assert pdfmap.pages(path) == [("1. sayfa, koordinatlı", True)]
    assert pdfmap.convert(path, tmp_path / "g.tif", 1, 150)
    with rasterio.open(tmp_path / "g.tif") as s:
        assert core.CRS.from_user_input(s.crs).to_epsg() == 5254 and s.bounds.left == pytest.approx(400000, abs=60) and s.transform.a == pytest.approx(-s.transform.e, rel=.01)
    cell = 5
    assert pixel(tmp_path / "g.tif", 402500, 4401500) == [255, 0, 0]
    for d in (3 * cell, -3 * cell):                                # kenar birkaç piksel içinde doğru yerde
        assert (pixel(tmp_path / "g.tif", 402000 + d, 4401500) == [255, 0, 0]) == (d > 0)
        assert (pixel(tmp_path / "g.tif", 402500, 4402000 - d) == [255, 0, 0]) == (d > 0)
    lay["series"] = {"layer": "nokta", "field": "ad", "margin": 10}
    layout.export(lay, path, [square(), other], CRS)
    assert [g for _, g in pdfmap.pages(path)] == [True, True]
    pdfmap.convert(path, tmp_path / "h.tif", 2, 100)
    assert pixel(tmp_path / "h.tif", 403500, 4401500) != [255, 0, 0] and pixel(tmp_path / "h.tif", 402950, 4401500) == [255, 0, 0]


def test_window_opens_pdf_and_makes_tiles(win, tmp_path):  # noqa: F811
    win.add_layers([square()])
    win.canvas.resize(500, 300)
    win.canvas.set_extent(EXT)
    win.make_tiles({"low": 12, "high": 14, "form": "png", "path": str(tmp_path / "k")})
    wait(win)
    win.write_map(str(tmp_path / "m.pdf"))
    win.open_pdf(str(tmp_path / "m.pdf"), {"page": 1, "dpi": 100, "path": str(tmp_path / "m.tif")})
    wait(win)
    win.open_paths([str(tmp_path / "k.mbtiles")])
    wait(win)
    assert win.errors == [] and {l.name for l in win.layers} == {"kare", "m", "k"}
    from PySide6.QtGui import QPainter, QPdfWriter
    w = QPdfWriter(str(tmp_path / "düz.pdf"))
    p = QPainter(w)
    p.drawText(100, 100, "x")
    p.end()
    del p, w
    win.open_pdf(str(tmp_path / "düz.pdf"), {"page": 1, "dpi": 60, "path": str(tmp_path / "d.tif")})
    wait(win)
    assert type(win.model_windows[-1]).__name__ == "GeorefWindow" and win.errors == []
    win.model_windows[-1].close()
    win.open_pdf(str(tmp_path / "k.mbtiles"))
    assert "okunamadı" in win.errors.pop()
