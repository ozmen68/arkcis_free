import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
import pandas as pd
import pytest
import rasterio
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox
from shapely.geometry import Point, box

from pafta import climate, core, rastertools, tools, widgets
from pafta import window as w
from pafta import symbology
from test_raster import X, Y, dem, grid, vec

app = QApplication.instance() or QApplication([])


@pytest.fixture
def win(monkeypatch):
    win = w.MainWindow()
    monkeypatch.setattr(win, "ok_to_discard", lambda: True)
    win.resize(900, 600)
    win.show()
    yield win
    win._job, win.modified = None, False
    win.close()


def layers(tmp_path):
    x, y = grid(60, 60)
    z = dem(tmp_path, 200 - (y - Y) * -0.05 + abs(x - x.mean()) * 0.1 + (x - X) % 70 * 0.01, "yer")
    pts = vec(Point(X + 105, Y + 105), Point(X + 405, Y + 405), Point(X + 505, Y + 95), Point(X + 50, Y + 500), Point(X + 300, Y + 15),
              h=[1.0, 5.0, 3.0, 2.0, 4.0], ad=list("abcde"))
    pts.name = "noktalar"
    area = vec(box(X + 100, Y + 100, X + 400, Y + 400), n=[3])
    area.name = "alanlar"
    return z, pts, area


def timed(layer, path):
    """Rasterin üç aylık, zamanlı eşi."""
    with rasterio.open(layer.raster) as src:
        band, profile = src.read(1), {**src.profile, "count": 3}
    with rasterio.open(path, "w", **profile) as dst:
        for i in range(3):
            dst.write(band + i, i + 1)
        climate._tag(dst, "°C", pd.DatetimeIndex(["2024-01-15", "2024-02-15", "2024-03-15"]), "sıcaklık")
    return core.open_raster(path)


@pytest.mark.parametrize("key", rastertools.TOOLS)
def test_every_tool_from_the_menu(win, tmp_path, monkeypatch, key):
    z, pts, area = layers(tmp_path)
    if key == "polygonize":
        z = dem(tmp_path, np.random.default_rng(0).integers(0, 3, (10, 10)), "sinif")
    if key.startswith("climate"):
        z = timed(z, tmp_path / "zamanli.tif")
    win.add_layers([z, pts, area])
    errors = []
    monkeypatch.setattr(win, "error", errors.append)

    def accept(dlg):
        if key == "streams":
            dlg.widgets["cells"].setValue(50)
        if key == "cost":
            dlg.widgets["t"].setCurrentIndex(1)
        return QDialog.Accepted
    monkeypatch.setattr(widgets.FormDialog, "exec", accept)
    before = len(win.layers)
    win.run_tool("raster_" + key)
    wait_job(win)
    assert errors == []
    added = len(win.layers) - before
    assert added == (2 if key == "cost" else 1)
    suffix = rastertools.TOOLS[key][5]
    new = win.layers[1 if key == "cost" else 0]
    if suffix:
        with rasterio.open(new.raster) as s:
            assert s.read(1, masked=True).count() > 0
        assert not list(tmp_path.glob(".*.tif*")) and new.raster_ramp in symbology.RAMPS
    else:
        assert len(new.gdf)
    win.canvas.redraw()


def wait_job(win):
    """Gerçek olay döngüsüyle bekler; QTest.qWait arka plandaki Python kodunu aç bırakır."""
    loop, timer = QEventLoop(), QTimer()
    timer.timeout.connect(lambda: win._job is None and loop.quit())
    timer.start(5)
    QTimer.singleShot(20000, loop.quit)
    loop.exec()
    assert win._job is None, "iş bitmedi"


def test_output_file_is_protected(win, tmp_path, monkeypatch):
    z, *_ = layers(tmp_path)
    win.add_layers([z])
    errors, path = [], {"p": z.raster}
    monkeypatch.setattr(win, "error", errors.append)

    def accept(dlg):
        dlg.widgets["cikti"].edit.setText(path["p"])
        return QDialog.Accepted
    monkeypatch.setattr(widgets.FormDialog, "exec", accept)
    win.run_tool("raster_slope")
    assert "açık bir katman" in errors.pop()
    other = tmp_path / "eski.tif"
    other.write_bytes(b"onemli")
    path["p"] = str(tmp_path / "eski")
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.No)
    win.run_tool("raster_slope")
    assert other.read_bytes() == b"onemli" and len(win.layers) == 1
    with pytest.raises(core.PaftaError):
        tools.execute("raster_warp", {"r": z, "crs": "", "cell": 0.0001, "method": "en yakın (sınıflı veri)"}, str(other))
    assert other.read_bytes() == b"onemli" and not list(tmp_path.glob(".*"))


def test_small_numbers_survive_the_form():
    dlg = widgets.FormDialog(None, "x", [("n", "n", "number", 0.00025), ("m", "m", "number", 10)])
    assert dlg.values() == {"n": 0.00025, "m": 10} and dlg.widgets["m"].text() == "10"
    assert dlg.widgets["n"].text()[1:] in (".00025", ",00025") and core.round_step(0.0034) == pytest.approx(0.002)


def test_missing_layers_are_explained(win, monkeypatch):
    errors = []
    monkeypatch.setattr(win, "error", errors.append)
    for key in rastertools.TOOLS:
        win.run_tool("raster_" + key)
    assert len(errors) == len(rastertools.TOOLS)
