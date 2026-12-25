"""NetCDF ve GRIB: çevirme, tarih, özet, zaman serisi ve zaman çubuğu."""
import time

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.shutil import copy
from PySide6.QtWidgets import QApplication
from scipy.io import netcdf_file
from shapely.geometry import Point, box

from pafta import climate, core, tools
from test_automation import win  # noqa: F401


def make(path, days=730, units="days since 2019-01-01", calendar="standard", lon=None, level=None, down=False, unit="K", warming=0.0):
    """Değer = 273,15 + ay + enlem/100 + boylam/1000 (boylam -180..180)."""
    lon = np.arange(0, 360, 10.0) if lon is None else lon
    lat = np.arange(-85, 90, 10.0)
    lat = lat[::-1] if down else lat
    with netcdf_file(path, "w") as f:
        f.createDimension("time", days)
        f.createDimension("lat", len(lat))
        f.createDimension("lon", len(lon))
        dims = ["time", "lat", "lon"]
        if level:
            f.createDimension("level", len(level))
            f.createVariable("level", "f8", ("level",))[:] = level
            f.variables["level"].units = "hPa"
            dims.insert(1, "level")
        for n, v, u in (("time", np.arange(days), units), ("lat", lat, "degrees_north"), ("lon", lon, "degrees_east")):
            var = f.createVariable(n, "f8", (n,))
            var[:] = v
            var.units = u
        f.variables["time"].calendar = calendar
        x = np.where(lon > 180, lon - 360, lon)
        when = pd.date_range("2019-01-01", periods=days)
        month = when.month.to_numpy() + warming * (when.year.to_numpy() - 2019)
        a = 273.15 + month[:, None, None] + lat[None, :, None] / 100 + x[None, None, :] / 1000
        if level:
            a = a[:, None] + np.arange(len(level))[None, :, None, None] * 100
        t = f.createVariable("t2m", "f4", tuple(dims))
        t[:] = a
        t.units, t.long_name = unit, "Hava sicakligi"
    return path


def at(path, x, y, band=1):
    with rasterio.open(path) as s:
        return float(next(s.sample([(x, y)], band))[0])


@pytest.mark.parametrize("down", [False, True])
def test_values_dates_and_longitudes(tmp_path, down):
    v, = climate.variables(make(tmp_path / "ş hava.nc", down=down))
    assert v.unit == "K" and len(v.times) == 730 and v.times[0] == pd.Timestamp("2019-01-01") and "730 zaman" in v.text
    out = climate.convert(v, tmp_path / "o.tif")
    for x, y in ((30, 35), (-170, -85), (-10, 85), (170, 5)):
        assert at(out, x, y) == pytest.approx(1 + y / 100 + x / 1000, abs=1e-3)
    l = core.open_raster(out)
    assert l.extent(core.parse_crs(4326))[0] >= -186 and l.moments()[31] == np.datetime64("2019-02-01")
    cut = climate.convert(v, tmp_path / "k.tif", (25, 30, 46, 43), core.parse_crs(4326), celsius=False)
    with rasterio.open(cut) as s:
        assert s.shape == (2, 3) and s.tags()["PAFTA_BIRIM"] == "K"
    assert at(cut, 30, 35, 40) == pytest.approx(273.15 + 2 + .35 + .03, abs=1e-3)
    with pytest.raises(core.PaftaError, match="dışında"):
        climate.convert(climate.variables(make(tmp_path / "b.nc", 3, lon=np.arange(20, 50, 5.0)))[0], tmp_path / "x.tif", (100, 0, 110, 10), core.parse_crs(4326))


def test_levels_and_calendars(tmp_path):
    a, b = climate.variables(make(tmp_path / "d.nc", 4, level=[850, 500]))
    assert "850" in a.level and "500" in b.level and at(climate.convert(b, tmp_path / "b.tif"), 30, 35, 2) == pytest.approx(101.38, abs=1e-2)
    d = lambda v, u, c="standard": climate.decode(v, u, c)
    assert d([59, 365], "days since 2020-01-01", "noleap").tolist() == [pd.Timestamp("2020-03-01"), pd.Timestamp("2021-01-01")]
    assert d([30, 45.5], "days since 2020-01-01", "360_day").tolist() == [pd.Timestamp("2020-02-01"), pd.Timestamp("2020-02-16 12:00")]
    assert d([14], "months since 2000-01-15").tolist() == [pd.Timestamp("2001-03-15")]
    assert d([1051896], "hours since 1900-01-01 00:00:0.0").tolist() == [pd.Timestamp("2020-01-01")]
    assert d([737792], "days since 0001-01-01").tolist() == [pd.Timestamp("2021-01-01")]     # eski takvimde iki gün kayma
    assert d([737424], "days since 0001-01-01", "proleptic_gregorian").tolist() == [pd.Timestamp("2020-01-01")]
    assert d([1], "days since 2020-01-01", "bilinmeyen") is None and d([1], "metre") is None


def test_grib_keeps_unit_and_value_together(tmp_path):
    src = tmp_path / "t.tif"
    with rasterio.open(src, "w", driver="GTiff", width=8, height=6, count=1, dtype="float32", crs="EPSG:4326", transform=rasterio.transform.from_origin(26, 42, 1, 1)) as s:
        s.write(np.full((6, 8), 11.85, "float32"), 1)          # GDAL yazarken °C bekler, dosyaya Kelvin yazar
    copy(src, tmp_path / "t.grib2", driver="GRIB", DISCIPLINE="0", IDS="CENTER=98 REF_TIME=2020-05-01T00:00:00Z", PDS_PDTN="0", PDS_TEMPLATE_ASSEMBLED_VALUES="0 0 2 0 0 0 0 1 6 103 0 2 255 0 0")
    v, = climate.variables(tmp_path / "t.grib2")
    assert v.unit == "K" and v.times[0] == pd.Timestamp("2020-05-01 06:00")
    assert at(climate.convert(v, tmp_path / "g.tif"), 30, 39) == pytest.approx(11.85, abs=.05)
    assert at(climate.convert(v, tmp_path / "h.tif", celsius=False), 30, 39) == pytest.approx(285, abs=.05)


def test_summary_and_series(tmp_path):
    l = core.open_raster(climate.convert(climate.variables(make(tmp_path / "h.nc", warming=.5))[0], tmp_path / "h.tif"))
    run = lambda **k: tools.execute("raster_climate", {"r": l, "period": "Ay", "how": "ortalama", "anomaly": False, **k}, str(tmp_path / f"{len(list(tmp_path.iterdir()))}.tif"), None, [])[0]
    m = run()
    assert len(m.moments()) == 24 and at(m.raster, 30, 35, 14) == pytest.approx(2.88, abs=1e-3)
    y = run(period="Yıl", how="toplam")
    assert at(y.raster, 30, 35, 1) == pytest.approx(sum(d.month + .38 for d in pd.date_range("2019-01-01", "2019-12-31")), rel=1e-4)
    assert at(run(period="Yılın ayları (uzun yıllar)", how="en yüksek").raster, 30, 35, 12) == pytest.approx(12.88, abs=1e-3)
    names = [n for n, _, _ in climate.groups(pd.DatetimeIndex(l.moments()), "Mevsim")]
    assert names[:2] == ["Kış 2019", "İlkbahar 2019"] and names[4] == "Kış 2020"
    d = run(anomaly=True)
    assert at(d.raster, 30, 35, 3) == pytest.approx(-.25, abs=1e-3) and at(d.raster, 30, 35, 15) == pytest.approx(.25, abs=1e-3) and d.stretch[1][0][0] < 0 < d.stretch[1][0][1]
    p = core.Layer("il", gpd.GeoDataFrame({"ad": ["Ankara", "Boş", "Bölge"]}, geometry=[Point(33, 40.5), Point(33, 40), box(20, 30, 45, 50)], crs=4326))
    t = tools.execute("raster_climate_series", {"r": l, "v": p, "field": "ad"}, None, None, [])[0].gdf
    assert len(t) == 730 * 3 and t["tarih"][3] == pd.Timestamp("2019-01-02") and t["birim"][0] == "°C"
    assert t["değer"][0] == pytest.approx(1 + .45 + .03, abs=1e-3)
    with pytest.raises(core.PaftaError, match="zamanlı"):
        climate.summarize(_plain(tmp_path), tmp_path / "q.tif")


def _plain(tmp_path):
    with rasterio.open(tmp_path / "duz.tif", "w", driver="GTiff", width=4, height=4, count=1, dtype="float32", crs="EPSG:4326", transform=rasterio.transform.from_origin(0, 4, 1, 1)) as s:
        s.write(np.ones((4, 4), "float32"), 1)
    return core.open_raster(tmp_path / "duz.tif")


def test_time_bar_moves_the_raster(win, tmp_path):  # noqa: F811
    def wait():
        t = time.time()
        while win._job and time.time() - t < 30:
            QApplication.processEvents()
            time.sleep(.01)
    make(tmp_path / "h.nc", 90)
    win.open_climate(tmp_path / "h.nc", {"path": str(tmp_path / "h.tif")})
    wait()
    wait()
    assert win.errors == []
    l, bar = win.layers[0], win.time
    assert l.name == "Hava sicakligi" and not bar.isHidden() and bar.edges is not None and l.moment_band() == 1 and bar.step.currentText() == "Gün" and len(bar.edges) == 91
    bar.step.setCurrentText("Ay")
    bar.slider.setValue(1)
    assert l.moment_band() == 59
    shown = dict(core.raster_values(l, 30, 35, core.parse_crs(4326)))
    assert shown["28.02.2019"] == "2,38 °C" and any("90 tarihte" in k for k in shown)
    frames = list(bar.frames()())
    assert len(frames) == 3 and (frames[0] != frames[2]).any()
    bar.toggle(False)
    assert l.moment_band() is None


def test_file_name_outside_the_system_alphabet(tmp_path, monkeypatch):
    p = make(tmp_path / "ş.nc", days=3) or tmp_path / "ş.nc"
    monkeypatch.setattr(climate, "_ansi", lambda path: str(path).isascii())
    v = climate.variables(p)[0]
    assert "ş" not in str(v.source) and len(v.bands) == 3
    assert climate.variables(p)[0].source == v.source                # ikinci kez kopyalanmaz
    climate.convert(v, tmp_path / "o.tif")
    assert core.open_raster(tmp_path / "o.tif").moments() is not None
