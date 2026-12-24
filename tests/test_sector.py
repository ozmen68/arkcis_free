import geopandas as gpd
import pandas as pd
import pytest

from pafta import core, tools
from pafta.core import PaftaError
from test_linear import lines
from test_stats import app  # noqa: F401


def run(key, **v):
    return tools.execute("sector_" + key, v)


def table(name, **cols):
    return core.Layer(name, gpd.GeoDataFrame(cols, geometry=[None] * len(next(iter(cols.values())))))


def test_linear_tools_work_together():
    road = core.Layer("yol", lines([(0, 0), (3000, 0)], ad=["D100"]))
    r = run("route_create", lines=road, id="ad")[0]
    t = table("kaza", y=["D100", "D100", "X"], m=[500, 2500, 3])
    placed, lost = run("route_events", routes=r, id="ad", table=t, tid="y", **{"from": "m"})
    assert len(placed.gdf) == 2 and lost.gdf["konum"].tolist() == ["Yol bulunamadı"]
    assert run("route_locate", routes=r, id="ad", layer=placed)[0].gdf["ölçü"].round(2).tolist() == [500, 2500]
    ticks, pts = run("route_stations", routes=r, id="ad", tick=30)
    assert pts.gdf["etiket"].tolist() == ["0+000", "1+000", "2+000", "3+000"] and len(ticks.gdf) == 4
    a = table("a", y=["D100"] * 2, s=[0, 10], e=[10, 30], k=["x", "x"])
    assert run("route_dissolve", table=a, id="y", by=["k"], **{"from": "s", "to": "e"})[0].gdf["e"].tolist() == [30]
    assert len(run("route_overlay", a=a, aid="y", a0="s", a1="e", b=a, bid="y", b0="s", b1="e")[0].gdf) == 1
    with pytest.raises(PaftaError, match="dosyadan"):
        run("route_read", lines=road, id="ad")


def test_aviation_tools():
    axis = core.Layer("pist", lines([(0, 0), (3000, 0)]))
    s = run("ols", runway=axis, z0=100, z1=100, kind="Hassas yaklaşma", code=4)[0]
    assert s.gdf.geometry.has_z.all() and s.cat_field == "yüzey"
    o = core.Layer("direk", gpd.GeoDataFrame({"z": [100.0, 100], "h": [10.0, 60]}, geometry=lines([(1500, 500), (1501, 500)], [(1500, 900), (1501, 900)]).centroid, crs=5254))
    out = run("ols_check", runway=axis, z0=100, z1=100, layer=o, ground="z", height="h")[0]
    assert out.gdf["durum"].tolist() == ["Uygun", "Engel"] and "1 engel" in out.name
    with pytest.raises(PaftaError, match="en az birini"):
        run("ols_check", runway=axis, layer=o)


def test_topographic_tools():
    road = core.Layer("yol", lines([(0, 0), (3000, 0), (3000, 4000)]))
    s = run("sheets", area=road, scale="1:5.000")[0]
    assert len(s.gdf) > 2 and s.label_field == "pafta"
    assert run("sheets", name="I29-a1, G42")[0].gdf["ölçek"].tolist() == [25000, 100000]
    assert len(run("grid", area=road)[0].gdf) == 9 and run("grid", area=road, kind="degree", step=1)[0].crs.is_geographic
    assert len(run("smooth", layer=road)[0].gdf) == 1
    with pytest.raises(PaftaError):
        run("sheets")


def test_maritime_and_indoor_tools(tmp_path):
    import numpy as np
    from test_maritime import pts
    from test_raster import dem
    sea = dem(tmp_path, np.tile(np.arange(20.0), (10, 1)))
    assert len(run("depths", r=sea)[0].gdf) == 3 and len(run("clearance", r=sea)[0].gdf) == 3
    b = run("depths", r=sea)[0].gdf.total_bounds
    import shapely
    line = core.Layer("rota", gpd.GeoDataFrame(geometry=[shapely.LineString([(b[0] + 1, b[1] + 5), (b[2] - 1, b[1] + 5)])], crs=5254))
    assert run("track", lines=line, r=sea)[0].gdf["durum"].tolist() == ["Geçilemez", "Riskli", "Güvenli"]
    assert "2 iskandil" in run("soundings", layer=core.Layer("i", pts([(0, 0), (1, 1), (500, 0)], d=[3.0, 2, 9])), field="d")[0].name
    assert tools.execute("sector_seabed", {"r": sea, "fine": 2, "broad": 4}, str(tmp_path / "s.tif"))[0].raster_classes
    ways = core.Layer("koridor", lines([(0, 0), (100, 0)], [(0, 0), (100, 0)], kat=[0, 1]))
    stops, link = core.Layer("d", pts([(0, 0), (0, 0)], kat=[0, 1])), core.Layer("m", pts([(50, 0)], a=[0], b=[1]))
    guide, legs = run("indoor", ways=ways, floor="kat", stops=stops, sfloor="kat", links=link, **{"from": "a", "to": "b"})
    assert len(legs.gdf) == 2 and len(guide.gdf) == 4
    assert [f.visible for f in run("floors", layer=ways, floor="kat")] == [True, False]
    assert len(run("rooms", walls=core.Layer("w", lines([(0, 0), (5, 0), (5, 5), (0, 5), (0, 0)])))[0].gdf) == 1
