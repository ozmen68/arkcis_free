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
