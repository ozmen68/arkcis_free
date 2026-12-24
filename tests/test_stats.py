import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from PySide6.QtWidgets import QApplication
from shapely.geometry import box

from pafta import core, model, spatialstat as ss, timestat, toolui, tools
from pafta.core import PaftaError
from test_raster import X, Y, vec

app = QApplication.instance() or QApplication([])


def city(n=400, seed=0, crs=None):
    """Doğuda yüksek değerler; y = 2 + a·(1 + konum) + 0,5·b"""
    r = np.random.default_rng(seed)
    x, y = r.uniform(0, 2000, n), r.uniform(0, 2000, n)
    a, b = r.normal(size=n), r.normal(size=n) * 3
    v = np.where((x > 1500) & (y > 1500), 30, 10) + r.normal(size=n)
    layer = vec(*shapely.points(x + X, y + Y), v=v, a=a, b=b, y=2 + a * (1 + x / 500) + .5 * b + r.normal(size=n) * .2, tür=np.where(a > 0, "A", "B"),
                sayı=r.poisson(np.exp(.5 + .4 * a)), var=(a + r.normal(size=n) * .5 > 0).astype(int),
                tarih=pd.Timestamp("2024-01-15") + pd.to_timedelta(r.integers(0, 700, n), "D"))
    if crs:
        layer.set_data(layer.gdf.to_crs(crs))
    return layer


def run(key, tmp_path=None, **v):
    return tools.execute("stat_" + key, v, str(tmp_path / f"{key}.tif") if tools.ALL["stat_" + key].suffix else None)


def lookup(note, name):
    return note.gdf.set_index("ölçü")["değer"][name]


def test_moran_on_a_checkerboard_and_a_gradient():
    cells = [box(X + i * 10, Y + j * 10, X + i * 10 + 10, Y + j * 10 + 10) for i in range(8) for j in range(8)]
    rook = [(i + j) % 2 for i in range(8) for j in range(8)]
    d = ss.data(vec(*cells, r=rook), ["r"])
    w = ss.weights(d, "touch")
    assert w.sum() == 2 * (2 * 7 * 8 + 2 * 49)
    side = w.copy()         # yalnızca kenar komşuları: satranç tahtası tam eksi ilişki
    i, j = side.nonzero()
    far = np.abs(d.xy[i] - d.xy[j]).sum(1) > 11
    side[i[far], j[far]] = 0
    side.eliminate_zeros()
    assert ss.moran(d.x[:, 0], side)[0] == pytest.approx(-1)
    assert ss.moran(d.xy[:, 0], w)[0] > .8


def test_every_tool_on_projected_and_geographic_data(tmp_path):
    for crs in (None, 4326):
        c = city(300, crs=crs)
        sheet, cross, lags, note = run("krige", tmp_path, v=c, field="v", cell=100)
        assert sheet.raster and len(cross.gdf) == 300 and lags.kind == "table" and "Menzil (m)" in set(note.gdf["ölçü"])
        assert lookup(run("moran", layer=c, field="v")[0], "Sonuç") == "kümelenmiş"
        assert (run("moran_distance", layer=c, field="v", steps=4)[0].gdf["tepe"] == "evet").sum() == 1
        hot = run("hot", layer=c, field="v")[0]
        place = hot.gdf.to_crs(5254).geometry
        corner = (place.x > X + 1600) & (place.y > Y + 1600)
        assert hot.gdf["sınıf"][corner].str.startswith("Sıcak").all() and hot.gdf.crs == c.gdf.crs
        assert not hot.gdf["sınıf"][(place.x < X + 1200) & (place.y < Y + 1200)].str.startswith("Sıcak").any()
        kinds = run("lisa", layer=c, field="v", tries=199)[0].gdf["grup"]
        assert (kinds[corner] == "Yüksek-Yüksek küme").mean() > .8
        assert float(lookup(run("nearest", layer=c)[0], "Oran").replace(",", ".")) == pytest.approx(1, abs=.15)
        assert (run("ripley", layer=c, tries=39)[0].gdf["sonuç"] == "rastgele").mean() > .6
        rings, spots = run("spread", layer=c, group="tür")
        assert len(rings.gdf) == 4 and len(spots.gdf) == 4
        out = run("regress", layer=c, y="y", fields=["a", "b"])
        assert out[1].gdf["katsayı"][2] == pytest.approx(.5, abs=.1)
        assert run("regress", layer=c, y="sayı", fields="a", family="poisson")[1].gdf["katsayı"][1] == pytest.approx(.4, abs=.15)
        assert run("regress", layer=c, y="var", fields="a", family="logit")[1].gdf["katsayı"][1] > 1
        local = run("gwr", layer=c, y="y", fields="a, b")[0]
        assert np.corrcoef(local.gdf["k_a"], 1 + (place.x - X) / 500)[0, 1] > .97
        assert run("forest", layer=c, y="tür", fields=["a", "b"])[0].gdf["tahmin"].eq(c.gdf["tür"]).mean() > .95
        assert run("forest", layer=c, y="y", fields=["a", "b"], target=c)[1].gdf["değişken"][0] == "a"
        assert len(run("emerging", layer=c, time="tarih", cell=500, step="Üç ay", reach=800)) == 3


def test_poisson_and_logit_match_their_score_equations():
    c = city(500, 3)
    d = ss.data(c, ["sayı", "var", "a", "b"])
    a = np.column_stack([np.ones(500), d.x[:, 2:]])
    for col, fam in ((0, "poisson"), (1, "logit")):
        *_, mu, e, _ = ss.glm(d.x[:, col], d.x[:, 2:], ["a", "b"], fam)
        assert np.allclose(a.T @ e, 0, atol=1e-6)


def test_clusters_and_groups():
    r = np.random.default_rng(1)
    pts = np.vstack([r.normal(c, 15, (60, 2)) for c in ((0, 0), (500, 0), (0, 500))] + [r.uniform(-300, 900, (20, 2))]) + [X, Y]
    layer = vec(*shapely.points(pts), q=np.r_[np.repeat([1.0, 5, 9], 60), r.uniform(0, 10, 20)])
    for method in ("DBSCAN", "HDBSCAN"):
        out = run("density", layer=layer, method=method)
        assert int(lookup(out[1], "Küme sayısı")) == 3 and out[0].gdf["küme"][:60].nunique() == 1
    grid = [box(X + i * 10, Y + j * 10, X + i * 10 + 10, Y + j * 10 + 10) for i in range(12) for j in range(12)]
    flip = vec(*grid, q=[float((i // 4) % 2) + .01 * j for i in range(12) for j in range(12)])     # değerler 0-1-0 şeritleri
    assert run("groups", layer=flip, fields=["q"], count=2)[0].gdf["grup"].nunique() == 2
    near = run("groups", layer=flip, fields=["q"], count=3, together=True)[0].gdf
    for _, g in near.groupby("grup"):
        assert shapely.union_all(g.geometry.values).geom_type == "Polygon"


def test_reading_times():
    want = pd.Timestamp("2024-03-05")
    for v in ("05.03.2024", "2024-03-05", "5/3/2024", 20240305, want):
        assert timestat.times([v, v])[0] == want
    assert timestat.times(["05.03.2024 14:30"])[0] == pd.Timestamp("2024-03-05 14:30")
    assert timestat.times([1999, 2005]).dt.year.tolist() == [1999, 2005]
    assert timestat.times(["2024-03-05T10:00:00", None]).isna().tolist() == [False, True]
    assert timestat.time_fields(city(50)) == ["tarih"]
    with pytest.raises(PaftaError, match="tarih"):
        timestat.times(["elma"])


def test_kendall_by_hand():
    s, z, p = timestat.kendall([[1, 2, 3, 4, 5], [5, 5, 5, 5, 5], [1, 1, 2, 2, 3]])
    assert s.tolist() == [10, 0, 8]
    assert z[0] == pytest.approx(9 / np.sqrt(5 * 4 * 15 / 18)) and z[1] == 0
    assert z[2] == pytest.approx(7 / np.sqrt((5 * 4 * 15 - 2 * 2 * 9) / 18))


def test_cube_and_emerging_patterns():
    t = pd.to_datetime(["2024-01-31", "2024-02-01", "2024-04-10", "2024-05-01"] * 3)
    c, x, starts, _ = timestat.cube(vec(*shapely.points([[X, Y]] * 12), t=t), "t", 10, "Ay")
    assert x.tolist() == [[3, 3, 0, 3, 3]] and starts[0] == pd.Timestamp("2024-01-01")
    _, x, starts, _ = timestat.cube(vec(*shapely.points([[X, Y]] * 12), t=t + pd.to_timedelta(np.repeat([0, 200, 400], 4), "D")), "t", 10, "Ay", 2)
    assert x.sum() == 12 and starts[-1] <= pd.Timestamp("2025-06-05") < starts[-1] + pd.DateOffset(months=2)
    gx, gy = np.meshgrid(np.arange(15) * 100.0, np.arange(15) * 100.0)
    centres = np.column_stack([gx.ravel(), gy.ravel()])
    r = np.random.default_rng(0)
    cube = r.poisson(3, (225, 12)).astype(float)
    at = lambda i, j: (np.abs(gx.ravel() / 100 - i) <= 1) & (np.abs(gy.ravel() / 100 - j) <= 1)
    cube[at(2, 2)] += 25                                # hep sıcak
    cube[np.ix_(at(12, 2), [11])] += 25                 # yalnızca son adım
    cube[np.ix_(at(2, 12), range(11))] += 25            # son adım dışında hep
    cube[np.ix_(at(12, 12), range(8, 12))] += 25        # son dört adım
    table, _, _ = timestat.emerging(centres, cube, 150, 0)
    seen = {k: table["desen"][at(*k) & (gx.ravel() / 100 == k[0]) & (gy.ravel() / 100 == k[1])].iloc[0] for k in ((2, 2), (12, 2), (2, 12), (12, 12))}
    assert seen == {(2, 2): "kalıcı sıcak", (12, 2): "yeni sıcak", (2, 12): "geçmişte kalan sıcak", (12, 12): "ardışık sıcak"}


def test_forms_offer_number_fields_and_history_keeps_them():
    c = city(60)
    form = toolui.ToolForm(None, tools.ALL["stat_regress"], [c], preset={"y": "y", "fields": "b, a"})
    assert form.values()["fields"] == ["b", "a"] and "tür" not in form.widgets["fields"].data_
    with pytest.raises(PaftaError, match="en az bir alan"):
        tools.check(tools.ALL["stat_regress"], {"layer": c, "y": "y"})
    with pytest.raises(PaftaError, match="tür"):
        tools.check(tools.ALL["stat_regress"], {"layer": c, "y": "y", "fields": ["tür"]})
    m = model.from_history([{"tool": "stat_groups", "values": {"layer": {"layer": "k"}, "fields": "a, b", "count": 3.0, "together": False}, "outputs": ["Gruplar"]}])
    out = model.run(m, {m["inputs"][0]["id"]: c}, ".")
    assert out[0].gdf["grup"].nunique() == 3
    assert toolui.ToolForm(None, tools.ALL["stat_krige"], [city(60, crs=4326)]).values()["cell"] >= 1


def test_hidden_by_time():
    c = city(50)
    crs = core.parse_crs("5254")
    whole_gdf = c.gdf
    c.time_field, c.window = "tarih", (pd.Timestamp("2024-03-01"), pd.Timestamp("2024-09-01"))
    want = c.gdf["tarih"].between("2024-03-01", "2024-08-31")
    arr, tree, bounds = c.geoms(crs)
    assert 0 < want.sum() < 50 and [g is not None for g in arr] == want.tolist() and np.isfinite(bounds).all(1).sum() == want.sum()
    assert c.geoms(crs)[1] is tree
    gdf = c.gdf.copy()
    gdf["tarih"] = pd.Timestamp("2024-04-01")       # veri değişince eski süzgeç kalmaz
    c.edit(gdf)
    assert all(g is not None for g in c.geoms(crs)[0])
    c.edit(whole_gdf)
    c.window = None
    whole = c.geoms(crs)
    assert c.geoms(crs)[1] is whole[1]


def test_clear_errors():
    c = city(60)
    c.gdf["eş"] = 1.0
    c.gdf["a2"] = c.gdf["a"] * 2
    for key, v, text in (("moran", {"field": "eş"}, "aynı"), ("regress", {"y": "y", "fields": ["a", "a2"]}, "birleşimi"), ("regress", {"y": "y", "fields": ["y"]}, "açıklayıcı"),
                         ("regress", {"y": "a", "fields": ["b"], "family": "logit"}, "0 ve 1"), ("hot", {"field": "v", "near": "touch"}, "alan katman"),
                         ("emerging", {"time": "tür", "cell": 100}, "tarih"), ("emerging", {"time": "tarih", "cell": 100, "step": "Yıl"}, "zaman dilimi")):
        with pytest.raises(PaftaError, match=text):
            run(key, layer=c, **v)
