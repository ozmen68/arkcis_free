"""Nokta listesi, özet çizelgesi, dönüşüm ve ifraz."""
import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString, Point, Polygon, box

from pafta import core, survey

CRS = core.parse_crs(5254)


def pts(xy, names, crs=CRS):
    return core.Layer("n", gpd.GeoDataFrame({"ad": names}, geometry=[Point(p) for p in xy], crs=crs))


def test_point_lists_in_every_dialect(tmp_path):
    texts = {"ncn": "P.1   500100.125   4400200.500  850.25 AGAC\nP.2   500110.000   4400210.000  851.00\n",
             "csv": "ad;X;Y;Z;kod\nP.1;4400200,500;500100,125;850,25;AGAC\nP.2;4400210;500110;851;\n",
             "txt": "P.1,500100.125,4400200.5,850.25,AGAC\nP.2,500110,4400210,851\n",
             "tab": "# Türkçe açıklama\nP.1\t500100,125\t4400200,500\t850,25\tAGAC\nP.2\t500110\t4400210\t851\n",
             "bos": "P.1 500100,125 4400200,500 850,25 AGAC\nP.2 500110,000 4400210,000 851,00\n"}
    for name, text in texts.items():
        p = tmp_path / f"n.{name}"
        p.write_text(text, encoding="cp1254")
        g = survey.read_points(p)
        assert g["nokta"].tolist() == ["P.1", "P.2"], name
        assert (g.geometry.x[0], g.geometry.y[0], g["kot"][0], g["kod"][0]) == (500100.125, 4400200.5, 850.25, "AGAC"), name
    (tmp_path / "a.ncn").write_text("1 10 20 0\n2 30 40 0\n")
    with pytest.raises(core.PaftaError, match="Sırayı"):
        survey.read_points(tmp_path / "a.ncn")
    assert survey.read_points(tmp_path / "a.ncn", "xy").geometry.x.tolist() == [20, 40]
    (tmp_path / "b.ncn").write_text("1 500000 4400000 0\n2 bozuk 4400000\n3 500000 4400000 0\n")
    with pytest.raises(core.PaftaError, match="2. satır"):
        survey.read_points(tmp_path / "b.ncn")


def test_written_list_reads_back(tmp_path):
    l = core.Layer("n", gpd.GeoDataFrame({"ad": ["Köşe 1", "2"], "k": ["ağaç", None]}, geometry=[Point(500100.1234, 4400000.5, 12.5), Point(500200, 4400100, 0)], crs=CRS))
    assert survey.write_points(l, tmp_path / "o.ncn", "ad", "k") == 2
    g = survey.read_points(tmp_path / "o.ncn")
    assert g["nokta"][0] == "Köşe_1" and g["kod"][0] == "ağaç" and g.geometry.x[0] == 500100.123 and g["kot"][0] == 12.5
    with pytest.raises(core.PaftaError, match="derece"):
        survey.write_points(core.Layer("n", l.gdf.to_crs(4326)), tmp_path / "x.ncn")


def test_corner_table():
    l = core.Layer("p", gpd.GeoDataFrame({"no": ["101/1", "101/2"]}, geometry=[box(0, 0, 30, 40), box(30, 0, 50, 40)], crs=CRS))
    points, t = survey.corners(l, "no", "K")
    assert len(points) == 6 and len(t) == 8                         # ortak kenarın köşeleri bir kez
    a = t[t["parsel"] == "101/1"]
    assert a["nokta"].tolist() == ["K1", "K2", "K3", "K4"] and a[["Y", "X"]].iloc[0].tolist() == [0, 40]
    assert a["semt_grad"].tolist() == [100, 200, 300, 0] and a["kenar_m"].tolist() == [30, 40, 30, 40] and a["alan_m2"].iloc[0] == 1200
    assert survey.bearing(1, 1) == pytest.approx(50)


def test_helmert_recovers_and_finds_the_bad_point():
    r = np.random.default_rng(4)
    old = r.uniform(0, 5000, (12, 2)) + [500000, 4400000]
    k, a = 1 + 25e-6, np.radians(.0012)
    m = k * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    new = (old - old.mean(0)) @ m.T + old.mean(0) + [-35.2, -180.7] + r.normal(0, .01, old.shape)
    new[4] += [.35, -.2]
    names = [f"N{i}" for i in range(12)]
    A, B = pts(old, names), pts(new, names[::-1][::-1])
    fit, table, crs = survey.match(A, "ad", B, "ad")
    assert table.loc[table["durum"] == "uyuşumsuz", "nokta"].tolist() == ["N4"]
    fit, table, crs = survey.match(A, "ad", B, "ad", skip="N4")
    s = {n: v for n, v, _ in fit.summary()}
    assert fit.m0 == pytest.approx(.01, abs=.005) and s["Ölçek farkı"] == pytest.approx(25, abs=5) and s["Dönüklük"] == pytest.approx(.0012 / .9, abs=5e-4)
    assert (table["durum"] == "uygun").sum() == 11 and table["vektör_cm"].iloc[-1] == pytest.approx(40.3, abs=3)
    out = survey.apply(fit, core.Layer("x", gpd.GeoDataFrame(geometry=[Point(*old[0], 7.0)], crs=CRS)), crs)
    assert out.geometry[0].distance(Point(new[0])) < .03 and out.geometry[0].z == 7
    exact = survey.Fit(old[:3], (old[:3] - 5) * [1.1, .9], "afin")
    assert np.abs(exact.v).max() < 1e-6 and exact.m0 is None
    with pytest.raises(core.PaftaError, match="doğru"):
        survey.Fit([[0, 0], [1, 1], [2, 2]], [[0, 0], [1, 1], [2, 2]], "afin")


def test_parcels_split_to_the_exact_area():
    para = Polygon([(500000, 4400000), (500080, 4400010), (500095, 4400062), (500020, 4400070), (499990, 4400030)])
    assert survey.targets("500; 1.250,5; kalan".replace("1.250,5", "1250,5"), 5000) == [500, 1250.5, 3249.5]
    assert survey.targets("4 eşit", 1000) == [250] * 4 and survey.targets("300 m²; 200", 1000) == [300, 200, 500]
    road = LineString([(499990, 4399990), (500100, 4400004)])
    for how in survey.CUTS:
        for flip in (False, True):
            got = survey.divide(para, survey.targets("500; 1250,5; kalan", para.area), how, road, flip)
            assert [round(g.area, 3) for g in got[:2]] == [500, 1250.5] and sum(g.area for g in got) == pytest.approx(para.area, abs=1e-3)
            assert got[0].intersection(got[1]).area < 1e-4
    front = survey.divide(para, [para.area / 3] * 3, survey.CUTS[0], road)
    side = LineString([(500000, 4400000), (500080, 4400010)])
    assert all(g.buffer(.001).intersection(side).length > 5 for g in front)        # her parçanın yola cephesi var
    l = core.Layer("p", gpd.GeoDataFrame({"no": ["7"], "malik": ["Ayşe"]}, geometry=[para], crs=CRS))
    out = survey.split_layer(l, "2 eşit", survey.CUTS[1], None, "no")
    assert out["yeni_parsel"].tolist() == ["7-1", "7-2"] and out["malik"].tolist() == ["Ayşe"] * 2 and out["yeni_alan"][0] == out["yeni_alan"][1]
    for bad, text in (("9000; kalan", "büyük"), ("abc", "noktalı"), ("1 eşit", "2 ile")):
        with pytest.raises(core.PaftaError, match=text):
            survey.targets(bad, 5000)
