import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely

from pafta import core, linear
from pafta.core import PaftaError
from test_raster import X, Y


def lines(*coords, crs=5254, **cols):
    return gpd.GeoDataFrame(cols, geometry=[shapely.linestrings(np.array(c, float) + [X, Y]) for c in coords], crs=crs)


def xy(g):
    return (shapely.get_coordinates(g) - [X, Y]).round(3).tolist()


def test_routes_chain_scattered_pieces_from_a_corner():
    g = lines([(100, 0), (200, 0)], [(100, 0), (0, 0)], [(250, 0), (300, 0)], yol=["D1"] * 3)
    r, _ = linear.create(g, "yol", corner=(0, 0))
    assert r["başlangıç"][0] == 0 and r["bitiş"][0] == pytest.approx(250) and len(r) == 1
    r, _ = linear.create(g, "yol", corner=(1, 0), scale=.001, origin=5, gaps=True)
    assert r["bitiş"][0] == pytest.approx(5.3)
    e, state = linear.events(r, "yol", pd.DataFrame({"y": ["D1"], "m": [5.0]}), "y", "m")
    assert xy(e.geometry[0]) == [[300, 0]]


def test_measures_survive_files_and_reprojection(tmp_path):
    g = lines([(0, 0), (100, 0), (100, 50)], yol=[7], a=[1000], b=[1600])
    r, _ = linear.create(g, "yol", "fields", "a", "b")
    core.export(r, tmp_path / "r.gpkg")
    back = core.open_vector(tmp_path / "r.gpkg").gdf.to_crs(4326)
    e, state = linear.events(back, "yol", pd.DataFrame({"y": [7.0, 7, 8, 7], "m": [1400, 1500, 1, 9]}), "y", "m")
    assert state.tolist() == ["Tamam", "Tamam", "Yol bulunamadı", "Ölçü yolun dışında"]
    p = e.to_crs(5254).geometry
    assert np.allclose(xy(p[0]) + xy(p[1]), [[100, 0], [100, 25]], atol=.01) and p[2] is None


def test_line_events_offset_and_partial():
    r, _ = linear.create(lines([(0, 0), (100, 0), (100, 100)], yol=["a"]), "yol")
    t = pd.DataFrame({"y": ["a"] * 3, "s": [50, 180, 20], "e": [150, 260, 10], "k": [0, 0, 5]})
    g, state = linear.events(r, "yol", t, "y", "s", "e", "k")
    assert xy(g.geometry[0]) == [[50, 0], [100, 0], [100, 50]] and state.tolist() == ["Tamam", "Bir bölümü yolun dışında", "Tamam"]
    assert xy(g.geometry[2]) == [[10, -5], [20, -5]]        # sağa kaydırma: doğuya giderken güney


def test_calibration_interpolates_and_extends():
    r, _ = linear.create(lines([(0, 0), (100, 0)], yol=["a"]), "yol")
    pts = gpd.GeoDataFrame({"y": ["a", "a", "a", "b"], "m": [1000, 1400, 1500, 3]}, geometry=shapely.points(np.array([[20, 1], [60, 0], [80, 0], [0, 0]]) + [X, Y]), crs=5254)
    c, used, left = linear.calibrate(r, "yol", pts, "y", "m")
    assert (used, left) == (3, 1) and c["başlangıç"][0] == pytest.approx(800) and c["bitiş"][0] == pytest.approx(1600)
    g, _ = linear.events(c, "yol", pd.DataFrame({"y": ["a"] * 2, "m": [1200, 1450]}), "y", "m")
    assert np.allclose(xy(g.geometry[0]) + xy(g.geometry[1]), [[40, 0], [70, 0]], atol=.01)
    pts["m"] = [1000, 900, 1500, 3]
    with pytest.raises(PaftaError, match="sırayla"):
        linear.calibrate(r, "yol", pts, "y", "m")


def test_locate_points_and_areas():
    r, _ = linear.create(lines([(0, 0), (100, 0)], [(0, 500), (100, 500)], yol=["a", "b"]), "yol")
    pts = gpd.GeoDataFrame({"no": [1, 2, 3], "yol": "x"}, geometry=shapely.points(np.array([[30, 4], [30, 497], [50, 250]]) + [X, Y]), crs=5254)
    g, out = linear.locate(r, "yol", pts, 10)
    assert out == 1 and g["yol_2"].tolist() == ["a", "b"] and g["ölçü"].round(3).tolist() == [30, 30] and g["kaydırma"].round(3).tolist() == [-4, 3]
    area = gpd.GeoDataFrame({"n": [1]}, geometry=[shapely.box(X + 20, Y - 5, X + 60, Y + 5)], crs=5254)
    g, out = linear.locate(r, "yol", area)
    assert out == 0 and g[["baş_ölçü", "son_ölçü"]].round(3).values.tolist() == [[20, 60]]


def test_stations_are_labelled_and_ticked():
    r, _ = linear.create(lines([(0, 0), (0, 2600)], yol=["a"]), "yol")
    p, t = linear.stations(r, "yol", 500, 20)
    assert p["etiket"].tolist() == ["0+000", "0+500", "1+000", "1+500", "2+000", "2+500"] and p["yön"][0] == 0
    assert xy(t.geometry[1]) == [[-10, 500], [10, 500]]


def test_overlay_and_dissolve():
    a = pd.DataFrame({"y": ["1", "1"], "s": [0, 100], "e": [100, 200], "kaplama": ["asfalt", "beton"]})
    b = pd.DataFrame({"y": [1], "s": [50], "e": [150], "hız": [90]})
    i = linear.overlay(a, ("y", "s", "e"), b, ("y", "s", "e"))
    assert i[["baş_ölçü", "son_ölçü", "kaplama"]].values.tolist() == [[50, 100, "asfalt"], [100, 150, "beton"]]
    u = linear.overlay(a, ("y", "s", "e"), b, ("y", "s", "e"), "outer")
    assert u["baş_ölçü"].tolist() == [0, 50, 100, 150] and u["hız"].isna().tolist() == [True, False, False, True]
    d = linear.dissolve(pd.DataFrame({"y": ["1"] * 4, "s": [0, 10, 30, 12], "e": [10, 20, 40, 15], "k": ["x"] * 4}), ("y", "s", "e"), ["k"])
    assert d[["s", "e"]].values.tolist() == [[0, 20], [30, 40]]


def test_measures_read_from_a_file_with_m_values(tmp_path):
    (tmp_path / "a.csv").write_text(f'id,WKT\nr1,"LINESTRING M ({X} {Y} 10, {X + 100} {Y} 20, {X + 200} {Y} 60)"\n')
    (tmp_path / "a.prj").write_text("")
    import pyogrio
    vrt = tmp_path / "a.vrt"
    vrt.write_text(f'<OGRVRTDataSource><OGRVRTLayer name="a"><SrcDataSource>{tmp_path / "a.csv"}</SrcDataSource><LayerSRS>EPSG:5254</LayerSRS></OGRVRTLayer></OGRVRTDataSource>')
    r, skipped = linear.from_source(str(vrt), "a", "id")
    g, _ = linear.events(r, "id", pd.DataFrame({"y": ["r1"], "m": [40]}), "y", "m")
    assert xy(g.geometry[0]) == [[150, 0]] and skipped == 0
