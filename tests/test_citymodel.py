import json

import geopandas as gpd
import numpy as np
import pytest
import shapely

from pafta import citymodel, core, edit
from pafta.core import Layer, PaftaError

GML = '''<?xml version="1.0"?>
<CityModel xmlns="http://www.opengis.net/citygml/2.0" xmlns:b="http://www.opengis.net/citygml/building/2.0" xmlns:gml="http://www.opengis.net/gml" xmlns:gen="http://www.opengis.net/citygml/generics/2.0">
<gml:boundedBy><gml:Envelope srsName="EPSG:5254" srsDimension="3"><gml:lowerCorner>500000 4400000 0</gml:lowerCorner><gml:upperCorner>500010 4400010 6</gml:upperCorner></gml:Envelope></gml:boundedBy>
<cityObjectMember><b:Building gml:id="B1"><gen:stringAttribute name="mahalle"><gen:value>Çay</gen:value></gen:stringAttribute><b:measuredHeight>6</b:measuredHeight>
<b:boundedBy><b:RoofSurface><b:lod2MultiSurface><gml:MultiSurface><gml:surfaceMember>%s</gml:surfaceMember></gml:MultiSurface></b:lod2MultiSurface></b:RoofSurface></b:boundedBy>
<b:boundedBy><b:WallSurface><b:lod2MultiSurface><gml:MultiSurface><gml:surfaceMember>%s</gml:surfaceMember></gml:MultiSurface></b:lod2MultiSurface></b:WallSurface></b:boundedBy>
</b:Building></cityObjectMember></CityModel>'''


def _poly(points):
    return "<gml:Polygon><gml:exterior><gml:LinearRing><gml:posList>" + " ".join(str(v) for p in points for v in p) + "</gml:posList></gml:LinearRing></gml:exterior></gml:Polygon>"


def _file(tmp_path, swap=False):
    x, y = 500000, 4400000
    roof = [(x, y, 6), (x + 10, y, 6), (x + 10, y + 10, 6), (x, y + 10, 6), (x, y, 6)]
    wall = [(x, y, 0), (x + 10, y, 0), (x + 10, y, 6), (x, y, 6), (x, y, 0)]
    if swap:
        roof, wall = ([(b, a, c) for a, b, c in q] for q in (roof, wall))
    f = tmp_path / "kent.gml"
    f.write_text(GML % (_poly(roof), _poly(wall)), encoding="utf-8")
    return f


@pytest.mark.parametrize("swap", [False, True])
def test_citygml(tmp_path, swap):
    layer = core.open_vector(_file(tmp_path, swap))
    g = layer.gdf
    assert g.crs.to_epsg() == 5254 and sorted(g["yüzey"]) == ["Duvar", "Çatı"] and set(g["kimlik"]) == {"B1"} and g["mahalle"][0] == "Çay" and g["yükseklik_m"][0] == 6
    np.testing.assert_allclose(g.total_bounds, [500000, 4400000, 500010, 4400010])
    assert shapely.get_coordinates(g.geometry.values, include_z=True)[:, 2].max() == 6


def test_source_is_never_overwritten(tmp_path):
    f = _file(tmp_path)
    with pytest.raises(PaftaError, match="desteklenmiyor"):
        edit.check_saveable(core.open_vector(f))
    flat = Layer("bina", gpd.GeoDataFrame({"kat": [2]}, geometry=[shapely.box(5e5, 44e5, 5e5 + 10, 44e5 + 8)], crs=5254))
    out = tmp_path / "x.city.json"
    citymodel.write(flat, out, 6.0)
    before = out.read_bytes()
    with pytest.raises(PaftaError, match="modeli"):
        edit.check_saveable(core.open_vector(out))
    with pytest.raises(PaftaError, match="zaten var"):
        citymodel.write(flat, out, 6.0)
    assert out.read_bytes() == before


def test_cityjson_round_trip(tmp_path):
    hole = shapely.box(5e5, 44e5, 5e5 + 20, 44e5 + 20).difference(shapely.box(5e5 + 5, 44e5 + 5, 5e5 + 9, 44e5 + 9))
    flat = Layer("bina", gpd.GeoDataFrame({"kat": [3], "ad": ["Okul"]}, geometry=[hole], crs=5254))
    a = tmp_path / "a.city.json"
    assert citymodel.write(flat, a, 9.0) == 1
    got = core.open_vector(a)
    g = got.gdf.set_index("yüzey")
    assert set(g.index) == {"Çatı", "Duvar", "Taban"} and g.crs.to_epsg() == 5254 and g["ad"].iloc[0] == "Okul"
    assert g.geometry["Çatı"].area == pytest.approx(400 - 16) and shapely.get_num_geometries(g.geometry["Duvar"]) == 8
    assert {z for _, _, z in shapely.get_coordinates(g.geometry["Çatı"], include_z=True)} == {9.0}
    b = tmp_path / "b.city.json"
    assert citymodel.write(got, b) == 1                      # yüzeyleri belli model aynen geri yazılır
    again = core.open_vector(b).gdf.set_index("yüzey")
    assert all(again.geometry[k].equals(g.geometry[k]) or again.geometry[k].area == pytest.approx(g.geometry[k].area) for k in g.index)
    assert shapely.get_num_geometries(again.geometry["Duvar"]) == 8 and json.loads(b.read_text(encoding="utf-8"))["version"] == "2.0"


def test_plain_files_are_left_alone(tmp_path):
    f = tmp_path / "d.geojson"
    gpd.GeoDataFrame({"a": [1]}, geometry=[shapely.Point(30, 40)], crs=4326).to_file(f, driver="GeoJSON")
    f.rename(tmp_path / "d.json")
    assert citymodel.sniff(tmp_path / "d.json") is None and len(core.open_vector(tmp_path / "d.json").gdf) == 1
    (tmp_path / "bozuk.gml").write_text("<CityModel xmlns='http://www.opengis.net/citygml/2.0'><a>")
    with pytest.raises(PaftaError):
        core.open_vector(tmp_path / "bozuk.gml")


def test_tool_writes_buildings(tmp_path):
    from pafta import tools
    flat = Layer("bina", gpd.GeoDataFrame({"boy": [4.0, 7.0]}, geometry=[shapely.box(5e5, 44e5, 5e5 + 10, 44e5 + 8), shapely.box(5e5 + 20, 44e5, 5e5 + 30, 44e5 + 8)], crs=5254))
    out = tools.execute("3d_city_write", {"layer": flat, "height": "boy", "file": str(tmp_path / "k")}, None)[0].gdf
    assert (tmp_path / "k.city.json").exists() and out["kimlik"].nunique() == 2
    assert sorted(shapely.get_coordinates(g, include_z=True)[:, 2].max() for g in out[out["yüzey"] == "Çatı"].geometry) == [4, 7]
