import shutil

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import pytest
import shapely
from shapely.geometry import LineString, MultiPolygon, Point, box

from pafta import core, edit


@pytest.fixture
def layer():
    gdf = gpd.GeoDataFrame({"ad": ["a", "b", "c"], "kat": [1, 2, 3]},
                           geometry=[box(0, 0, 10, 10), box(10, 0, 20, 10), box(40, 0, 50, 10)], crs=5254)
    l = core.Layer("p", gdf)
    l.history = edit.History()
    return l


def test_vertices():
    donut = shapely.Polygon([(0, 0), (10, 0), (10, 10), (0, 10)], [[(4, 4), (6, 4), (6, 6), (4, 6)]])
    multi = MultiPolygon([donut, box(20, 0, 30, 10)])
    moved = edit.move_vertex(multi, 0, -5, -5)
    assert moved.geoms[0].exterior.coords[0] == moved.geoms[0].exterior.coords[-1] == (-5, -5)
    assert multi.geoms[0].exterior.coords[0] == (0, 0)  # özgün nesne değişmez
    added = edit.insert_vertex(multi, 5, 3.9)
    assert len(added.geoms[0].interiors[0].coords) == 6 and added.geoms[1].equals(multi.geoms[1])
    gone = edit.delete_vertex(multi, 0)
    assert gone.geoms[0].exterior.is_closed and len(gone.geoms[0].exterior.coords) == 4
    with pytest.raises(core.PaftaError):
        edit.delete_vertex(shapely.Polygon([(0, 0), (1, 0), (0, 1)]), 1)
    z = edit.insert_vertex(LineString([(0, 0, 10), (10, 0, 20)]), 5, 1)
    assert z.coords[1] == (5, 1, 15)
    assert edit.move_vertex(z, 0, 1, 1).coords[0] == (1, 1, 10)


def test_features_and_history(layer):
    before = layer.gdf
    edit.add_features(layer, [box(60, 0, 70, 10)])
    assert len(layer.gdf) == 4 and pd.isna(layer.gdf.kat[3]) and str(layer.gdf.kat.dtype) == "Int64"
    assert layer.selected.tolist() == [False, False, False, True] and layer.gdf.crs.to_epsg() == 5254
    assert edit.delete_selected(layer) == 1
    layer.selected[:2] = True
    assert edit.merge_selected(layer) == 2 and layer.gdf.area.tolist() == [200, 100]
    layer.selected[:] = False
    assert edit.split_features(layer, LineString([(5, -5), (5, 15)])) == (1, 2)
    assert sorted(layer.gdf.area) == [50, 100, 150] and layer.gdf.ad.tolist() == ["a", "c", "a"]
    layer.set_value(0, "ad", "yeni")
    for _ in range(5):
        layer.history.undo()
    pd.testing.assert_frame_equal(pd.DataFrame(layer.gdf), pd.DataFrame(before))
    for _ in range(5):
        layer.history.redo()
    assert layer.gdf.ad.tolist() == ["yeni", "c", "a"] and layer.history.redo() is None
    with pytest.raises(core.PaftaError):
        edit.split_features(layer, LineString([(100, 0), (101, 0)]))


def test_move_other_crs(layer):
    geo = core.Layer("g", layer.gdf.to_crs(4326))
    geo.selected[0] = True
    crs = core.parse_crs(5254)
    edit.move_selected(geo, (0, 0), (100, 50), crs)
    assert geo.gdf.to_crs(5254).geometry[0].bounds == pytest.approx((100, 50, 110, 60), abs=0.01)
    assert geo.gdf.crs.to_epsg() == 4326


def test_draw_checks():
    with pytest.raises(core.PaftaError):
        edit.make_geometry("Polygon", [(0, 0), (1, 1), (1, 0), (0, 1)])
    with pytest.raises(core.PaftaError):
        edit.make_geometry("LineString", [(0, 0), (0, 0)])
    assert edit.make_geometry("Polygon", [(0, 0), (1, 0), (1, 1)]).area == 0.5


def test_snap(layer):
    assert edit.snap([layer], layer.crs, 10.5, 9.8, 1) == (10, 10)
    assert edit.snap([layer], layer.crs, 5, 10.5, 1) == (5, 10)
    assert edit.snap([layer], layer.crs, 30, 30, 1) is None


def test_fields(layer):
    edit.add_field(layer, "nüfus", "tamsayı")
    edit.calculate(layer, "nüfus", "[kat] * 100")
    assert layer.gdf["nüfus"].tolist() == [100, 200, 300]
    edit.add_field(layer, "yoğunluk", "ondalık")
    edit.calculate(layer, "yoğunluk", "yuvarla([nüfus] / alan(), 2)")
    assert layer.gdf["yoğunluk"].round().tolist() == [1, 2, 3]
    edit.calculate(layer, "ad", 'büyük("i" + [ad]) + "-" + metin([kat])')
    assert layer.gdf["ad"].tolist() == ["İA-1", "İB-2", "İC-3"]
    layer.selected[1] = True
    edit.calculate(layer, "ad", 'eğer([kat] > 1 and [kat] < 3, "orta", "diğer")')
    assert layer.gdf["ad"].tolist() == ["İA-1", "orta", "İC-3"]
    with pytest.raises(core.PaftaError):
        edit.calculate(layer, "nüfus", "[kat] / 4")
    for bad in ("__import__('os')", "[yok] + 1", "[kat].values", "1 +", "[ad] * 5", "open('x')"):
        with pytest.raises(core.PaftaError):
            edit.calculate(layer, "nüfus", bad)
    edit.delete_field(layer, "nüfus")
    assert "nüfus" not in layer.fields
    with pytest.raises(core.PaftaError):
        edit.add_field(layer, "AD", "metin")


def test_join(layer):
    other = core.Layer("t", gpd.GeoDataFrame({"no": ["1", "3", "3"], "ad": ["x", "y", "z"], "n": [5, 6, 7]},
                                             geometry=[None] * 3))
    assert edit.join_table(layer, other, "kat", "no") == (2, 1)
    assert layer.gdf["ad_2"].fillna("-").tolist() == ["x", "-", "y"]
    assert layer.gdf["n"].tolist()[::2] == [5, 6] and pd.isna(layer.gdf["n"][1])


@pytest.mark.parametrize("ext", [".gdb", ".gpkg", ".shp", ".geojson"])
def test_save_to_source(tmp_path, layer, ext):
    path = tmp_path / f"veri{ext}"
    data = layer.gdf.to_crs(4326) if ext == ".geojson" else layer.gdf
    core.export(data, path, "parsel")
    if ext in (".gdb", ".gpkg"):
        core.export(data, path, "komsu")
    src = core.open_vector(path, "parsel" if ext in (".gdb", ".gpkg") else None)
    src.set_value(0, "ad", "Işık")
    src.set_value(1, "kat", "")
    edit.add_features(src, [shapely.transform(src.gdf.geometry[0], lambda c: c + 0.0001)])
    backup = edit.save_to_source(src)
    assert not src.dirty and backup.exists()
    again = core.open_vector(path, src.sublayer)
    assert again.gdf["ad"][0] == "Işık" and len(again.gdf) == 4
    assert again.gdf["kat"].isna().tolist() == [False, True, False, True]
    assert pd.api.types.is_integer_dtype(again.gdf["kat"].dtype)
    old = core.open_vector(backup / "veri.shp" if ext == ".shp" else backup, src.sublayer)
    assert old.gdf["ad"].tolist() == ["a", "b", "c"]
    if ext in (".gdb", ".gpkg"):
        assert len(core.open_vector(path, "komsu").gdf) == 3
    assert not list(tmp_path.glob(".pafta_*"))
    src.set_value(0, "ad", "ikinci")  # aynı oturumda yeniden kaydedilebilir
    # başka program dosyayı değiştirdiyse üzerine yazılmaz
    other = core.open_vector(path, src.sublayer)
    other.set_value(0, "ad", "dış")
    edit.save_to_source(other)
    with pytest.raises(core.PaftaError, match="değiştirilmiş"):
        edit.save_to_source(src)
    assert core.open_vector(path, src.sublayer).gdf["ad"][0] == "dış"


def test_save_failure_keeps_source(tmp_path, layer, monkeypatch):
    path = tmp_path / "v.shp"
    core.export(layer.gdf, path)
    src = core.open_vector(path)
    src.set_value(0, "ad", "x")
    real, calls = edit.os.rename, []

    def flaky(a, b):
        calls.append(a)
        if len(calls) == 7:
            raise PermissionError("kilitli")
        real(a, b)
    monkeypatch.setattr(edit.os, "rename", flaky)
    with pytest.raises(core.PaftaError, match="olduğu gibi"):
        edit.save_to_source(src)
    assert core.open_vector(path).gdf["ad"].tolist() == ["a", "b", "c"]
    assert sorted(p.suffix for p in tmp_path.iterdir()) == [".cpg", ".dbf", ".prj", ".shp", ".shx"]


def test_gdb_lock_and_kml_refused(tmp_path, layer):
    path = tmp_path / "k.gdb"
    core.export(layer.gdf, path, "p")
    src = core.open_vector(path, "p")
    (path / "x.lock").write_text("")
    with pytest.raises(core.PaftaError, match="açık"):
        edit.save_to_source(src)
    with pytest.raises(core.PaftaError):
        edit.check_saveable(layer)


def test_empty_layer_roundtrip(tmp_path):
    l = edit.new_layer("yeni", "Polygon", core.parse_crs(5254), [("ad", "metin"), ("n", "tamsayı"), ("t", "tarih")])
    assert l.kind == "vector" and l.geometry_name() == "Alan"
    core.save_project(tmp_path / "a.pafta", [l], l.crs, [0, 0, 1, 1])
    back = core.load_project(tmp_path / "a.pafta")[0][0]
    assert back.kind == "vector" and back.geom_type == "Polygon" and back.fields == ["ad", "n", "t"]
    edit.add_features(back, [box(0, 0, 1, 1)])
    back.set_value(0, "t", "2026-01-05")
    back.set_value(0, "n", "4")
    core.export(back.gdf, tmp_path / "x.gpkg")
    assert core.open_vector(tmp_path / "x.gpkg").gdf["n"][0] == 4


def test_gdb_shape_fields(tmp_path, layer):
    path = tmp_path / "s.gdb"
    data = layer.gdf.assign(Shape_Length=0.0, Shape_Area=0.0)
    core.export(data, path, "p")
    src = core.open_vector(path, "p")
    area = next(f for f in src.fields if f.lower() == "shape_area")
    assert src.gdf[area].tolist() == [100, 100, 100]
    edit.set_geometries(src, [0], [box(0, 0, 5, 10)])
    edit.save_to_source(src)
    assert src.gdf[area].tolist() == [50, 100, 100]
