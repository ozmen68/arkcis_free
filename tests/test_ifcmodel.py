import numpy as np
import pytest
import shapely
from pyproj import Transformer

from pafta import core, ifcmodel, tools
from pafta.core import PaftaError

ifcopenshell = pytest.importorskip("ifcopenshell")


def _model(path, schema="IFC4", place=None, unit="MILLI"):
    """10 x 0,3 x 3 m bir duvar; dosya birimi milimetre."""
    f = ifcopenshell.file(schema=schema)
    k = 1000.0 if unit else 1.0
    point = lambda *c: f.createIfcCartesianPoint([float(v) for v in c])
    axes = f.createIfcAxis2Placement3D(point(0, 0, 0), None, None)
    context = f.createIfcGeometricRepresentationContext(None, "Model", 3, 1e-5, axes, f.createIfcDirection([0.0, 1.0]))
    units = f.createIfcUnitAssignment([f.createIfcSIUnit(None, "LENGTHUNIT", unit, "METRE")])
    who = None
    if schema == "IFC2X3":
        app = f.createIfcOrganization(None, "x")
        who = f.createIfcOwnerHistory(f.createIfcPersonAndOrganization(f.createIfcPerson(None, "x"), app), f.createIfcApplication(app, "1", "x", "x"), None, "ADDED", None, None, None, 0)
    new = ifcopenshell.guid.new
    project = f.createIfcProject(new(), who, "Proje", None, None, None, None, [context], units)
    geo = place if place and len(place) == 2 else None
    dms = lambda v: [int(v), int(v % 1 * 60), int(v * 60 % 1 * 60), int(v * 3600 % 1 * 1e6)]
    site = f.createIfcSite(new(), who, "Arsa", None, None, f.createIfcLocalPlacement(None, axes), None, None, "ELEMENT", *((dms(geo[1]), dms(geo[0]), 0.0) if geo else (None, None, None)), None, None)
    storey = f.createIfcBuildingStorey(new(), who, "Zemin kat", None, None, f.createIfcLocalPlacement(None, axes), None, None, "ELEMENT", 0.0)
    f.createIfcRelAggregates(new(), who, None, None, project, [site])
    f.createIfcRelAggregates(new(), who, None, None, site, [storey])
    shape = f.createIfcExtrudedAreaSolid(f.createIfcRectangleProfileDef("AREA", None, f.createIfcAxis2Placement2D(f.createIfcCartesianPoint([5 * k, .15 * k]), None), 10 * k, .3 * k), axes,
                                         f.createIfcDirection([0.0, 0.0, 1.0]), 3 * k)
    body = f.createIfcProductDefinitionShape(None, None, [f.createIfcShapeRepresentation(context, "Body", "SweptSolid", [shape])])
    wall = f.createIfcWall(new(), who, "Dış duvar", None, None, f.createIfcLocalPlacement(None, axes), body, None)
    f.createIfcRelContainedInSpatialStructure(new(), who, None, None, [wall], storey)
    if place and len(place) == 3:
        crs = f.createIfcProjectedCRS("EPSG:5254", None, None, None, None, None, None)
        f.createIfcMapConversion(context, crs, *[float(v) for v in place], 0.0, 1.0, None)
    f.write(str(path))
    return path


def test_map_coordinates_are_used(tmp_path):
    layer = core.open_vector(_model(tmp_path / "a.ifc", place=(500000, 4400000, 900)))
    r = layer.gdf.iloc[0]
    assert layer.gdf.crs.to_epsg() == 5254 and (r["ad"], r["tür"], r["kat"], r["ifc_sınıfı"]) == ("Dış duvar", "Duvar", "Zemin kat", "IfcWall")
    assert r["hacim_m3"] == pytest.approx(9) and (r["alt_kot"], r["üst_kot"]) == (900, 903)
    np.testing.assert_allclose(layer.gdf.total_bounds, [499999.7, 4400000, 500000, 4400010], atol=1e-3)     # model doğusu haritada kuzeye bakıyor


@pytest.mark.parametrize("schema", ["IFC2X3", "IFC4"])
def test_site_position_and_metres(tmp_path, schema):
    layer = core.open_vector(_model(tmp_path / "a.ifc", schema, (32.85, 39.92), None))
    e, n = Transformer.from_crs(4326, 32636, always_xy=True).transform(32.85, 39.92)
    assert layer.gdf.crs.to_epsg() == 32636
    np.testing.assert_allclose(layer.gdf.total_bounds, [e, n, e + 10, n + .3], atol=.05)


def test_placing_by_hand(tmp_path):
    f = _model(tmp_path / "a.ifc")
    assert core.open_vector(f).gdf.crs is None
    g = tools.execute("3d_city_ifc", {"file": str(f), "crs": "5254", "x": 500100.0, "y": 4400200.0, "z": 50.0, "turn": 90.0}, None)[0].gdf
    assert g.crs.to_epsg() == 5254 and shapely.get_coordinates(g.geometry.values, include_z=True)[:, 2].min() == pytest.approx(50)
    np.testing.assert_allclose(g.total_bounds, [500099.7, 4400200, 500100, 4400210], atol=1e-3)
    with pytest.raises(PaftaError):
        tools.execute("3d_city_ifc", {"file": str(f), "crs": "4326"}, None)


def test_broken_file(tmp_path):
    (tmp_path / "b.ifc").write_text("ISO-10303-21; bozuk")
    with pytest.raises(PaftaError):
        core.open_vector(tmp_path / "b.ifc")
    assert ifcmodel.is_ifc(tmp_path / "b.ifc")
