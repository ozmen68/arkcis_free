import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Point

from pafta import core, gdb
from pafta.gdb import Domain, Relationship


@pytest.fixture(params=[".gdb", ".gpkg"])
def db(tmp_path, request):
    path = tmp_path / f"a{request.param}"
    pts = [Point(5e5, 44e5), Point(5e5 + 1, 44e5)]
    core.export(gpd.GeoDataFrame({"no": np.array([1, 2], "int32"), "tür": ["a", "b"], "kot": [1.5, 2.5]},
                                 geometry=pts, crs=5254), path, "direk")
    core.export(gpd.GeoDataFrame({"direk_no": np.array([1, 1], "int32")}, geometry=pts, crs=5254), path, "bakım")
    return path


def test_domains(db):
    gdb.write_domain(db, Domain("Tür", "Direk türü", gdb.STRING, {"a": "Ağaç", "b": "Çelik"}))
    gdb.write_domain(db, Domain("Kot", "", gdb.REAL, low=0.5, high=10))
    gdb.write_domain(db, Domain("No", "", gdb.INTEGER, {1: "Bir", 2: "İki"}))
    gdb.assign_domain(db, "direk", "tür", "Tür")
    gdb.assign_domain(db, "direk", "kot", "Kot")
    found = gdb.domains(db)
    assert found["Tür"].codes == {"a": "Ağaç", "b": "Çelik"} and found["No"].codes == {1: "Bir", 2: "İki"}
    assert (found["Kot"].low, found["Kot"].high) == (0.5, 10)
    assert gdb.field_domains(db, "direk") == {"tür": "Tür", "kot": "Kot"}
    assert found["Tür"].problem("c") and not found["Tür"].problem("a") and found["Kot"].problem(11)
    gdb.write_domain(db, Domain("Tür", "", gdb.STRING, {"a": "Ahşap"}))
    assert gdb.domains(db)["Tür"].codes == {"a": "Ahşap"}
    with pytest.raises(core.PaftaError):
        gdb.assign_domain(db, "direk", "tür", "Kot")
    gdb.assign_domain(db, "direk", "tür", None)
    assert gdb.field_domains(db, "direk") == {"kot": "Kot"}
    gdb.delete_domain(db, "Tür")
    assert set(gdb.domains(db)) == {"Kot", "No"}
    assert core.open_vector(db, "direk").gdf["tür"].tolist() == ["a", "b"]  # veri değişmedi


def test_relationships(db):
    r = Relationship("direk_bakım", "direk", "bakım", "no", "direk_no")
    if db.suffix == ".gpkg":
        with pytest.raises(core.PaftaError):
            gdb.add_relationship(db, r)
        return
    gdb.add_relationship(db, r)
    assert gdb.relationships(db) == [r]
    gdb.delete_relationship(db, "direk_bakım")
    assert gdb.relationships(db) == []


def test_other_formats_are_refused(tmp_path):
    with pytest.raises(core.PaftaError):
        gdb.domains(tmp_path / "a.shp")
