import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import geopandas as gpd
import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox
from shapely.geometry import Point

from pafta import core, edit, gdb
from pafta.gdb import Domain, Relationship
from pafta.widgets import DomainDialog
from test_app import wait, win  # noqa: F401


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


def test_row_save_keeps_rules(db):
    """Kaynağa kayıt değer listelerini, ilişkileri ve diğer katmanları korur."""
    gdb.write_domain(db, Domain("Tür", "", gdb.STRING, {"a": "Ağaç", "b": "Çelik"}))
    gdb.assign_domain(db, "direk", "tür", "Tür")
    if db.suffix == ".gdb":
        gdb.add_relationship(db, Relationship("r", "direk", "bakım", "no", "direk_no"))
    l = core.open_vector(db, "direk")
    l.history = edit.History()
    ids = l.fids.copy()
    edit.add_features(l, [Point(5e5 + 9, 44e5)], rows=[1])
    l.set_value(0, "tür", "b")
    edit.set_geometries(l, [1], [Point(5e5 + 5, 44e5)])
    assert l.fids.tolist() == [*ids, -1]
    l.history.undo()
    l.history.redo()
    assert l.fids.tolist() == [*ids, -1]
    edit.save_to_source(l)
    back = core.open_vector(db, "direk")
    assert back.gdf["tür"].tolist() == ["b", "b", "b"] and back.gdf["no"].tolist() == [1, 2, 2]
    assert [g.x for g in back.gdf.geometry] == [5e5, 5e5 + 5, 5e5 + 9]
    assert back.fids[:2].tolist() == ids.tolist() and (l.fids == back.fids).all()
    assert gdb.field_domains(db, "direk") == {"tür": "Tür"}
    assert len(core.open_vector(db, "bakım").gdf) == 2
    back.selected[0] = True
    edit.delete_selected(back)
    if db.suffix == ".gdb":
        assert len(gdb.relationships(db)) == 1
        with pytest.raises(core.PaftaError, match="ilişki"):
            edit.save_to_source(back)
    else:
        edit.save_to_source(back)
        assert core.open_vector(db, "direk").fids.tolist() == [2, 3]


def test_row_save_fields(db):
    l = core.open_vector(db, "direk")
    edit.add_field(l, "tarih", "tarih")
    l.set_value(1, "tarih", "2026-01-05")
    edit.add_field(l, "say", "tamsayı")
    l.set_value(0, "say", "7")
    edit.delete_field(l, "kot")
    edit.save_to_source(l)
    back = core.open_vector(db, "direk")
    assert set(back.fields) >= {"no", "tür", "tarih", "say"} and "kot" not in back.fields
    assert str(back.gdf["tarih"][1])[:10] == "2026-01-05" and back.gdf["say"][0] == 7


def test_split_piece_is_new_record(tmp_path):
    from shapely.geometry import LineString, box
    path = tmp_path / "b.gpkg"
    core.export(gpd.GeoDataFrame({"ad": ["x", "y"]}, geometry=[box(0, 0, 10, 10), box(20, 0, 30, 10)], crs=5254), path, "p")
    l = core.open_vector(path, "p")
    edit.split_features(l, LineString([(5, -1), (5, 11)]))
    assert l.fids.tolist() == [1, 2, -1]
    edit.save_to_source(l)
    assert core.open_vector(path, "p").gdf.area.sum() == 200


SUBTYPE_XML = """<DEFeatureClassInfo><Name>direk</Name><SubtypeFieldName>no</SubtypeFieldName><DefaultSubtypeCode>1</DefaultSubtypeCode>
<Subtypes><Subtype><SubtypeName>Aydınlatma</SubtypeName><SubtypeCode>1</SubtypeCode><FieldInfos><SubtypeFieldInfo>
<FieldName>tür</FieldName><DomainName>Tür</DomainName></SubtypeFieldInfo></FieldInfos></Subtype>
<Subtype><SubtypeName>Enerji</SubtypeName><SubtypeCode>2</SubtypeCode></Subtype></Subtypes></DEFeatureClassInfo>"""


def test_subtype_rules(db):
    l = core.open_vector(db, "direk")
    d = Domain("Tür", "", gdb.STRING, {"a": "Ağaç"})
    l.rules = gdb.Rules({}, *gdb.parse_subtypes(SUBTYPE_XML, {"Tür": d}))
    assert l.domain(0, "tür") is d and l.domain(1, "tür") is None
    assert l.domain(0, "no").codes == {1: "Aydınlatma", 2: "Enerji"}
    with pytest.raises(core.PaftaError):
        l.set_value(0, "tür", "x")
    with pytest.raises(core.PaftaError):
        l.set_value(0, "no", "9")
    l.set_value(1, "tür", "x")
    assert not l.rule_problems().any()
    l.set_value(1, "no", "1")
    assert l.rule_problems().tolist() == [False, True]


def test_domain_window(win, db, monkeypatch):
    win.add_layers([core.open_vector(db, "bakım"), core.open_vector(db, "direk")])
    l = next(x for x in win.layers if x.name == "direk")
    win.list.setCurrentRow(win.layers.index(l))

    def fill(self):
        self.name.setText("Tür")
        self.text.setPlainText("a = Ağaç\nb = Çelik")
        self._check()
        assert self.result() == 1
        return 1
    monkeypatch.setattr(DomainDialog, "exec", fill)
    win.edit_domains()
    wait(win)
    assert win.errors == [] and gdb.domains(db)["Tür"].codes == {"a": "Ağaç", "b": "Çelik"}

    def link(self):
        combo = self.links.cellWidget(l.fields.index("tür"), 1)
        combo.setCurrentIndex(combo.findData("Tür"))
        self._check()
        return 1
    monkeypatch.setattr(DomainDialog, "exec", link)
    win.edit_domains()
    wait(win)
    m, col = win.table.model, l.fields.index("tür")
    assert m.index(0, col).data() == "Ağaç" and m.index(0, col).data(Qt.EditRole) == "a"
    box = win.table.view.itemDelegate().createEditor(win, None, m.index(0, col))
    assert isinstance(box, QComboBox) and box.count() == 3
    box.setCurrentIndex(2)
    win.table.view.itemDelegate().setModelData(box, m, m.index(0, col))
    assert l.gdf["tür"][0] == "b"
    m.setData(m.index(0, col), "yok")
    assert l.gdf["tür"][0] == "b" and "listesinde yok" in win.errors.pop()
    edit.save_to_source(l, win.layers)  # kural değişikliğinden sonra da kaydedilebilir
    assert len(list(db.parent.glob("a_yedek_*"))) == 3

    monkeypatch.setattr(DomainDialog, "exec", lambda self: (self.pick.setCurrentIndex(1), self.remove.setChecked(True), 1)[2])
    win.edit_domains()
    wait(win)
    assert gdb.domains(db) == {} and l.rules is None
    if db.suffix == ".gdb":
        edit.change_database(db, win.layers, lambda p: gdb.add_relationship(p, Relationship("r", "direk", "bakım", "no", "direk_no")))
        l.selected[0] = True
        win.select_related()
        assert next(x for x in win.layers if x.name == "bakım").selected.all()
    assert win.errors == []


def test_same_layer_opened_twice(db):
    a, b, other = (core.open_vector(db, n) for n in ("direk", "direk", "bakım"))
    a.set_value(0, "tür", "yeni")
    edit.save_to_source(a, [a, b, other])
    other.set_value(0, "direk_no", "2")
    edit.save_to_source(other, [a, b, other])
    b.set_value(1, "tür", "eski")
    with pytest.raises(core.PaftaError, match="değiştirilmiş"):  # yoksa ilk değişikliği geri alırdı
        edit.save_to_source(b, [a, b, other])
    assert core.open_vector(db, "direk").gdf["tür"][0] == "yeni"
