import json

import numpy as np
import pandas as pd
import pytest
import shapely
from shapely.geometry import LineString, MultiPoint, Point, Polygon, box

from pafta import convert, core, gdb, quality as q, workflow
from pafta.core import PaftaError
from test_raster import X, Y, vec


def bad(layers, kind, layer="v", **args):
    found, _ = q.run_rule(layers, q.rule(layer, kind, **args))
    return sorted({i for i, *_ in found})


def parcels():
    p = vec(box(0, 0, 10, 10), box(10, 0, 20, 10), box(19, 0, 30, 10), None, no=["A1", "A2", "A2", " "], kat=[1.0, 5, 99, np.nan], tür=["ev", "iş", "arsa", None],
            ilk=[1, 2, 3, 4], son=[2, 1, 3, 5])
    p.name = "parsel"
    return p


def test_attribute_rules():
    p, o = parcels(), vec(Point(0, 0), kod=["A1"])
    o.name = "kayıtlar"
    ls = [p, o]
    f = lambda kind, **a: bad(ls, kind, "parsel", **a)
    assert f("required", field="no") == [3] and f("unique", field="no") == [1, 2]
    assert f("range", field="kat", low="2", high="50") == [0, 2] and f("range", field="kat", low="", high="50,5") == [2]
    assert f("codes", field="tür", values="ev; iş") == [2] and f("codes", field="kat", values="1;5;99") == []
    assert f("pattern", field="no", pattern="A0") == [] and f("pattern", field="no", pattern="A1*") == [1, 2]
    assert f("reference", field="no", other="kayıtlar", key="kod") == [1, 2]
    assert f("expr", expr="[son] >= [ilk]") == [1]
    p.rules = gdb.Rules(fields={"kat": gdb.Domain("k", type=gdb.INTEGER, codes={1: "bir", 5: "beş"})})
    assert f("domain") == [2]
    for kind, a, text in (("range", {"field": "kat"}, "sınır"), ("required", {"field": "yok"}, "alanı yok"), ("expr", {"expr": "[ilk]"}, "Koşul"), ("reference", {"field": "no", "other": "x", "key": "y"}, "haritada yok")):
        with pytest.raises(PaftaError, match=text):
            f(kind, **a)


def test_geometry_rules():
    assert bad([parcels()], "present", "parsel") == [3]
    assert bad([vec(MultiPoint([(0, 0), (1, 1)]), Point(0, 0))], "single") == [0]
    g = vec(box(X, Y, X + 1, Y + .5), box(X, Y, X + 9, Y + 9))
    assert bad([g], "size", least="1") == [0]
    g.set_data(g.gdf.to_crs(4326))
    assert bad([g], "size", least="1") == [0]       # derece birimli katmanda da metrekare
    needle = Polygon([(0, 0), (100, 1), (0, 2), (0, 0)])
    first = Polygon([(100, 1), (0, 2), (0, 0), (100, 1)])         # sivri köşe halkanın başlangıcında
    s = vec(needle, box(0, 0, 9, 9), first, LineString([(0, 0), (50, 0), (0, 1)]), LineString([(0, 0), (5, 0), (5, 5)]))
    found, n = q.run_rule([s], q.rule("v", "spike", angle="5"))
    assert [(i, p.x) for i, _, p in found] == [(0, 100), (2, 100), (3, 50)] and n == 5
    assert bad([parcels()], "topo_overlap", "parsel") == [1]
    zone = vec(box(-1, -1, 12, 12))
    zone.name = "bölge"
    zone.set_data(zone.gdf)
    assert bad([parcels(), zone], "topo_covered", "parsel", other="bölge") == [1, 2]
    with pytest.raises(PaftaError, match="türüne"):
        bad([parcels()], "topo_dangle", "parsel")


def test_run_report_and_file(tmp_path):
    p = parcels()
    p.gdf["no"] = ["<b>", "x", "x", None]
    rules = [q.rule("parsel", "unique", field="no"), q.rule("parsel", "required", "Uyarı", field="ilk"), q.rule("yok", "present"), q.rule("parsel", "present", on=False)]
    e, s = q.run([p], rules, p.gdf.crs)
    assert s["sonuç"].tolist()[:2] == ["Kaldı", "Geçti"] and s["sonuç"][2].startswith("Çalışmadı") and len(e) == 2 and e["kayıt"].tolist() == [2, 3]
    page = q.report_html("Rapor <1>", s, e)
    assert "Rapor &lt;1&gt;" in page and "1 tanesi kaldı, 1 tanesi çalışmadı" in page
    q.save(rules, tmp_path / "k.json")
    assert q.load(tmp_path / "k.json") == rules
    assert q.clean([{"kind": "sil", "layer": "a", "args": {}}, 5, None]) == [] and q.clean("x") == []
    (tmp_path / "b").write_text("[1]")
    with pytest.raises(PaftaError):
        q.load(tmp_path / "b")
    clean, s = q.run([p], [q.rule("parsel", "required", field="ilk")], p.gdf.crs)
    assert not len(clean) and "hatalı" in s


def test_casting():
    c = lambda v, k: convert.cast(pd.Series(v), k)
    v, n = c(["1.234,5", "2", "x", "", None], "ondalık")
    assert v[:2].tolist() == [1234.5, 2] and v[2:].isna().all() and n == 1
    v, n = c(["3", "2,5"], "tam sayı")
    assert v[0] == 3 and pd.isna(v[1]) and n == 1
    assert c([1.0, None, 2.0], "metin")[0].tolist() == ["1", None, "2"]
    assert c(["Evet", "HAYIR", "belki"], "evet/hayır")[0].tolist() == [True, False, None] or c(["Evet", "HAYIR", "belki"], "evet/hayır")[1] == 1
    v, n = c(["05.03.2024", "elma", None], "tarih")
    assert v[0] == pd.Timestamp("2024-03-05") and n == 1
    assert c([True, False], "metin")[0].tolist() == ["Evet", "Hayır"] and c(["a", "b"], "tarih")[1] == 2


def test_append_with_mapping_and_undo():
    from pafta import edit
    a = vec(Point(X, Y), Adı=["Bir"], nufus=pd.array([5], "Int64"), tarih=pd.to_datetime(["2024-01-01"]))
    b = vec(Point(X + 100, Y), Point(X + 200, Y), adi=["İki", "Üç"], NÜFUS=["7", "çok"], ek=[1, 2])
    b.set_data(b.gdf.to_crs(4326))
    rows = convert.match(b, a)
    assert [r[2] for r in rows] == ["[adi]", "[NÜFUS]", ""]
    a.fids = np.array([41])
    a.history = edit.History()
    n, notes = convert.append(a, b, rows)
    assert n == 2 and "1 değer" in notes[0] and a.gdf["Adı"].tolist() == ["Bir", "İki", "Üç"] and a.gdf["nufus"].tolist()[:2] == [5, 7]
    assert abs(a.gdf.geometry.x[1] - X - 100) < 1e-3 and a.fids.tolist() == [41, -1, -1] and a.selected.tolist() == [False, True, True]
    a.history.undo()
    assert len(a.gdf) == 1
    b.selected[:] = [False, True]
    assert convert.append(a, b, rows)[0] == 1
    with pytest.raises(PaftaError, match="türleri"):
        convert.append(a, vec(box(0, 0, 1, 1), adi=["x"]), rows)
    g, _ = convert.build(b, [("ad", "metin", "[adi]"), ("iki", "ondalık", "[ek] * 2"), ("sabit", "metin", "'TR'")])
    assert g.iloc[0][["ad", "iki", "sabit"]].tolist() == ["Üç", 4, "TR"]


def test_batch_conversion(tmp_path):
    src, out = tmp_path / "in", tmp_path / "out"
    src.mkdir(), out.mkdir()
    g = vec(Point(X, Y), ad=["Şile"]).gdf
    core.export(g, src / "a.shp")
    core.export(g, src / "b.gdb", "bir")
    core.export(g, src / "b.gdb", "iki")
    (src / "c.geojson").write_text("bozuk")
    files = [src / "a.shp", src / "b.gdb", src / "c.geojson"]
    done, skipped = convert.convert_files(files, out, ".geojson", 4326)
    assert [d[1] for d in done] == ["a", "b_bir", "b_iki"] and len(skipped) == 1
    assert json.loads((out / "a.geojson").read_text(encoding="utf-8"))["features"][0]["properties"]["ad"] == "Şile"
    assert convert.convert_files(files[:1], out, ".geojson")[0][0][1] == "a_2"      # üzerine yazmaz
    done, _ = convert.convert_files(files[:2], out, ".gpkg", 3857, "hepsi")
    assert len(core.list_sublayers(out / "hepsi.gpkg")) == 3 and core.open_vector(out / "hepsi.gpkg", "a").gdf.crs.to_epsg() == 3857
    with pytest.raises(PaftaError, match="zaten var"):
        convert.convert_files(files[:1], out, ".gpkg", None, "hepsi")


def test_workflow(tmp_path):
    w = workflow.new("Kontrol")
    w["steps"] = [workflow.step("Aç"), workflow.step("Tampon", tool="buffer"), workflow.step("Bitir", who="Ayşe")]
    assert workflow.current(w) == 0 and not workflow.tool_ran(w, "buffer")
    workflow.finish(w, 0, "tamam")
    assert workflow.tool_ran(w, "buffer") and workflow.current(w) == 2
    workflow.save(w, tmp_path / "w")
    assert [s["done"] for s in workflow.load(tmp_path / "w")["steps"]] == ["", "", ""]
    workflow.save(w, tmp_path / "w", False)
    assert workflow.load(tmp_path / "w") == w
    workflow.reopen(w)
    assert workflow.current(w) == 0 and w["steps"][0]["note"] == ""
    assert workflow.clean([{"name": "x", "steps": [{"title": "a", "tool": "uydurma"}, 3]}])[0]["steps"][0]["tool"] == ""
    with pytest.raises(PaftaError):
        workflow.load(tmp_path)
