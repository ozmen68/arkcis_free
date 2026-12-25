"""Modellerde tekrar (döngü) ve koşul."""
import numpy as np
import pytest
from shapely.geometry import Point, box

from pafta import core, model, script
from pafta.core import PaftaError
from test_raster import X, Y, dem, grid, values, vec


def provinces():
    layer = vec(*[box(X + i * 100, Y, X + i * 100 + 100, Y + 100) for i in range(4)], il=["Van", "Ağrı", "Van", "Çorum"], nüfus=[5, 20, 7, 100])
    layer.name = "iller"
    return layer


def loop(each=None, **step):
    """Her il için: birleştir, tampon."""
    return {"name": "m", "inputs": [{"id": "g", "label": "İller", "kind": "vector", "value": None, "each": each or {"by": "il"}},
                                    {"id": "d", "label": "mesafe", "kind": "number", "value": 10.0}],
            "steps": [{"id": "a", "label": "Tek", "tool": "dissolve", "values": {"a": {"from": "g"}}, "keep": True},
                      {"id": "b", "label": "Tampon", "tool": "buffer", "values": {"a": {"from": "a"}, "metres": "{mesafe}"}, "keep": True, **step}]}


def results(m, inputs, folder):
    out = model.run(m, inputs, str(folder))
    return {l.name: l for l in out}


def test_runs_once_for_each_value(tmp_path):
    seen = []
    m = loop()
    out = {l.name: l for l in model.run(m, {"g": provinces()}, str(tmp_path), lambda n, t, s: seen.append((n, t, s)))}
    t = out["Tampon"].gdf
    assert t["İller"].tolist() == ["Ağrı", "Çorum", "Van"] and len(out["Tek"].gdf) == 3      # Van'ın iki parçası birleşti
    assert t.area[1] == pytest.approx(10000 + 4000 + np.pi * 100, rel=1e-2)
    assert "3 tur tamamlandı" in out["m - çalışma özeti"].gdf["açıklama"][0]
    assert [s[:2] for s in seen] == [(n, 6) for n in range(1, 7)] and seen[0][2] == "Ağrı: Tek"
    one = results(loop({"by": ""}), {"g": provinces()}, tmp_path)["Tampon"].gdf
    assert one["İller"].tolist() == ["1", "2", "3", "4"]


def test_selection_limits_the_turns(tmp_path):
    layer = provinces()
    layer.selected[:] = [True, False, False, True]
    assert results(loop(), {"g": layer}, tmp_path)["Tampon"].gdf["İller"].tolist() == ["Çorum", "Van"]


def test_every_combination_and_no_repeated_work(tmp_path):
    m = loop()
    m["inputs"][1].update(each={"list": True})
    seen = []
    out = {l.name: l for l in model.run(m, {"g": provinces(), "d": "10; 20"}, str(tmp_path), lambda n, t, s: seen.append(s))}
    t = out["Tampon"].gdf
    assert len(t) == 6 and len(out["Tek"].gdf) == 3 and sum(s.endswith("Tek") for s in seen) == 3
    assert set(t["İller, mesafe"]) == {f"{a}, {b}" for a in ("Ağrı", "Çorum", "Van") for b in (10, 20)}
    assert model.listed("0 - 1 : 0,25") == [0, .25, .5, .75, 1] and model.listed("a; b", False) == ["a", "b"]
    for bad in ("a; 3", "0 - 1 : 0"):
        with pytest.raises(PaftaError, match="anlaşılamadı"):
            model.listed(bad)


def test_rasters_in_a_folder_and_step_after_the_turns(tmp_path):
    x, _ = grid(20, 20)
    src = tmp_path / "dem"
    src.mkdir()
    for n, k in (("b", .1), ("a", .5), ("c", .9)):
        dem(src, (x - X) * k, n)
    (src / "not.txt").write_text("x")
    m = {"name": "r", "inputs": [{"id": "g", "label": "yükseklik", "kind": "raster", "value": None, "each": {"folder": True}}],
         "steps": [{"id": "s", "label": "Eğim", "tool": "raster_slope", "values": {"r": {"from": "g"}, "unit": "yüzde"}},
                   {"id": "t", "label": "Dik", "tool": "raster_reclassify", "values": {"r": {"from": "s"}, "text": "0 - 1000 = 7"}, "keep": True,
                    "when": {"of": "s", "measure": "mean", "op": ">", "value": "30"}},
                   {"id": "e", "label": "En dik", "tool": "image_mosaic", "values": {"list": [{"from": "s"}], "method": "en büyük"}, "after": True}]}
    texts = [t for _, t in model.problems(m)]
    assert texts == []
    out = results(m, {"g": str(src)}, tmp_path)
    assert {"Dik - a", "Dik - c", "En dik"} <= set(out) and "Dik - b" not in out
    assert np.nanmax(values(out["En dik"])) == pytest.approx(90, abs=.1)
    notes = out["r - çalışma özeti"].gdf
    assert notes[notes["durum"] == "atlandı"]["tur"].tolist() == ["b"] and "10,0000 > 30" in notes["açıklama"][1]
    assert not list(tmp_path.glob("E*im*")), "ara rasterler silinmeli"
    m["steps"][2] = {"id": "e", "label": "Son", "tool": "raster_slope", "values": {"r": {"from": "s"}}, "after": True}
    assert "ayrı bir raster" in model.problems(m)[0][1]
    with pytest.raises(PaftaError, match="Klasör yok"):
        results(loop({"folder": True}), {"g": str(tmp_path / "yok")}, tmp_path)


@pytest.mark.parametrize("op,value,run", [(">", "100", True), (">", "{sınır}", False), ("≤", "132", True), ("=", "132", True), ("≠", "132", False)])
def test_condition(tmp_path, op, value, run):
    m = {"name": "k", "inputs": [{"id": "g", "label": "g", "kind": "vector", "value": None}, {"id": "s", "label": "sınır", "kind": "number", "value": 200.0}],
         "steps": [{"id": "a", "label": "A", "tool": "buffer", "values": {"a": {"from": "g"}, "metres": 5.0},
                    "when": {"of": "g", "measure": "sum", "field": "nüfus", "op": op, "value": value}},
                   {"id": "b", "label": "B", "tool": "centroid", "values": {"a": {"from": "a"}}}]}
    out = results(m, {"g": provinces()}, tmp_path)
    assert ("B" in out) == run and ("k - çalışma özeti" in out) == (not run)
    m["steps"][0]["otherwise"] = {"from": "g"}
    out = results(m, {"g": provinces()}, tmp_path)      # koşul sağlanmazsa özgün katmanla sürer
    assert len(out["B"].gdf) == 4


def test_one_failing_turn_does_not_stop_the_rest(tmp_path):
    layer = provinces()
    m = loop()
    m["steps"][1]["values"]["metres"] = "{İller}"       # sayı olmayan ad yalnızca o turu bozar
    layer.gdf["il"] = ["5", "x", "7", "9"]
    out = results(m, {"g": layer}, tmp_path)
    notes = out["m - çalışma özeti"].gdf
    assert out["Tampon"].gdf["İller"].tolist() == ["5", "7", "9"] and "3 tur tamamlandı, 1 turda hata" in notes["açıklama"][0]
    assert notes["tur"][1] == "x" and "sayı olmalı" in notes["açıklama"][1]
    layer.gdf["il"] = list("abcd")
    with pytest.raises(PaftaError, match="hiçbiri"):
        results(m, {"g": layer}, tmp_path)


def test_after_the_turns_vectors_come_merged(tmp_path):
    m = loop()
    m["steps"].append({"id": "c", "label": "Hepsi", "tool": "dissolve", "values": {"a": {"from": "b"}}, "after": True})
    out = results(m, {"g": provinces()}, tmp_path)
    assert len(out["Hepsi"].gdf) == 1 and "Tampon" in out
    m["steps"][2]["values"] = {"a": {"from": "b"}, "field": "{İller}"}
    assert "burada kullanılamaz" in " ".join(t for _, t in model.problems(m))


def test_save_and_python(tmp_path):
    m = loop(when={"of": "a", "measure": "count", "field": "", "op": ">", "value": "0"})
    m["inputs"][1].update(each={"list": True}, value="10; 20")
    m["steps"].append({"id": "c", "label": "Hepsi", "tool": "centroid", "values": {"a": {"from": "b"}}, "after": True})
    model.save(m, tmp_path / "m.paftamodel")
    back = model.load(tmp_path / "m.paftamodel")
    assert back["inputs"][0]["each"] == {"by": "il"} and back["steps"][1]["when"]["op"] == ">" and back["steps"][2]["after"]
    want = results(m, {"g": provinces()}, tmp_path)
    layer = provinces()
    layer.name = "İller"
    api = script.Api(folder=tmp_path)
    api.ekle(layer)
    code = model.to_python(back)
    exec(code, {"pafta": api})
    for name in ("Tek", "Tampon", "Hepsi"):
        assert api.katman(name).gdf.area.sum() == pytest.approx(want[name].gdf.area.sum()) and len(api.katman(name).gdf) == len(want[name].gdf), code
    again = {l.name: l for l in api.model(str(tmp_path / "m.paftamodel"), İller="İller")}
    assert len(again["Hepsi"].gdf) == 6
    broken = (tmp_path / "m.paftamodel").read_text(encoding="utf-8").replace('">"', '"?"')
    (tmp_path / "k.paftamodel").write_text(broken, encoding="utf-8")
    with pytest.raises(PaftaError, match="okunamadı"):
        model.load(tmp_path / "k.paftamodel")


def test_clear_messages(tmp_path):
    m = loop({"by": "yok"})
    with pytest.raises(PaftaError, match="“yok” alanı yok"):
        results(m, {"g": provinces()}, tmp_path)
    m = loop(when={"of": "a", "measure": "sum", "field": "", "op": ">", "value": ""}, otherwise={"from": "d"})
    texts = " ".join(t for _, t in model.problems(m))
    assert "alan seçilmedi" in texts and "değer boş" in texts and "aynı türde değil" in texts
    empty = provinces()
    empty.gdf = empty.gdf.iloc[:0]
    with pytest.raises(PaftaError, match="tekrarlanacak"):
        results(loop(), {"g": core.Layer("boş", empty.gdf)}, tmp_path)
    assert Point
