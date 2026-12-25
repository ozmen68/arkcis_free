import json

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Point, box

from pafta import core, model, script, tools
from test_raster import X, Y, dem, grid, values, vec


@pytest.fixture
def parcels():
    layer = vec(*[box(X + i * 100, Y, X + i * 100 + 100, Y + 100) for i in range(4)], n=[1, 2, 3, 4], tür=["a", "a", "b", "b"])
    layer.name = "Parsel"
    return layer


def test_check_reports_plain_errors(parcels):
    bad = [({}, "seçilmedi"), ({"a": parcels, "metre": 5}, "metre"), ({"a": parcels, "metres": "x"}, "sayı olmalı"),
           ({"a": "Parsel"}, "katmanı olmalı")]
    for v, text in bad:
        with pytest.raises(core.PaftaError, match=text):
            tools.execute("buffer", v)
    with pytest.raises(core.PaftaError, match="alanı yok"):
        tools.execute("filter", {"a": parcels, "field": "yok", "op": "=", "text": "1"})
    with pytest.raises(core.PaftaError, match="Seçenekler"):
        tools.execute("filter_location", {"a": parcels, "b": parcels, "predicate": "yanında"})
    with pytest.raises(core.PaftaError, match="boş|uyan"):
        tools.execute("filter", {"a": parcels, "field": "n", "op": "=", "text": "99"})
    assert tools.execute("buffer", {"a": parcels, "metres": "2,5"})[0].gdf.area[0] == pytest.approx(11019.6, rel=1e-3)


def test_data_tools(parcels, tmp_path):
    run = lambda t, **v: tools.execute(t, v)[0].gdf
    assert run("filter", a=parcels, field="n", op="≥", text="3")["n"].tolist() == [3, 4]
    assert run("filter_expression", a=parcels, text="[n] > 1 and [tür] == 'a'")["n"].tolist() == [2]
    with pytest.raises(core.PaftaError, match="doğru ya da yanlış"):
        run("filter_expression", a=parcels, text="[n] + 1")
    near = vec(Point(X + 150, Y + 50))
    assert run("filter_location", a=parcels, b=near, predicate="kesişen")["n"].tolist() == [2]
    out = run("compute", a=parcels, name="yarı", kind="ondalık", text="[n] / 2")
    assert out["yarı"].tolist() == [.5, 1, 1.5, 2] and "yarı" not in parcels.gdf
    side = core.Layer("t", gpd.GeoDataFrame({"tür": ["a", "b"], "puan": [7, 8]}, geometry=[None, None]))
    assert run("join", a=parcels, b=side, key="tür", okey="tür")["puan"].tolist() == [7, 7, 8, 8]
    path = tmp_path / "ç.gpkg"
    assert tools.execute("export", {"a": parcels, "file": str(path)}) == [] and len(core.open_vector(path).gdf) == 4
    parcels.selected[:2] = True
    assert len(run("centroid", a=parcels)) == 2


def test_batch_continues_after_errors(tmp_path):
    x, _ = grid(20, 20)
    a, b = dem(tmp_path, x - X, "a"), dem(tmp_path, x * 0, "b")
    broken = tmp_path / "bozuk.tif"
    broken.write_text("x")
    seen = []
    done, failed = tools.batch("raster_slope", {"unit": "yüzde"}, "r", [a, str(broken), b.raster], tmp_path, lambda *r: seen.append(r))
    assert [round(float(values(l).max())) for l in done] == [100, 0] and failed[0][0] == "bozuk.tif" and len(seen) == 3
    assert len({l.raster for l in done}) == 2


def chain():
    m = model.new("Deneme")
    m["inputs"] = [{"id": "g1", "label": "arazi", "kind": "raster", "value": None}, {"id": "g2", "label": "sınır", "kind": "polygons", "value": None},
                   {"id": "g3", "label": "eşik", "kind": "number", "value": 40}]
    m["steps"] = [
        {"id": "s3", "label": "Dik alan", "tool": "raster_polygonize", "values": {"r": {"from": "s2"}, "merge": True}, "keep": False},
        {"id": "s1", "label": "Eğim", "tool": "raster_slope", "values": {"r": {"from": "g1"}, "unit": "yüzde"}, "keep": True},
        {"id": "s2", "label": "Sınıf", "tool": "raster_calculate", "values": {"text": "if([Eğim] > {eşik}, 1, 0)"}, "keep": False},
        {"id": "s4", "label": "Sonuç", "tool": "clip", "values": {"a": {"from": "s3"}, "b": {"from": "g2"}}, "keep": False}]
    return m


def test_model_runs_in_order(tmp_path):
    x, y = grid(40, 40)
    z = dem(tmp_path, np.where(x < X + 200, 0, (x - X - 200) * 0.8), "z")
    area = vec(box(X + 100, Y + 100, X + 300, Y + 300))
    m = chain()
    assert model.problems(m) == [] and [s["id"] for s in model.order(m)] == ["s1", "s2", "s3", "s4"]
    folder = tmp_path / "çıktı"
    folder.mkdir()
    out = model.run(m, {"g1": z, "g2": area}, folder)
    assert [l.name for l in out] == ["Eğim", "Sonuç"] and [p.name for p in folder.iterdir()] == ["Eğim.tif"]
    steep = out[1].gdf.set_index("değer").area
    assert steep.sum() == pytest.approx(40000) and steep[1] == pytest.approx(20000, abs=2100)
    none = model.run(m, {"g1": z, "g2": area, "g3": 500}, folder)
    assert none[1].gdf["değer"].tolist() == [0]
    model.save(m, tmp_path / "m.paftamodel")
    assert model.load(tmp_path / "m.paftamodel") == model.validated(m)


def test_model_problems(tmp_path):
    m = chain()
    m["steps"][1]["values"]["r"] = {"from": "s3"}
    texts = " ".join(t for _, t in model.problems(m))
    assert "uyuşmuyor" in texts
    m = chain()
    m["steps"][2]["values"]["text"] = "[Dik alan] + {yok}"
    assert "“yok” adlı girdi yok" in " ".join(t for _, t in model.problems(m))
    m["steps"][2]["values"]["text"] = "[Sınıf]"
    assert "kendine dönen" in model.problems(m)[0][1]
    m = chain()
    m["steps"] = m["steps"][1:]
    assert "silinmiş" in model.problems(m)[0][1]
    for text in ("{}", "[]", "x", json.dumps({"pafta_model": 1, "name": "a", "inputs": [], "steps": [{"id": 1}]})):
        (tmp_path / "k").write_text(text)
        with pytest.raises(core.PaftaError):
            model.load(tmp_path / "k")
    bad = chain()
    bad["steps"][3]["values"]["b"] = {"from": "g1"}
    with pytest.raises(core.PaftaError, match="uyuşmuyor"):
        model.run(bad, {}, tmp_path)


def test_model_as_python_gives_the_same_result(tmp_path):
    x, _ = grid(30, 30)
    z, area = dem(tmp_path, (x - X) ** 2 / 500, "z"), vec(box(X + 50, Y + 50, X + 250, Y + 250))
    z.name, area.name = "arazi", "sınır"
    want = model.run(chain(), {"g1": z, "g2": area}, tmp_path)
    api = script.Api(folder=tmp_path)
    api.ekle([z, area])
    exec(model.to_python(chain()), {"pafta": api})
    assert api.katmanlar() == ["arazi", "sınır", "Eğim", "Sonuç"]
    assert api.katman("Sonuç").gdf.area.tolist() == want[1].gdf.area.tolist()


def test_history_becomes_a_model(tmp_path):
    x, _ = grid(30, 30)
    z = dem(tmp_path, (x - X) ** 2 / 500, "z")
    entries = [{"tool": "raster_slope", "values": {"r": {"layer": "z"}, "unit": "yüzde", "z": 1.0}, "outputs": ["z - Eğim"]},
               {"tool": "raster_calculate", "values": {"text": "[z - Eğim] + [z]"}, "rasters": ["z - Eğim", "z"], "outputs": ["hesap"]},
               {"tool": "raster_contours", "values": {"r": {"layer": "hesap"}, "interval": 20.0}, "outputs": ["e"]}]
    m = model.from_history(entries)
    assert len(m["inputs"]) == 1 and model.problems(m) == []
    out = model.run(m, {m["inputs"][0]["id"]: z}, tmp_path)
    assert len(out) == 3 and np.allclose(values(out[1]), values(out[0]) + values(z), atol=1e-3)


def test_api_helpers(parcels, tmp_path):
    said = []
    p = script.Api(folder=tmp_path, say=said.append)
    p.ekle(parcels)
    p.araclar("EGIM")
    assert said[-1].split()[0] == "raster_slope"
    p.yardim("buffer")
    assert "metres" in said[-1]
    out = p.calistir("buffer", a="Parsel", metres=10)
    assert len(out.gdf) == 4 and p.katmanlar() == ["Parsel"]
    assert len(p.calistir("buffer", a=parcels.gdf, metres=1, ad="t").gdf) == 4
    with pytest.raises(core.PaftaError, match="Olanlar: Parsel"):
        p.katman("x")
    m = model.new()
    m["inputs"] = [{"id": "g", "label": "girdi katmanı", "kind": "vector", "value": None}, {"id": "u", "label": "uzaklık", "kind": "number", "value": 5}]
    m["steps"] = [{"id": "s", "label": "T", "tool": "buffer", "values": {"a": {"from": "g"}, "metres": "{uzaklık}"}, "keep": True}]
    model.save(m, tmp_path / "m.paftamodel")
    big = p.model(tmp_path / "m.paftamodel", girdi_katmanı="Parsel", uzaklık=50)
    assert big[0].gdf.area.min() > 25000


def test_plugins(parcels, tmp_path):
    f = tmp_path / "ornek.py"
    f.write_text(script.EXAMPLE, encoding="utf-8")
    try:
        assert script.load_plugin(f) == 1 and script.load_plugin(f) == 1
        assert tools.execute("ornek.dikdortgen", {"katman": parcels, "pay": 5})[0].gdf.area[0] == pytest.approx(12100)
        f.write_text(script.EXAMPLE + "\n1/0\n", encoding="utf-8")
        with pytest.raises(core.PaftaError, match="satır .*: 1/0"):
            script.load_plugin(f)
        assert "ornek.dikdortgen" not in tools.ALL
        f.write_text("def kur(e):\n    e.arac('a', 'A', [('x', 'X', 'nmber', 1)], None)\n")
        with pytest.raises(core.PaftaError, match="nmber"):
            script.load_plugin(f)
        f.write_text("import rasterio, numpy as np\ndef yap(r, cikti_yolu):\n    with rasterio.open(r.raster) as s:\n        p = s.profile\n"
                     "        with rasterio.open(cikti_yolu, 'w', **p) as d:\n            d.write(s.read() * 2)\n"
                     "def kur(e):\n    e.arac('iki', 'İki kat', [('r', 'Raster', 'raster')], yap, cikti='iki')\n", encoding="utf-8")
        script.load_plugin(f)
        z = dem(tmp_path, np.ones((5, 5)))
        assert values(tools.execute("ornek.iki", {"r": z}, tmp_path / "o.tif")[0]).max() == 2
    finally:
        script.unload_plugin("ornek")


def test_script_file(parcels, tmp_path):
    core.export(parcels.gdf, tmp_path / "p.gpkg")
    f = tmp_path / "iş.py"
    f.write_text("import sys\np = pafta.ac(pafta.klasor + '/p.gpkg')\nt = pafta.calistir('buffer', a=p, metres=3)\n"
                 "pafta.kaydet(t, pafta.klasor + '/' + sys.argv[1])\nprint('bitti', len(t.gdf))\n", encoding="utf-8")
    assert script.run_file(f, ["t.gpkg"]) == 0 and (tmp_path / "t.gpkg").exists()
    assert "bitti 4" in f.with_suffix(".log").read_text(encoding="utf-8")
    assert script.run_file(f, ["t.gpkg"]) == 1  # var olan dosyanın üzerine yazmaz
    assert "satır 4" in f.with_suffix(".log").read_text(encoding="utf-8")
