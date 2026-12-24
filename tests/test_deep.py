import json

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import shapely
from rasterio import features
from rasterio.transform import from_origin

from pafta import classtools, core, deep, tools
from pafta.core import PaftaError
from test_raster import X, Y, vec

T = from_origin(5e5, 44e5, .5, .5)


def world(path, seed, n=512, count=70):
    """Çimen üzerinde kırmızı büyük ve beyaz küçük dikdörtgenler."""
    r = np.random.default_rng(seed)
    im = np.array([80, 110, 70.0])[:, None, None] + np.zeros((3, n, n))
    shapes, names = [], []
    for _ in range(count):
        kind = r.choice(["bina", "araç"])
        w, h = (r.uniform(26, 40), r.uniform(20, 30)) if kind == "bina" else (14, 8)
        g = shapely.affinity.translate(shapely.affinity.rotate(shapely.box(-w / 2, -h / 2, w / 2, h / 2), r.uniform(0, 180)), *r.uniform(20, n - 20, 2))
        if any(g.distance(q) < 4 for q in shapes):
            continue
        im[:, features.rasterize([g], (n, n)) > 0] = np.array([170, 80, 60] if kind == "bina" else [235, 235, 240])[:, None]
        shapes.append(g)
        names.append(kind)
    with rasterio.open(path, "w", driver="GTiff", width=n, height=n, count=3, dtype="uint8", crs="EPSG:32635", transform=T) as d:
        d.write(np.clip(im + r.normal(0, 6, im.shape), 0, 255).astype("u1"))
    geo = shapely.transform(np.array(shapes), lambda v: np.column_stack([T.a * v[:, 0] + T.c, T.e * v[:, 1] + T.f]))
    return core.open_raster(path), core.Layer("e", gpd.GeoDataFrame({"tür": names}, geometry=geo, crs=32635))


@pytest.fixture(scope="module")
def scenes(tmp_path_factory):
    d = tmp_path_factory.mktemp("d")
    return d, world(d / "a.tif", 1), world(d / "b.tif", 2)


def test_samples_split_and_area(scenes):
    _, (r, v), _ = scenes
    s = deep.samples(r, v, "tür", deep.PIXEL, tile=128)
    assert s.classes == ["Arka plan", "araç", "bina"] and s.tile == 128 and 0 < s.val.sum() < len(s.val) / 2
    assert sum(s.count.values()) == pytest.approx(512 * 512, rel=.01)
    # denetim parçasına taşan komşu kenarı eğitimde kapalıdır
    assert min(s.known[i].mean() for i in np.flatnonzero(~s.val)) < .95
    fence = core.Layer("f", gpd.GeoDataFrame(geometry=[shapely.box(5e5, 44e5 - 128, 5e5 + 128, 44e5)], crs=32635))
    inside = deep.samples(r, v, "tür", deep.PIXEL, fence, tile=64)
    assert sum(inside.count.values()) == pytest.approx(256 * 256, rel=.01)
    only = deep.samples(r, v, "tür", deep.PIXEL, rest=False, tile=128)
    assert only.classes == ["araç", "bina"] and sum(only.count.values()) < 512 * 512 * .4
    o = deep.samples(r, v, "tür", deep.OBJECT, tile=128)
    assert sum(o.count.values()) == len(v.gdf)
    half = deep.samples(r, v, "tür", deep.OBJECT, cell=1.0, tile=128)
    assert half.size == pytest.approx(o.size / 2, rel=.05) and half.cell == pytest.approx(1, rel=.01)
    with pytest.raises(PaftaError, match="Tek sınıf"):
        deep.samples(r, core.Layer("t", v.gdf[v.gdf["tür"] == "bina"]), "tür", deep.PIXEL, rest=False)
    points = core.Layer("n", v.gdf.set_geometry(v.gdf.centroid))
    with pytest.raises(PaftaError, match="nokta"):
        deep.samples(r, points, "tür", deep.OBJECT)
    assert deep.samples(r, points, "tür", deep.OBJECT, point=6, tile=128).size == pytest.approx(12, abs=.5)


def test_objects_learned_and_found_elsewhere(scenes):
    pytest.importorskip("torch")
    d, (r, v), (r2, v2) = scenes
    said = []
    info, turns = deep.train(r, v, "tür", d / "nesne.onnx", deep.OBJECT, epochs=14, size="Hafif (hızlı)", tile=128, report=said.append)
    assert info["score"] > .8 and len(turns) <= 14 and any("Tur" in t for t in said)
    found = deep.detect(r2, d / "nesne.onnx")
    table, marks = deep.object_accuracy(core.Layer("b", found), v2, field_truth="tür")
    assert table["F1"].min() > 80, table
    assert set(marks["durum"]) <= {"doğru", "yanlış", "kaçan"} and found["güven"].between(0, 100).all() and found.crs.to_epsg() == 32635
    box = deep.detect(r2, d / "nesne.onnx", shape="kutu")
    assert len(box) == len(found) and box.area.sum() > found.area.sum()
    part = core.Layer("p", gpd.GeoDataFrame(geometry=[shapely.box(5e5, 44e5 - 128, 5e5 + 128, 44e5)], crs=32635))
    some = tools.execute("image_detect", {"r": r2, "model": str(d / "nesne.onnx"), "area": part, "shape": "döndürülmüş kutu"})[0]
    assert 0 < len(some.gdf) < len(found) and some.cat_field == "sınıf"
    with pytest.raises(PaftaError, match="başka bir iş"):
        deep.pixels(r2, d / "x.tif", d / "nesne.onnx")
    # üstüne eğitme ve durdurma
    more, _ = deep.train(r2, v2, "tür", d / "n2.onnx", deep.OBJECT, epochs=1, tile=128, start=d / "nesne.onnx")
    assert more["score"] > .5
    with pytest.raises(PaftaError, match="durduruldu"):
        deep.train(r, v, "tür", d / "n3.onnx", deep.OBJECT, epochs=3, tile=128, stop=lambda: True)
    assert not (d / "n3.onnx").exists()


def test_pixels_learned(scenes):
    pytest.importorskip("torch")
    from pafta import imagery
    d, (r, v), (r2, v2) = scenes
    info, _ = deep.train(r, v, "tür", d / "ışık.onnx", deep.PIXEL, epochs=8, size="Hafif (hızlı)", tile=128)
    assert info["score"] > .8
    out = tools.execute("image_pixels", {"r": r2, "model": str(d / "ışık.onnx")}, str(d / "s.tif"))[0]
    assert [c[1] for c in out.raster_classes] == ["Arka plan", "araç", "bina"]
    t = imagery.accuracy(out, v2, "tür")
    assert t.loc[t["harita"] == "Genel doğruluk (%)", "gerçek_Arka plan"].iat[0] > 85


def test_yolo_outputs(tmp_path, scenes):
    raw = np.zeros((1, 6, 50), "f4")
    raw[0, :, 7] = [100, 60, 20, 10, .1, .9]
    b, s, k = deep._foreign([raw], 640)
    assert b[7].tolist() == [90, 55, 110, 65] and s[7] == pytest.approx(.9) and k[7] == 1
    old = np.zeros((1, 50, 7), "f4")
    old[0, 3] = [100, 60, 20, 10, .5, .2, .8]
    b, s, k = deep._foreign([old], 640)
    assert b[3].tolist() == [90, 55, 110, 65] and s[3] == pytest.approx(.4) and k[3] == 1
    b, s, k = deep._foreign([np.array([[1, 2, 3, 4.0]]), np.array([2]), np.array([.7])], 640)
    assert s.tolist() == [.7] and k.tolist() == [2]
    with pytest.raises(PaftaError, match="tanınmadı"):
        deep._foreign([np.zeros((3, 3))], 640)
    # parlak pikselin yerini kutu olarak veren küçük bir "YOLO"
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto as P, helper as h
    nodes = [h.make_node("ReduceMean", ["x"], ["m"], axes=[1, 2, 3], keepdims=0), h.make_node("Reshape", ["m", "sh"], ["r"]), h.make_node("Mul", ["r", "zero"], ["z"]),
             h.make_node("Add", ["z", "fix"], ["y"])]
    fix = np.zeros((1, 5, 8), "f4")
    fix[0, :, 0] = [320, 320, 40, 20, .9]
    init = [h.make_tensor("sh", P.INT64, [3], [1, 1, 1]), h.make_tensor("zero", P.FLOAT, [1], [0.0]), h.make_tensor("fix", P.FLOAT, [1, 5, 8], fix.ravel())]
    m = h.make_model(h.make_graph(nodes, "g", [h.make_tensor_value_info("x", P.FLOAT, [1, 3, 640, 640])], [h.make_tensor_value_info("y", P.FLOAT, [1, 5, 8])], init),
                     opset_imports=[h.make_opsetid("", 13)], ir_version=8)
    h.set_model_props(m, {"names": "{0: 'uçak'}"})
    onnx.save(m, str(tmp_path / "y.onnx"))
    got = deep.detect(scenes[1][0], tmp_path / "y.onnx", shape="kutu")
    assert set(got["sınıf"]) == {"uçak"} and got["en_m"].iat[0] == pytest.approx(20, abs=.1)


def test_object_accuracy():
    truth = vec(shapely.box(0, 0, 10, 10), shapely.box(20, 0, 30, 10), shapely.box(40, 0, 50, 10), tür=["a", "a", "b"])
    found = vec(shapely.box(1, 0, 11, 10), shapely.box(100, 0, 110, 10), shapely.box(40, 0, 50, 10), sınıf=["a", "a", "a"], güven=[90.0, 80.0, 70.0])
    t, m = deep.object_accuracy(found, truth, field_truth="tür")
    a = t.set_index("sınıf").loc["a"]
    assert (a["doğru_bulunan"], a["yanlış_bulunan"], a["kaçan"]) == (1, 2, 1) and a["ortalama_kesinlik_AP"] == pytest.approx(50)
    assert m["durum"].value_counts().to_dict() == {"yanlış": 2, "kaçan": 2, "doğru": 1}
    assert deep.object_accuracy(found, truth)[0]["doğru_bulunan"].tolist() == [2]


@pytest.mark.parametrize("kind", deep.FORMATS)
def test_export(tmp_path, scenes, kind):
    _, (r, v), _ = scenes
    n, count = deep.export_samples(r, v, "tür", tmp_path, kind, tile=128)
    images = sorted((tmp_path / "images").rglob("*.png"))
    assert len(images) == n and (tmp_path / "siniflar.txt").read_text(encoding="utf-8").split() == (["Arka", "plan"] if "piksel" in kind else []) + ["araç", "bina"]
    if "YOLO" in kind:
        rows = [l.split() for f in (tmp_path / "labels").rglob("*.txt") for l in f.read_text().splitlines()]
        assert len(rows) >= sum(count.values()) * .9 and all(0 <= float(q) <= 1 for row in rows for q in row[1:])
    if "COCO" in kind:
        j = json.loads((tmp_path / "egitim.json").read_text(encoding="utf-8"))
        assert j["annotations"] and {c["name"] for c in j["categories"]} == {"araç", "bina"}
    with pytest.raises(PaftaError, match="boş olmalı"):
        deep.export_samples(r, v, "tür", tmp_path, kind)


def classed(tmp_path, a, name, names=("Çam", "Meşe", "Su"), cell=10.0):
    from pafta import raster
    from pafta.imagery import tag_classes
    p = tmp_path / f"{name}.tif"
    a = np.asarray(a, "int32")
    with rasterio.open(p, "w", **raster._profile(a.shape[1], a.shape[0], from_origin(X, Y, cell, cell), core.parse_crs(5254), "int32", 0)) as d:
        d.write(a, 1)
        tag_classes(d, [[i, n, "#112233"] for i, n in enumerate(names, 1)])
    return core.open_raster(p)


def codes(l):
    with rasterio.open(l.raster) as s:
        return s.read(1)


def test_class_raster_tools(tmp_path):
    a = np.ones((40, 60), int)
    a[:, 30:] = 2
    a[:, 50:] = 3
    noisy = a.copy()
    noisy[10, 10], noisy[20:22, 40:42], noisy[0, 0] = 3, 1, 0
    l = classed(tmp_path, noisy, "a")
    c = codes(tools.execute("image_class_clean", {"r": l, "window": 3}, str(tmp_path / "c.tif"))[0])
    assert c[10, 10] == 1 and c[0, 0] == 0
    c = codes(classtools.clean(l, tmp_path / "c2.tif", 1, 5))
    assert c[10, 10] == 1 and (c[20:22, 40:42] == 2).all()
    m = classtools.merge(l, tmp_path / "m.tif", "Çam = Orman, Meşe = Orman")
    assert [k[1] for k in m.raster_classes] == ["Orman", "Su"] and codes(m)[5, 35] == codes(m)[5, 5] == 1 and codes(m)[0, 0] == 0 and codes(m)[5, 55] == 2
    with pytest.raises(PaftaError, match="adlı sınıf yok"):
        classtools.merge(l, tmp_path / "m2.tif", "Kavak = Orman")
    t = classtools.areas(classed(tmp_path, a, "t"))
    assert t["alan_ha"].tolist() == pytest.approx([12, 8, 4]) and t["pay_yüzde"].sum() == pytest.approx(100)
    fix = classtools.correct(l, tmp_path / "f.tif", vec(shapely.box(X, Y - 100, X + 100, Y), s=["Yol"]), "s")
    assert codes(fix)[5, 5] == 4 and codes(fix)[0, 0] == 0 and codes(fix)[15, 5] == 1 and fix.raster_classes[-1][1] == "Yol"
    b = a.copy()
    b[:20, 30:50] = 3
    r, table = classtools.changes(classed(tmp_path, a, "once"), classed(tmp_path, b, "sonra"), tmp_path / "d.tif")
    name = {int(v): n for v, n, _ in r.raster_classes}
    assert name[codes(r)[5, 35]] == "Meşe → Su" and name[codes(r)[5, 5]] == "Değişmedi" and table.set_index("önce").loc["Meşe", "sonra_Su"] == pytest.approx(4)


def test_check_points(tmp_path):
    a = np.ones((100, 100), int)
    a[:, 90:] = 2
    l = classed(tmp_path, a, "a")
    p = classtools.check_points(l, 200)
    assert p["harita"].value_counts().to_dict() == {"Çam": 180, "Meşe": 20} and p["gerçek"].isna().all()
    assert classtools.check_points(l, 100, "her sınıfa eşit")["harita"].value_counts().tolist() == [50, 50]
    assert ((p.geometry.x > X + 900) == (p["harita"] == "Meşe")).all() and len(set(p.geometry.to_wkt())) == 200


def test_objects_and_separability(tmp_path):
    from test_imagery import scene, training
    img, truth = scene(tmp_path)
    t = classtools.separability(img, training(), "tür")
    assert len(t) == 3 and (t["ayrılık_JM"] > 1.9).all()
    from pafta import imagery
    seg = core.Layer("p", imagery.segment(img, 60))
    many = vec(*[shapely.box(X + i * 300 + 20, Y + 20 + j * 300, X + i * 300 + 280, Y + 280 + j * 300) for i in range(3) for j in range(2)], tür=[s for s in ("su", "orman", "kent") for _ in range(2)])
    for method in imagery.CLASSIFIERS[:1] + imagery.CLASSIFIERS[3:]:
        out = classtools.classify_objects(img, seg, many, "tür", method)
        x = (out.geometry.centroid.x - X) // 300
        assert (out["sınıf"].to_numpy() == np.array(["su", "orman", "kent"], object)[x.astype(int)]).mean() > .95, method
    other, _ = scene(tmp_path, seed=5, name="b")
    for method in ("en yakın komşu", "gradyan artırma"):
        c = imagery.classify(img, tmp_path / "k.tif", training(), "tür", method, other)
        names = {int(v): n for v, n, _ in c.raster_classes}
        assert np.mean([names[v] == ["su", "orman", "kent"][q - 1] for v, q in zip(codes(c).ravel(), truth.ravel())]) > .97


def test_panel(tmp_path, scenes):
    from pafta import deepui
    from pafta.window import MainWindow
    from test_stats import app
    w = MainWindow()
    errors = []
    w.error = errors.append
    w.add_layers([scenes[1][0]])
    p = w.samples
    p.add("Bina")
    p.add("Araç")
    p.table.setCurrentCell(0, 0)
    p.draw.click()
    assert w.canvas.mode == "draw" and w.current() is p.layer()
    w.finish_drawing("draw", [(5e5, 44e5 - 50), (5e5 + 50, 44e5 - 50), (5e5 + 50, 44e5)])
    p.table.setCurrentCell(1, 0)
    w.finish_drawing("draw", [(5e5 + 60, 44e5 - 50), (5e5 + 90, 44e5 - 50), (5e5 + 90, 44e5)])
    assert p.layer().gdf["sınıf"].tolist() == ["Bina", "Araç"] and p.table.item(1, 2).text() == "1" and not errors
    p.rename("Taşıt")
    assert p.layer().gdf["sınıf"].tolist() == ["Bina", "Taşıt"] and [c[0] for c in p.layer().cats] == ["Bina", "Taşıt"]
    w.confirm = lambda text: True
    p.remove()
    assert p.layer().gdf["sınıf"].tolist() == ["Bina"] and p.table.rowCount() == 1
    w.modes["pan"].trigger()
    app.processEvents()
    assert not p.draw.isChecked()
    images, marks = deepui._inputs(w, p.layer())
    form = deepui._Form(w, "x", [*deepui._common(images, marks, [], w), ("path", "p", "save", ("", ""))], "", "Tamam")
    assert form.values()["field"] == "sınıf" and form.values()["bands"] == "1, 2, 3"
    w.modified = False
    w.close()
