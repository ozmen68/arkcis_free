import dataclasses
import hashlib

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import shapely
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from rasterio.transform import from_origin

from pafta import core, deep, nets, outline, tools, zoo, zooui
from pafta.core import PaftaError
from test_app import wait, win  # noqa: F401

T = from_origin(5e5, 44e5, .5, .5)
FIELD = (slice(100, 220), slice(140, 300))      # satır, sütun: 60 x 80 m'lik tarla


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("PAFTA_MODELS", str(tmp_path / "modeller"))
    return tmp_path / "modeller"


@pytest.fixture
def scene(tmp_path):
    im = np.zeros((3, 400, 500), "uint8") + np.array([60, 120, 60], "uint8")[:, None, None]
    im[:, FIELD[0], FIELD[1]] = np.array([200, 160, 90], "uint8")[:, None, None]
    im[:, 150:170, 200:230] = np.array([20, 20, 160], "uint8")[:, None, None]
    with rasterio.open(tmp_path / "g.tif", "w", driver="GTiff", width=500, height=400, count=3, dtype="uint8", crs="EPSG:32635", transform=T) as d:
        d.write(im)
    return core.open_raster(tmp_path / "g.tif")


class _Out:
    def __init__(self, name):
        self.name = name


class Look:
    def get_outputs(self):
        return [_Out(n) for n in ("high_res_feats_0", "high_res_feats_1", "image_embed")]

    def run(self, _, feed):
        x = feed["image"]
        assert x.shape == (1, 3, 1024, 1024)
        return [x[0, :, 2::4, 2::4]] * 3


class Draw:
    """Tıklanan rengin yerini veren sahte model: 1. aday dar, 3. aday bütün görüntü."""

    def run(self, _, feed):
        im, at, kind = feed["image_embed"], feed["point_coords"][0], feed["point_labels"][0]
        mask = np.zeros((256, 256), bool)
        pick = [(at[0] * 3 + at[1]) / 4] if 2 in kind else at[kind == 1]
        for c, r in pick:
            mask |= np.abs(im - im[:, int(r) // 4, int(c) // 4][:, None, None]).max(0) < .2
        for c, r in at[kind == 0]:
            mask &= np.abs(im - im[:, int(r) // 4, int(c) // 4][:, None, None]).max(0) >= .2
        small = mask.copy()
        small[:, :int(pick[0][0]) // 4 - 4] = False
        all_ = [np.where(m, 5.0, -5.0) for m in (small, mask, np.ones_like(mask))]
        return [np.array([all_], "float32"), np.array([[.5, .9, .4]], "float32")]


@pytest.fixture
def smart(monkeypatch):
    monkeypatch.setattr(outline, "_model", lambda: {"look": Look(), "draw": Draw()})
    monkeypatch.setattr(zoo, "ready", lambda key: True)


def test_catalogue_is_pinned():
    for e in zoo.ALL.values():
        own = e.url.startswith("https://raw.githubusercontent.com/ozmen68/arkcis_free/")
        assert len(e.sha256) == 64 and e.size > 1e6 and e.revision in e.url and len(e.revision) == 40 and (own or e.url.startswith("https://huggingface.co/"))
        assert e.licence and e.credit and e.limits


def test_install_checks_file(tmp_path, home, monkeypatch):
    (tmp_path / "x").write_bytes(b"baska")
    with pytest.raises(PaftaError, match="beklenen model"):
        zoo.install("sinir", source=tmp_path / "x")
    assert not zoo.ready("sinir") and not list(home.iterdir())       # yarım klasör kalmaz
    with pytest.raises(PaftaError, match="indirilmemiş"):
        zoo.path("sinir")

    class Reply:
        def __init__(self, data):
            self.data = [data]

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def read(self, _):
            return self.data.pop() if self.data else b""
    monkeypatch.setattr(zoo.urllib.request, "urlopen", lambda *a, **k: Reply(b"bozuk"))
    with pytest.raises(PaftaError, match="bozuk"):
        zoo.install("sinir")

    def offline(*a, **k):
        raise zoo.urllib.error.URLError("yok")
    monkeypatch.setattr(zoo.urllib.request, "urlopen", offline)
    with pytest.raises(PaftaError, match="indirilemedi"):
        zoo.install("sinir")
    assert not list(home.iterdir())


def _fake(monkeypatch, key, file):
    monkeypatch.setitem(zoo.ALL, key, dataclasses.replace(zoo.ALL[key], sha256=hashlib.sha256(file.read_bytes()).hexdigest(), size=1000))


def test_land_model_and_fine_tuning(tmp_path, scene, monkeypatch):
    torch = pytest.importorskip("torch")
    net = nets.unet34(19, [0, 0, 0], [1, 1, 1])
    state = {f"model.seg_model.{k}": v for k, v in net.state_dict().items() if k not in ("mean", "std")}
    torch.save({"state_dict": {**state, "criterion.weight": torch.ones(19)}}, tmp_path / "f.pth")
    _fake(monkeypatch, "arazi", tmp_path / "f.pth")
    model = zoo.install("arazi", source=tmp_path / "f.pth")
    assert zoo.ready("arazi")
    out = tools.execute("image_land", {"r": scene}, str(tmp_path / "a.tif"))[0]
    with rasterio.open(out.raster) as d:
        a = d.read(1)
        assert d.res[0] == pytest.approx(.2, rel=.01) and a.min() >= 1 and a.max() <= 15
    with pytest.raises(PaftaError, match="üç bant"):
        tools.execute("image_land", {"r": scene, "bands": "1"}, str(tmp_path / "b.tif"))
    # hazır ağırlıkla başlayıp hem piksel hem nesne modeli eğitilebilir
    rows = [("tarla", 140, 100, 300, 150), ("tarla", 140, 170, 300, 220), ("çayır", 0, 0, 500, 90), ("çayır", 0, 240, 500, 400), ("tarla", 240, 150, 300, 170)]
    marks = core.Layer("e", gpd.GeoDataFrame({"tür": [r[0] for r in rows]}, geometry=[shapely.box(5e5 + r[1] * .5, 44e5 - r[4] * .5, 5e5 + r[3] * .5, 44e5 - r[2] * .5) for r in rows], crs=32635))
    info, _ = deep.train(scene, marks, "tür", tmp_path / "p.onnx", deep.PIXEL, rest=False, cell=.5, tile=64, epochs=2, start=model)
    assert info["arch"] == "unet34" and info["classes"] == ["tarla", "çayır"]
    deep.pixels(scene, tmp_path / "c.tif", tmp_path / "p.onnx")
    marks = core.Layer("o", gpd.GeoDataFrame({"tür": ["kare"] * 30}, geometry=[shapely.box(x, y, x + 12, y + 12) for x in 5e5 + 10 + 38 * np.arange(6) for y in 44e5 - 190 + 36 * np.arange(5)], crs=32635))
    info, _ = deep.train(scene, marks, "tür", tmp_path / "o.onnx", deep.OBJECT, cell=.5, tile=64, epochs=1, start=model)
    assert info["task"] == deep.OBJECT and info["cell"] == pytest.approx(.5)
    deep.detect(scene, tmp_path / "o.onnx", 50)
    info, _ = deep.train(scene, marks, "tür", tmp_path / "o2.onnx", deep.OBJECT, cell=.5, tile=64, epochs=1, start=tmp_path / "o.onnx")   # eğitilen model sürdürülebilir
    assert info["arch"] == "unet34"


def test_tree_model(tmp_path, scene, monkeypatch):
    pytest.importorskip("torch")
    net = nets.retinanet(1, 400)
    import json
    names, blobs, at = {}, [], 0
    for k, v in net.state_dict().items():
        if k in ("mid", "wh", "mean", "std"):
            continue
        b = v.numpy().tobytes()
        names["model." + k] = {"dtype": "I64" if v.dtype.is_floating_point is False else "F32", "shape": list(v.shape), "data_offsets": [at, at + len(b)]}
        blobs.append(b)
        at += len(b)
    head = json.dumps(names).encode()
    (tmp_path / "t").write_bytes(len(head).to_bytes(8, "little") + head + b"".join(blobs))
    _fake(monkeypatch, "agac", tmp_path / "t")
    model = zoo.install("agac", source=tmp_path / "t")
    got = deep.Model(model).run(np.zeros((1, 3, 400, 400)))
    assert got[0].shape == (len(got[1]), 4) and got[1].shape[1] == 1
    # bilinen çıktıyla: güçlü kutu kalır, üst üste gelen ve zayıf olan elenir
    box = np.array([[100, 100, 140, 140], [102, 101, 141, 141], [200, 200, 240, 240]], "float32")
    monkeypatch.setattr(deep.Model, "run", lambda self, x: [box, np.array([[.9], [.6], [.1]], "float32")])
    out = tools.execute("image_trees", {"r": scene, "cell": .5})[0].gdf
    assert set(out["sınıf"]) == {"Ağaç"} and (out["güven"] == 90).all() and out["en_m"].iloc[0] == pytest.approx(20, abs=.1)


def test_byte_range(tmp_path):
    a = np.random.default_rng(0).integers(200, 3000, (3, 100, 100)).astype("uint16")
    with rasterio.open(tmp_path / "s.tif", "w", driver="GTiff", width=100, height=100, count=3, dtype="uint16", crs="EPSG:32635", transform=T) as d:
        d.write(a)
    with rasterio.open(tmp_path / "s.tif") as src, deep.Grid(src) as g:
        x, _ = g.to_byte().read(0, 0, 100, 100)
    assert x.min() == 0 and x.max() == 255 and 110 < x.mean() < 145


def test_refine_boxes_and_points(scene, smart):
    real = shapely.box(5e5 + 70, 44e5 - 110, 5e5 + 150, 44e5 - 50)
    boxes = core.Layer("k", gpd.GeoDataFrame({"no": [7, 8]}, geometry=[real.buffer(4, join_style="mitre"), shapely.box(1, 1, 2, 2)], crs=32635))
    got, lost = outline.refine(scene, boxes)
    assert lost == 1 and list(got["no"]) == [7]
    g = got.geometry.iloc[0]
    assert g.intersection(real).area / g.union(real).area > .85
    dots = core.Layer("n", gpd.GeoDataFrame({"no": [1]}, geometry=[shapely.Point(5e5 + 80, 44e5 - 60)], crs=32635).to_crs(4326))
    out = tools.execute("image_outline", {"r": scene, "v": dots, "width": 80})[0].gdf
    assert out["sınır_alan_m2"].iloc[0] == pytest.approx(80 * 60 - 150, rel=.1)


def test_smart_drawing(win, scene, smart):  # noqa: F811
    win.add_layers([scene])
    win.zoom_full() if hasattr(win, "zoom_full") else win.canvas.set_extent(scene.extent(win.crs))
    wait(win)
    win.modes["outline"].trigger()
    assert win.canvas.mode == "outline"

    def click(col, row, button=Qt.LeftButton):
        p = win.canvas.to_screen(5e5 + col * .5, 44e5 - row * .5)
        QTest.mouseClick(win.canvas, button, Qt.NoModifier, QPoint(round(p.x()), round(p.y())))
        wait(win)
    click(160, 120)
    whole = win.smart.shape
    assert whole.area == pytest.approx(80 * 60 - 150, rel=.1) and win.canvas.preview is not None
    p = win.canvas.to_screen(5e5 + 90, 44e5 - 60)
    seen = win.canvas.grab().toImage().pixelColor(round(p.x()), round(p.y()))
    assert seen.blue() > 100 and seen.green() < 140          # öneri haritada boyalı görünür
    QTest.keyClick(win.canvas, Qt.Key_S)
    QTest.keyClick(win.canvas, Qt.Key_S)
    assert win.smart.size == 2
    QTest.keyClick(win.canvas, Qt.Key_Escape)
    assert win.smart.shape is None and win.canvas.preview is None
    click(160, 120)
    click(210, 160, Qt.RightButton)
    assert len(win.smart.points) == 2
    QTest.keyClick(win.canvas, Qt.Key_Backspace)
    assert len(win.smart.points) == 1
    QTest.keyClick(win.canvas, Qt.Key_Return)
    made = win.smart.made
    assert len(made.gdf) == 1 and made.gdf.area.iloc[0] == pytest.approx(whole.area) and win.canvas.mode == "outline"
    click(215, 160)
    QTest.keyClick(win.canvas, Qt.Key_Return)
    assert len(made.gdf) == 2 and made.gdf.area.iloc[1] == pytest.approx(150, rel=.25)
    win.undo() if hasattr(win, "undo") else None
    assert not win.errors
    win.modes["pan"].trigger()
    assert win.canvas.preview is None


def test_library_window(win, monkeypatch):  # noqa: F811
    ready, asked = {"sinir"}, []
    monkeypatch.setattr(zoo, "ready", lambda key: key in ready)
    monkeypatch.setattr(zoo, "install", lambda key, report, source=None: ready.add(key))
    monkeypatch.setattr(win, "confirm", lambda t: asked.append(t) or True)
    dlg = zooui.Library(win)
    assert ("agac", "İndir") in dlg.buttons and ("sinir", "Kullan…") in dlg.buttons
    dlg.buttons["agac", "İndir"].click()
    wait(win)
    assert ("agac", "Kullan…") in dlg.buttons and not win.errors
    ran = []
    zooui.need(win, "arazi", lambda: ran.append(1))
    wait(win)
    assert ran and "98 MB" in asked[0] and "Etalab" in asked[0]


def test_pixel_tiles_blend(tmp_path, scene, monkeypatch):
    """Her pikseli rengine göre bilen modelde parça sınırı iz bırakmaz; çok geniş görüntü öbeklerle işlenir."""
    class Net:
        info = {"task": deep.PIXEL, "classes": ["çayır", "tarla"], "bands": [1, 2, 3], "cell": .5, "size": None}

        def run(self, x):
            hot = (x[0, 0] > 130).astype("float32")
            p = np.stack([1 - hot, hot]) * .8 + .1
            p[:, :3], p[:, :, :3] = np.array([.3, .7])[:, None, None], np.array([.3, .7])[:, None, None]      # kenarda yanılır
            return [p[None]]
    monkeypatch.setattr(deep, "Model", lambda path: Net())
    with rasterio.open(scene.raster) as d:
        real = (d.read(1) > 130) + 1
    for tile in (512, 32):
        out = deep.pixels(scene, tmp_path / f"{tile}.tif", "x", tile=tile)
        with rasterio.open(out.raster) as d:
            assert (d.read(1) == real).all() if tile == 32 else (d.read(1) == real).mean() > .999


def test_tuning_the_tree_model(tmp_path, monkeypatch):
    """Küçük ağla: çapa eşleme, kayıp, denetim ve kayıt; eğitim hazır modeli geçemezse hazır model saklanır."""
    from pafta import tune
    torch = pytest.importorskip("torch")
    net = nets.retinanet(1, 400)
    boxes = torch.tensor([[100., 100, 180, 180], [300, 300, 380, 370]])
    a = torch.cat([net.mid - net.wh / 2, net.mid + net.wh / 2], 1)
    who = tune._match(torch, a, boxes)
    assert set(who.unique().tolist()) == {-2, -1, 0, 1}
    hit = a[who == 0]
    assert ((hit[:, :2] + hit[:, 2:]) / 2 - 140).abs().max() < 40
    assert (tune._match(torch, a, boxes[:0]) == -1).all()

    rng = np.random.default_rng(0)
    im = rng.normal(90, 5, (3, 700, 700))
    at = [(x, y) for x in range(60, 660, 90) for y in range(60, 660, 90)]
    for x, y in at:
        im[1, y - 18:y + 18, x - 18:x + 18] += 90
    with rasterio.open(tmp_path / "b.tif", "w", driver="GTiff", width=700, height=700, count=3, dtype="uint8", crs="EPSG:32635", transform=rasterio.transform.from_origin(5e5, 44e5, .1, .1)) as d:
        d.write(im.clip(0, 255).astype("uint8"))
    trees = core.Layer("t", gpd.GeoDataFrame({"tür": ["çam" if x < 300 else "meşe" for x, _ in at]}, crs=32635,
                                             geometry=[shapely.box(5e5 + x / 10 - 1.8, 44e5 - y / 10 - 1.8, 5e5 + x / 10 + 1.8, 44e5 - y / 10 + 1.8) for x, y in at]))
    info = {"task": deep.OBJECT, "bands": [1, 2, 3], "byte": True, "classes": ["Ağaç"], "cell": .1, "form": "kutu", "tile": 400, "pad": 50, "threshold": .3, "overlap": .15,
            "size": None, "arch": tune.ARCH}
    tune.save(torch, net, tmp_path / "hazir.onnx", info)
    monkeypatch.setattr(tune, "MOST", 2)
    said = []
    got, turns = deep.train(core.open_raster(tmp_path / "b.tif"), trees, "tür", tmp_path / "yeni.onnx", deep.OBJECT, start=tmp_path / "hazir.onnx", epochs=1, report=said.append)
    assert got["classes"] == ["meşe", "çam"] and len(turns) == 2 and got["score"] >= got["first"] and any("hazır model" in t for t in said)
    out = deep.Model(tmp_path / "yeni.onnx").run(np.zeros((1, 3, 400, 400)))
    assert out[1].shape[1] == 2
    again = torch.load(tmp_path / "yeni.egitim", weights_only=True)
    assert again["bilgi"]["arch"] == tune.ARCH and "head.classification_head.cls_logits.weight" in again["net"]
    with pytest.raises(core.PaftaError, match="nesne"):
        deep.train(core.open_raster(tmp_path / "b.tif"), trees, "tür", tmp_path / "p.onnx", deep.PIXEL, start=tmp_path / "hazir.onnx")


def test_cut_keeps_boxes_on_their_objects():
    from types import SimpleNamespace
    from pafta import tune
    im = np.zeros((3, 576, 576), "float32")
    im[:, 200:240, 300:360] = 200
    s = SimpleNamespace(images=[im], known=[np.ones((576, 576), bool)], items=[np.array([[330., 220, 60, 40, 0]])])
    for seed in range(8):
        a, ok, box, kind = tune._cut(s, 0, np.random.default_rng(seed))
        x0, y0, x1, y1 = box[0].astype(int)
        assert a[:, y0 + 1:y1 - 1, x0 + 1:x1 - 1].min() > 120 and a[0].mean() < 40 and ok.all() and list(kind) == [0]
    s = SimpleNamespace(images=[im[:, 150:438, 200:488]], known=[np.ones((288, 288), bool)], items=[np.array([[130., 70, 60, 40, 0]])])
    a, ok, box, _ = tune._cut(s, 0)
    assert ok.sum() == 288 * 288 and a[0, int(box[0, 1]) + 2, int(box[0, 0]) + 2] == 200


def test_car_model(tmp_path, scene, monkeypatch):
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    mean, std = [100.0] * 3, [50.0] * 3
    net = nets.unet34(7, mean, std, True).eval()
    half = {k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}
    torch.save({"net": half, "mean": mean, "std": std, "threshold": .4}, tmp_path / "t")
    _fake(monkeypatch, "arac", tmp_path / "t")
    model = zoo.install("arac", source=tmp_path / "t")
    x = np.random.default_rng(0).integers(0, 255, (1, 3, 128, 128)).astype("float32")
    with torch.no_grad():
        want = net(torch.from_numpy(x)).numpy()
    assert deep.Model(model).run(x)[0] == pytest.approx(want, abs=.02) and deep.Model(model).info["cell"] == .125
    out = np.zeros((1, 7, 160, 160), "float32")       # tek otomobil: merkez hücresi (60, 80)
    out[0, 0, 60, 80] = .9
    out[0, 3:5, 60, 80] = np.log(np.array([9, 4]) * 4 / deep.UNIT)
    monkeypatch.setattr(deep.Model, "run", lambda self, x: [out[:, :, :x.shape[2] // deep.STRIDE, :x.shape[3] // deep.STRIDE]])
    got = tools.execute("image_cars", {"r": scene, "cell": .5})[0].gdf
    assert set(got["sınıf"]) == {"Otomobil"} and got["en_m"].iloc[0] == pytest.approx(9 * 4 * .5, rel=.05)
