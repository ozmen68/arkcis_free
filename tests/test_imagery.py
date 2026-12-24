import numpy as np
import pytest
import rasterio
from rasterio.rpc import RPC
from scipy import ndimage
from shapely.geometry import Point, box

from pafta import core, imagery, raster
from test_raster import X, Y, dem, grid, values, vec


def cube(layer):
    with rasterio.open(layer.raster) as s:
        return s.read(masked=True).astype(float).filled(np.nan)


def scene(tmp_path, n=90, noise=4, seed=0, name="s"):
    """Üç şeritli, dört bantlı sahne: su, orman, kent."""
    truth = np.repeat([1, 2, 3], n // 3)[None, :].repeat(n, 0)
    means = np.array([[60, 50, 30, 10], [30, 60, 30, 160], [120, 115, 125, 130]], float)
    img = means[truth - 1].transpose(2, 0, 1) + np.random.default_rng(seed).normal(0, noise, (4, n, n))
    return dem(tmp_path, img.clip(0, 255), name, count=4, dtype="uint8", nodata=None), truth


def training(n=90, field="tür"):
    w = n * 10 / 3
    return vec(*[box(X + i * w + 60, Y + 100, X + i * w + 160, Y + 300) for i in range(3)], **{field: ["su", "orman", "kent"]})


def test_index(tmp_path):
    img = np.array([[[10, 0]], [[30, 0]]], float)
    l = dem(tmp_path, img, "i", count=2, dtype="uint8", nodata=None)
    v = values(imagery.index(l, tmp_path / "n.tif", "NDVI (bitki örtüsü)", {"red": 1, "nir": 2}))
    assert v[0, 0] == pytest.approx(0.5) and np.isnan(v[0, 1])
    s = values(imagery.index(l, tmp_path / "s.tif", "SAVI (seyrek bitki)", {"red": 1, "nir": 2}, 0.01))
    assert s[0, 0] == pytest.approx(1.5 * 0.2 / 0.9)
    for bands, text in (({"red": 1, "nir": 5}, "5. bant yok"), ({"red": 1, "nir": 1}, "ayrı bir bant")):
        with pytest.raises(core.PaftaError, match=text):
            imagery.index(l, tmp_path / "x.tif", "NDVI (bitki örtüsü)", bands)


def test_compose_and_extract(tmp_path):
    s, _ = scene(tmp_path)
    one = dem(tmp_path, np.full((90, 90), 7), "tek", dtype="uint8", nodata=None)
    both = cube(imagery.compose([s, one], tmp_path / "c.tif"))
    assert both.shape[0] == 5 and (both[4] == 7).all() and (both[:4] == cube(s)).all()
    assert (cube(imagery.extract(s, tmp_path / "e.tif", "4, 1")) == cube(s)[[3, 0]]).all()
    with pytest.raises(core.PaftaError):
        imagery.extract(s, tmp_path / "e2.tif", "5")


@pytest.mark.parametrize("block", [2048, 32])
def test_mosaic(tmp_path, monkeypatch, block):
    monkeypatch.setattr(raster, "BLOCK", block)
    x, y = grid(60, 100)
    full = (x - X) / 5 + 1
    a = dem(tmp_path, full[:, :60], "a", dtype="uint8", nodata=None)
    b = dem(tmp_path, full[:, 40:] + 10, "b", dtype="uint8", nodata=None, x=X + 400)
    f = np.floor(full)
    m = {k: cube(imagery.mosaic([a, b], tmp_path / f"{i}.tif", k))[0] for i, k in enumerate(imagery.MOSAIC)}
    assert m["üstteki görüntü"].shape == (60, 100)
    assert (m["üstteki görüntü"][:, :60] == f[:, :60]).all() and (m["üstteki görüntü"][:, 60:] == f[:, 60:] + 10).all()
    assert (m["en büyük"][:, 40:60] == f[:, 40:60] + 10).all() and (m["en küçük"][:, 40:60] == f[:, 40:60]).all()
    assert np.abs(m["ortalama"][:, 40:60] - f[:, 40:60] - 5).max() <= 1
    seam = m["yumuşak geçiş"][30] - f[30]
    assert seam[39] == 0 and seam[60] == 10 and (np.diff(seam[38:62]) >= -1).all() and np.abs(np.diff(seam)).max() <= 2
    far = dem(tmp_path, full[:, :10], "u", dtype="uint8", nodata=None, x=X + 2000)
    gap = cube(imagery.mosaic([a, far], tmp_path / "g.tif"))[0]
    assert np.isnan(gap[:, 100]).all() and not np.isnan(gap[:, 205]).any()


def test_fourth_band_is_not_transparency(tmp_path):
    s, _ = scene(tmp_path)
    for n, out in enumerate((imagery.extract(s, tmp_path / "e.tif", "1,2,3,4"), raster.clip(s, tmp_path / "k.tif", vec(box(X, Y, X + 900, Y + 900))),
                             raster.warp(s, tmp_path / "w.tif", core.parse_crs(5255)))):
        with rasterio.open(out.raster) as d:
            assert rasterio.enums.ColorInterp.alpha not in d.colorinterp, n
            assert (d.dataset_mask() > 0).mean() > 0.9


def test_mosaic_of_two_projections(tmp_path):
    x, y = grid(80, 80)
    whole = dem(tmp_path, (x - X) / 10 + 50, "w")
    geo = raster.warp(whole, tmp_path / "geo.tif", core.parse_crs(4326))
    left = raster.clip(whole, tmp_path / "l.tif", vec(box(X, Y, X + 300, Y + 800)))
    v = values(imagery.mosaic([left, geo], tmp_path / "m.tif"))
    row = v[v.shape[0] // 2]
    ok = np.isfinite(row)
    assert ok.sum() > 75 and np.abs(np.diff(row[ok]) - 1).max() < 0.3


def test_pansharpen(tmp_path):
    fine = ndimage.gaussian_filter(np.random.default_rng(1).random((120, 120)), 2) * 100 + 50
    ratio = np.array([0.8, 1.0, 1.2])[:, None, None]
    coarse = fine.reshape(30, 4, 30, 4).mean((1, 3))
    ms = dem(tmp_path, coarse * ratio, "ms", cell=40, count=3)
    pan = dem(tmp_path, fine, "pan")
    out = cube(imagery.pansharpen(ms, pan, tmp_path / "p.tif"))
    err = np.abs(out - fine * ratio)[:, 8:-8, 8:-8].max()
    assert err < 0.5
    with pytest.raises(core.PaftaError):
        imagery.pansharpen(pan, ms, tmp_path / "q.tif")


def test_pca(tmp_path):
    t = np.random.default_rng(0).normal(0, 10, (50, 50))
    l = dem(tmp_path, np.stack([t + 100, 2 * t + 5, -t]), "p", count=3)
    out = imagery.pca(l, tmp_path / "o.tif", 2)
    v = cube(out)
    assert v[0].std() == pytest.approx(t.std() * 6**.5, rel=1e-3) and np.abs(v[1]).max() < 1e-2
    with rasterio.open(out.raster) as s:
        assert "%100" in s.descriptions[0]


def test_convolve_keeps_edges_clean(tmp_path, monkeypatch):
    a = np.full((40, 40), 9.0)
    a[10:14, 10:14] = np.nan
    a[:, 30:] = 19
    monkeypatch.setattr(raster, "BLOCK", 16)
    v = cube(imagery.convolve(dem(tmp_path, a), tmp_path / "o.tif", "kenar (Sobel)"))[0]
    assert np.isnan(v).sum() == 16 and np.nanmax(v[:, :28]) == 0 and v[5, 29] == 40


def test_change(tmp_path):
    a = np.random.default_rng(0).normal(100, 1, (50, 50))
    b = a + np.random.default_rng(1).normal(5, 1, (50, 50))
    b[:5, :5] += 40
    b[-5:, -5:] -= 40
    out = imagery.change(dem(tmp_path, a, "a"), dem(tmp_path, b, "b"), tmp_path / "c.tif", 3)
    v = values(out)
    assert (v[:5, :5] == 3).all() and (v[-5:, -5:] == 1).all() and (v == 2).sum() == 2450
    assert [c[1] for c in out.raster_classes] == ["Azalma", "Değişmedi", "Artış"]


def test_cluster(tmp_path):
    s, truth = scene(tmp_path)
    out = imagery.cluster(s, tmp_path / "k.tif", 3)
    v = values(out)
    pairs = {(int(a), int(b)) for a, b in zip(truth.ravel(), v.ravel())}
    assert len(pairs) == 3 and len(out.raster_classes) == 3


@pytest.mark.parametrize("method", imagery.CLASSIFIERS)
def test_classify_and_accuracy(tmp_path, method):
    s, truth = scene(tmp_path, noise=8)
    out = imagery.classify(s, tmp_path / "c.tif", training(), "tür", method)
    names = {v: n for v, n, _ in out.raster_classes}
    want = np.array(["", "su", "orman", "kent"])[truth]
    got = np.vectorize(names.get)(values(out))
    assert (got == want).mean() > 0.99
    t = imagery.accuracy(out, training(), "tür").set_index("harita")
    assert t.loc["Genel doğruluk (%)"].iloc[0] > 99 and t.loc["Kappa"].iloc[0] > 0.98


def test_accuracy_matches_hand_calculation(tmp_path):
    a = np.array([[1] * 6 + [2] * 4] * 10, "int32")
    l = dem(tmp_path, a, "k", dtype="int32", nodata=0)
    l.raster_classes = [[1, "a", "#000"], [2, "b", "#fff"]]
    ref = vec(box(X, Y, X + 50, Y + 100), box(X + 50, Y, X + 100, Y + 100), s=["a", "b"])  # 10 hücre yanlış
    t = imagery.accuracy(l, ref, "s").set_index("harita")
    assert t.loc["a", "gerçek_a"] == 50 and t.loc["a", "gerçek_b"] == 10 and t.loc["b", "gerçek_b"] == 40
    assert t.loc["Genel doğruluk (%)"].iloc[0] == 90 and t.loc["Kappa"].iloc[0] == pytest.approx(0.8)
    assert t.loc["a", "kullanıcı_doğruluğu"] == pytest.approx(250 / 3)


def test_segment(tmp_path):
    s, truth = scene(tmp_path, noise=1)
    g = imagery.segment(s, 300)
    assert g.area.sum() == pytest.approx(900 * 900) and 10 < len(g) < 60 and g["piksel"].sum() == 8100
    assert g["bant4"].round(-1).nunique() == 3  # hiçbir parça iki sınıfı karıştırmaz


def test_onnx(tmp_path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper
    # sınıf 1: bant1 > bant2, sınıf 2: tersi
    w = np.zeros((2, 2, 1, 1), "float32")
    w[0, 0], w[1, 1] = 1, 1
    graph = helper.make_graph([helper.make_node("Conv", ["x", "w"], ["y"])], "g",
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 64, 64])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 64, 64])],
                              [helper.make_tensor("w", TensorProto.FLOAT, w.shape, w.ravel())])
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.save(m, str(tmp_path / "m.onnx"))
    img = np.random.default_rng(0).integers(1, 255, (2, 150, 130))
    l = dem(tmp_path, img, "o", count=2, dtype="uint8", nodata=None)
    out = imagery.infer(l, tmp_path / "r.tif", tmp_path / "m.onnx", names="yol, bina")
    v = values(out)
    diff = img[0] != img[1]
    assert (v[diff] == np.where(img[0] > img[1], 1, 2)[diff]).all() and out.raster_classes[1][1] == "bina"
    (tmp_path / "k.onnx").write_text("x")
    with pytest.raises(core.PaftaError, match="açılamadı"):
        imagery.infer(l, tmp_path / "r2.tif", tmp_path / "k.onnx")


def _project(kind):
    """Bilinen dönüşüm: (sütun, satır) -> harita."""
    a = np.radians(20)
    r = np.array([[np.cos(a), np.sin(a)], [np.sin(a), -np.cos(a)]]) * 2.0

    def f(p):
        q = p @ r.T + [X, Y]
        if kind != "benzerlik":
            q[:, 0] += p[:, 1] * 0.1
        if kind == "2. derece":
            q[:, 1] += (p[:, 0] / 100) ** 2 * 5
        return q
    return f


@pytest.mark.parametrize("kind", imagery.TRANSFORMS)
def test_fit_recovers_a_known_transform(kind):
    f = _project("benzerlik" if kind.startswith("benzerlik") else "2. derece" if kind[0] in "23" else "afin")
    pts = np.random.default_rng(0).random((14, 2)) * 300
    fit = imagery.Fit(pts, f(pts), kind)
    new = np.random.default_rng(1).random((50, 2)) * 200 + 50
    assert fit.rms < 1e-6 and np.abs(fit.to_map(new) - f(new)).max() < 1e-5
    assert np.abs(fit.to_pixel(f(new)) - new).max() < (1e-3 if kind[0] in "23" else 1e-5)


def test_fit_errors_are_explained():
    line = [[0, 0], [1, 1], [2, 2], [3, 3]]
    for pts, kind, text in ((line[:2], "1. derece (afin)", "en az 3"), (line, "1. derece (afin)", "tek doğru"),
                            (line, "ince levha (esnek)", "tek doğru"), ([[0, 0], [0, 0]], "benzerlik (kaydır, döndür, ölçekle)", "aynı yerde")):
        with pytest.raises(core.PaftaError, match=text):
            imagery.Fit(pts, line[:len(pts)], kind)


def test_georeference(tmp_path, monkeypatch):
    monkeypatch.setattr(raster, "BLOCK", 100)
    r, c = np.mgrid[0:150, 0:200]
    img = np.stack([c, r, np.full_like(c, 255)]).astype("uint8")
    path = tmp_path / "tarama.png"
    with rasterio.open(path, "w", driver="PNG", width=200, height=150, count=3, dtype="uint8") as d:
        d.write(img)
    f = _project("afin")
    px = np.array([[10, 10], [190, 15], [180, 140], [15, 130], [100, 70.0]])
    out = imagery.georeference(core.open_raster(path), tmp_path / "g.tif", px, f(px), core.parse_crs(5254))
    with rasterio.open(out.raster) as s:
        data, ok = s.read(), s.dataset_mask() > 0
        rows, cols = np.nonzero(ok)
        xy = np.column_stack(s.transform @ (cols + .5, rows + .5))
        assert s.crs.to_epsg() == 5254 and s.dtypes[0] == "uint8"
    # her çıktı pikselinin rengi, geldiği görüntü konumunu söyler
    back = np.column_stack([data[0][ok], data[1][ok]]) + 0.5
    err = np.abs(f(back) - xy)
    assert np.percentile(err, 99) < 2 and ok.sum() * abs(s.transform.a) ** 2 == pytest.approx(150 * 200 * 4 * 1.0, rel=0.12)


def test_orthorectify_moves_pixels_by_height(tmp_path):
    lat0, lon0 = 39.75, 33.0
    n = 200
    # satır ve sütun enlem-boylamla doğrusal; yükseklik sütunu kaydırır (100 m -> 10 piksel)
    num = lambda i, h=0.0: [0.0, 1.0 if i == "x" else 0.0, 1.0 if i == "y" else 0.0, h] + [0.0] * 16
    one = [1.0] + [0.0] * 19
    rpc = RPC(height_off=0, height_scale=100, lat_off=lat0, lat_scale=0.01, long_off=lon0, long_scale=0.01, line_off=n / 2, line_scale=-n / 2,
              samp_off=n / 2, samp_scale=n / 2, line_num_coeff=num("y"), line_den_coeff=one, samp_num_coeff=num("x", 0.1), samp_den_coeff=one,
              err_bias=None, err_rand=None)
    img = np.zeros((n, n), "uint8")
    img[:, 95:105] = 200
    raw = tmp_path / "ham.tif"
    with rasterio.open(raw, "w", driver="GTiff", width=n, height=n, count=1, dtype="uint8", rpcs=rpc) as d:
        d.write(img, 1)
    layer = core.open_raster(raw)
    centers = []
    for height in (0, 100):
        z = dem(tmp_path, np.full((60, 60), float(height)), f"z{height}", crs="EPSG:4326", cell=0.001, x=lon0 - 0.03, top=lat0 + 0.03)
        out = imagery.orthorectify(layer, tmp_path / f"o{height}.tif", z, core.parse_crs(4326))
        v = values(out)
        with rasterio.open(out.raster) as s:
            col = np.nanmean(np.nonzero(v[v.shape[0] // 2] > 100)[0]) + .5
            centers.append(s.transform.c + col * s.transform.a)
    assert centers[0] == pytest.approx(lon0, abs=2e-4) and centers[0] - centers[1] == pytest.approx(0.001, abs=2e-4)
    with pytest.raises(core.PaftaError, match="RPC"):
        imagery.orthorectify(z, tmp_path / "x.tif", None, core.parse_crs(4326))
