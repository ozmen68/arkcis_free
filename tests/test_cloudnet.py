"""Nokta bulutunu hazır ağla sınıflama: ağırlık okuma, ağın kendisi, kareleme ve yazma."""
import laspy
import numpy as np
import pytest

from pafta import cloud, cloudnet, tools
from pafta.core import PaftaError
from test_app import wait, win  # noqa: F401


class Evil:
    def __reduce__(self):
        import os
        return os.mkdir, ("/tmp/pafta-calismamali",)


def test_weight_reader_never_runs_code(tmp_path):
    import os
    torch = pytest.importorskip("torch")
    a, b = torch.arange(24.0).reshape(2, 3, 4), torch.arange(6)
    torch.save({"state_dict": {"a": a.transpose(0, 2), "b": b, "c": torch.tensor(5.0)}, "callbacks": Evil(), "x": pytest.raises}, tmp_path / "m.ckpt")
    got = cloudnet.checkpoint(tmp_path / "m.ckpt")["state_dict"]
    assert (got["a"] == a.transpose(0, 2).numpy()).all() and (got["b"] == b.numpy()).all() and got["c"].shape == () and got["c"] == 5
    assert not os.path.exists("/tmp/pafta-calismamali")


def test_network_survives_the_trip_to_onnx(tmp_path):
    torch, ort = pytest.importorskip("torch"), pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    torch.manual_seed(0)
    made = cloudnet.net(torch).eval()
    back = {"start": "fc0", "top": "mlp_summit", "last": "fc_classif", "first": "mlp1", "side": "shortcut", "two": "lfa2", "one": "lfa1", "code": "mlp_encoder", "look": "mlp_attention", "post": "mlp_post_attention"}
    state = {}
    for k, v in made.state_dict().items():
        p = k.split(".")
        if p[0] == "down":
            p = [f"block{int(p[1]) + 1}"] + ["mlp2" if x == "last" else back.get(x, x) for x in p[2:]]
        elif p[0] == "up":
            p = [f"fp{4 - int(p[1])}", "nn"] + p[2:]
        elif p[0] == "end":
            p = ["mlp_classif", {"line": "lins", "norm": "norms"}[p[2]], p[1]] + (["module"] if p[2] == "norm" else []) + p[3:]
        else:
            p = [back.get(p[0], p[0])] + p[1:]
        name = "model." + ".".join(p)
        if p[0] != "mlp_classif":
            name = name.replace(".line.", ".lins.0.").replace(".norm.", ".norms.0.module.")
        state[name] = v.numpy()
    cloudnet.convert(torch, state, tmp_path, {"tür": "bulut"})
    r = np.random.default_rng(1)
    x, pos = r.normal(size=(3000, 9)).astype("float32"), r.uniform(0, 1, (3000, 3)).astype("float32")
    link = cloudnet.links(pos)
    with torch.no_grad():
        want = made(*[torch.from_numpy(v) for v in (x, pos, *link)]).numpy()
    run = ort.InferenceSession(str(tmp_path / "model.onnx"), providers=["CPUExecutionProvider"])
    got = run.run(None, dict(zip([i.name for i in run.get_inputs()], [x, pos, *link])))[0]
    assert got.shape == (3000, 7) and np.abs(got - want).max() < 1e-4 and np.allclose(got.sum(1), 1, atol=1e-5)


@pytest.fixture
def brain(monkeypatch):
    """Şiddete bakan sahte ağ: 100 zemin, 200 bitki, 300 bina."""
    seen = []

    def run(x, pos, link):
        seen.append(len(x))
        assert x.shape[1] == 9 and np.abs(pos[:, :2]).max() <= 1.6 and [len(a) for a in link[:4]] == [len(x) // 4**i for i in range(4)]
        out = np.full((len(x), 7), .02, "float32")
        out[np.arange(len(x)), 1 + np.round(x[:, 1] * 7).astype(int) - 1] = .88       # dönüş numarası sınıfı söyler
        return out
    monkeypatch.setattr(cloudnet, "_run", run)
    monkeypatch.setattr(cloudnet.zoo, "path", lambda key: "yok")
    monkeypatch.setattr(cloudnet.zoo, "ready", lambda key: True)
    return seen


def village(path, crs=5254, size=130, each=1.0):
    """Eğimli zemin (1), 1,5 ve 8 m'lik bitki (2), 6 m'lik bina (3); dönüş numarası gerçeği taşır."""
    r = np.random.default_rng(0)
    g = np.stack(np.meshgrid(np.arange(0, size, each), np.arange(0, size, each)), -1).reshape(-1, 2) + r.uniform(0, .3 * each, (int(np.ceil(size / each))**2, 2))
    x, y = g.T
    kind = np.where((x > 20) & (x < 40) & (y > 20) & (y < 60), 3, np.where((x > 90) & (np.arange(len(x)) % 7 > 0), 2, 1))      # bitkinin altında da zemin var
    z = 100 + .1 * x + np.select([kind == 3, (kind == 2) & (y > 60), kind == 2], [6, 8, 1.5], 0)
    head = laspy.LasHeader(point_format=6, version="1.4")
    head.offsets, head.scales = [500000, 4400000, 0], [.001] * 3
    from pyproj import CRS
    head.add_crs(CRS.from_epsg(crs))
    las = laspy.LasData(head)
    las.x, las.y, las.z = 500000 + x, 4400000 + y, z
    las.return_number, las.number_of_returns, las.intensity = kind, np.full(len(x), 3), np.full(len(x), 50)
    las.classification = np.where(np.arange(len(x)) % 500 == 0, 7, 0)
    las.write(path)
    return kind, z - 100 - .1 * x


def test_whole_file_from_the_menu(brain, win, tmp_path, monkeypatch):  # noqa: F811
    from PySide6.QtWidgets import QDialog
    from pafta import toolui
    kind, above = village(tmp_path / "köy.laz")
    layer = cloud.open_cloud(tmp_path / "köy.laz")
    layer.path = str(tmp_path / "köy.laz")
    win.add_layers([layer])

    def accept(d):
        d.widgets["file"].edit.setText(str(tmp_path / "sınıflı.laz"))
        return QDialog.Accepted
    monkeypatch.setattr(toolui.ToolForm, "exec", accept)
    win.run_tool("3d_cloud_smart")
    wait(win)
    assert win.errors == []
    a, b = laspy.read(tmp_path / "köy.laz"), laspy.read(tmp_path / "sınıflı.laz")
    assert (np.asarray(a.X) == np.asarray(b.X)).all() and len(brain) == 16
    got, noise = np.asarray(b.classification), np.asarray(a.classification) == 7
    assert (got[noise] == 7).all()
    want = np.select([kind == 1, kind == 3, above > 5], [2, 6, 5], 4)
    assert (got == want)[~noise].mean() > .995
    assert win.layers[0].cat_field == "sınıf" or win.layers[-1].cat_field == "sınıf"


def test_sparse_doubtful_and_refused(brain, tmp_path, monkeypatch):
    village(tmp_path / "seyrek.laz", size=60, each=4.0)           # karede NEAR'dan az nokta kalabilir
    got = cloudnet.classify(tmp_path / "seyrek.laz", tmp_path / "a.laz", confidence=95)
    assert set(np.unique(got.gdf["sınıf"])) <= {1, 7}             # güven yetmedi
    with pytest.raises(PaftaError, match="zaten var"):
        cloudnet.classify(tmp_path / "seyrek.laz", tmp_path / "a.laz")
    village(tmp_path / "derece.laz", crs=4326, size=30, each=2.0)
    with pytest.raises(PaftaError, match="derece"):
        cloudnet.classify(tmp_path / "derece.laz", tmp_path / "b.laz")
    monkeypatch.setattr(cloudnet, "POINTS", 10)
    with pytest.raises(PaftaError, match="parçala"):
        cloudnet.classify(tmp_path / "seyrek.laz", tmp_path / "c.laz")


def test_colours_are_scaled_like_the_training_data(tmp_path):
    las = laspy.LasData(laspy.LasHeader(point_format=8, version="1.4"))
    las.x = las.y = las.z = np.arange(3.0)
    las.return_number, las.number_of_returns = [1, 1, 2], [1, 2, 2]
    las.red, las.green, las.blue, las.nir = [100 * 256] * 3, [50 * 256] * 3, [25 * 256] * 3, [200 * 256] * 3
    f = cloudnet.features(las.points)
    assert np.allclose(f[0, 3:7], np.array([100, 50, 25, 200]) / 255, atol=1e-3) and np.isclose(f[0, 8], 1 / 3, atol=1e-3)
    assert (f[2, 3:] == 0).all() and np.allclose(f[:, 2], [1 / 7, 2 / 7, 2 / 7])


def test_places_cover_everything():
    for n in range(1, 60):
        seen = {i for a in cloudnet._places(n, 10) for i in range(a, a + 10)}
        assert set(range(n)) <= seen


def test_tool_is_listed():
    assert "3d_cloud_smart" in tools.TOOLS if hasattr(tools, "TOOLS") else tools.get("3d_cloud_smart")
