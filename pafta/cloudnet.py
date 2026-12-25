"""Nokta bulutunu yapay zekâyla sınıflama: zemin, bitki, bina, su, köprü (RandLA-Net, IGN FRACTAL).

Komşuluklar ve seyreltme ağın dışında hesaplanır; böylece ağ sıradan bir ONNX dosyası olur. Bulut 50 m'lik,
birbirini örten karelerde işlenir ve örtüşen karelerin olasılıkları birleştirilir.
"""
import pickle
import zipfile

import numpy as np
from scipy.spatial import cKDTree

from . import cloud, deep, zoo
from .core import PaftaError

WIDE, STEP, VOXEL, MOST, NEAR, LEVELS = 50.0, 35.0, .25, 40_000, 16, 4
CODES = np.array([1, 2, 5, 6, 9, 17, 1])        # ağın sırası: diğer, zemin, bitki, bina, su, köprü, kalıcı yapı (direk, vinç)
NAMES = ["Diğer", "Zemin", "Bitki", "Bina", "Su", "Köprü", "Kalıcı yapı"]
POINTS = 60_000_000
_net = {}


# --- ağırlık dosyası -------------------------------------------------------------------------
class _Blank:
    """Dosyadaki bilinmeyen her adın yerine geçen, hiçbir şey yapmayan nesne."""

    def __init__(self, *_, **__):
        pass

    def __call__(self, *_, **__):
        return _Blank()

    def __setstate__(self, state):
        pass

    def __setitem__(self, key, value):
        pass

    def append(self, value):
        pass

    def extend(self, values):
        pass


class _Table(dict):
    def __setstate__(self, state):
        pass


KINDS = {"FloatStorage": "<f4", "DoubleStorage": "<f8", "HalfStorage": "<f2", "LongStorage": "<i8", "IntStorage": "<i4", "BoolStorage": "?"}


def _array(data, offset, size, stride, *_):
    at = np.array(offset)
    for k, s in zip(size, stride):
        at = at[..., None] + np.arange(k) * s
    return data[at]


def checkpoint(path):
    """PyTorch dosyasının sayıları. Dosyanın içindeki hiçbir ad içe aktarılmaz, hiçbir şey çalıştırılmaz."""
    with zipfile.ZipFile(path) as z:
        root = next(n for n in z.namelist() if n.endswith("data.pkl"))[:-len("data.pkl")]

        class Reader(pickle.Unpickler):
            def find_class(self, module, name):
                if module == "torch._utils":
                    return {"_rebuild_tensor_v2": _array, "_rebuild_parameter": lambda data, *_: data}.get(name, _Blank)
                if module == "torch" and name in KINDS:
                    return KINDS[name]
                return _Table if (module, name) == ("collections", "OrderedDict") else _Blank

            def persistent_load(self, pid):
                return np.frombuffer(z.read(f"{root}data/{int(pid[2])}"), pid[1])
        with z.open(root + "data.pkl") as f:
            return Reader(f).load()


# --- ağ ----------------------------------------------------------------------------------------
def net(torch, features=9, classes=7):
    nn = torch.nn

    class Shared(nn.Module):
        def __init__(self, a, b, act=True, plain=False):
            super().__init__()
            self.line, self.norm, self.act = nn.Linear(a, b, bias=not plain), None if plain else nn.BatchNorm1d(b, eps=1e-6), act

        def forward(self, x):
            x = self.line(x)
            if self.norm is not None:
                n = self.norm
                x = (x - n.running_mean) / torch.sqrt(n.running_var + n.eps) * n.weight + n.bias
            return nn.functional.leaky_relu(x, .2) if self.act else x

    class Gather(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.code, self.look, self.post = Shared(10, c // 2), Shared(c, c, False, True), Shared(c, c)

        def forward(self, x, pos, near):
            other = pos[near]
            here = pos[:, None].expand_as(other)
            gap = other - here
            info = torch.cat([here, other, gap, torch.sqrt((gap * gap).sum(-1, keepdim=True))], -1)
            f = torch.cat([x[near], self.code(info)], -1)
            return self.post((torch.softmax(self.look(f), 1) * f).sum(1))

    class Block(nn.Module):
        def __init__(self, a, b):
            super().__init__()
            self.first, self.side, self.last = Shared(a, b // 8), Shared(a, b, False), Shared(b // 2, b, False)
            self.one, self.two = Gather(b // 4), Gather(b // 2)

        def forward(self, x, pos, near):
            return nn.functional.leaky_relu(self.last(self.two(self.one(self.first(x), pos, near), pos, near)) + self.side(x), .2)

    class Cloud(nn.Module):
        def __init__(self):
            super().__init__()
            d = (32, 32, 128, 256, 512)
            self.start = nn.Linear(features, d[0])
            self.down = nn.ModuleList(Block(a, b) for a, b in zip(d, d[1:]))
            self.top = Shared(d[4], d[4])
            self.up = nn.ModuleList([Shared(512 + 256, 256), Shared(256 + 128, 128), Shared(128 + 32, 32), Shared(32 + 32, 32)])
            self.end, self.last = nn.ModuleList([Shared(32, 64), Shared(64, 32)]), nn.Linear(32, classes)

        def forward(self, x, pos, *links):
            """links: 4 düzeyin komşuları, sonra 4 düzeyin bir alt düzeydeki en yakın noktası. Alt düzey, noktaların ilk çeyreğidir."""
            near, back = links[:LEVELS], links[LEVELS:]
            x, skip = self.start(x), []
            for i, block in enumerate(self.down):
                x = block(x, pos[:near[i].shape[0]], near[i])
                if i == 0:
                    skip.append(x)
                x = x[:near[i + 1].shape[0]] if i < LEVELS - 1 else x[:back[3].max() + 1]
                if i < LEVELS - 1:
                    skip.append(x)
            x = self.top(x)
            for i, layer in enumerate(self.up):
                x = layer(torch.cat([x[back[3 - i]], skip[3 - i]], -1))
            for layer in self.end:
                x = layer(x)
            return torch.softmax(self.last(x), -1)
    return Cloud()


def convert(torch, state, work, info):
    """IGN'in ağırlıklarından model.onnx."""
    pairs = [("fc0", "start"), ("mlp_summit", "top"), ("fc_classif", "last"), ("mlp_classif.lins.0", "end.0.line"), ("mlp_classif.norms.0.module", "end.0.norm"),
             ("mlp_classif.lins.1", "end.1.line"), ("mlp_classif.norms.1.module", "end.1.norm")]
    pairs += [(f"fp{4 - i}.nn", f"up.{i}") for i in range(4)] + [(f"block{i + 1}.{a}", f"down.{i}.{b}") for i in range(4) for a, b in
              (("mlp1", "first"), ("shortcut", "side"), ("mlp2", "last"), ("lfa1.mlp_encoder", "one.code"), ("lfa1.mlp_attention", "one.look"), ("lfa1.mlp_post_attention", "one.post"),
               ("lfa2.mlp_encoder", "two.code"), ("lfa2.mlp_attention", "two.look"), ("lfa2.mlp_post_attention", "two.post"))]
    got = {}
    for k, v in state.items():
        k = k.removeprefix("model.")
        a, b = next(((a, b) for a, b in pairs if k.startswith(a + ".")), (None, None))
        if a is None:
            continue
        got[b + k[len(a):].replace(".lins.0.", ".line.").replace(".norms.0.module.", ".norm.")] = torch.from_numpy(np.array(v))
    made = net(torch).eval()
    zoo._load(made, got)
    rng = np.random.default_rng(0)
    x, pos = rng.normal(size=(6000, 9)).astype("float32"), rng.uniform(0, 1, (6000, 3)).astype("float32")
    example = [torch.from_numpy(v) for v in (x, pos, *links(pos))]
    import json
    import warnings
    import onnx
    names = ["x", "pos"] + [f"near{i}" for i in range(LEVELS)] + [f"back{i}" for i in range(LEVELS)]
    axes = {"x": {0: "n"}, "pos": {0: "n"}, "sonuc": {0: "n"}} | {f"near{i}": {0: f"n{i}"} for i in range(LEVELS)} | {f"back{i}": {0: f"n{i}"} for i in range(LEVELS)}
    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("ignore")
        torch.onnx.export(made, tuple(example), str(work / "model.onnx"), dynamo=False, opset_version=17, input_names=names, output_names=["sonuc"], dynamic_axes=axes)
    model = onnx.load(str(work / "model.onnx"))
    onnx.helper.set_model_props(model, {deep.KEY: json.dumps(info, ensure_ascii=False)})
    onnx.save(model, str(work / "model.onnx"))


# --- bulut ----------------------------------------------------------------------------------------
def links(pos):
    """Rastgele sıralı noktaların dört düzeydeki komşuları ve her düzeyden bir alt düzeye bağları."""
    near, back = [], []
    size = [len(pos) // 4**i for i in range(LEVELS + 1)]
    for i in range(LEVELS):
        here = pos[:size[i]]
        near.append(cKDTree(here).query(here, NEAR, workers=-1)[1].astype("int64"))
        back.append(cKDTree(pos[:max(size[i + 1], 1)]).query(here, workers=-1)[1].astype("int64"))
    return near + back


def _standard(v):
    s = v.std(ddof=1) + 1e-6 if len(v) > 1 else 1.0
    return np.clip((v - v.mean()) / s, -3 * s, 3 * s)       # eğitimdeki hesabın aynısı


def features(p):
    """laspy noktalarından ağın istediği 9 özellik (şiddet, dönüş, dönüş sayısı, K, Y, M, kızılötesi, ortalama, NDVI)."""
    names, n = set(p.point_format.dimension_names), len(p)
    back = np.asarray(p.return_number).astype("float32")
    out = np.zeros((n, 9), "float32")
    out[:, 0], out[:, 1], out[:, 2] = np.asarray(p.intensity), back / 7, np.asarray(p.number_of_returns) / 7
    if {"red", "green", "blue"} <= names:
        c = np.column_stack([np.asarray(p[k]) for k in ("red", "green", "blue")] + ([np.asarray(p["nir"])] if "nir" in names else [])).astype("float32")
        top = c.max(initial=0)
        c /= 255 if top <= 255 else 65280
        c = np.minimum(c, 1.0)
        c[back > 1] = 0
        out[:, 3:3 + c.shape[1]] = c
        out[:, 7] = c[:, :3].mean(1)
        if c.shape[1] == 4 and c[:, 3].any():
            out[:, 8] = (c[:, 3] - c[:, 0]) / (c[:, 3] + c[:, 0] + 1e-6)
    return out


def predict(xyz, feats, run, seed=0):
    """Tek karenin noktalarına 7 sınıfın olasılığı."""
    rng = np.random.default_rng(seed)
    key = np.floor((xyz - xyz.min(0)) / VOXEL).astype("int64")
    span = key.max(0) + 1
    _, cell, size = np.unique(key[:, 0] + span[0] * (key[:, 1] + span[1] * key[:, 2]), return_inverse=True, return_counts=True)
    pos = np.stack([np.bincount(cell, xyz[:, i]) for i in range(3)], 1) / size[:, None]
    x = np.stack([np.bincount(cell, feats[:, i]) for i in range(9)], 1) / size[:, None]
    pick = rng.permutation(len(pos))[:MOST]
    while len(pick) < NEAR * 4**(LEVELS - 1) * 1.2:         # çok seyrek karede noktalar yinelenir
        pick = np.concatenate([pick, rng.permutation(len(pos))])
    pos, x = pos[pick], x[pick].copy()
    place = pos - pos.mean(0)
    place[:, 2] = pos[:, 2] - pos[:, 2].min()
    place = (place / (WIDE / 2)).astype("float32")
    x[:, 0], x[:, 7] = _standard(np.log(x[:, 0] + 1)), _standard(x[:, 7])
    got = run(x.astype("float32"), place, links(place))
    d, k = cKDTree(pos).query(xyz, 4, workers=-1)
    w = 1 / np.maximum(d, 1e-3)**2
    return (got[k] * (w / w.sum(1, keepdims=True))[..., None]).sum(1)


def _run(x, pos, link):
    at = zoo.path("bulut")
    if _net.get("path") != at:
        _net.update(path=at, model=deep.Model(at).net)
    names = ["x", "pos"] + [f"near{i}" for i in range(LEVELS)] + [f"back{i}" for i in range(LEVELS)]
    return _net["model"].run(None, dict(zip(names, [x, pos, *link])))[0]


def classify(path, out, confidence=0.0, plants=True, report=lambda text: None):
    """Bütün dosyayı sınıflar. Gürültü sınıfları korunur; güveni düşük noktalar 1 (atanmamış) olur."""
    zoo.path("bulut")
    if not 0 <= confidence < 100:
        raise PaftaError("Güven 0 ile 100 arasında olmalı.")
    with cloud._reader(path) as f:
        total, crs = f.header.point_count, cloud.crs_of(f.header)
        if not total:
            raise PaftaError("Dosyada nokta yok.")
        if total > POINTS:
            raise PaftaError(f"Dosyada {total / 1e6:.0f} milyon nokta var; bu araç en çok {POINTS // 10**6} milyon noktayla çalışır. Önce “Nokta bulutunu kes ve süz” ile parçala.")
        if crs is not None and crs.is_geographic:
            raise PaftaError("Koordinatlar derece cinsinden. Metre kullanan bir sisteme çevrilmiş dosya gerekiyor.")
        metre = crs.axis_info[0].unit_conversion_factor if crs is not None and crs.axis_info else 1.0
        points = f.read().points
    old = np.asarray(points.classification).astype("uint8")
    use = np.flatnonzero(~np.isin(old, cloud.NOISE))
    if not len(use):
        raise PaftaError("Dosyada yalnızca gürültü noktaları var.")
    xyz = (cloud._xyz(points) * metre)[use]
    xyz -= xyz.min(0)
    feats = features(points)[use]
    del points
    # noktalar STEP boyunda gözlere ayrılır; her 50 m'lik kare, ortası bir göz olan komşu gözlerden toplanır
    side = STEP / 7
    w, h = (np.floor(xyz[:, :2].max(0) / side).astype(int) + 1)
    bin_ = np.floor(xyz[:, 0] / side).astype("int64") + w * np.floor(xyz[:, 1] / side).astype("int64")
    order = np.argsort(bin_, kind="stable")
    starts = np.searchsorted(bin_[order], np.arange(w * h + 1))
    wide = int(WIDE / side)
    chance = np.zeros((len(use), 7), "float32")
    tiles = [(i, j) for j in _places(h, wide) for i in _places(w, wide)]
    for k, (i, j) in enumerate(tiles):
        report(f"Nokta bulutu sınıflanıyor: {k + 1}/{len(tiles)} kare")
        at = np.concatenate([order[starts[i + w * r]:starts[min(i + wide, w) + w * r]] for r in range(j, min(j + wide, h))])
        if not len(at):
            continue
        middle = (np.array([i, j]) + wide / 2) * side
        edge = 1 - np.abs(xyz[at, :2] - middle).max(1) / (WIDE / 2)         # kenardaki nokta çevresini tam görmez
        chance[at] += predict(xyz[at], feats[at], _run, k) * np.maximum(edge, .02)[:, None].astype("float32")
    chance /= np.maximum(chance.sum(1, keepdims=True), 1e-9)
    best = chance.argmax(1)
    kind = CODES[best].astype("uint8")
    if plants:
        _heights(xyz, kind)
    if confidence:
        kind[chance.max(1) < confidence / 100] = 1
    new, done = old.copy(), 0
    new[use] = kind

    def change(p):
        nonlocal done
        p.classification = new[done:done + len(p)]
        done += len(p)
        return p
    report("Dosya yazılıyor")
    return cloud._copy(path, out, change)


def _places(n, wide):
    """Bütün gözleri örten kare başları; son kare kenara yaslanır."""
    last = max(n - wide, 0)
    return sorted({*range(0, last, 7), last})


def _heights(xyz, kind):
    """Bitki noktalarını zeminden yüksekliğe göre 3, 4, 5 yapar."""
    ground, plant = kind == 2, kind == 5
    if ground.sum() < 3 or not plant.any():
        return
    cell = max(1.0, float(np.sqrt(np.prod(xyz[:, :2].max(0) + 1) / 2e7)))
    c, r = (np.floor(xyz[:, :2] / cell).astype("int64")).T
    w, h = c.max() + 1, r.max() + 1
    k = c + w * r
    n = np.bincount(k[ground], minlength=w * h)
    z = np.divide(np.bincount(k[ground], xyz[ground, 2], w * h), n, out=np.full(w * h, np.nan), where=n > 0).reshape(h, w)
    above = xyz[plant, 2] - cloud.fill_gaps(z).ravel()[k[plant]]
    kind[plant] = np.select([above < .5, above < 2], [3, 4], 5)
