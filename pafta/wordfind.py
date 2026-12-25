"""Görüntüde yazıyla arama: “yüzme havuzu”, “tekne” gibi bir sözle anlatılan nesneleri bulma.

Görüntü örtüşen karelere bölünür; hava görüntüsü ve metin çiftleriyle eğitilmiş ağ (Git-RSCLIP) her karenin
sözle uyumunu ölçer. Aday karelerde, inmişse tıklayarak sınır modeli nesneleri ayırır ve her parça yeniden ölçülür.
Karelerin ölçümü bellekte kalır: aynı görüntüde ikinci söz hemen yanıtlanır.
"""
import json
import re
import unicodedata
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import shapely

from . import deep, engine, zoo
from .core import PaftaError
from .imagery import _crs
from .raster import _open

SIDE, LENGTH, VOCAB, WIDTH, DEPTH = 224, 64, 32000, 768, 12
MOST = 60_000
# söz: (İngilizcesi, yaklaşık boyu m)
WORDS = {
    "ağaç": ("tree", 9), "ahır": ("barn", 25), "alışveriş merkezi": ("shopping mall", 120), "ambulans": ("ambulance", 6), "antrepo": ("warehouse", 60), "araba": ("cars", 6),
    "araç": ("cars", 6), "arıtma tesisi": ("sewage treatment plant", 60), "atletizm pisti": ("running track", 120), "baraj": ("dam", 120), "basketbol sahası": ("basketball court", 25),
    "bataklık": ("swamp", 40), "bina": ("building", 20), "biyogaz tesisi": ("biogas plant", 40), "cami": ("mosque", 35), "çadır": ("tent", 8), "çeşme": ("fountain", 8), "çim alan": ("lawn", 25),
    "çöp": ("garbage dump", 15), "çöplük": ("landfill", 60), "çukur": ("pit", 12), "dalgakıran": ("breakwater", 50), "demiryolu": ("railway", 25), "depo": ("warehouse", 50),
    "döner kavşak": ("roundabout", 45), "ev": ("house", 13), "fabrika": ("factory", 80), "feribot": ("ferry", 60), "futbol sahası": ("soccer field", 90), "gemi": ("ship", 60),
    "golf sahası": ("golf course", 100), "gölet": ("pond", 25), "gölge": ("shadow", 10), "gölgelik": ("canopy", 8), "güneş paneli": ("solar panels", 12), "havalimanı": ("airport", 200),
    "havuz": ("swimming pool", 10), "helikopter": ("helicopter", 14), "helikopter pisti": ("helipad", 20), "heyelan": ("landslide", 50), "hurda araç": ("scrap cars", 15), "hurdalık": ("junkyard", 40),
    "inşaat": ("construction site", 40), "iskele": ("pier", 10), "iş makinesi": ("excavator", 8), "kamyon": ("truck", 11), "kanal": ("canal", 25), "karavan": ("camper trailer", 8),
    "kaya": ("rocks", 10), "kavşak": ("road intersection", 35), "kilise": ("church", 30), "konteyner": ("shipping containers", 12), "köprü": ("bridge", 40), "kum": ("sand", 15),
    "kum havuzu": ("sand bunker", 12), "kumsal": ("beach", 20), "liman": ("harbor", 100), "maden": ("open pit mine", 120), "marina": ("marina", 80), "meydan": ("plaza", 40),
    "mezarlık": ("cemetery", 50), "meyve bahçesi": ("orchard", 40), "moloz": ("rubble", 15), "nehir": ("river", 50), "okul": ("school", 60), "orman": ("forest", 25), "otobüs": ("bus", 12),
    "otogar": ("bus station", 60), "otopark": ("parking lot", 16), "otoyol": ("highway", 50), "oyun parkı": ("playground", 20), "park": ("park", 60), "petrol istasyonu": ("gas station", 30),
    "plaj": ("beach", 20), "resif": ("reef", 40), "römork": ("trailer", 8), "rüzgâr türbini": ("wind turbine", 50), "rüzgar türbini": ("wind turbine", 50), "sera": ("greenhouse", 30), "silo": ("silo", 12),
    "spor sahası": ("sports field", 60), "sokak": ("street", 20), "stadyum": ("stadium", 150), "su birikintisi": ("puddle", 8), "su deposu": ("water tank", 12), "su kulesi": ("water tower", 12),
    "tank": ("storage tank", 20), "tarla": ("farmland", 60), "taş ocağı": ("quarry", 100), "tekne": ("boat", 10), "tenis kortu": ("tennis court", 25), "tır": ("semi truck", 16), "toprak yol": ("dirt road", 15),
    "toprak yığını": ("dirt pile", 10), "traktör": ("tractor", 6), "trafo merkezi": ("electrical substation", 40), "tren": ("train", 40), "uçak": ("airplane", 35), "üzüm bağı": ("vineyard", 40), "bağ": ("vineyard", 40),
    "yakıt tankı": ("oil storage tank", 20), "yanmış alan": ("burned area", 40), "yaya geçidi": ("crosswalk", 8), "yelkenli": ("sailboat", 10), "yıkık bina": ("collapsed building", 20), "yol": ("road", 20),
    "yüksek gerilim direği": ("transmission tower", 15), "yüzme havuzu": ("swimming pool", 10), "zeytinlik": ("olive orchard", 30), "voleybol sahası": ("volleyball court", 18), "beyzbol sahası": ("baseball field", 50),
}
# her aramada karşılaştırılan sıradan görünümler: söz bunlardan daha iyi uymuyorsa kare sayılmaz
OTHERS = ["tree", "forest", "grass", "bare soil", "farmland", "road", "sidewalk", "building roof", "houses", "parking lot", "cars", "water", "river", "beach sand", "shadow", "bushes", "driveway", "rocks", "a lawn", "sea waves"]
_kept = {}


# --- ağ ----------------------------------------------------------------------------------------
def nets(torch):
    """SigLIP yapısının metin ve görüntü yarısı."""
    nn = torch.nn

    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj, self.k_proj, self.v_proj, self.out_proj = (nn.Linear(WIDTH, WIDTH) for _ in range(4))

        def forward(self, x, y=None):
            y = x if y is None else y
            q, k, v = (f(z).reshape(z.shape[0], -1, DEPTH, WIDTH // DEPTH).transpose(1, 2) for f, z in ((self.q_proj, x), (self.k_proj, y), (self.v_proj, y)))
            a = torch.softmax(q @ k.transpose(-1, -2) / (WIDTH // DEPTH)**.5, -1) @ v
            return self.out_proj(a.transpose(1, 2).reshape(x.shape[0], -1, WIDTH))

    class Mlp(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1, self.fc2 = nn.Linear(WIDTH, 4 * WIDTH), nn.Linear(4 * WIDTH, WIDTH)

        def forward(self, x):
            return self.fc2(nn.functional.gelu(self.fc1(x), approximate="tanh"))

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn, self.mlp = Attention(), Mlp()
            self.layer_norm1, self.layer_norm2 = nn.LayerNorm(WIDTH, 1e-6), nn.LayerNorm(WIDTH, 1e-6)

        def forward(self, x):
            x = x + self.self_attn(self.layer_norm1(x))
            return x + self.mlp(self.layer_norm2(x))

    def unit(x):
        return x / x.norm(dim=-1, keepdim=True)

    class Text(nn.Module):
        def __init__(self):
            super().__init__()
            self.token, self.place = nn.Embedding(VOCAB, WIDTH), nn.Embedding(LENGTH, WIDTH)
            self.layers, self.norm, self.head = nn.ModuleList(Layer() for _ in range(DEPTH)), nn.LayerNorm(WIDTH, 1e-6), nn.Linear(WIDTH, WIDTH)

        def forward(self, ids):
            x = self.token(ids) + self.place.weight
            for layer in self.layers:
                x = layer(x)
            return unit(self.head(self.norm(x)[:, -1]))

    class Image(nn.Module):
        def __init__(self):
            super().__init__()
            self.patch, self.place = nn.Conv2d(3, WIDTH, 16, 16), nn.Embedding((SIDE // 16)**2, WIDTH)
            self.layers, self.norm = nn.ModuleList(Layer() for _ in range(DEPTH)), nn.LayerNorm(WIDTH, 1e-6)
            self.probe, self.attention, self.last, self.mlp = nn.Parameter(torch.zeros(1, 1, WIDTH)), Attention(), nn.LayerNorm(WIDTH, 1e-6), Mlp()

        def forward(self, x):
            x = self.patch(x / 127.5 - 1).flatten(2).transpose(1, 2) + self.place.weight
            for layer in self.layers:
                x = layer(x)
            x = self.norm(x)
            q = self.attention(self.probe.expand(x.shape[0], 1, WIDTH), x)
            return unit((q + self.mlp(self.last(q)))[:, 0])
    return Text(), Image()


NAMES = ({"text_model.embeddings.token_embedding": "token", "text_model.embeddings.position_embedding": "place", "text_model.encoder.layers": "layers",
          "text_model.final_layer_norm": "norm", "text_model.head": "head"},
         {"vision_model.embeddings.patch_embedding": "patch", "vision_model.embeddings.position_embedding": "place", "vision_model.encoder.layers": "layers",
          "vision_model.post_layernorm": "norm", "vision_model.head.probe": "probe", "vision_model.head.attention": "attention", "vision_model.head.layernorm": "last",
          "vision_model.head.mlp": "mlp"})


def convert(torch, state, work, info):
    """İndirilen ağırlıklardan gorsel.onnx ve metin.onnx."""
    for part in ("weight", "bias"):         # birleşik q, k, v matrisi ayrılır
        whole = state.pop(f"vision_model.head.attention.in_proj_{part}")
        for name, piece in zip(("q", "k", "v"), np.split(whole, 3)):
            state[f"vision_model.head.attention.{name}_proj.{part}"] = piece
    for net, names, file, example in zip(nets(torch), NAMES, ("metin.onnx", "gorsel.onnx"),
                                                (torch.zeros(1, LENGTH, dtype=torch.int64), torch.zeros(1, 3, SIDE, SIDE))):
        got = {b + k[len(a):]: torch.from_numpy(np.ascontiguousarray(v)).float() for a, b in names.items() for k, v in state.items() if k == a or k.startswith(a + ".")}
        zoo._load(net, got)
        deep._export(torch, net.eval(), work / file, info, example, ["sonuc"], {"goruntu": {0: "n"}, "sonuc": {0: "n"}})
        _shrink(work / file, work / ("islemci.onnx" if file == "gorsel.onnx" else file))


def _shrink(source, target):
    """8 bitlik ağırlık: işlemcide yaklaşık dört kat hızlı, sonuç neredeyse aynı."""
    import logging
    from onnxruntime.quantization import QuantType, quantize_dynamic
    part = target.with_name("." + target.name)
    logging.disable(logging.WARNING)
    try:
        quantize_dynamic(str(source), str(part), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])
    finally:
        logging.disable(logging.NOTSET)
    part.replace(target)


# --- metin ----------------------------------------------------------------------------------------
def tokens(text, vocab):
    """Unigram bölme (en olası parçalar); vocab: {parça: (numara, puan)}."""
    text = "▁" + re.sub(r"\s+", "▁", re.sub(r"[^\w\s]", "", text.lower()).strip())
    best = [(0.0, 0)] + [(-1e9, 0)] * len(text)
    for j in range(1, len(text) + 1):
        for i in range(max(0, j - 24), j):
            _, score = vocab.get(text[i:j], (2, -100.0 if j - i == 1 else None))
            if score is not None and best[i][0] + score > best[j][0]:
                best[j] = best[i][0] + score, i
    out, j = [], len(text)
    while j:
        i = best[j][1]
        out.append(vocab.get(text[i:j], (2, 0))[0])
        j = i
    return (out[::-1][:LENGTH - 1] + [1] * LENGTH)[:LENGTH]


def _plain(text):
    text = text.strip().replace("İ", "i").replace("I", "ı").lower()
    return unicodedata.normalize("NFC", text)


def translate(word):
    """-> (İngilizcesi, yaklaşık boyu ya da 0)"""
    w = _plain(word)
    for form in (w, re.sub(r"(lar|ler)[ıi]?$", "", w), re.sub(r"(ları|leri)$", "ı", w), re.sub(r"(ları|leri)$", "i", w), re.sub(r"(ları|leri)$", "u", w), re.sub(r"(ları|leri)$", "ü", w),
                 re.sub(r"(ları|leri)$", "sı", w), re.sub(r"(ları|leri)$", "si", w)):
        if form in WORDS:
            return WORDS[form]
    if re.search("[çğışöü]", w):
        raise PaftaError(f"“{word.strip()}” sözlükte yok. İngilizcesini yaz (örneğin “tennis court”) ya da şunlardan birini seç: {', '.join(sorted(WORDS)[:200:9])}…")
    return word.strip().lower(), next((s for e, s in WORDS.values() if e == w), 0)


def _net(part):
    at = zoo.path("sozcuk")
    if _kept.get("path") != at:
        _kept.clear()
        _kept["path"] = at
    if part not in _kept:
        home = zoo.folder("sozcuk")
        if part == "sozluk":
            _kept[part] = {i: (n, s) for n, (i, s) in enumerate(json.loads((home / "sozluk.json").read_text("utf-8")))}
        elif part == "gorsel":
            net = deep.Model(at) if engine.wanted and engine.available() else None
            _kept[part] = net if net and net.net.fast else deep.Model(home / "islemci.onnx")       # kart yoksa hızlı 8 bitlik ağ
        else:
            _kept[part] = deep.Model(home / f"{part}.onnx")
    return _kept[part]


def text_vectors(phrases):
    _net("sozluk")
    known = _kept.setdefault("sozler", {})
    for p in phrases:
        if p not in known:
            ids = np.array([tokens("a remote sensing image of " + p, _net("sozluk"))], "int64")
            known[p] = _net("metin").net.run(None, {"goruntu": ids})[0][0]
    return np.array([known[p] for p in phrases])


# --- görüntü ----------------------------------------------------------------------------------------
def _vectors(tiles):
    x = np.stack([cv2.resize(t.astype("uint8"), (SIDE, SIDE), interpolation=cv2.INTER_CUBIC if t.shape[0] < SIDE else cv2.INTER_AREA) for t in tiles])
    return _net("gorsel").run(np.moveaxis(x, -1, 1))[0]


def _squares(layer, side, area, bands, report):
    """Örtüşen kareler: (sol, üst, vektör); ızgara, dönüşüm. Aynı seçimle ikinci kez bellekten."""
    key = (layer.raster, Path(layer.raster).stat().st_mtime_ns, round(side, 3), None if area is None else shapely.to_wkb(shapely.union_all(area.gdf.geometry.values)), tuple(bands or ()))
    _net("gorsel")
    if _kept.get("kare_anahtarı") == key:
        return _kept["kareler"]
    with _open(layer) as src:
        crs, own, metres = _crs(src), deep.cell_metres(src), deep._metres(src)
        count = src.count - (src.count > 1 and src.colorinterp[-1].name == "alpha")
        if count < 3:
            raise PaftaError("Yazıyla arama renkli (kırmızı, yeşil, mavi) görüntü ister.")
        cell = max(own, side / SIDE)
        with deep.Grid(src, cell, bands or [1, 2, 3]) as g:
            g.to_byte()
            n = max(int(round(side / cell)), 16)
            step = max(n // 2, 1)
            t = g.transform
            at = [(c, r) for r in range(0, max(g.height - n // 2, 1), step) for c in range(0, max(g.width - n // 2, 1), step)]
            if area is not None:
                shape = shapely.union_all((area.gdf.to_crs(crs) if crs is not None and area.gdf.crs is not None else area.gdf).geometry.dropna().values)
                shapely.prepare(shape)
                xy = np.array([t @ (c + n / 2, r + n / 2) for c, r in at])
                at = [p for p, ok in zip(at, shapely.contains_xy(shape, xy)) if ok]
            if not at:
                raise PaftaError("Çalışma alanı görüntünün dışında.")
            if len(at) > MOST:
                raise PaftaError(f"{len(at)} kareye bakmak gerekiyor; en çok {MOST}. Daha küçük bir çalışma alanı seç ya da nesne boyunu büyüt.")
            place, vec = [], []
            for i in range(0, len(at), 16):
                some = []
                for c, r in at[i:i + 16]:
                    data, ok = g.read(c, r, n, n)
                    if ok.mean() > .5:
                        some.append(np.moveaxis(data[:3], 0, -1))
                        place.append((c, r))
                if some:
                    vec.append(_vectors(some))
                if i % 160 == 0:
                    report(f"Görüntü inceleniyor: {i + len(some)}/{len(at)} kare")
    if not place:
        raise PaftaError("Çalışma alanında görüntü yok.")
    _kept["kareler"] = np.array(place), np.concatenate(vec), n, t, crs, metres
    _kept["kare_anahtarı"] = key
    return _kept["kareler"]


def _chance(vectors, phrase):
    """Sözle uyum (0-1): benzerlik yeterli ve sıradan görünümlerden daha iyi olmalı."""
    words = text_vectors([phrase, *OTHERS])
    far = np.r_[True, words[1:] @ words[0] < .9]       # aynı anlama gelen karşılaştırma sözü sayılmaz
    score = vectors @ words[far].T
    lead = score[:, 0] - score[:, 1:].max(1)            # en iyi sıradan görünüme üstünlük
    return np.clip((score[:, 0] - .03) / .05, 0, 1) / (1 + np.exp(-60 * lead))


def find(layer, words, size=0.0, confidence=0.0, shape="kare", area=None, bands=None, report=lambda t: None):
    """words: virgülle ayrılmış sözler. Döner: GeoDataFrame (nesne, güven, alan)."""
    asked = [w.strip() for w in str(words or "").split(",") if w.strip()]
    if not asked:
        raise PaftaError("Aranacak nesneyi yaz; örneğin “yüzme havuzu”.")
    known = [translate(w) for w in asked]
    limit = (confidence or 65) / 100
    trace = shape == "sınır" and zoo.ready("sinir")
    rows, crs = [], None
    for word, (phrase, usual) in zip(asked, known):
        long = size or usual or 20
        side = 2.2 * long
        place, vec, n, t, crs, metres = _squares(layer, side, area, bands, report)
        p = _chance(vec, phrase)
        hit = np.flatnonzero(p >= limit * (.85 if trace else 1))
        if not len(hit):
            continue
        box = np.column_stack([place[hit], place[hit] + n]).astype(float)
        some = deep._suppress(box, p[hit], .3)
        found = _trace(layer, [(box[i], p[hit][i]) for i in some], n, t, phrase, limit, long / metres, bands, report) if trace else \
            [(shapely.transform(shapely.box(*box[i]), lambda v: np.column_stack(t @ v.T)), p[hit][i]) for i in some]
        rows += [(word, round(100 * float(q), 1), g) for g, q in found]
    geo = [g for *_, g in rows]
    out = gpd.GeoDataFrame({"nesne": [r[0] for r in rows], "güven": [r[1] for r in rows]}, geometry=geo, crs=crs)
    out["alan_m2"] = np.round(out.geometry.area * metres**2, 1) if len(out) else []
    if not len(out):
        raise PaftaError(f"“{', '.join(asked)}” bulunamadı. Nesne boyunu ya da güveni değiştir; aynı şeyi başka bir sözle anlatmak da işe yarayabilir.")
    return out


def _trace(layer, squares, n, t, phrase, limit, long, bands, report):
    """Aday karelerdeki nesneleri tek tek ayırır ve ölçer; ayrılamayan güçlü aday kare olarak kalır."""
    from .outline import View
    near, got, whole = abs(t.a) * n, [], []
    groups = {}
    for b, q in squares:                # komşu kareler aynı pencerede incelenir
        x, y = t @ ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
        groups.setdefault((round(x / (1.5 * near)), round(y / (1.5 * near))), []).append((b, q))
    with _open(layer) as src, deep.Grid(src, abs(t.a) * deep._metres(src), bands or [1, 2, 3]) as crop:
        crop.to_byte()
        for k, ((i, j), some) in enumerate(groups.items(), 1):
            report(f"Nesneler ayrılıyor: {k}/{len(groups)}")
            view = View(layer, i * 1.5 * near, j * 1.5 * near, near * 2.7, bands)
            points = [t @ (b[0] + u * n, b[1] + v * n) for b, _ in some for v in (.2, .5, .8) for u in (.2, .5, .8)]
            keep = view.parts(points, long**2 * .03, long**2 * 5)
            tiles = []
            for g in keep:
                c0, r0, c1, r1 = shapely.transform(g, lambda v: np.column_stack(~t @ v.T)).bounds
                half = max(int(max(c1 - c0, r1 - r0) * .8) + 4, n // 4)
                data, _ = crop.read(int((c0 + c1) / 2) - half, int((r0 + r1) / 2) - half, 2 * half, 2 * half)
                tiles.append(np.moveaxis(data[:3], 0, -1))
            p = np.concatenate([_chance(_vectors(tiles[i:i + 16]), phrase) for i in range(0, len(tiles), 16)]) if tiles else []
            good = [(g, q) for g, q in zip(keep, p) if q >= limit]
            got += good
            for b, q in some:
                square = shapely.transform(shapely.box(*b), lambda v: np.column_stack(t @ v.T))
                if q >= limit and not any(square.intersects(g) for g, _ in good):
                    whole.append((square, q))
    out = []
    for g, q in sorted(got, key=lambda a: -a[1]):       # iç içe parçalardan en uyumlusu kalır
        if all(g.intersection(h).area < .3 * min(g.area, h.area) for h, _ in out):
            out.append((g, q))
    return out + [(g, q) for g, q in whole if not any(g.intersects(h) for h, _ in out)]
