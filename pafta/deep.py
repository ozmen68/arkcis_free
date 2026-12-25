"""Derin öğrenme: örnek alanlardan model eğitme, piksel sınıflandırma, nesne algılama ve doğruluk.

Model ONNX dosyasıdır; piksel ölçekleme ağın içindedir, sınıf adları ve eğitim bilgisi dosyada saklanır.
Nesne ağı her nesnenin merkezini, boyutunu ve her pikselin merkeze uzaklığını öğrenir; böylece hem kutu hem sınır verir."""
import json
import math
import os
from dataclasses import dataclass, field as dc_field
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from affine import Affine
from rasterio import features
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window, from_bounds
from scipy import ndimage

from . import engine, nets
from .core import PaftaError
from .imagery import COLORS, _crs, tag_classes
from .raster import _finish, _open, _profile, _target

KEY = "pafta_model"
PIXEL, OBJECT = "piksel", "nesne"
SIZES = {"Hafif (hızlı)": 12, "Normal": 20, "Güçlü (yavaş)": 32}
MAX_TILES = 1500
MAX_BYTES = 1.5e9
STRIDE = 2          # nesne ağının çıktı adımı
UNIT = 16.0         # merkez uzaklığı bu kadar piksellik birimlerle öğrenilir


# --- görüntüye erişim ------------------------------------------------------------------------------
def _metres(src):
    """Bir CRS biriminin yaklaşık metre karşılığı."""
    crs = _crs(src)
    if crs is None:
        return 1.0
    if crs.is_geographic:
        lat = src.transform.f + src.transform.e * src.height / 2
        return 111_320 * math.sqrt(max(math.cos(math.radians(lat)), .01))
    return crs.axis_info[0].unit_conversion_factor


def cell_metres(src):
    return math.sqrt(abs(src.transform.a * src.transform.e)) * _metres(src)


class Grid:
    """Görüntüyü modelin hücre boyutunda, istenen pencerelerle okur; dışarıda kalan yer boş sayılır."""

    def __init__(self, src, cell=0.0, bands=None):
        self.src, self.bands = src, list(bands or range(1, src.count + 1))
        if max(self.bands) > src.count or min(self.bands) < 1:
            raise PaftaError(f"Model {max(self.bands)}. bandı istiyor; görüntüde {src.count} bant var.")
        own = cell_metres(src)
        ratio = cell / own if cell else 1.0
        if abs(ratio - 1) < .02:
            self.ds, self.vrt, ratio = src, None, 1.0
        else:
            w, h = max(1, round(src.width / ratio)), max(1, round(src.height / ratio))
            t = src.transform @ Affine.scale(src.width / w, src.height / h)
            self.vrt = WarpedVRT(src, crs=src.crs, transform=t, width=w, height=h, resampling=Resampling.average if ratio > 1 else Resampling.bilinear)
            self.ds = self.vrt
        self.width, self.height, self.transform = self.ds.width, self.ds.height, self.ds.transform
        self.cell = own * ratio
        self.range = None

    def to_byte(self):
        """8 bit olmayan görüntüyü, 8 bit görüntüyle eğitilmiş modeller için 0-255 aralığına yayar."""
        if all(self.src.dtypes[b - 1] == "uint8" for b in self.bands):
            return self
        k = max(1, max(self.src.width, self.src.height) / 1000)
        some = self.src.read(self.bands, masked=True, out_shape=(len(self.bands), max(1, int(self.src.height / k)), max(1, int(self.src.width / k)))).astype("float32")
        good = np.isfinite(some.filled(np.nan)).all(0)
        if good.any():
            lo, hi = np.percentile(some.data[:, good], (1, 99), axis=1)
            self.range = lo.astype("float32")[:, None, None], np.maximum(hi - lo, 1e-6).astype("float32")[:, None, None]
        return self

    def read(self, x, y, w, h):
        out = np.zeros((len(self.bands), h, w), "float32")
        ok = np.zeros((h, w), bool)
        x0, y0, x1, y1 = max(0, x), max(0, y), min(self.width, x + w), min(self.height, y + h)
        if x1 > x0 and y1 > y0:
            got = self.ds.read(self.bands, window=Window(x0, y0, x1 - x0, y1 - y0), masked=True)
            data = got.filled(0).astype("float32")
            good = ~np.ma.getmaskarray(got).all(0) & np.isfinite(data).all(0)
            if self.range is not None:
                data = np.clip((data - self.range[0]) / self.range[1] * 255, 0, 255)
            cut = (slice(y0 - y, y1 - y), slice(x0 - x, x1 - x))
            out[(slice(None), *cut)] = np.where(good, data, 0)
            ok[cut] = good
        return out, ok

    def close(self):
        if self.vrt is not None:
            self.vrt.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _pixels(gdf, grid):
    """Geometrileri ızgaranın piksel koordinatına taşır."""
    i = ~grid.transform
    return shapely.transform(gdf.geometry.values, lambda c: np.column_stack([i.a * c[:, 0] + i.b * c[:, 1] + i.c, i.d * c[:, 0] + i.e * c[:, 1] + i.f]))


def _features(layer, crs, what):
    gdf = layer.subset()
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]
    if not len(gdf):
        raise PaftaError(f"{what} katmanı boş.")
    return gdf.to_crs(crs) if crs is not None and gdf.crs is not None else gdf


# --- eğitim verisi ------------------------------------------------------------------------------------
@dataclass
class Samples:
    task: str
    classes: list
    bands: list
    cell: float
    tile: int
    images: list = dc_field(default_factory=list)   # (bant, S, S); S = tile * 1,5
    marks: list = dc_field(default_factory=list)    # piksel: sınıf (0 = bilinmiyor); nesne: nesne sırası (0 = boş)
    known: list = dc_field(default_factory=list)    # etiketine güvenilen pikseller
    items: list = dc_field(default_factory=list)    # nesne: (n, 5) merkez x, merkez y, en, boy, sınıf
    val: np.ndarray = None
    size: float = 0.0                               # nesnelerin %95'inin sığdığı piksel boyu
    count: dict = None


def _fit_cell(layer, labels, point):
    """Nesneler gereğinden ayrıntılıysa hücreyi büyütür: ortanca nesne 24 piksel olunca eğitim hem hızlı hem daha başarılıdır."""
    with _open(layer) as src, Grid(src) as g:
        geoms = shapely.get_parts(_pixels(_features(labels, _crs(src), "Örnek"), g))
        b = shapely.bounds(geoms)
        wh = np.where(shapely.get_dimensions(geoms) < 2, point / g.cell, (b[:, 2:] - b[:, :2]).max(1))
        return g.cell * max(1.0, float(np.median(wh)) / 24)


def samples(layer, labels, field, task=PIXEL, area=None, rest=True, cell=0.0, bands=None, tile=256, point=0.0, seed=0, report=lambda t: None):
    """Görüntü ve etiketlerden eğitim parçaları çıkarır.

    rest: True ise (çalışma alanı içindeki) etiketsiz yer arka plandır; False ise yok sayılır.
    point: nokta etiketlerin temsil ettiği nesnenin çapı (metre)."""
    rng = np.random.default_rng(seed)
    if task == OBJECT and not cell:
        cell = _fit_cell(layer, labels, point)
    with _open(layer) as src, Grid(src, cell, bands) as g:
        crs = _crs(src)
        gdf = _features(labels, crs, "Örnek")
        gdf = gdf[gdf[field].notna()] if field else gdf
        name = gdf[field].astype(str).to_numpy() if field else np.full(len(gdf), "nesne")
        geoms = _pixels(gdf, g)
        kinds = set(shapely.get_dimensions(geoms))
        if kinds & {0, 1}:
            if not point:
                raise PaftaError("Örnekler nokta ya da çizgi. “Nokta ve çizgi örneklerin genişliği” kutusuna metre olarak nesnenin çapını yaz.")
            thin = shapely.get_dimensions(geoms) < 2
            geoms = np.where(thin, shapely.buffer(geoms, point / g.cell / 2), geoms)
        if task == OBJECT:  # her parça ayrı nesnedir
            geoms, owner = shapely.get_parts(geoms, return_index=True)
            name = name[owner]
        geoms = shapely.make_valid(geoms)
        b = shapely.bounds(geoms)
        inside = (b[:, 2] > 0) & (b[:, 3] > 0) & (b[:, 0] < g.width) & (b[:, 1] < g.height) & (shapely.area(geoms) > 0)
        geoms, name, b = geoms[inside], name[inside], b[inside]
        if not len(geoms):
            raise PaftaError("Örneklerin hiçbiri görüntünün üzerine düşmüyor.")
        classes = sorted(set(name))
        if task == PIXEL and rest:
            classes = ["Arka plan", *[c for c in classes if c != "Arka plan"]]
        if task == PIXEL and len(classes) < 2:
            raise PaftaError("Tek sınıf var. “Etiketsiz yer” için “arka plan” seç ya da ikinci bir sınıf için örnek çiz.")
        code = np.array([classes.index(n) for n in name]) + 1
        fence = None
        if area is not None:
            fence = shapely.union_all(shapely.make_valid(_pixels(_features(area, crs, "Çalışma alanı"), g)))
        out = Samples(task, classes, g.bands, g.cell, 0)
        if task == OBJECT:
            wh = np.maximum(b[:, 2:] - b[:, :2], 1)
            out.size = float(np.percentile(wh.max(1), 95))
            if np.median(wh.max(1)) < 4:
                raise PaftaError(f"Nesneler bu çözünürlükte çok küçük (ortanca {np.median(wh.max(1)):.1f} piksel). Hücre boyutunu küçült ya da daha ayrıntılı görüntü kullan.")
            if out.size > 400:
                raise PaftaError(f"Nesneler {out.size:.0f} piksel genişliğinde. Hücre boyutunu büyüt; örneğin {g.cell * out.size / 100:.2g} metre.")
            tile = max(tile, int(math.ceil(out.size * 1.6 / 32)) * 32)
        # küçük görüntüde parça küçülür
        while tile > 64 and (g.width * g.height) < 6 * tile * tile and (task == PIXEL or tile / 2 >= out.size * 1.6):
            tile //= 2
        out.tile = tile = int(math.ceil(tile / 32)) * 32
        side, pad = tile + tile // 2, tile // 4
        nx, ny = max(1, math.ceil(g.width / tile - .25)), max(1, math.ceil(g.height / tile - .25))
        gx, gy = (a.ravel() for a in np.meshgrid(np.arange(nx) * tile, np.arange(ny) * tile))
        boxes = shapely.box(gx, gy, gx + tile, gy + tile)
        tree = shapely.STRtree(geoms)
        full = np.zeros(len(boxes), bool)
        full[np.unique(tree.query(boxes, "intersects")[0])] = True
        use = full.copy()
        if rest or task == OBJECT:
            use |= shapely.intersects(boxes, fence) if fence is not None else True
        elif fence is not None:
            use &= shapely.intersects(boxes, fence)
        have, empty = np.flatnonzero(use & full), np.flatnonzero(use & ~full)
        limit = int(min(MAX_TILES, MAX_BYTES / (side * side * (4 * len(g.bands) + 6))))
        have = rng.permutation(have)[:limit]
        empty = rng.permutation(empty)[:min(limit - len(have), max(4, len(have) // 2))]
        chosen = np.concatenate([have, empty])
        amount, cells = [], []
        for n, k in enumerate(chosen, 1):
            if n % 20 == 0 or n == len(chosen):
                report(f"Eğitim parçaları okunuyor: {n}/{len(chosen)}")
            x, y = int(gx[k]) - pad, int(gy[k]) - pad
            im, ok = g.read(x, y, side, side)
            if ok[pad:-pad, pad:-pad].mean() < .05:
                continue
            near = tree.query(shapely.box(x, y, x + side, y + side), "intersects")
            shift = Affine.translation(x, y)
            if fence is not None:
                ok &= features.rasterize([(fence, 1)], ok.shape, transform=shift, fill=0, dtype="uint8") > 0 if not fence.is_empty else False
            if task == PIXEL:
                mark = np.full(ok.shape, 1 if rest else 0, "uint8")
                if len(near):
                    features.rasterize([(geoms[i], int(code[i])) for i in sorted(near)], out=mark, transform=shift)
                mark[~ok] = 0
                ok &= mark > 0
                core = mark[pad:-pad, pad:-pad]
                amount.append(np.bincount(core.ravel(), minlength=len(classes) + 1)[1:])
                out.items.append(None)
            else:
                order = near[np.argsort(-shapely.area(geoms[near]))]
                mark = np.zeros(ok.shape, "uint16")
                if len(order):
                    features.rasterize([(geoms[i], r) for r, i in enumerate(order, 1)], out=mark, transform=shift, all_touched=True)
                q = b[order]
                it = np.column_stack([(q[:, 0] + q[:, 2]) / 2 - x, (q[:, 1] + q[:, 3]) / 2 - y, np.maximum(q[:, 2] - q[:, 0], 1), np.maximum(q[:, 3] - q[:, 1], 1), code[order] - 1])
                out.items.append(it)
                mid = ((it[:, :2] >= pad) & (it[:, :2] < pad + tile)).all(1)
                amount.append(np.bincount(it[mid, 4].astype(int), minlength=len(classes)))
            out.images.append(im)
            out.marks.append(mark)
            out.known.append(ok)
            cells.append((int(gx[k]), int(gy[k])))
        if len(out.images) < 2:
            raise PaftaError("Eğitim için yeterli görüntü parçası yok. Daha geniş alanda örnek çiz ya da hücre boyutunu küçült.")
        amount = np.array(amount, float)
        out.count = dict(zip(classes, amount.sum(0).astype(int).tolist()))
        none = [c for c, v in out.count.items() if v == 0 and c != "Arka plan"]
        if none:
            raise PaftaError(f"Bu sınıfların örneği dolu görüntü alanına düşmüyor: {', '.join(none)}")
        # denetim parçaları: her sınıftan yaklaşık beşte bir
        n = len(amount)
        share, best = amount / np.maximum(amount.sum(0), 1), None
        for _ in range(300):
            pick = rng.permutation(n)[:max(1, min(200, round(n * .2)))]
            got = share[pick].sum(0)
            score = np.abs(got - .2).sum() + 2 * (got == 0).sum() + 2 * (got >= .999).sum()
            if best is None or score < best[0]:
                best = score, pick
        out.val = np.zeros(n, bool)
        out.val[best[1]] = True
        # eğitim parçalarının denetim parçalarına taşan kenarı eğitimde kullanılmaz
        taken = {cells[i] for i in np.flatnonzero(out.val)}
        for i in np.flatnonzero(~out.val):
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if (cells[i][0] + dx * tile, cells[i][1] + dy * tile) in taken:
                        ys, xs = (slice(0, pad) if d < 0 else slice(pad + tile, None) if d > 0 else slice(pad, pad + tile) for d in (dy, dx))
                        out.known[i][ys, xs] = False
        return out


# --- ağ ----------------------------------------------------------------------------------------------
def _torch():
    try:
        import torch
    except Exception as exc:
        raise PaftaError(f"Model eğitimi için PyTorch gerekir ve bu kurulumda açılamadı: {exc}") from exc
    return torch


def _net(bands, outputs, base, mean, std, task):
    torch = _torch()
    nn, F = torch.nn, torch.nn.functional

    class Block(nn.Module):
        def __init__(self, a, b):
            super().__init__()
            self.one = nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True),
                                     nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b))
            self.skip = nn.Identity() if a == b else nn.Conv2d(a, b, 1, bias=False)

        def forward(self, x):
            return F.relu(self.one(x) + self.skip(x))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            c = [base, base * 2, base * 4, base * 6, base * 8]
            self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32)[None, :, None, None])
            self.register_buffer("std", torch.tensor(std, dtype=torch.float32)[None, :, None, None])
            self.down = nn.ModuleList([Block(bands, c[0]), *[Block(a, b) for a, b in zip(c, c[1:])]])
            stop = 1 if task == OBJECT else 0
            self.up = nn.ModuleList([Block(c[i + 1] + c[i], c[i]) for i in range(3, 0, -1)])
            if task == PIXEL:   # tam çözünürlükte tek hafif adım: işlemcide süreyi üçte bire indirir
                self.last = nn.Conv2d(c[1], c[0], 1, bias=False)
            self.head = nn.Sequential(nn.Conv2d(c[stop], c[stop], 3, padding=1), nn.ReLU(True), nn.Conv2d(c[stop], outputs, 1))
            if task == OBJECT:  # başta hiçbir yer nesne değildir
                nn.init.constant_(self.head[-1].bias[:outputs - 5], -3.5)

        def forward(self, x, raw=False):
            x, keep = (x - self.mean) / self.std, []
            for i, d in enumerate(self.down):
                x = d(F.max_pool2d(x, 2) if i else x)
                keep.append(x)
            for i, u in enumerate(self.up):
                x = u(torch.cat([F.interpolate(x, scale_factor=2.0, mode="nearest"), keep[3 - i]], 1))
            if task == PIXEL:
                x = F.relu(F.interpolate(self.last(x), scale_factor=2.0, mode="nearest") + keep[0])
            x = self.head(x)
            if raw:
                return x
            if task == PIXEL:
                return torch.softmax(x, 1)
            return torch.cat([torch.sigmoid(x[:, :-4]), x[:, -4:]], 1)   # sınıf merkezleri, gövde; en, boy, dx, dy
    return Net()


def _crop(s, i, rng, train):
    """Bir parçadan (rastgele çevrilmiş) tile x tile örnek: görüntü, işaret, bilinen, nesneler."""
    t, pad = s.tile, s.tile // 4
    x, y = (rng.integers(0, 2 * pad + 1, 2) if train else (pad, pad))
    cut = (slice(y, y + t), slice(x, x + t))
    im, mark, ok = s.images[i][(slice(None), *cut)], s.marks[i][cut], s.known[i][cut]
    it = None
    if s.items[i] is not None:
        it = s.items[i].copy()
        it[:, :2] -= [x, y]
    if train:
        if rng.random() < .5:
            im, mark, ok = im[:, :, ::-1], mark[:, ::-1], ok[:, ::-1]
            if it is not None:
                it[:, 0] = t - it[:, 0]
        if rng.random() < .5:
            im, mark, ok = im[:, ::-1], mark[::-1], ok[::-1]
            if it is not None:
                it[:, 1] = t - it[:, 1]
        if rng.random() < .5:
            im, mark, ok = im.transpose(0, 2, 1), mark.T, ok.T
            if it is not None:
                it = it[:, [1, 0, 3, 2, 4]]
    return im, mark, ok, it


def _targets(s, mark, ok, it):
    """Nesne ağının hedefleri: merkez tepeleri, gövde, boyut ve merkeze uzaklık."""
    n = s.tile // STRIDE
    heat, reg = np.zeros((len(s.classes), n, n), "float32"), np.zeros((4, n, n), "float32")
    small, known = mark[STRIDE // 2::STRIDE, STRIDE // 2::STRIDE], ok[::STRIDE, ::STRIDE]
    body = small > 0
    yy, xx = np.mgrid[:n, :n]
    px, py = (xx + .5) * STRIDE, (yy + .5) * STRIDE
    near = np.zeros((n, n), "float32")
    if len(it):
        row = it[np.maximum(small.astype(int) - 1, 0)]
        reg[2], reg[3] = np.where(body, (row[..., 0] - px) / UNIT, 0), np.where(body, (row[..., 1] - py) / UNIT, 0)
        reg[0], reg[1] = np.where(body, np.log(row[..., 2] / UNIT), 0), np.where(body, np.log(row[..., 3] / UNIT), 0)
        for cx, cy, w, h, c in it:
            if not (0 <= cx < s.tile and 0 <= cy < s.tile):
                continue
            sx, sy = max(w / STRIDE * .14, .7), max(h / STRIDE * .14, .7)
            ix, iy = min(int(cx / STRIDE), n - 1), min(int(cy / STRIDE), n - 1)
            rx, ry = int(3 * sx) + 1, int(3 * sy) + 1
            ys, xs = slice(max(0, iy - ry), iy + ry + 1), slice(max(0, ix - rx), ix + rx + 1)
            g = np.exp(-((xx[ys, xs] - ix)**2 / (2 * sx * sx) + (yy[ys, xs] - iy)**2 / (2 * sy * sy))).astype("float32")
            np.maximum(heat[int(c), ys, xs], g, out=heat[int(c), ys, xs])
            np.maximum(near[ys, xs], g, out=near[ys, xs])
    return heat, reg, body.astype("float32"), np.where(body, .3 + near, 0).astype("float32"), known.astype("float32")


def _loss(torch, s, out, batch, weight):
    F = torch.nn.functional
    if s.task == PIXEL:
        mark, ok = batch
        want = torch.where(ok > 0, mark.long() - 1, torch.full_like(mark, -1).long())
        ce = F.cross_entropy(out, want, weight=weight, ignore_index=-1, label_smoothing=.03)
        if not torch.isfinite(ce):
            return out.sum() * 0
        p, m = torch.softmax(out, 1), (want >= 0)
        one = F.one_hot(want.clamp(min=0), out.shape[1]).permute(0, 3, 1, 2).float() * m[:, None]
        p = p * m[:, None]
        seen = one.sum((0, 2, 3)) > 0
        dice = 1 - (2 * (p * one).sum((0, 2, 3)) + 1) / (p.sum((0, 2, 3)) + one.sum((0, 2, 3)) + 1)
        return ce + dice[seen].mean()
    heat, reg, body, wreg, ok = batch
    c = heat.shape[1]
    lg, ok1 = out[:, :c], ok[:, None]
    p = torch.sigmoid(lg)
    hit = heat > .99
    pos = -(F.logsigmoid(lg) * (1 - p)**2 * hit * ok1).sum()
    neg = -(F.logsigmoid(-lg) * p**2 * (1 - heat)**4 * ~hit * ok1).sum()
    n = (hit * ok1).sum().clamp(min=1)
    lb = out[:, c]
    bce = (F.binary_cross_entropy_with_logits(lb, body, reduction="none") * ok).sum() / ok.sum().clamp(min=1)
    pb = torch.sigmoid(lb) * ok
    dice = 1 - (2 * (pb * body).sum() + 1) / (pb.sum() + (body * ok).sum() + 1)
    w = (wreg * ok)[:, None]
    l1 = (F.smooth_l1_loss(out[:, c + 1:], reg, reduction="none", beta=.1) * w).sum() / w.sum().clamp(min=1)
    return (pos + neg) / n + bce + dice + 2 * l1


def train(layer, labels, field, path, task=PIXEL, area=None, rest=True, cell=0.0, bands=None, size="Normal", epochs=40, tile=256, point=0.0,
          start=None, seed=0, report=lambda text: None, stop=lambda: False):
    """Modeli eğitir ve `path` (.onnx) dosyasına yazar. -> (bilgi sözlüğü, tur tablosu). `stop()` doğru olunca o ana kadarki en iyi model saklanır."""
    path = Path(path)
    if path.suffix.lower() != ".onnx":
        path = path.with_name(path.name + ".onnx")
    if not path.parent.is_dir():
        raise PaftaError(f"Klasör yok: {path.parent}")
    epochs = int(epochs)
    if not 1 <= epochs <= 1000:
        raise PaftaError("Tur sayısı 1 ile 1000 arasında olmalı.")
    torch = _torch()
    before = None
    if start:
        side = _weights(start)
        if not side.is_file():
            raise PaftaError(f"Başlangıç modelinin eğitim dosyası bulunamadı: {side.name}. Bu dosya modelle aynı klasörde durmalı.")
        before = torch.load(side, map_location="cpu", weights_only=True)
        old = before["bilgi"]
        if old.get("arch") == "retinanet":
            if task != OBJECT:
                raise PaftaError("Bu başlangıç modeli nesne bulur. “Ne öğrenecek?” için nesneleri bulmayı seç.")
            from . import tune
            return tune.train(before, layer, labels, field, path, area, cell, bands, epochs, point, seed, report, stop)
        if old["task"] != task and not old.get("arch"):
            raise PaftaError("Başlangıç modeli başka bir iş için eğitilmiş (piksel / nesne).")
        bands, cell = bands or old["bands"], cell or (old["cell"] if old["task"] == task else 0.0)
    arch = before["bilgi"].get("arch") if before else None
    s = samples(layer, labels, field, task, area, rest, cell, bands, tile, point, seed, report)
    if arch:
        with _open(layer) as src, Grid(src, s.cell, s.bands) as g:
            span = g.to_byte().range
        if span is not None:
            for im in s.images:
                im[:] = np.clip((im - span[0]) / span[1] * 255, 0, 255)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() or 1))
    learn, check = np.flatnonzero(~s.val), np.flatnonzero(s.val)
    if before is not None:
        mean, std, base = before["mean"], before["std"], before["bilgi"].get("base", 0)
        if len(before["bilgi"]["bands"]) != len(s.bands) or not arch and before["bilgi"]["bands"] != s.bands:
            raise PaftaError(f"Başlangıç modeli {before['bilgi']['bands']} bantlarıyla eğitilmiş; aynı bantları seç.")
    else:
        some = np.concatenate([s.images[i][:, s.known[i]][:, ::max(1, s.known[i].sum() // 4000)] for i in learn], 1) if any(s.known[i].any() for i in learn) else None
        if some is None or some.shape[1] < 10:
            raise PaftaError("Eğitim için yeterli dolu piksel yok.")
        mean, std, base = some.mean(1).tolist(), np.maximum(some.std(1), 1e-6).tolist(), SIZES[size]
    outputs = len(s.classes) + (5 if task == OBJECT else 0)
    net = nets.unet34(outputs, mean, std, task == OBJECT) if arch else _net(len(s.bands), outputs, base, mean, std, task)
    net = net.to(device, memory_format=torch.channels_last)
    if before is not None:
        own, got = net.state_dict(), before["net"]
        if before["bilgi"]["classes"] != s.classes or before["bilgi"]["task"] != task:   # sınıflar değiştiyse son katman yeniden öğrenilir
            got = {k: v for k, v in got.items() if k in own and own[k].shape == v.shape and not k.startswith(("head.2", "segmentation_head"))}
        net.load_state_dict(got, strict=False)
    import copy
    calm = copy.deepcopy(net).eval()    # ağırlıkların kayan ortalaması: denetlenen ve saklanan ağ budur
    seen = 0
    batch = 8
    steps = int(np.clip(math.ceil(2 * len(learn) / batch), 12 if task == PIXEL else 24, 200))
    groups, top = [{"params": list(net.parameters())}], 3e-3 if before is None else 1e-3
    if arch:    # hazır omurga yavaş, yeni katmanlar hızlı öğrenir
        groups, top = [{"params": list(m.parameters())} for m in (net.encoder, net.decoder, net.segmentation_head)], [3e-4, 1e-3, 3e-3]
    opt = torch.optim.AdamW(groups, lr=2e-3, weight_decay=1e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, top, total_steps=steps * epochs, pct_start=.2)
    weight = None
    if task == PIXEL:
        n = np.array([s.count[c] for c in s.classes], float)
        w = 1 / np.sqrt(np.maximum(n / n.sum(), 1e-4))
        weight = torch.tensor(w / w.mean(), dtype=torch.float32, device=device)
        rich = np.array([sum((s.marks[i] == k + 1).any() / max(1, sum((s.marks[j] == k + 1).any() for j in learn)) for k in range(len(s.classes))) for i in learn], float)
    else:
        rich = np.array([1.0 + 2 * min(len(s.items[i]), 3) for i in learn])
    rich = (rich + rich.mean() * .2 + 1e-9)
    rich /= rich.sum()
    history, best, since = [], None, 0
    spread = np.asarray(std, "float32")[:, None, None]
    for epoch in range(1, epochs + 1):
        net.train()
        total = 0.0
        for k in range(steps):
            if stop():
                break
            rows, marks = [], []
            for i in rng.choice(learn, batch, p=rich):
                im, mark, ok, it = _crop(s, i, rng, True)
                im = im * float(rng.uniform(.8, 1.2)) + spread * rng.normal(0, .15, (len(im), 1, 1)).astype("float32")
                rows.append(im)
                marks.append((mark.astype("int64"), ok.astype("int64")) if task == PIXEL else _targets(s, mark, ok, it))
            x = torch.from_numpy(np.ascontiguousarray(np.stack(rows))).to(device, memory_format=torch.channels_last)
            want = [torch.from_numpy(np.ascontiguousarray(np.stack(m))).to(device) for m in zip(*marks)]
            loss = _loss(torch, s, net(x, raw=True), want, weight)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            plan.step()
            seen += 1
            with torch.no_grad():
                keep = min(.995, (1 + seen) / (12 + seen))
                for a, b in zip(calm.state_dict().values(), net.state_dict().values()):
                    if a.dtype.is_floating_point:
                        a.mul_(keep).add_(b, alpha=1 - keep)
                    else:
                        a.copy_(b)
            total += float(loss.detach())
        if stop() and (best is not None or epoch == 1 and k == 0):
            break
        with torch.no_grad():
            made = [calm(torch.from_numpy(np.ascontiguousarray(_crop(s, i, rng, False)[0][None])).to(device))[0].cpu().numpy() for i in check]
        score, table = _score(s, check, made)
        history.append({"tur": epoch, "kayıp": total / (k + 1), "başarı": 100 * score})
        report(f"Tur {epoch}/{epochs}: başarı %{100 * score:.0f}".replace(".", ",") + (f" (en iyi %{100 * max(score, best[0] if best else 0):.0f})"))
        since = 0 if best is None or score > best[0] + 1e-4 else since + 1
        if best is None or score >= best[0]:    # eşit başarıda daha uzun eğitilmiş olan
            best = score, table, {k_: v.detach().cpu().clone() for k_, v in calm.state_dict().items()}, epoch
        if stop() or since >= max(12, epochs // 3):
            break
    if best is None:
        raise PaftaError("Eğitim durduruldu.")
    net.load_state_dict(best[2])
    info = {"task": task, "classes": s.classes, "bands": s.bands, "cell": s.cell, "tile": s.tile, "size": s.size, "base": base, "epochs": best[3],
            "score": best[0], "threshold": best[1].attrs.get("eşik", .3), "metrics": best[1].to_dict("records"), "count": s.count, "photos": len(s.images)}
    if arch:
        info.update(arch=arch, byte=True, source=before["bilgi"].get("source", ""))
    info = json.loads(json.dumps(info, default=float))     # numpy sayıları dosyaya girmesin
    report("Model kaydediliyor")
    _save(torch, net.cpu().eval(), path, info, mean, std)
    return info, pd.DataFrame(history)


def _weights(path):
    return Path(path).with_suffix(".egitim")


def _export(torch, net, path, info, example, outputs, axes):
    """Ağı, bilgisi içinde saklanan ONNX dosyasına yazar."""
    import warnings
    import onnx
    part = path.with_name(f".{path.stem}.{os.getpid()}.onnx")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.onnx.export(net, (example,), str(part), dynamo=False, opset_version=17, input_names=["goruntu"], output_names=outputs, dynamic_axes=axes)
        model = onnx.load_from_string(part.read_bytes())
        onnx.helper.set_model_props(model, {KEY: json.dumps(info, ensure_ascii=False)})
        part.write_bytes(model.SerializeToString())
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)


def _save(torch, net, path, info, mean, std):
    try:
        _export(torch, net, path, info, torch.zeros(1, len(info["bands"]), 64, 64), ["sonuc"],
                {"goruntu": {0: "n", 2: "h", 3: "w"}, "sonuc": {0: "n", 2: "h", 3: "w"}})
        torch.save({"net": net.state_dict(), "bilgi": info, "mean": mean, "std": std}, _weights(path))
    except OSError as exc:
        raise PaftaError(f"Model yazılamadı: {path}\n{exc}") from exc


# --- ağ çıktısından nesneye ------------------------------------------------------------------------------
def _decode(out, classes, threshold, outline=False):
    """(sınıf + 5, h, w) çıktıdan nesneler: kutu (piksel), güven, sınıf ve istenirse sınır."""
    heat, body, reg = out[:classes], out[classes], out[classes + 1:]
    top, kind = heat.max(0), heat.argmax(0)
    peak = (top >= threshold) & (top == ndimage.maximum_filter(top, 3))
    r, c = np.nonzero(peak)
    keep = np.argsort(-top[r, c], kind="stable")[:2000]
    r, c = r[keep], c[keep]
    x, y = (c + .5) * STRIDE + reg[2, r, c] * UNIT * (body[r, c] > .3), (r + .5) * STRIDE + reg[3, r, c] * UNIT * (body[r, c] > .3)
    w, h = (np.exp(np.clip(reg[i, r, c], -5, 5)) * UNIT for i in (0, 1))
    boxes = np.column_stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2])
    score, kind = top[r, c], kind[r, c]
    keep = _suppress(boxes, score, .45)
    boxes, score, kind = boxes[keep], score[keep], kind[keep]
    shapes = None
    if outline:
        shapes = _outlines(body, reg, boxes)
    return boxes, score, kind, shapes


def _outlines(body, reg, boxes):
    """Her gövde pikselini gösterdiği merkeze en yakın nesneye verir ve nesnelerin sınırını çıkarır."""
    from scipy.spatial import cKDTree
    out = [None] * len(boxes)
    r, c = np.nonzero(body > .5)
    if not len(boxes) or not len(r):
        return out
    to = np.column_stack([(c + .5) * STRIDE + reg[2, r, c] * UNIT, (r + .5) * STRIDE + reg[3, r, c] * UNIT])
    mid = (boxes[:, :2] + boxes[:, 2:]) / 2
    d, who = cKDTree(mid).query(to)
    side = (boxes[who, 2:] - boxes[who, :2]).max(1)
    good = d < np.maximum(side * .35, 3)
    lab = np.zeros(body.shape, "int32")
    lab[r[good], c[good]] = who[good] + 1
    for geom, code in features.shapes(lab, lab > 0, 4, Affine.scale(STRIDE)):
        g = shapely.geometry.shape(geom)
        k = int(code) - 1
        if out[k] is None or g.area > out[k].area:
            out[k] = g
    return out


def _iou(a, b):
    """(n, 4) ve (m, 4) kutuların örtüşme oranı."""
    lo, hi = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(hi - lo, 0, None), 2)
    area = [np.prod(q[:, 2:] - q[:, :2], 1) for q in (a, b)]
    return inter / np.maximum(area[0][:, None] + area[1][None] - inter, 1e-9)


def _suppress(boxes, score, limit):
    """Aynı nesneyi gösteren kutulardan en güvenlisini bırakır; güven sırasıyla indeks döndürür."""
    order = np.argsort(-score, kind="stable")
    if len(order) < 2:
        return order
    tree = shapely.STRtree(shapely.box(*boxes.T))
    a, b = tree.query(shapely.box(*boxes.T), "intersects")
    on = a != b
    a, b = a[on], b[on]
    lo, hi = np.maximum(boxes[a, :2], boxes[b, :2]), np.minimum(boxes[a, 2:], boxes[b, 2:])
    inter = np.prod(np.clip(hi - lo, 0, None), 1)
    size = np.prod(boxes[:, 2:] - boxes[:, :2], 1)
    clash = inter > limit * np.maximum(size[a] + size[b] - inter, 1e-9)
    clash |= inter > .8 * np.minimum(size[a], size[b])  # iç içe kutular
    near = {}
    for i, j in zip(a[clash], b[clash]):
        near.setdefault(i, []).append(j)
    dead, keep = np.zeros(len(boxes), bool), []
    for i in order:
        if not dead[i]:
            keep.append(i)
            dead[near.get(i, [])] = True
    return np.array(keep, int)


def _precision(found, truth, classes, limit=.5):
    """found: parça başına (kutu, güven, sınıf); truth: parça başına (kutu, sınıf, sayılır mı). -> sınıf tablosu, en iyi eşik"""
    rows, marks = [], []
    for c in range(classes):
        hits, scores, n = [], [], 0
        for (fb, fs, fk), (tb, tk, ok) in zip(found, truth):
            f, t = fk == c, tk == c
            n += int((t & ok).sum())
            m = _iou(fb[f], tb[t]) if f.any() and t.any() else np.zeros((f.sum(), t.sum()))
            taken = np.zeros(t.sum(), bool)
            for i in np.argsort(-fs[f], kind="stable"):
                free = np.where(taken, 0, m[i]) if t.any() else np.zeros(0)
                j = int(free.argmax()) if len(free) else -1
                good = j >= 0 and free[j] >= limit
                if good:
                    taken[j] = True
                    if not ok[t][j]:
                        continue
                hits.append(good)
                scores.append(fs[f][i])
        hits, scores = np.array(hits, bool), np.array(scores, float)
        order = np.argsort(-scores, kind="stable")
        tp = np.cumsum(hits[order])
        rec, pre = tp / max(n, 1), tp / np.maximum(np.arange(1, len(tp) + 1), 1)
        env = np.maximum.accumulate(pre[::-1])[::-1] if len(pre) else pre
        ap = float(np.sum(np.diff(np.r_[0, rec]) * env)) if n else np.nan
        rows.append((n, ap))
        marks.append((hits, scores, n))
    return rows, marks


def _at(marks, threshold):
    out = []
    for hits, scores, n in marks:
        on = scores >= threshold
        tp, fp = int(hits[on].sum()), int((~hits[on]).sum())
        out.append((tp, fp, n - tp))
    return out


def _score(s, check, made):
    """Denetim parçalarındaki başarı (0-1) ve sınıf tablosu."""
    pad, rows = s.tile // 4, []
    if s.task == PIXEL:
        n = len(s.classes)
        m = np.zeros((n, n))
        for i, out in zip(check, made):
            cut = slice(pad, pad + s.tile)
            real, ok = s.marks[i][cut, cut].astype(int), s.known[i][cut, cut]
            said = out.argmax(0) + 1
            m += np.bincount((real[ok] - 1) * n + said[ok] - 1, minlength=n * n).reshape(n, n)
        for k, c in enumerate(s.classes):
            tp, real, said = m[k, k], m[k].sum(), m[:, k].sum()
            rows.append({"sınıf": c, "kesinlik": 100 * tp / said if said else np.nan, "duyarlılık": 100 * tp / real if real else np.nan,
                         "F1": 100 * 2 * tp / (real + said) if real + said else np.nan, "örtüşme_IoU": 100 * tp / (real + said - tp) if real + said else np.nan})
        t = pd.DataFrame(rows)
        t.attrs["eşik"] = .5
        return float(np.nan_to_num(t["F1"].mean()) / 100), t
    found, truth = [], []
    for i, out in zip(check, made):
        b, sc, kd, _ = _decode(out, len(s.classes), .1)
        it = s.items[i].copy()
        it[:, :2] -= pad
        inside = ((it[:, :2] >= 0) & (it[:, :2] < s.tile)).all(1)
        it = it[inside]
        cy, cx = (np.clip((it[:, k] + pad).astype(int), 0, s.known[i].shape[0] - 1) for k in (1, 0))
        mid = (b[:, :2] + b[:, 2:]) / 2
        on = ((mid >= 0) & (mid < s.tile)).all(1)
        at = np.clip(mid + pad, 0, s.known[i].shape[0] - 1).astype(int)
        on &= s.known[i][at[:, 1], at[:, 0]]
        found.append((b[on], sc[on], kd[on]))
        truth.append((np.column_stack([it[:, 0] - it[:, 2] / 2, it[:, 1] - it[:, 3] / 2, it[:, 0] + it[:, 2] / 2, it[:, 1] + it[:, 3] / 2]), it[:, 4].astype(int), s.known[i][cy, cx]))
    ap, marks = _precision(found, truth, len(s.classes))

    def f1(t):
        tp, fp, fn = np.sum(_at(marks, t), 0)
        return 2 * tp / max(2 * tp + fp + fn, 1)
    best = max(np.arange(.15, .86, .05), key=lambda t: (round(f1(t), 3), -abs(t - .4)))
    for c, (n, a), (tp, fp, fn) in zip(s.classes, ap, _at(marks, best)):
        rows.append({"sınıf": c, "kesinlik": 100 * tp / (tp + fp) if tp + fp else np.nan, "duyarlılık": 100 * tp / n if n else np.nan,
                     "F1": 100 * 2 * tp / (2 * tp + fp + fn) if n else np.nan, "ortalama_kesinlik_AP50": 100 * a})
    t = pd.DataFrame(rows)
    t.attrs["eşik"] = round(float(best), 2)
    return float(np.nan_to_num(np.nanmean([a for _, a in ap]) if any(n for n, _ in ap) else 0)), t


# --- modeli çalıştırma ---------------------------------------------------------------------------------
class Model:
    """ONNX modeli; Pafta'nın eğittikleri kendi bilgisini taşır, YOLO türü modeller çıktısından tanınır."""

    def __init__(self, path):
        path = Path(str(path).strip().strip('"'))
        if not path.is_file():
            raise PaftaError(f"Model dosyası yok: {path}")
        try:
            self.net = engine.Net(path.read_bytes())
        except Exception as exc:
            raise PaftaError(f"Model açılamadı: {exc}") from exc
        meta = self.net.get_modelmeta().custom_metadata_map
        self.info = json.loads(meta[KEY]) if KEY in meta else None
        self.entry = self.net.get_inputs()[0]
        self.names = []
        if self.info:
            self.names = self.info["classes"]
        elif "names" in meta:
            import ast
            try:
                got = ast.literal_eval(meta["names"])
                self.names = [str(got[k]) for k in sorted(got)] if isinstance(got, dict) else [str(n) for n in got]
            except (ValueError, SyntaxError):
                pass

    def run(self, x):
        kind = {"tensor(float)": "float32", "tensor(float16)": "float16", "tensor(uint8)": "uint8"}.get(self.entry.type)
        if kind is None:
            raise PaftaError(f"Modelin girdi türü desteklenmiyor: {self.entry.type}")
        try:
            return self.net.run(None, {self.entry.name: np.ascontiguousarray(x).astype(kind)})
        except Exception as exc:
            raise PaftaError(f"Model bu görüntüyle çalışmadı: {exc}") from exc


def _need(model, task):
    if model.info and model.info["task"] != task:
        other = "Piksel sınıflandır" if model.info["task"] == PIXEL else "Nesne algıla"
        raise PaftaError(f"Bu model başka bir iş için eğitilmiş. “{other} (derin öğrenme)” aracını kullan.")


def _tiles(g, tile, pad):
    step = tile - 2 * pad
    for r in range(0, g.height, step):
        for c in range(0, g.width, step):
            yield c, r, min(step, g.width - c), min(step, g.height - r)


def _grid(src, info, cell, bands):
    if bands and info and len(bands) != len(info["bands"]):
        raise PaftaError(f"Bu model {len(info['bands'])} bant istiyor; {len(bands)} bant yazıldı.")
    return Grid(src, cell, bands or (info or {}).get("bands"))


def pixels(layer, path, model_path, confidence=0.0, tile=512, bands=None, report=lambda t: None):
    """Pafta'da eğitilen ya da kütüphaneden indirilen modelle her pikseli sınıflandırır. Güveni `confidence` (%) altında kalan piksel boş bırakılır."""
    path, model = _target(path, layer), Model(model_path)
    _need(model, PIXEL)
    if not model.info:
        raise PaftaError("Bu model Pafta'da eğitilmemiş. “Derin öğrenme (ONNX)” aracını kullan.")
    info, step = model.info, tile // 2 if model.info.get("arch") else tile * 3 // 4
    colors = info.get("colors") or ["#d9d9d9" if n == "Arka plan" else COLORS[i % len(COLORS)] for i, n in enumerate(info["classes"])]
    ramp = np.minimum(np.arange(tile) + .5, tile - np.arange(tile) - .5) / (tile - step)
    ramp = np.clip(ramp, 0, 1)**2 + 1e-4
    weight = np.outer(ramp, ramp).astype("float32")      # parçanın ortası kenarından güvenilirdir; örtüşen yerler ağırlıkla ortalanır
    n, side = len(info["classes"]), 8 * tile
    with _open(layer) as src, _grid(src, info, info["cell"], bands) as g:
        if info.get("byte"):
            g.to_byte()
        lead = tile - step
        rows, blocks = list(range(-lead, g.height, step)), list(range(0, g.width, side))
        with rasterio.open(path, "w", **_profile(g.width, g.height, g.transform, _crs(src), "int32", 0)) as dst:
            for done, x0 in enumerate(blocks):              # çok geniş görüntü sütun öbekleriyle işlenir
                wide = min(side, g.width - x0)
                total, full = np.zeros((n, tile, wide), "float32"), np.zeros((tile, wide), bool)
                for k, r in enumerate(rows, 1):
                    for c in range(x0 - lead, x0 + wide, step):
                        x, ok = g.read(c, r, tile, tile)
                        a, b = max(c, x0), min(c + tile, x0 + wide)
                        here, there = slice(a - x0, b - x0), slice(a - c, b - c)
                        if ok[:, there].any():
                            if info.get("arch") and not ok.all():       # siyah boşluk su sanılmasın
                                x[:, ~ok] = x[:, ok].mean(1)[:, None]
                            total[:, :, here] += (model.run(x[None])[0][0] * weight)[:, :, there]
                            full[:, here] |= ok[:, there]
                    top = max(r, 0)                         # bu satırlara artık başka parça katkı vermez
                    end = min(r + step, g.height)
                    if end > top:
                        p, ok = total[:, top - r:end - r], full[top - r:end - r]
                        best = p.max(0) / np.maximum(p.sum(0), 1e-9)
                        dst.write(np.where(ok & (best * 100 >= confidence), p.argmax(0) + 1, 0).astype("int32"), 1, window=Window(x0, top, wide, end - top))
                    total = np.concatenate([total[:, step:], np.zeros((n, step, wide), "float32")], 1)
                    full = np.concatenate([full[step:], np.zeros((step, wide), bool)])
                    report(f"Sınıflandırılıyor: %{100 * (done + k / len(rows)) / len(blocks):.0f}")
            tag_classes(dst, [[i, n, colors[i - 1]] for i, n in enumerate(info["classes"], 1)])
    return _finish(path)


SHAPES = ("sınır", "kutu", "döndürülmüş kutu")


def _foreign(outs, size):
    """YOLO ve benzeri modellerin çıktısı -> kutu, güven, sınıf."""
    if len(outs) >= 3 and any(o.ndim >= 2 and o.shape[-1] == 4 for o in outs):    # kutu, sınıf, güven ayrı ayrı
        box = next(o for o in outs if o.ndim >= 2 and o.shape[-1] == 4).reshape(-1, 4).astype(float)
        flat = [o.ravel() for o in outs if o.size == len(box)]
        if len(flat) >= 2:
            whole = [bool(np.issubdtype(o.dtype, np.integer) or (o.size and (o == np.round(o)).all() and o.max() > 1)) for o in flat]
            kind = flat[whole.index(True)] if any(whole) else flat[0]
            score = next(o for o in flat if o is not kind)
            return box * (size if box.size and box.max() <= 1.5 else 1), score.astype(float), kind.astype(int)
    o = outs[0]
    if o.ndim == 3 and o.shape[0] == 1:
        o = o[0].astype(float)
        if o.shape[1] == 6 and o.shape[0] <= 1000:                         # uçtan uca: x0, y0, x1, y1, güven, sınıf
            return o[:, :4], o[:, 4], o[:, 5].astype(int)
        old = o.shape[0] > o.shape[1]
        if not old:                                                        # (4 + sınıf, n)
            o = o.T
        cls = o[:, 5:] * o[:, 4:5] if old else o[:, 4:]
        if cls.shape[1]:
            mid, half = o[:, :2], o[:, 2:4] / 2
            box = np.hstack([mid - half, mid + half])
            return box * (size if len(box) and o[:, :4].max() <= 1.5 else 1), cls.max(1), cls.argmax(1)
    raise PaftaError(f"Modelin çıktısı tanınmadı: {', '.join(str(o.shape) for o in outs)}. Pafta'nın eğittiği modeller ve YOLO (v5, v8 ve sonrası) desteklenir.")


def detect(layer, model_path, confidence=0.0, shape="sınır", names="", cell=0.0, scale=1 / 255, area=None, bands=None, report=lambda t: None):
    """Nesneleri bulur: sınıfı, güveni (%) ve boyutuyla alan katmanı. confidence 0 ise eğitimde bulunan en iyi eşik kullanılır."""
    model = Model(model_path)
    _need(model, OBJECT)
    info = model.info
    names = [n.strip() for n in names.split(",") if n.strip()] or model.names
    dims = model.entry.shape
    if len(dims) != 4:
        raise PaftaError(f"Modelin girdisi (1, bant, satır, sütun) biçiminde olmalı; bu model {dims} istiyor.")
    boxed = bool(info) and info.get("form") == "kutu"     # hazır kutu modeli: çıktısı kutular ve sınıf güvenleri
    if boxed:
        tile, pad, cell, limit = info["tile"], info["pad"], cell or info["cell"], confidence / 100 or info["threshold"]
    elif info:
        tile = max(512, int(math.ceil(info["size"] * 4 / 32)) * 32)
        pad, bands, cell, limit = max(48, int(math.ceil(info["size"] * .75 / 16)) * 16), bands, cell or info["cell"], confidence / 100 or info["threshold"]
    else:
        tile = dims[2] if isinstance(dims[2], int) else 640
        pad, bands, limit = tile // 6, bands or list(range(1, (dims[1] if isinstance(dims[1], int) else 3) + 1)), confidence / 100 or .25
    boxes, scores, kinds, shapes = [], [], [], []
    with _open(layer) as src, _grid(src, info, cell, bands) as g:
        crs, t = _crs(src), g.transform
        if info and info.get("byte"):
            g.to_byte()
        fence = shapely.union_all(shapely.make_valid(_pixels(_features(area, crs, "Çalışma alanı"), g))) if area is not None else None
        jobs = [j for j in _tiles(g, tile, pad) if fence is None or fence.intersects(shapely.box(j[0], j[1], j[0] + j[2], j[1] + j[3]))]
        for n, (c, r, w, h) in enumerate(jobs, 1):
            if n % 10 == 0 or n == len(jobs):
                report(f"Nesneler aranıyor: {n}/{len(jobs)}")
            x, ok = g.read(c - pad, r - pad, tile, tile)
            if not ok[pad:pad + h, pad:pad + w].any():
                continue
            got = model.run(x[None] if info or "uint8" in model.entry.type else x[None] * scale)
            if boxed:
                b, s, k, o = got[0], got[1].max(1), got[1].argmax(1), None
                on = np.flatnonzero(s >= limit)
                on = on[_suppress(b[on], s[on], info["overlap"])] if len(on) else on
                b, s, k = b[on], s[on], k[on]
            elif info:
                b, s, k, o = _decode(got[0][0], len(info["classes"]), limit, shape != "kutu")
            else:
                b, s, k = _foreign(got, tile)
                on = s >= limit
                b, s, k, o = b[on], s[on], k[on], None
            mid = (b[:, :2] + b[:, 2:]) / 2 - pad
            on = np.flatnonzero((mid[:, 0] >= 0) & (mid[:, 1] >= 0) & (mid[:, 0] < w) & (mid[:, 1] < h))    # her nesneyi tek parça verir
            here = np.clip(mid[on] + pad, 0, tile - 1).astype(int)
            on = on[ok[here[:, 1], here[:, 0]]]
            boxes.append(b[on] + [c - pad, r - pad, c - pad, r - pad])
            scores.append(s[on])
            kinds.append(k[on])
            shapes += [None if o is None or o[i] is None else shapely.transform(o[i], lambda v, dx=c - pad, dy=r - pad: v + [dx, dy]) for i in on]
        boxes, scores, kinds = (np.concatenate(v) if v else np.zeros(d) for v, d in ((boxes, (0, 4)), (scores, 0), (kinds, 0)))
        keep = _suppress(boxes, scores, info["overlap"] if boxed else .45) if len(boxes) else np.zeros(0, int)
        geoms = []
        for i in keep:
            plain = shapely.box(*boxes[i])
            g_ = plain if shape == "kutu" or shapes[i] is None or shapes[i].area < .25 * plain.area else shapes[i]
            if g_ is not plain:
                g_ = shapely.Polygon(shapely.simplify(g_, STRIDE * .75).exterior)
                g_ = g_.minimum_rotated_rectangle if shape == "döndürülmüş kutu" else g_
            geoms.append(g_)
        geoms = np.array(geoms, object)
        if fence is not None and len(geoms):
            on = shapely.intersects(shapely.centroid(geoms), fence)
            geoms, keep = geoms[on], keep[on]
        size = (boxes[keep, 2:] - boxes[keep, :2]) * g.cell
        geoms = shapely.transform(geoms, lambda v: np.column_stack([t.a * v[:, 0] + t.c, t.e * v[:, 1] + t.f])) if len(geoms) else []
        label = [names[int(k)] if int(k) < len(names) else f"Sınıf {int(k) + 1}" for k in kinds[keep]]
        area_m2 = shapely.area(np.array(geoms, object)) * _metres(src)**2 if len(geoms) else np.zeros(0)
        return gpd.GeoDataFrame({"sınıf": np.array(label, object), "güven": np.round(100 * scores[keep], 1), "en_m": np.round(size[:, 0], 2),
                                 "boy_m": np.round(size[:, 1], 2), "alan_m2": np.round(area_m2, 2)}, geometry=list(geoms), crs=crs)


# --- doğruluk --------------------------------------------------------------------------------------------
def object_accuracy(found, truth, field_found="sınıf", field_truth=None, limit=50.0):
    """Bulunan nesneleri gerçekleriyle karşılaştırır. -> (özet tablo, doğru / yanlış / kaçan işaretli nesneler)"""
    a, b = _features(found, None, "Bulunan nesneler"), _features(truth, found.gdf.crs, "Gerçek nesneler")
    ka = a[field_found].astype(str).to_numpy() if field_found else np.full(len(a), "nesne")
    kb = b[field_truth].astype(str).to_numpy() if field_truth else np.full(len(b), "nesne")
    if not field_truth or not field_found:
        ka, kb = np.full(len(a), "nesne"), np.full(len(b), "nesne")
    conf = pd.to_numeric(a["güven"], errors="coerce").fillna(0).to_numpy() if "güven" in a else np.ones(len(a))
    ga, gb = shapely.make_valid(a.geometry.values), shapely.make_valid(b.geometry.values)
    points = bool((shapely.get_dimensions(gb) == 0).all())
    i, j = shapely.STRtree(gb).query(ga, "intersects")
    if points:
        iou = np.ones(len(i))
    else:
        inter = shapely.area(shapely.intersection(ga[i], gb[j]))
        iou = inter / np.maximum(shapely.area(ga[i]) + shapely.area(gb[j]) - inter, 1e-12)
    on = (iou * 100 >= (0 if points else limit)) & (ka[i] == kb[j])
    pair, used = {}, set()
    for k in sorted(np.flatnonzero(on), key=lambda k: (-conf[i[k]], -iou[k])):
        if i[k] not in pair and j[k] not in used:
            pair[i[k]] = j[k]
            used.add(j[k])
    rows = []
    for c in sorted({*ka, *kb}):
        n, tp = int((kb == c).sum()), sum(ka[x] == c for x in pair)
        order = [x for x in np.argsort(-conf, kind="stable") if ka[x] == c]
        hit = np.cumsum([x in pair for x in order]) if order else np.zeros(0)
        rec, pre = hit / max(n, 1), hit / np.arange(1, len(hit) + 1)
        env = np.maximum.accumulate(pre[::-1])[::-1] if len(pre) else pre
        fp = len(order) - tp
        rows.append({"sınıf": c, "gerçek": n, "doğru_bulunan": tp, "yanlış_bulunan": fp, "kaçan": n - tp, "kesinlik": 100 * tp / (tp + fp) if tp + fp else np.nan,
                     "duyarlılık": 100 * tp / n if n else np.nan, "F1": 200 * tp / (2 * tp + fp + n - tp) if n + fp else np.nan,
                     "ortalama_kesinlik_AP": 100 * float(np.sum(np.diff(np.r_[0, rec]) * env)) if n else np.nan})
    table = pd.DataFrame(rows)
    state = ["doğru" if x in pair else "yanlış" for x in range(len(a))] + ["kaçan"] * (len(b) - len(used))
    missed = [x for x in range(len(b)) if x not in used]
    marks = gpd.GeoDataFrame({"durum": state, "sınıf": [*ka, *kb[missed]], "güven": [*conf, *[np.nan] * len(missed)]},
                             geometry=[*a.geometry.values, *b.geometry.values[missed]], crs=found.gdf.crs)
    return gpd.GeoDataFrame(table, geometry=[None] * len(table)), marks


# --- örnekleri başka yazılımlara verme ----------------------------------------------------------------------
FORMATS = ("YOLO (nesne)", "COCO (nesne)", "Pascal VOC (nesne)", "Sınıflı parçalar (piksel)")


def export_samples(layer, labels, field, folder, kind=FORMATS[0], area=None, cell=0.0, bands=None, tile=256, point=0.0, report=lambda t: None):
    """Eğitim parçalarını yaygın biçimlerde klasöre yazar; beşte biri denetim için ayrılır."""
    from xml.sax.saxutils import escape
    folder = Path(folder)
    if not folder.is_dir():
        raise PaftaError(f"Klasör yok: {folder}")
    if any(folder.iterdir()):
        raise PaftaError("Klasör boş olmalı. Yeni bir klasör seç.")
    task = PIXEL if kind == FORMATS[3] else OBJECT
    s = samples(layer, labels, field, task, area, True, cell, bands, tile, point, report=report)
    pad, t = s.tile // 4, s.tile
    cut = slice(pad, pad + t)
    some = np.concatenate([im[:, ::7, ::7].reshape(len(s.bands), -1) for im in s.images], 1)
    byte = some.min() >= 0 and some.max() <= 255
    lo, hi = (np.zeros(len(s.bands)), np.full(len(s.bands), 255.0)) if byte else np.percentile(some, [1, 99], axis=1)
    coco = {"images": [], "annotations": [], "categories": [{"id": i, "name": c} for i, c in enumerate(s.classes, 1)]}
    for n, im in enumerate(s.images):
        part, name = "denetim" if s.val[n] else "egitim", f"parca_{n:05d}"
        for sub in ("images", *(["labels"] if kind != FORMATS[1] else [])):
            (folder / sub / part).mkdir(parents=True, exist_ok=True)
        data = np.clip((im[:, cut, cut] - lo[:, None, None]) / np.maximum(hi - lo, 1e-9)[:, None, None] * 255 + .5, 0, 255).astype("uint8")
        ext = ".png" if len(data) in (1, 3) else ".tif"
        with rasterio.open(folder / "images" / part / (name + ext), "w", driver="PNG" if ext == ".png" else "GTiff", width=t, height=t, count=len(data), dtype="uint8") as dst:
            dst.write(data)
        if task == PIXEL:
            with rasterio.open(folder / "labels" / part / (name + ".png"), "w", driver="PNG", width=t, height=t, count=1, dtype="uint8") as dst:
                dst.write(s.marks[n][cut, cut].astype("uint8"), 1)
            continue
        it = s.items[n].copy()
        it[:, :2] -= pad
        lo_, hi_ = np.clip(it[:, :2] - it[:, 2:4] / 2, 0, t), np.clip(it[:, :2] + it[:, 2:4] / 2, 0, t)
        on = np.prod(hi_ - lo_, 1) > .4 * np.prod(it[:, 2:4], 1)
        lo_, hi_, cls = lo_[on], hi_[on], it[on, 4].astype(int)
        if kind == FORMATS[0]:
            text = "".join(f"{c} {(a[0] + b[0]) / 2 / t:.6f} {(a[1] + b[1]) / 2 / t:.6f} {(b[0] - a[0]) / t:.6f} {(b[1] - a[1]) / t:.6f}\n" for a, b, c in zip(lo_, hi_, cls))
            (folder / "labels" / part / (name + ".txt")).write_text(text, encoding="utf-8")
        elif kind == FORMATS[1]:
            coco["images"].append({"id": n + 1, "file_name": f"{part}/{name}{ext}", "width": t, "height": t})
            for a, b, c in zip(lo_, hi_, cls):
                wh = b - a
                coco["annotations"].append({"id": len(coco["annotations"]) + 1, "image_id": n + 1, "category_id": int(c) + 1, "iscrowd": 0,
                                            "bbox": [round(float(v), 2) for v in (*a, *wh)], "area": round(float(wh.prod()), 2)})
        else:
            rows = "".join(f"<object><name>{escape(s.classes[c])}</name><difficult>0</difficult><bndbox><xmin>{a[0]:.0f}</xmin><ymin>{a[1]:.0f}</ymin>"
                           f"<xmax>{b[0]:.0f}</xmax><ymax>{b[1]:.0f}</ymax></bndbox></object>" for a, b, c in zip(lo_, hi_, cls))
            (folder / "labels" / part / (name + ".xml")).write_text(f"<annotation><filename>{name}{ext}</filename><size><width>{t}</width><height>{t}</height>"
                                                                    f"<depth>{len(data)}</depth></size>{rows}</annotation>", encoding="utf-8")
    (folder / "siniflar.txt").write_text("\n".join(s.classes) + "\n", encoding="utf-8")
    if kind == FORMATS[0]:
        (folder / "data.yaml").write_text("path: .\ntrain: images/egitim\nval: images/denetim\nnames:\n" + "".join(f"  {i}: {json.dumps(c, ensure_ascii=False)}\n" for i, c in enumerate(s.classes)), encoding="utf-8")
    elif kind == FORMATS[1]:
        for part in ("egitim", "denetim"):
            ids = {i["id"] for i in coco["images"] if i["file_name"].startswith(part)}
            (folder / f"{part}.json").write_text(json.dumps({"images": [i for i in coco["images"] if i["id"] in ids], "categories": coco["categories"],
                                                             "annotations": [a for a in coco["annotations"] if a["image_id"] in ids]}, ensure_ascii=False), encoding="utf-8")
    return len(s.images), s.count
