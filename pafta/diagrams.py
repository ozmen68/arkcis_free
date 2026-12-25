"""Isı haritası, pasta ve çubuk simge, nokta yoğunluğu, iki değişkenli renk ve kural tabanlı gösterim.

Ayar `layer.symbol` sözlüğündedir; `kind` türü verir. Hepsi projeyle ve görünüm dosyasıyla saklanır."""
import math

import numpy as np
import pandas as pd
import shapely
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPen
from scipy import ndimage

from . import symbology
from .core import OTHER_COLOR, PaftaError, _number
from .edit import condition

HEAT, PIE, BARS, DOTS, TWO, RULES = "ısı", "pasta", "çubuk", "yoğunluk", "iki", "kural"
TITLES = {HEAT: "Isı haritası", PIE: "Pasta grafik", BARS: "Çubuk grafik", DOTS: "Nokta yoğunluğu", TWO: "İki değişkenli renk", RULES: "Kurallara göre"}
# iki ucun rengi çarpılarak karıştırılır: ikisi de yüksekse koyu
PAIRS = {"Turkuaz - Pembe": ("#5ac8c8", "#be64ac"), "Mavi - Turuncu": ("#4aa3df", "#f0a04b"), "Yeşil - Mor": ("#73ae80", "#8c78c8")}
MAX_DOTS = 300_000


def numbers(layer, field):
    return pd.to_numeric(layer.gdf[field], errors="coerce").to_numpy("float64", na_value=np.nan)


def used(s):
    """Gösterimin dayandığı alanlar (kurallar koşul metniyle ayrıca denetlenir)."""
    return [f[0] if isinstance(f, (list, tuple)) else f for f in s.get("fields", [])] + ([s["field"]] if s.get("field") else [])


def check(layer, s):
    """Ayarı denetler; iki değişkenli gösterimde sınıf sınırlarını hesaplar."""
    kind, fields = s["kind"], used(s)
    lost = [f for f in fields if f not in layer.gdf]
    if lost:
        raise PaftaError(f"Alan bulunamadı: {', '.join(map(str, lost))}")
    if kind in (PIE, BARS, DOTS) and not fields:
        raise PaftaError(f"{TITLES[kind]} için en az bir sayısal alan işaretle.")
    if kind == DOTS:
        if s["per"] <= 0:
            raise PaftaError("Bir noktanın değeri sıfırdan büyük olmalı.")
        total = sum(np.nansum(np.clip(numbers(layer, f), 0, None)) for f in fields) / s["per"]
        if total > MAX_DOTS:
            raise PaftaError(f"Bu ayarla {total:,.0f} nokta gerekir; en fazla {MAX_DOTS:,} çizilir. Bir noktanın değerini en az {_number(math.ceil(total * s['per'] / MAX_DOTS))} yap.".replace(",", "."))
        if total < 1:
            raise PaftaError("Bu ayarla hiç nokta çıkmıyor. Bir noktanın değerini küçült.")
    if kind == TWO:
        if len(fields) != 2 or fields[0] == fields[1]:
            raise PaftaError("İki farklı sayısal alan seç.")
        s["edges"] = [symbology.breaks(pd.Series(numbers(layer, f)), "Eşit adet", 3) for f in fields]
        if any(len(e) != 4 for e in s["edges"]):
            raise PaftaError("Alanlardan birinde üç sınıfa ayrılacak kadar farklı değer yok.")
    if kind == RULES:
        if not s["rules"]:
            raise PaftaError("En az bir kural ekle.")
        for name, text, _ in s["rules"]:
            if not text.strip():
                raise PaftaError(f"“{name}” kuralının koşulu boş.")
            condition(layer.gdf, text)
    return s


def pair_colors(name):
    """3 × 3 renk; satır ilk alan, sütun ikinci alan."""
    a, b = (np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)], float) for c in PAIRS[name])
    base = np.full(3, 238.0)
    side = lambda end: [base + (end - base) * t for t in (0, .5, 1)]
    return [["#%02x%02x%02x" % tuple(int(round(v)) for v in x * y / base) for y in side(b)] for x in side(a)]


def classes(layer):
    """Kural ya da iki değişkenli gösterimde satırların sınıfı; -1: hiçbirine uymayan. Veri değişene kadar saklanır."""
    s, hit = layer.symbol, layer._drawn.get("sınıf")
    if hit is not None and hit[0] is layer.gdf and hit[1] is s:
        return hit[2]
    out = np.full(len(layer.gdf), -1)
    try:
        if s["kind"] == RULES:
            for i, (_, text, _) in reversed(list(enumerate(s["rules"]))):       # ilk uyan kural geçerlidir
                out[condition(layer.gdf, text)] = i
        elif s["kind"] == TWO:
            v = [numbers(layer, f) for f in s["fields"]]
            ok = np.isfinite(v[0]) & np.isfinite(v[1])
            a, b = (np.clip(np.searchsorted(e[1:-1], x, side="left"), 0, 2) for e, x in zip(s["edges"], v))
            out[ok] = (a * 3 + b)[ok]
    except (PaftaError, KeyError):          # alan sonradan silindi
        pass
    layer._drawn["sınıf"] = (layer.gdf, s, out)
    return out


def colors(layer):
    """Satır renkleri; bu gösterim renk vermiyorsa None."""
    s = layer.symbol
    if s["kind"] == RULES:
        table = [c for _, _, c in s["rules"]]
    elif s["kind"] == TWO:
        table = [c for row in pair_colors(s["pair"]) for c in row]
    else:
        return None
    return np.array([*table, OTHER_COLOR], dtype=object)[classes(layer)]


def hidden(layer):
    """Hiçbir kurala uymadığı için çizilmeyen satırlar ya da None."""
    s = layer.symbol
    return classes(layer) < 0 if s and s["kind"] == RULES and not s.get("others") else None


def legend(layer):
    s = layer.symbol
    kind = s["kind"]
    if kind == RULES:
        return [(n, c, None) for n, _, c in s["rules"]] + ([("Diğer", OTHER_COLOR, None)] if s.get("others") else [])
    if kind == TWO:
        words, c = ("az", "orta", "çok"), pair_colors(s["pair"])
        return [(f"{s['fields'][0]} {words[i]}, {s['fields'][1]} {words[j]}", c[i][j], None) for i in range(3) for j in range(3)]
    if kind == HEAT:
        ramp = symbology.ramp_hex(s["ramp"], 5, s["reverse"])
        return [("seyrek", ramp[1], None), ("orta", ramp[2], None), ("yoğun", ramp[4], None)]
    if kind == DOTS:
        return [(f"{f}: 1 nokta = {_number(s['per'])}", c, None) for f, c in s["fields"]]
    return [(str(f), c, None) for f, c in s["fields"]]


# --- çizim ----------------------------------------------------------------------
def draw_heat(p, layer, crs, ext, w, h, k):
    s = layer.symbol
    arr = layer.geoms(crs)[0]
    radius = max(2.0, s["radius"]) * k
    sx, sy = w / (ext[2] - ext[0]), h / (ext[3] - ext[1])
    ok = np.flatnonzero(~shapely.is_missing(arr) & ~shapely.is_empty(arr))
    if not len(ok):
        return
    c = shapely.centroid(arr[ok])
    x, y = (shapely.get_x(c) - ext[0]) * sx, (ext[3] - shapely.get_y(c)) * sy
    weight = np.ones(len(ok)) if not s.get("field") or s["field"] not in layer.gdf else np.nan_to_num(np.clip(numbers(layer, s["field"])[ok], 0, None))
    step = max(1.0, radius / 8)                 # yumuşatılacak görüntü; ince ızgara gerekmez
    pad = radius * 2
    W, H = int(np.ceil((w + 2 * pad) / step)), int(np.ceil((h + 2 * pad) / step))
    near = (x > -pad) & (x < w + pad) & (y > -pad) & (y < h + pad) & (weight > 0)
    if not near.any():
        return
    col, row = np.minimum(((x[near] + pad) / step).astype(int), W - 1), np.minimum(((y[near] + pad) / step).astype(int), H - 1)
    grid = np.bincount(row * W + col, weight[near], W * H).reshape(H, W)
    grid = ndimage.gaussian_filter(grid, radius / step / 2, mode="constant")
    top = grid.max()
    if top <= 0:
        return
    t = grid / top
    lut = symbology.ramp_colors(s["ramp"], 256, s["reverse"])
    out = np.zeros((H, W, 4), np.uint8)
    out[..., :3] = lut[(t * 255).astype(np.uint8)]
    out[..., 3] = (np.clip(t * 5, 0, 1) * 225).astype(np.uint8)
    img = QImage(out.tobytes(), W, H, W * 4, QImage.Format_RGBA8888).copy()
    p.setRenderHint(p.RenderHint.SmoothPixmapTransform)
    p.setClipRect(QRectF(0, 0, w, h))
    p.drawImage(QRectF(-pad, -pad, W * step, H * step), img)


def dots(layer, crs):
    """Alanların içine rastgele ama her çizimde aynı yere düşen noktalar: (x, y, alan sırası)."""
    s = layer.symbol
    arr = layer.geoms(crs)[0]
    hit = layer._drawn.get("nokta")
    if hit is not None and hit[0] is arr and hit[1] is s:
        return hit[2]
    rng = np.random.default_rng(7)
    ok = ~shapely.is_missing(arr) & (shapely.get_dimensions(arr) == 2)
    owner, kind = [], []
    for j, (f, _) in enumerate(s["fields"]):
        if f not in layer.gdf:
            continue
        want = np.where(ok, np.nan_to_num(np.clip(numbers(layer, f), 0, None)) / s["per"], 0)
        n = np.floor(want).astype(int) + (rng.random(len(want)) < want % 1)
        owner.append(np.repeat(np.arange(len(arr)), n))
        kind.append(np.full(n.sum(), j))
    owner, kind = (np.concatenate(v) if v else np.empty(0, int) for v in (owner, kind))
    x, y = np.full(len(owner), np.nan), np.full(len(owner), np.nan)
    if len(owner):
        shapely.prepare(arr[np.unique(owner)])
        b = shapely.bounds(arr)
        todo = np.arange(len(owner))
        for _ in range(60):
            o = owner[todo]
            px, py = b[o, 0] + rng.random(len(o)) * (b[o, 2] - b[o, 0]), b[o, 1] + rng.random(len(o)) * (b[o, 3] - b[o, 1])
            good = shapely.contains_xy(arr[o], px, py)
            x[todo[good]], y[todo[good]] = px[good], py[good]
            todo = todo[~good]
            if not len(todo):
                break
    mix = rng.permutation(len(owner))           # bir alanın rengi öbürünü örtmesin
    out = x[mix], y[mix], kind[mix]
    layer._drawn["nokta"] = (arr, s, out)
    return out


def draw_dots(p, layer, crs, ext, w, h, k):
    x, y, kind = dots(layer, crs)
    s = layer.symbol
    sx, sy = w / (ext[2] - ext[0]), h / (ext[3] - ext[1])
    near = (x >= ext[0]) & (x <= ext[2]) & (y >= ext[1]) & (y <= ext[3])
    size = s["dot"] * k
    X, Y, K = (x[near] - ext[0]) * sx, (ext[3] - y[near]) * sy, kind[near]
    pens = [QPen(QColor(c), size, Qt.SolidLine, Qt.RoundCap) for _, c in s["fields"]]
    for i in range(0, len(X), 2000):            # karışık sırada, küçük kümelerle
        for j, pen in enumerate(pens):
            at = np.flatnonzero(K[i:i + 2000] == j) + i
            if len(at):
                p.setPen(pen)
                p.drawPoints([QPointF(a, b) for a, b in zip(X[at], Y[at])])


def draw_charts(p, layer, crs, ext, w, h, k):
    s = layer.symbol
    arr, tree, bounds = layer.geoms(crs)
    fields = [(f, QColor(c)) for f, c in s["fields"] if f in layer.gdf]
    if not fields:
        return
    v = np.nan_to_num(np.clip(np.column_stack([numbers(layer, f) for f, _ in fields]), 0, None))
    total = v.sum(1)
    top, best = max(total.max(initial=0), 1e-300), max(v.max(initial=0), 1e-300)
    rows = np.sort(tree.query(shapely.box(*ext)))
    if not len(rows):
        return
    at = shapely.point_on_surface(arr[rows])
    x, y = (shapely.get_x(at) - ext[0]) * w / (ext[2] - ext[0]), (ext[3] - shapely.get_y(at)) * h / (ext[3] - ext[1])
    size = s["size"] * k
    edge = QPen(QColor("#ffffff"), .8 * k)
    for n in np.argsort(-total[rows], kind="stable")[:3000]:        # küçükler büyüklerin üstünde kalsın
        i, cx, cy = rows[n], x[n], y[n]
        if total[i] <= 0 or not np.isfinite(cx):
            continue
        p.setPen(edge)
        if s["kind"] == PIE:
            d = size * (math.sqrt(total[i] / top) if s["scaled"] else 1)
            box, start = QRectF(cx - d / 2, cy - d / 2, d, d), 90 * 16
            for (_, color), part in zip(fields, v[i] / total[i]):
                p.setBrush(color)
                if part >= .9999:
                    p.drawEllipse(box)
                elif part > 0:
                    p.drawPie(box, round(start), round(-part * 5760))
                start -= part * 5760
        else:
            wide = size / max(len(fields), 3)
            left, scale = cx - wide * len(fields) / 2, best if s["scaled"] else max(v[i].max(), 1e-300)
            for j, (_, color) in enumerate(fields):
                p.setBrush(color)
                tall = size * v[i, j] / scale
                p.drawRect(QRectF(left + j * wide, cy + size / 2 - tall, wide, tall))
            p.setPen(QPen(QColor("#3a4652"), .8 * k))
            p.drawLine(QPointF(left, cy + size / 2), QPointF(left + wide * len(fields), cy + size / 2))


def draw_pair_legend(p, layer, x, y, side, text):
    """İki değişkenli gösterimin 3 × 3 kutusu; `text(x, y, yazı)` eksen adlarını yazar."""
    c = pair_colors(layer.symbol["pair"])
    cell = side / 3
    p.setPen(Qt.NoPen)
    for i in range(3):
        for j in range(3):
            p.setBrush(QColor(c[i][j]))
            p.drawRect(QRectF(x + j * cell, y + (2 - i) * cell, cell, cell))
    p.setBrush(Qt.NoBrush)
    a, b = layer.symbol["fields"]
    text(x + side, y, f"↑ {a}")
    text(x + side, y + side * .62, f"→ {b}")
