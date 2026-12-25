"""Bina tabanları: hazır modelle bulma, bitişik binaları ayırma ve sınırları dik açılı düzeltme."""
import math

import geopandas as gpd
import numpy as np
import shapely
from affine import Affine
from rasterio import features
from scipy import ndimage

from . import deep
from .core import PaftaError
from .imagery import _crs
from .raster import _open

TILE, STEP = 256, 176       # model yalnızca 256 piksellik parça alır
CELL = .3                   # modelin eğitildiği hücre (m)
MAX_CELLS = 250e6
MEAN = np.array([.485, .456, .406], "float32")[:, None, None] * 255
STD = np.array([.229, .224, .225], "float32")[:, None, None] * 255


# --- olasılık ----------------------------------------------------------------------------------------
def _chance(g, model, fence, report):
    """Her hücrenin bina olma olasılığı (0-255)."""
    out = np.zeros((g.height, g.width), "uint8")
    r = np.minimum(np.arange(TILE) + .5, TILE - np.arange(TILE) - .5)
    weight = np.outer(r, r).astype("float32") + 1
    lead = TILE - STEP
    rows, cols = range(-lead // 2, g.height, STEP), range(-lead // 2, g.width, STEP)
    total, sums = np.zeros((TILE, g.width), "float32"), np.zeros((TILE, g.width), "float32")
    for k, y in enumerate(rows, 1):
        for x in cols:
            if fence is not None and not fence.intersects(shapely.box(x, y, x + TILE, y + TILE)):
                continue
            im, ok = g.read(x, y, TILE, TILE)
            if not ok.any():
                continue
            if not ok.all():
                im[:, ~ok] = im[:, ok].mean(1)[:, None]
            o = model.run(((im - MEAN) / STD)[None])[0][0]
            o = np.exp(o - o.max(0))
            a, b = max(x, 0), min(x + TILE, g.width)
            w = (weight * ok)[:, a - x:b - x]
            total[:, a:b] += (o[0] / o.sum(0))[:, a - x:b - x] * w
            sums[:, a:b] += w
        top, end = max(y, 0), min(y + STEP, g.height)
        if end > top:
            out[top:end] = np.rint(255 * total[top - y:end - y] / np.maximum(sums[top - y:end - y], 1e-6)).astype("uint8")
        total, sums = (np.concatenate([a[STEP:], np.zeros((STEP, g.width), "float32")]) for a in (total, sums))
        report(f"Binalar aranıyor: %{100 * k / len(rows):.0f}")
    return out


# --- bitişik binalar -----------------------------------------------------------------------------------
def _split(chance, mask, least):
    """Birbirine değen binaları, aralarındaki olasılık çukurundan ve boyun yerinden ayırır. -> etiket dizisi"""
    from skimage.segmentation import watershed
    lab, n = ndimage.label(mask)
    nxt = n + 1
    for i, box in enumerate(ndimage.find_objects(lab), 1):
        if box is None:
            continue
        m = lab[box] == i
        if m.sum() < 2 * least:
            continue
        m = np.pad(m, 1)
        p = np.pad(chance[box], 1).astype("float32") * m
        depth = ndimage.distance_transform_edt(m)
        # her düzeyde yeterince büyük kalan parçalar ayrı binadır
        seeds, high = np.zeros(m.shape, "int32"), ndimage.gaussian_filter(p, 1) * np.minimum(depth / 4, 1)
        _grow(m, high, [150, 170, 190, 205, 218, 228], max(least * .3, 12), seeds)
        if seeds.max() < 2:
            continue
        cut = watershed(-high, seeds, mask=m)[1:-1, 1:-1]
        size = np.bincount(cut.ravel())
        for s in range(2, len(size)):
            if size[s] >= least * .5:
                lab[box][cut == s] = nxt
                nxt += 1
    return lab


def _grow(region, high, levels, least, seeds):
    """Bölgeyi yükselen düzeylerle böler: iki ya da daha çok parça kalırsa her biri ayrı çekirdek olur."""
    stack = [(region, 0)]
    while stack:
        m, k = stack.pop()
        while k < len(levels):
            lab, n = ndimage.label(m & (high >= levels[k]))
            k += 1
            if n:
                size = np.bincount(lab.ravel())[1:]
                big = np.flatnonzero(size >= least) + 1
                if len(big) >= 2:
                    stack += [(lab == b, k) for b in big]
                    break
        else:
            seeds[m] = seeds.max() + 1


# --- dik açılı sınır -------------------------------------------------------------------------------------
def square(geom, tolerance=1.0, keep=.8):
    """Sınırı binanın ana yönüne dik ve paralel kenarlara çevirir. Şekil bozulacaksa sadeleştirilmiş hali kalır."""
    if geom.geom_type != "Polygon" or geom.is_empty:
        return geom
    plain = geom.simplify(tolerance * .8)
    plain = plain if plain.is_valid and not plain.is_empty and plain.geom_type == "Polygon" else geom
    ring = np.asarray(plain.exterior.coords)[:-1]
    d = np.diff(np.vstack([ring, ring[:1]]), axis=0)
    size, angle = np.hypot(*d.T), np.arctan2(d[:, 1], d[:, 0])
    turn = np.angle((size**2 * np.exp(4j * angle)).sum()) / 4       # kenar uzunluğuyla ağırlıklı ana yön (90° dönemli)
    mid = ring.mean(0)
    c, s = math.cos(-turn), math.sin(-turn)
    spin = lambda v, c=c, s=s: np.column_stack([(v[:, 0] - mid[0]) * c - (v[:, 1] - mid[1]) * s, (v[:, 0] - mid[0]) * s + (v[:, 1] - mid[1]) * c])
    back = lambda v: np.column_stack([v[:, 0] * c + v[:, 1] * s, -v[:, 0] * s + v[:, 1] * c]) + mid
    holes = [h for h in plain.interiors if shapely.Polygon(h).area > 9 * tolerance**2]
    rings = [_right(spin(np.asarray(r.coords)[:-1]), tolerance) for r in (plain.exterior, *holes)]
    if rings[0] is not None:
        made = shapely.make_valid(shapely.Polygon(back(rings[0]), [back(r) for r in rings[1:] if r is not None]))
        if made.geom_type == "Polygon" and _same(made, geom) >= keep:
            return made
    box = geom.minimum_rotated_rectangle
    return box if not holes and _same(box, geom) >= max(keep, .85) else plain


def _same(a, b):
    b = b if b.is_valid else shapely.make_valid(b)
    return a.intersection(b).area / max(a.union(b).area, 1e-9)


def _right(p, tolerance):
    """Yönü düzeltilmiş halkayı yatay ve dikey kenarlara oturtur."""
    n = len(p)
    if n < 4:
        lo, hi = p.min(0), p.max(0)
        return np.array([lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]])
    d = np.roll(p, -1, 0) - p
    flat = np.abs(d[:, 0]) >= np.abs(d[:, 1])                       # yatay kenar mı
    size, mid = np.hypot(*d.T), (p + np.roll(p, -1, 0)) / 2
    runs = []                                                       # [yatay mı, uzunluk, konum]
    first = next((i for i in range(n) if flat[i] != flat[i - 1]), None)
    if first is None:
        return None
    for i in np.roll(np.arange(n), -first):
        at = mid[i][1] if flat[i] else mid[i][0]
        if runs and runs[-1][0] == flat[i]:
            r = runs[-1]
            r[2] = (r[2] * r[1] + at * size[i]) / max(r[1] + size[i], 1e-9)
            r[1] += size[i]
        else:
            runs.append([bool(flat[i]), size[i], at])
    while len(runs) > 4:                                            # küçük girinti ve çıkıntılar komşu kenara katılır
        m = len(runs)
        step = [abs(runs[i - 1][2] - runs[(i + 1) % m][2]) for i in range(m)]
        i = int(np.argmin(step))
        if step[i] >= tolerance:
            break
        a, b = runs[i - 1], runs[(i + 1) % m]
        a[2] = (a[2] * a[1] + b[2] * b[1]) / max(a[1] + b[1], 1e-9)
        a[1] += b[1]
        dead = {i, (i + 1) % m}
        runs = [r for k, r in enumerate(runs) if k not in dead]
    if len(runs) < 4 or len(runs) % 2:
        return None
    m = len(runs)
    return np.array([[runs[i][2], runs[i - 1][2]] if runs[i - 1][0] else [runs[i - 1][2], runs[i][2]] for i in range(m)])


def regularize(layer, tolerance=1.0):
    """Alan katmanındaki bina sınırlarını dik açılı yapar; öznitelikler korunur."""
    if tolerance <= 0:
        raise PaftaError("Tolerans sıfırdan büyük olmalı.")
    gdf = layer.subset().copy()
    crs = gdf.crs
    if crs is not None and crs.is_geographic:
        gdf = gdf.to_crs(gdf.estimate_utm_crs())

    def one(g):
        if g is None or g.is_empty or g.geom_type not in ("Polygon", "MultiPolygon"):
            return g
        got = [square(p, tolerance) for p in shapely.get_parts(g)]
        return got[0] if len(got) == 1 else shapely.make_valid(shapely.MultiPolygon([q for p in got for q in shapely.get_parts(p) if q.geom_type == "Polygon"]))
    gdf = gdf.set_geometry([one(g) for g in gdf.geometry], crs=gdf.crs)
    return gdf.to_crs(crs) if crs is not None and gdf.crs != crs else gdf


# --- araç ------------------------------------------------------------------------------------------------
def find(layer, model_path, confidence=50.0, least=20.0, split=True, right=True, area=None, bands=None, cell=0.0, report=lambda t: None):
    """Görüntüdeki bina tabanları: güven (%), alan ve çevresiyle alan katmanı."""
    if not 1 <= (confidence or 50) <= 99:
        raise PaftaError("Güven 1 ile 99 arasında olmalı.")
    model, cell = deep.Model(model_path), cell or CELL
    with _open(layer) as src, deep.Grid(src, cell, bands or [1, 2, 3]) as g:
        crs, t, own = _crs(src), g.transform, deep.cell_metres(src)
        if own > 1.2:
            raise PaftaError(f"Görüntünün hücresi {own:.1f} m. Binaları tek tek bulmak için en çok 1 m, iyi sonuç için 30-50 cm hücreli görüntü gerekir.".replace(".", ",", 1))
        if g.width * g.height > MAX_CELLS:
            raise PaftaError(f"Görüntü bu iş için çok geniş ({g.width * g.height * g.cell**2 / 1e6:.0f} km²). Raster > Kes ile en çok {MAX_CELLS * g.cell**2 / 1e6:.0f} km²'lik parçalara böl.")
        fence = shapely.union_all(shapely.make_valid(deep._pixels(deep._features(area, crs, "Çalışma alanı"), g))) if area is not None else None
        chance = _chance(g.to_byte(), model, fence, report)
        size = g.cell
    report("Bina sınırları çıkarılıyor")
    cells = least / size**2
    mask = ndimage.binary_opening(chance >= (confidence or 50) * 2.55, iterations=1)
    lab = _split(chance, mask, cells) if split else ndimage.label(mask)[0]
    many = np.bincount(lab.ravel())
    sure = np.bincount(lab.ravel(), chance.ravel()) / np.maximum(many, 1) / 2.55
    lab[many[lab] < cells] = 0
    parts = {}
    for shape, code in features.shapes(lab.astype("int32"), lab > 0, 4):
        p = shapely.geometry.shape(shape)
        if code not in parts or p.area > parts[code].area:
            parts[code] = p
    codes, geoms = [], []
    for code, p in parts.items():
        p = shapely.Polygon(p.exterior, [h for h in p.interiors if shapely.Polygon(h).area > cells])
        p = square(p, 1.2 / size) if right else p.simplify(1.2)
        if fence is None or fence.intersects(p.centroid):
            codes.append(int(code))
            geoms.append(p)
    m2 = shapely.area(np.array(geoms, object)) * size**2 if geoms else np.zeros(0)
    around = shapely.length(np.array(geoms, object)) * size if geoms else np.zeros(0)
    to = Affine(t.a, t.b, t.c, t.d, t.e, t.f)
    geoms = [shapely.transform(p, lambda v: np.column_stack([to.a * v[:, 0] + to.b * v[:, 1] + to.c, to.d * v[:, 0] + to.e * v[:, 1] + to.f])) for p in geoms]
    return gpd.GeoDataFrame({"sınıf": np.full(len(geoms), "Bina", object), "güven": np.round(sure[codes], 1), "alan_m2": np.round(m2, 1), "çevre_m": np.round(around, 1)},
                            geometry=geoms, crs=crs)
