"""Tarla sınırları: bir yılın dört mevsim görüntüsünden hazır modelle tek tek tarlalar (Fields of The World, FTW-Q)."""
import tempfile
from datetime import date
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import shapely
from rasterio.features import shapes
from scipy import ndimage

from . import catalog, deep, zoo
from .core import Layer, PaftaError

BANDS = ("red", "green", "blue", "nir")
QUARTERS = ((1, 3), (4, 6), (7, 9), (10, 12))
SIDE, STEP, UP = 384, 192, 4          # 10 m'lik parça, adım ve büyütme: sonuç 2,5 m hücreli
MOST = 40_000_000                     # 10 m'lik hücre


def _up(x):
    """Pikselleri çift doğrusal olarak 4 kat inceltir."""
    n = x.shape[-1] * UP
    at = np.clip((np.arange(n) + .5) / UP - .5, 0, x.shape[-1] - 1)
    a = np.minimum(at.astype(int), x.shape[-1] - 2)
    f = (at - a).astype("float32")
    x = x[..., a] * (1 - f) + x[..., a + 1] * f
    x = np.swapaxes(x, -1, -2)
    x = x[..., a] * (1 - f) + x[..., a + 1] * f
    return np.swapaxes(x, -1, -2)


def classes(stack, model, report=lambda t: None):
    """16 bantlı (4 çeyrek x KYMN, yansıma) yığından 2,5 m'lik sınıflar: 0 tarla değil, 1 tarla, 2 sınır."""
    _, h, w = stack.shape
    x = np.nan_to_num(stack * (1e4 / 3000)).astype("float32")
    # kenardaki yer de parçanın ortasında görülsün diye görüntü yansıtılarak genişletilir
    pad = (STEP // 2, STEP // 2)
    rows, cols = int(np.ceil((h + sum(pad) - SIDE) / STEP - 1e-9)) + 1, int(np.ceil((w + sum(pad) - SIDE) / STEP - 1e-9)) + 1
    rows, cols = max(1, rows), max(1, cols)
    full = ((0, 0), (pad[0], (rows - 1) * STEP + SIDE - pad[0] - h), (pad[0], (cols - 1) * STEP + SIDE - pad[0] - w))
    x = np.pad(x, full, mode="symmetric")
    n, step = SIDE * UP, STEP * UP
    hann = np.hanning(n + 2)[1:-1]
    weight = np.outer(hann, hann).astype("float32") + 1e-4
    out = np.zeros((h * UP, w * UP), "uint8")
    total = np.zeros((3, n, x.shape[2] * UP), "float32")
    skip = pad[0] * UP
    for r in range(rows):
        for c in range(cols):
            part = x[:, r * STEP:r * STEP + SIDE, c * STEP:c * STEP + SIDE]
            if part.any():
                p = model.run(_up(part)[None])[0][0]
                p = np.exp(p - p.max(0))
                total[:, :, c * step:c * step + n] += p / p.sum(0) * weight
            report(f"Tarlalar aranıyor: %{100 * (r * cols + c + 1) / (rows * cols):.0f}")
        end = n if r == rows - 1 else step
        top = r * step - skip
        a, b = max(top, 0), min(top + end, h * UP)
        if b > a:
            out[a:b] = total[:, a - top:b - top].argmax(0)[:, skip:skip + w * UP]
        total = np.concatenate([total[:, step:], np.zeros_like(total[:, :step])], 1)
    return out


def _separate(cls):
    """Her tarlaya bir numara verir; tarla, ince sınır çizgisinin ortasına kadar büyür."""
    mark, n = ndimage.label(cls == 1)
    if not n:
        return mark
    reach = 3                             # eğitimde sınır çizgisi 7 m genişletilmişti
    near, at = ndimage.distance_transform_edt(mark == 0, return_indices=True)
    grown = mark[at[0], at[1]]
    return np.where((mark > 0) | ((cls == 2) & (near <= reach)), grown, 0).astype("int32")


def polygons(cls, transform, crs, least=1000.0, inside=None):
    mark = _separate(cls)
    size = np.bincount(mark.ravel()) * abs(transform.a * transform.e)
    small = size < least
    small[0] = True
    mark[small[mark]] = 0
    found = [(shapely.geometry.shape(g), v) for g, v in shapes(mark, mask=mark > 0, transform=transform, connectivity=4)]
    if not found:
        raise PaftaError("Bu alanda tarla bulunamadı.")
    geoms = shapely.make_valid(shapely.simplify(np.array([g for g, _ in found], object), abs(transform.a) * 1.5))
    geoms = np.array([max(shapely.get_parts(g), key=shapely.area) if g.geom_type != "Polygon" else g for g in geoms], object)
    g = gpd.GeoDataFrame(geometry=geoms, crs=crs)
    if inside is not None:
        g = g[g.intersects(inside)]
    area = g.area
    g = g[area >= least].reset_index(drop=True)
    if not len(g):
        raise PaftaError("Bu alanda tarla bulunamadı.")
    g.insert(0, "no", np.arange(1, len(g) + 1))
    g.insert(1, "alan_dekar", (g.area / 1000).round(2))
    g.insert(2, "çevre_m", g.length.round(1))
    return g


def find(layer, year, least=1000.0, report=lambda t: None):
    """Çalışma alanındaki tarlalar. Yılın dört çeyreğinin bulutsuz görüntüleri arşivden alınır."""
    year = int(year)
    if not 2017 <= year <= date.today().year:
        raise PaftaError(f"Yıl 2017 ile {date.today().year} arasında olmalı.")
    model = deep.Model(zoo.path("tarla"))
    area = catalog.region(layer)
    box = shapely.box(*area.bounds)
    stack, grid, missing = [], None, []
    with tempfile.TemporaryDirectory() as tmp:
        for q, (a, b) in enumerate(QUARTERS, 1):
            end = date(year, b, 31 if b in (3, 12) else 30)
            say = lambda t, q=q: report(f"{q}. çeyrek · {t}")
            days = catalog.search(box, date(year, a, 1), end, 90, 5, say) if date(year, a, 1) <= date.today() else []
            if not days:
                stack.append(None)
                missing.append(q)
                continue
            if grid is None:
                lead = days[0].shots[0]
                t, w, h, flat = catalog._grid(lead, box, 10.0)
                if w * h > MOST:
                    raise PaftaError(f"Alan çok büyük ({w * h / 1e4:.0f} km²). En çok {MOST / 1e4:.0f} km² işlenir.")
                grid = lead, t, w, h, flat
            for d in days:          # bütün çeyrekler aynı ızgarada olsun
                d.shots.sort(key=lambda s: s.epsg != grid[0].epsg)
            days = [d for d in days if d.shots[0].epsg == grid[0].epsg] or days
            made = catalog.composite(days, box, Path(tmp) / f"{q}.tif", 6, 10.0, BANDS, say, "bulutsuz görüntü", .25)       # model ilk çeyrek bileşimiyle eğitildi
            with rasterio.open(made.raster) as src:
                if (src.width, src.height) != (grid[2], grid[3]) or src.crs.to_epsg() != grid[0].epsg:
                    from rasterio.vrt import WarpedVRT
                    with WarpedVRT(src, crs=f"EPSG:{grid[0].epsg}", transform=grid[1], width=grid[2], height=grid[3]) as v:
                        data = v.read(masked=True)
                else:
                    data = src.read(masked=True)
            stack.append(data.filled(np.nan).astype("float32"))
    if len(missing) > 2:
        raise PaftaError("Bu yılda yeterli açık görüntü yok. Başka bir yıl seç.")
    for q in range(4):                      # eksik çeyrek ve bulutlu kalan yer komşu çeyrekten dolar
        order = sorted(range(4), key=lambda k: abs(k - q))
        base = np.full_like(next(s for s in stack if s is not None), np.nan) if stack[q] is None else stack[q].copy()
        for k in order:
            if stack[k] is not None and k != q:
                base = np.where(np.isfinite(base), base, stack[k])
        stack[q] = base
    lead, t, w, h, _ = grid
    cls = classes(np.concatenate(stack), model, report)
    report("Sınırlar çiziliyor")
    flat = gpd.GeoSeries([area], crs=4326).to_crs(lead.epsg).iloc[0]
    g = polygons(cls, t @ rasterio.Affine.scale(1 / UP), f"EPSG:{lead.epsg}", least, flat)
    out = Layer(f"Tarlalar {year}", g)
    out.attribution = f"{catalog.CREDIT} {year}"
    return out
