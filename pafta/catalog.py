"""Uydu görüntüsü arama ve indirme: herkese açık Sentinel-2 arşivi (AWS), üyelik gerekmez.

Arşiv karo ve aya göre klasörlenmiştir; ayrı bir arama sunucusu olmadan klasör listesinden aranır.
Bulut oranı bütün sahne için değil, seçilen alan için kalite bandından hesaplanır."""
import json
import re
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.errors import RasterioError
from rasterio.features import geometry_mask
from rasterio.vrt import WarpedVRT
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .core import Layer, PaftaError
from .imagery import INDICES
from .online import AGENT
from .raster import NODATA, _finish, _profile, _target, _windows
from .satellite import NAMES, cloud

SOURCE = "https://sentinel-cogs.s3.us-west-2.amazonaws.com"
CREDIT = "Copernicus Sentinel verisi içerir"
FIRST = date(2016, 11, 1)
BANDS = {"blue": "B02", "green": "B03", "red": "B04", "nir": "B08", "swir": "B11", "swir2": "B12"}
CELL = {"B11": 20, "B12": 20, "SCL": 20}
KINDS = ("6 bant (analiz için)", "doğal renk (yalnızca bakmak için)")
MAX_CELLS = 250_000_000
MAX_SHOTS = 600
WORKERS = 16
LOST = "Uydu arşivine ulaşılamadı. İnternet bağlantısını denetle."


class Missing(PaftaError):
    """Arşivde sahne listelenmiş ama dosyası yok."""


@dataclass
class Shot:
    """Arşivdeki bir karo görüntüsü."""
    id: str
    url: str
    day: date
    epsg: int
    outline: object                              # boylam/enlem çokgeni: dolu kısım
    shift: float = 0.0                           # piksel değerine eklenecek kayma
    baseline: str = ""


@dataclass
class Day:
    """Aynı gün, aynı uydunun alanı örten karoları."""
    day: date
    platform: str
    shots: list = field(default_factory=list)
    cloud: float = 100.0                         # alandaki bulut ve gölge (%)
    cover: float = 0.0                           # alanın görüntüyle dolu kısmı (%)


def _env():
    return rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_HTTP_TIMEOUT="40", GDAL_HTTP_CONNECTTIMEOUT="10",
                        GDAL_HTTP_MAX_RETRY="3", GDAL_HTTP_RETRY_DELAY="1", GDAL_HTTP_USERAGENT=AGENT, GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES")


def _get(url, missing=None):
    for turn in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": AGENT}), timeout=20) as r:
                return r.read(20_000_000)
        except urllib.error.HTTPError as exc:
            if exc.code in (403, 404):
                return missing
            error = exc
        except OSError as exc:
            error = exc
    raise PaftaError(f"{LOST}\n{error}")


def _bands(shot, files, epsg, t, w, h):
    """Bantları aynı anda okur."""
    with ThreadPoolExecutor(max(1, len(files))) as pool:
        return list(pool.map(lambda f: _read(shot, f, epsg, t, w, h), files))


def _each(fn, items, report, text):
    """İşi paralel yürütür; `report` durdurma isteğinde hata verir ve bekleyenler iptal edilir."""
    out = []
    with ThreadPoolExecutor(WORKERS) as pool:
        jobs = [pool.submit(fn, x) for x in items]
        try:
            for n, job in enumerate(jobs, 1):
                out.append(job.result())
                report(f"{text}: {n}/{len(jobs)}")
        except BaseException:
            for job in jobs:
                job.cancel()
            raise
    return out


# --- karolar
def _letters(zone, col, row):
    """100 km karesinin iki harfi."""
    e = ("ABCDEFGH", "JKLMNPQR", "STUVWXYZ")[(zone - 1) % 3][col - 1]
    return e + "ABCDEFGHJKLMNPQRSTUV"[(row + 5 * (zone % 2 == 0)) % 20]


def tiles(area):
    """Alanı (boylam/enlem çokgeni) örten karoların klasörleri: "35/T/PF" gibi."""
    x0, y0, x1, y1 = area.bounds
    if y0 < -80 or y1 > 84:
        raise PaftaError("Kutup bölgeleri desteklenmiyor.")
    found = set()
    for zone in range(max(1, int((x0 + 180) // 6)), min(60, int((x1 + 180) // 6) + 2) + 1):
        for south in (False, True):
            if (south and y0 >= 0) or (not south and y1 < 0):
                continue
            to = Transformer.from_crs(4326, (32700 if south else 32600) + zone, always_xy=True)
            back = Transformer.from_crs((32700 if south else 32600) + zone, 4326, always_xy=True)
            # dilimin dışına taşan yerler başka dilimde de bulunur; bir derecelik pay yeter
            part = area.intersection(shapely.box(zone * 6 - 187, -80 if south else 0, zone * 6 - 179, 0 if south else 84))
            if part.is_empty:
                continue
            flat = shapely.transform(shapely.segmentize(part, .05), lambda v: np.column_stack(to.transform(v[:, 0], v[:, 1])))
            a, b, c, d = flat.bounds
            for col in range(max(1, int((a - 9800) // 1e5)), min(8, int(c // 1e5)) + 1):
                for row in range(int(b // 1e5), int((d + 9800) // 1e5) + 1):
                    # karo 109,8 km: kare sağa ve aşağıya taşar
                    if not flat.intersects(shapely.box(col * 1e5, row * 1e5 - 9800, col * 1e5 + 109800, row * 1e5 + 1e5)):
                        continue
                    _, lat = back.transform([col * 1e5 + 5e4] * 2, [row * 1e5, row * 1e5 + 1e5])
                    for k in range(int((min(lat) + 80) // 8), int((max(lat) + 80) // 8) + 1):
                        found.add(f"{zone}/{'CDEFGHJKLMNPQRSTUVWX'[min(max(k, 0), 19)]}/{_letters(zone, col, row)}")
    return sorted(found)


def _months(start, end):
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        yield y, m
        y, m = (y, m + 1) if m < 12 else (y + 1, 1)


def _list(prefix):
    text = _get(f"{SOURCE}/?list-type=2&delimiter=/&prefix={prefix}", b"").decode()
    return re.findall(r"<Prefix>([^<]+/(S2[A-Z])_[^<]*?_(\d{8})_(\d+)_L2A)/</Prefix>", text)


def _shot(entry):
    prefix, _, _, _ = entry
    name = prefix.rsplit("/", 1)[-1]
    raw = _get(f"{SOURCE}/{prefix}/{name}.json")
    if raw is None:
        return None
    d = json.loads(raw)
    p = d["properties"]
    base = str(p.get("s2:processing_baseline", "0"))
    # 04.00 sürümünden beri değerlere 1000 eklenir; arşiv bunu çoğu sahnede geri almıştır, almadıklarını işaretler
    shift = -1000.0 if not p.get("earthsearch:boa_offset_applied", False) and float(base) >= 4 else 0.0
    epsg = p.get("proj:epsg") or int(str(p.get("proj:code", "EPSG:0")).split(":")[1])
    return Shot(name, f"{SOURCE}/{prefix}", date.fromisoformat(p["datetime"][:10]), epsg, shapely.make_valid(shapely.geometry.shape(d["geometry"])), shift, base)


# --- arama
def region(layer_or_geom, crs=None):
    """Katmanı ya da geometriyi boylam/enlem çalışma alanına çevirir."""
    if isinstance(layer_or_geom, Layer):
        g = layer_or_geom.gdf
        if g is None or not len(g) or g.crs is None:
            raise PaftaError("Çalışma alanı boş ya da koordinat sistemi yok.")
        geom, crs = shapely.union_all(shapely.force_2d(shapely.make_valid(g.geometry.dropna().values))), g.crs
    else:
        geom = layer_or_geom
    to = Transformer.from_crs(crs, 4326, always_xy=True)
    if not (crs.is_geographic if hasattr(crs, "is_geographic") else False):
        geom = shapely.segmentize(geom, max(1.0, shapely.length(shapely.envelope(geom)) / 200))
    geom = shapely.make_valid(shapely.transform(geom, lambda v: np.column_stack(to.transform(v[:, 0], v[:, 1]))))
    if geom.is_empty or not np.isfinite(geom.bounds).all():
        raise PaftaError("Çalışma alanı boş.")
    return geom


def _dates(start, end):
    def one(v, name):
        if isinstance(v, date):
            return v
        for form in ("%d.%m.%Y", "%Y-%m-%d"):
            try:
                return pd.to_datetime(str(v).strip(), format=form).date()
            except ValueError:
                pass
        raise PaftaError(f"{name} tarihini 15.07.2024 gibi yaz.")
    a, b = one(start, "Başlangıç"), one(end, "Bitiş")
    if a > b:
        raise PaftaError("Başlangıç tarihi bitişten sonra.")
    if b < FIRST:
        raise PaftaError("Arşiv 2016 sonunda başlıyor; Türkiye için düzenli görüntü 2017'den itibaren var.")
    return max(a, FIRST), min(b, date.today() + timedelta(1))


def _grid(shot, area, cell):
    """Alanı örten, karonun hücrelerine oturan ızgara."""
    to = Transformer.from_crs(4326, shot.epsg, always_xy=True)
    flat = shapely.transform(shapely.segmentize(area, .02), lambda v: np.column_stack(to.transform(v[:, 0], v[:, 1])))
    x0, y0, x1, y1 = flat.bounds
    x0, y1 = np.floor(x0 / cell) * cell, np.ceil(y1 / cell) * cell
    w, h = max(1, int(np.ceil((x1 - x0) / cell - 1e-9))), max(1, int(np.ceil((y1 - y0) / cell - 1e-9)))
    return rasterio.Affine(cell, 0, x0, 0, -cell, y1), w, h, flat


def _read(shot, band, epsg, t, w, h, how=None, count=1):
    """Bandı istenen ızgarada okur; internetten yalnızca gereken parçalar ve ayrıntı düzeyi gelir."""
    fine = t.a > CELL.get(band, 10) * 1.5
    how = how or (Resampling.average if fine else Resampling.nearest)     # parçaların birleştiği yerde iz kalmaz
    for turn in range(2):
        try:
            with _env(), rasterio.open(f"/vsicurl/{shot.url}/{band}.tif") as src:
                if src.crs.to_epsg() == epsg:       # aynı ızgara: doğrudan pencere, yeniden örnekleme yok
                    win = rasterio.windows.from_bounds(t.c, t.f + t.e * h, t.c + t.a * w, t.f, transform=src.transform)
                    return src.read(1 if count == 1 else list(range(1, count + 1)), window=win, out_shape=(h, w) if count == 1 else (count, h, w), boundless=True, fill_value=0, resampling=how)
                with WarpedVRT(src, crs=f"EPSG:{epsg}", transform=t, width=w, height=h, resampling=how, src_nodata=0, nodata=0) as v:
                    return v.read(1 if count == 1 else list(range(1, count + 1)))
        except RasterioError as exc:
            if "404" in str(exc):
                raise Missing(f"{shot.id} arşivde eksik: {band}") from exc
            error = exc
    raise PaftaError(f"{shot.id} okunamadı. İnternet bağlantısını denetle.\n{error}")


def _look(day, area):
    """Günün alandaki bulut ve doluluk oranı."""
    epsg = day.shots[0].epsg
    size = max(20.0, np.sqrt(shapely.area(shapely.box(*area.bounds))) * 90000 / 200)
    t, w, h, flat = _grid(day.shots[0], area, size)
    inside = geometry_mask([flat], (h, w), t, invert=True, all_touched=True)
    seen, bad = np.zeros((h, w), bool), np.zeros((h, w), bool)
    for s in list(day.shots):
        try:
            q = _read(s, "SCL", epsg, t, w, h, Resampling.nearest)
        except Missing:
            day.shots.remove(s)
            continue
        new = (q > 0) & ~seen
        bad |= new & cloud(q, "scl")
        seen |= new
    n = inside.sum()
    day.cover = 100 * (seen & inside).sum() / n
    day.cloud = 100 * (bad & inside).sum() / max(1, (seen & inside).sum())
    return day


def search(area, start, end, clouds=30.0, cover=50.0, report=lambda t: None):
    """Alandaki görüntü günleri, en yeniden eskiye. `clouds`: alanda en çok bulut (%), `cover`: en az doluluk (%)."""
    start, end = _dates(start, end)
    grid, months = tiles(area), list(_months(start, end))
    if len(grid) > 40:
        raise PaftaError("Alan çok geniş. En çok birkaç il büyüklüğünde bir alan seç.")
    if len(grid) * len(months) > 1500:
        raise PaftaError("Bu alan için tarih aralığı çok uzun. Aralığı kısalt ya da alanı küçült.")
    listed = _each(_list, [f"sentinel-s2-l2a-cogs/{g}/{y}/{m}/" for g in grid for y, m in months], report, "Arşiv taranıyor")
    a, b = f"{start:%Y%m%d}", f"{end:%Y%m%d}"
    entries = [e for part in listed for e in part if a <= e[2] <= b]
    if not entries:
        return []
    if len(entries) > MAX_SHOTS * 2:
        raise PaftaError(f"Bu aralıkta {len(entries)} sahne var. Tarih aralığını kısalt ya da alanı küçült.")
    shots = [s for s in _each(_shot, entries, report, "Sahneler okunuyor") if s is not None and s.outline.intersects(area)]
    best = {}       # aynı sahne yeniden işlenmişse en yeni sürümü kalır
    for s in shots:
        key = re.sub(r"_\d+_L2A$", "", s.id)
        part = s.outline.intersection(area).area
        old = best.setdefault((key, round(part / max(area.area, 1e-12), 2)), s)
        if (s.baseline, s.id) > (old.baseline, old.id):
            best[key, round(part / max(area.area, 1e-12), 2)] = s
    days = {}
    for s in best.values():
        name = f"Sentinel-{s.id[1:3]}"
        days.setdefault((s.day, name), Day(s.day, name)).shots.append(s)
    for d in days.values():
        d.shots.sort(key=lambda s: -s.outline.intersection(area).area)
    out = _each(lambda d: _look(d, area), list(days.values()), report, "Alandaki bulut ölçülüyor")
    return sorted((d for d in out if d.cloud <= clouds and d.cover >= cover), key=lambda d: d.day, reverse=True)


def preview(day, area, size=420):
    """Alanın doğal renkli küçük görüntüsü (satır, sütun, 3)."""
    t, w, h, _ = _grid(day.shots[0], area, 10)
    k = max(1.0, max(w, h) / size)
    t, w, h, _ = _grid(day.shots[0], area, 10 * k)
    out = np.zeros((3, h, w), "uint8")
    for s in day.shots:
        a = _read(s, "TCI", day.shots[0].epsg, t, w, h, Resampling.average if k > 1.5 else Resampling.nearest, 3)
        out = np.where((out > 0).any(0), out, a)
    return np.moveaxis(out, 0, 2).astype("uint8").copy()


# --- indirme
def fetch(day, area, path, kind=KINDS[0], mask=True, cell=10.0, report=lambda t: None):
    """Günün görüntüsünü alana göre kesip indirir. 6 bantlı sonuç 0-1 arası yüzey yansımasıdır."""
    path = _target(path)
    if not 10 <= cell <= 1000:
        raise PaftaError("Hücre boyutu 10 ile 1000 metre arasında olmalı.")
    t, w, h, flat = _grid(day.shots[0], area, cell)
    if w * h > MAX_CELLS:
        raise PaftaError(f"Alan bu hücre boyutu için çok büyük ({w * h / 1e6:.0f} milyon hücre). Alanı küçült ya da hücreyi büyüt.")
    epsg, plain = day.shots[0].epsg, kind == KINDS[1]
    crs = rasterio.crs.CRS.from_epsg(epsg)
    keys = [] if plain else list(BANDS)
    prof = _profile(w, h, t, crs, "uint8", None, 3) if plain else _profile(w, h, t, crs, count=len(keys))
    blocks = [out for out, _, _ in _windows(w, h)]

    def one(win):
        bt = t @ rasterio.Affine.translation(win.col_off, win.row_off)
        bw, bh = int(win.width), int(win.height)
        full, ok = np.zeros((3 if plain else len(keys), bh, bw), "uint8" if plain else "float32"), np.zeros((bh, bw), bool)
        for s in day.shots:
            if ok.all():
                break
            q = _read(s, "SCL", epsg, bt, bw, bh, Resampling.nearest)
            new = (q > 0) & ~ok
            if not new.any():
                continue
            if plain:
                full = np.where(new, _read(s, "TCI", epsg, bt, bw, bh, count=3), full)
                ok |= new
                continue
            for i, a in enumerate(_bands(s, [BANDS[k] for k in keys], epsg, bt, bw, bh)):
                full[i] = np.where(new, np.clip((a.astype("float32") + s.shift) / 1e4, 0, 1.6), full[i])
                new &= a > 0
            ok |= new & ~cloud(q, "scl") if mask else new
        return win, full, ok
    # Yazma sırası önemsiz; aynı anda en çok birkaç parça bellekte durur
    gate, lock = threading.Semaphore(8), threading.Lock()
    try:
        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), rasterio.open(path, "w", **prof) as dst:
            def work(win):
                with gate:
                    got = one(win)
                with lock:
                    dst.write(got[1] if plain else np.where(got[2], got[1], NODATA).astype("float32"), window=win)
                    if plain:
                        dst.write_mask(got[2], window=win)
            _each(work, blocks, report, f"{day.day:%d.%m.%Y} indiriliyor")
            for i, k in enumerate(keys, 1):
                dst.set_band_description(i, NAMES[k])
            dst.update_tags(PAFTA_UYDU=f"{day.platform}; yüzey yansıması ürünü", TARIH=f"{day.day:%Y-%m-%d}", KAYNAK=f"{CREDIT} {day.day.year}")
    except BaseException:
        Path(path).unlink(missing_ok=True)
        raise
    layer = _finish(path)
    layer.name, layer.attribution = f"{day.platform} {day.day:%d.%m.%Y}", f"{CREDIT} {day.day.year}"
    return layer


def clearest(area, start, end, path, kind=KINDS[0], mask=True, cell=10.0, report=lambda t: None):
    """Tarih aralığının alanda en az bulutlu, en dolu gününü indirir."""
    days = search(area, start, end, 100, 1, report)
    if not days:
        raise PaftaError("Bu alan ve tarih aralığında görüntü yok.")
    day = max(days, key=lambda d: (round(d.cover * (100 - d.cloud) / 1e4, 2), d.day))
    if day.cloud > 95:
        raise PaftaError("Bu aralıkta alanın göründüğü bulutsuz bir gün yok. Aralığı genişlet.")
    return fetch(day, area, path, kind, mask, cell, report)


def _middle(stack, ok, share=.5):
    """Açık piksellerin sıralamadaki değeri (.5: ortanca, .25: ilk çeyrek); hiç açık olmayan yer boş (nan) kalır."""
    a = np.sort(np.where(ok[:, None], stack, np.nan), axis=0)       # boşlar sona gider
    n = ok.sum(0)
    at = np.maximum(n - 1, 0) * share
    low = np.floor(at).astype(int)
    part = at - low
    pick = lambda k: np.take_along_axis(a, np.broadcast_to(k[None, None], (1, *a.shape[1:])), 0)[0]
    return np.where(n > 0, pick(low) * (1 - part) + pick(np.minimum(low + 1, np.maximum(n - 1, 0))) * part, np.nan)


def composite(days, area, path, most=8, cell=10.0, keys=tuple(BANDS), report=lambda t: None, text="Bulutsuz görüntü", share=.5):
    """Birçok günün açık piksellerinden bulutsuz tek görüntü (ortanca). Hiç açık görünmeyen yer boş kalır."""
    path = _target(path)
    if not 10 <= cell <= 1000:
        raise PaftaError("Hücre boyutu 10 ile 1000 metre arasında olmalı.")
    if not days:
        raise PaftaError("Bu alan ve tarih aralığında görüntü yok.")
    use = sorted(days, key=lambda d: d.cover * (100 - d.cloud), reverse=True)[:most]
    lead = use[0].shots[0]
    t, w, h, _ = _grid(lead, area, cell)
    if w * h > MAX_CELLS:
        raise PaftaError(f"Alan bu hücre boyutu için çok büyük ({w * h / 1e6:.0f} milyon hücre). Alanı küçült ya da hücreyi büyüt.")
    prof = _profile(w, h, t, rasterio.crs.CRS.from_epsg(lead.epsg), count=len(keys))
    lock, gate = threading.Lock(), threading.Semaphore(4)

    def work(win):
        with gate:
            bt, bw, bh = t @ rasterio.Affine.translation(win.col_off, win.row_off), int(win.width), int(win.height)
            def one(day):
                full, ok = np.zeros((len(keys), bh, bw), "float32"), np.zeros((bh, bw), bool)
                for s in day.shots:
                    try:
                        q = _read(s, "SCL", lead.epsg, bt, bw, bh, Resampling.nearest)
                        new = ~cloud(q, "scl") & ~ok
                        if not new.any():
                            continue
                        got = np.stack(_bands(s, [BANDS[k] for k in keys], lead.epsg, bt, bw, bh))
                    except Missing:
                        continue
                    new &= (got > 0).all(0)
                    full = np.where(new, np.clip((got.astype("float32") + s.shift) / 1e4, 0, 1.6), full)
                    ok |= new
                return full, ok
            with ThreadPoolExecutor(4) as inner:
                got = [(a, ok) for a, ok in inner.map(one, use) if ok.any()]
            res = _middle(np.stack([a for a, _ in got]), np.stack([ok for _, ok in got]), share) if got else np.full((len(keys), bh, bw), np.nan)
        with lock:
            dst.write(np.where(np.isfinite(res), res, NODATA).astype("float32"), window=win)
    try:
        with rasterio.open(path, "w", **prof) as dst:
            _each(work, [out for out, _, _ in _windows(w, h)], report, text)
            for i, k in enumerate(keys, 1):
                dst.set_band_description(i, NAMES[k])
            dst.update_tags(PAFTA_UYDU="Sentinel-2; yüzey yansıması, ortanca", TARIH=", ".join(sorted(f"{d.day:%Y-%m-%d}" for d in use)), KAYNAK=f"{CREDIT} {use[0].day.year}")
    except BaseException:
        Path(path).unlink(missing_ok=True)
        raise
    layer = _finish(path)
    layer.attribution = f"{CREDIT} {use[0].day.year}"
    return layer


# --- zaman grafiği
def smooth(days, values, weight, strength=2.0):
    """Whittaker düzleştirme: günlük eğri; ölçülmeyen günler komşularından gelir. Bulutun düşürdüğü değerlere az inanılır."""
    first, last = days.min(), days.max()
    n = int(last - first) + 1
    y, w = np.zeros(n), np.zeros(n)
    at = (days - first).astype(int)
    np.add.at(w, at, weight)
    np.add.at(y, at, weight * values)
    y = np.divide(y, w, out=np.zeros(n), where=w > 0)
    if n < 4:
        return first, np.interp(np.arange(n), at, values)
    d = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n))
    smoothness = 10 ** strength * (d.T @ d)
    use = w.copy()
    for _ in range(4):
        z = spsolve(sparse.csc_matrix(sparse.diags(use + 1e-9) + smoothness), use * y)
        use = np.where(y < z - .03, w * .25, w)
    return first, z


def series(layer, kind, start, end, name=None, clear=70.0, report=lambda t: None):
    """Her nesne için indeksin günlere göre ortalaması. (tablo, özet) döndürür."""
    g = layer.gdf
    if g is None or not len(g) or g.crs is None:
        raise PaftaError("Katman boş ya da koordinat sistemi yok.")
    if len(g) > 50:
        raise PaftaError("En çok 50 nesne için çizilir. Önce nesneleri seçip ayrı katman yap.")
    *need, fn = INDICES[kind]
    files = {n: BANDS["swir2" if n == "swir" and kind.startswith("NBR") else n] for n in need}
    ground = g.to_crs(4326).geometry
    points = ground.geom_type.isin(["Point", "MultiPoint"]).to_numpy()
    if points.any():        # nokta: çevresindeki 30 m'lik yer
        utm = g.estimate_utm_crs()
        ground = ground.where(~points, g.to_crs(utm).buffer(15).to_crs(4326))
    area = region(Layer("alan", gpd.GeoDataFrame(geometry=list(ground), crs=4326)))
    box = shapely.box(*area.bounds)
    if max(area.bounds[2] - area.bounds[0], area.bounds[3] - area.bounds[1]) > 1:
        raise PaftaError("Nesneler birbirinden çok uzak. Birbirine yakın olanlar için ayrı ayrı çalıştır.")
    names = [str(x) for x in g[name]] if name else [str(i + 1) for i in range(len(g))]
    if len(set(names)) < len(names):
        names = [f"{x} ({i + 1})" for i, x in enumerate(names)]
    days = search(box, start, end, 100, 1, report)

    def one(day):
        out = []
        for at, place in enumerate(ground):
            shot = next((s for s in day.shots if s.outline.contains(place)), None)
            if shot is None:
                continue
            t, w, h, flat = _grid(shot, place, 10.0)
            if w * h > 4e6:
                k = np.sqrt(w * h / 4e6)
                t, w, h, flat = _grid(shot, place, 10.0 * k)
            inside = geometry_mask([flat], (h, w), t, invert=True)
            if not inside.any():
                inside = geometry_mask([flat], (h, w), t, invert=True, all_touched=True)
            try:
                q = _read(shot, "SCL", shot.epsg, t, w, h, Resampling.nearest)
                data = {n: np.clip((_read(shot, files[n], shot.epsg, t, w, h).astype("float64") + shot.shift) / 1e4, 1e-4, 1.6) for n in need} if (~cloud(q, "scl", snow=True) & inside).any() else {}
            except Missing:
                continue
            good = inside & ~cloud(q, "scl", snow=True)
            share = 100 * good.sum() / inside.sum()
            if share < clear:
                continue
            with np.errstate(all="ignore"):
                v = np.asarray(fn(data), float)[good]
            v = v[np.isfinite(v)]
            if v.size:
                out.append((names[at], pd.Timestamp(day.day), float(v.mean()), float(v.std()), round(share, 1), day.platform))
        return out
    short = kind.split(" ")[0]
    rows = [r for part in _each(one, days, report, "Görüntüler ölçülüyor") for r in part]
    if not rows:
        raise PaftaError("Bu aralıkta nesnelerin açık göründüğü gün yok.")
    df = pd.DataFrame(rows, columns=["yer", "tarih", short, "sapma", "açık_%", "uydu"]).sort_values(["yer", "tarih"], ignore_index=True)
    df["düzgün"], brief = np.nan, []
    for place, part in df.groupby("yer"):
        d = (part["tarih"].astype("datetime64[s]").astype("int64") // 86400).to_numpy()
        first, z = smooth(d.astype(float), part[short].to_numpy(), part["açık_%"].to_numpy() / 100)
        df.loc[part.index, "düzgün"] = z[(d - first).astype(int)]
        top = int(np.argmax(z))
        brief.append((place, len(part), pd.Timestamp((first + top) * 86400, unit="s"), float(z[top]), float(z.min())))
    table = Layer(f"{short} zaman grafiği", gpd.GeoDataFrame(df, geometry=[None] * len(df)))
    return table, pd.DataFrame(brief, columns=["yer", "gün_sayısı", "en_yüksek_tarih", "en_yüksek", "en_düşük"])
