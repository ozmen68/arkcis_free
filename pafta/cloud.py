"""LiDAR nokta bulutu (.las, .laz): açma, zemin sınıflama, yükseklik modelleri, kesme ve süzme.

Dosyalar parça parça okunur; milyarlarca nokta belleğe alınmaz. Haritada seyreltilmiş bir örnek görünür,
araçlar ise dosyanın tamamını kullanır."""
import os
import re
import urllib.error
import urllib.request
from pathlib import Path

import geopandas as gpd
import laspy
import numpy as np
import shapely
from pyproj import CRS
from rasterio import features
from scipy import ndimage
from scipy.interpolate import LinearNDInterpolator

from . import raster
from .core import CLOUD_EXT as EXT
from .core import Layer, PaftaError, parse_crs

CHUNK = 2_000_000
SHOWN = 100_000
CLASSES = {0: "Sınıflanmamış", 1: "Atanmamış", 2: "Zemin", 3: "Alçak bitki", 4: "Orta bitki", 5: "Yüksek bitki", 6: "Bina", 7: "Gürültü (alçak)",
           8: "Model noktası", 9: "Su", 10: "Demiryolu", 11: "Yol", 12: "Örtüşme", 13: "Tel (koruma)", 14: "Tel (iletken)", 15: "Direk",
           16: "Bağlantı", 17: "Köprü", 18: "Gürültü (yüksek)"}
COLORS = {0: "#9aa3ad", 1: "#9aa3ad", 2: "#a9744f", 3: "#a8d08d", 4: "#5fa04e", 5: "#2f6b2f", 6: "#c2412c", 9: "#2f7fc1", 11: "#5a5f66", 17: "#8a63b8"}
NOISE = (7, 18)


def is_cloud(layer):
    return bool(layer.path) and Path(layer.path).suffix.lower() in EXT


def _reader(path):
    try:
        return laspy.open(str(path))
    except Exception as exc:
        raise PaftaError(f"Nokta bulutu açılamadı: {Path(path).name}\n{exc}") from exc


def crs_of(header):
    """Yatay koordinat sistemi; dosyada yoksa None."""
    try:
        crs = header.parse_crs()
    except Exception:       # bozuk ya da eksik kayıt dosyanın açılmasını engellemesin
        return None
    if crs is None:
        return None
    return CRS(crs.sub_crs_list[0]) if crs.is_compound else CRS(crs).to_2d()


def _chunks(path):
    with _reader(path) as f:
        for p in f.chunk_iterator(CHUNK):
            yield p


def _xyz(p):
    return np.column_stack([np.asarray(p.x), np.asarray(p.y), np.asarray(p.z)])


def sample(path, most=SHOWN):
    """Dosyadan eşit aralıklı en fazla `most` nokta: xyz, sınıf, şiddet, dönüş ve varsa renk; toplam sayı."""
    with _reader(path) as f:
        total = f.header.point_count
        every = max(1, int(np.ceil(total / most)))
        parts, seen = [], 0
        for p in f.chunk_iterator(CHUNK):
            k = np.arange((-seen) % every, len(p), every)
            seen += len(p)
            q = p[k]
            colour = np.column_stack([np.asarray(q.red), np.asarray(q.green), np.asarray(q.blue)]) if "red" in p.point_format.dimension_names else None
            parts.append((_xyz(q), np.asarray(q.classification), np.asarray(q.intensity), np.asarray(q.return_number), colour))
        header = f.header
    if not parts:
        raise PaftaError(f"{Path(path).name} dosyasında nokta yok.")
    xyz, kind, power, back = (np.concatenate([p[i] for p in parts]) for i in range(4))
    colour = np.concatenate([p[4] for p in parts]) if parts[0][4] is not None else None
    if colour is not None:      # kimi dosyalar 16 bitlik alana 8 bitlik renk yazar
        top = colour.max(initial=0)
        colour = None if top == 0 else (colour / (257 if top > 255 else 1)).astype("uint8")
    return {"xyz": xyz, "sınıf": kind.astype(int), "şiddet": power.astype(int), "dönüş": back.astype(int), "renk": colour, "toplam": total,
            "crs": crs_of(header)}


def open_cloud(path):
    s = sample(path)
    xyz = s["xyz"]
    gdf = gpd.GeoDataFrame({"z": xyz[:, 2], "sınıf": s["sınıf"], "şiddet": s["şiddet"], "dönüş": s["dönüş"]},
                           geometry=shapely.points(xyz), crs=s["crs"])
    name = Path(path).stem
    layer = Layer(name if len(gdf) == s["toplam"] else f"{name} ({s['toplam']:,} noktadan örnek)".replace(",", "."), gdf, geom_type="Point")
    layer.size = 2.5
    if xyz[:, 2].min() < xyz[:, 2].max():
        layer.graduate("z", n=7, ramp="Arazi" if "Arazi" in _ramps() else "Mavi")
    return layer


def _ramps():
    from . import symbology
    return symbology.RAMPS


def summary(path):
    """Sınıf başına nokta sayısı ve yükseklik aralığı."""
    count, low, high = np.zeros(256, "int64"), np.full(256, np.inf), np.full(256, -np.inf)
    for p in _chunks(path):
        k, z = np.asarray(p.classification).astype(int), np.asarray(p.z)
        count += np.bincount(k, minlength=256)
        np.minimum.at(low, k, z)
        np.maximum.at(high, k, z)
    k = np.flatnonzero(count)
    with _reader(path) as f:
        a, b = f.header.mins, f.header.maxs
    area = max((b[0] - a[0]) * (b[1] - a[1]), 1e-9)
    return gpd.GeoDataFrame({"sınıf": k, "ad": [CLASSES.get(int(v), f"Sınıf {v}") for v in k], "nokta": count[k], "yüzde": 100 * count[k] / count.sum(),
                             "z_en_az": low[k], "z_en_çok": high[k], "nokta_m2": count[k] / area}, geometry=[None] * len(k))


# --- raster ------------------------------------------------------------------------
def fill_gaps(z, reach=None):
    """Boş hücreleri çevrelerindeki değerlerden üçgenlerle doldurur. reach: en fazla kaç hücre uzağa kadar."""
    known = np.isfinite(z)
    if known.all() or not known.any():
        return z
    want = ~known
    if reach is not None:
        want &= ndimage.distance_transform_edt(want) <= reach
    if not want.any():
        return z
    # Karşılıklı iki komşusu dolu olan tek tük boşluklar: eğimli düzlemde de doğru sonucu verir ve üçgenlemeyi küçültür
    z = z.copy()
    for _ in range(2):
        big = np.pad(z, 1, constant_values=np.nan)
        pairs = [(big[1 + a:big.shape[0] - 1 + a, 1 + b:big.shape[1] - 1 + b] + big[1 - a:big.shape[0] - 1 - a, 1 - b:big.shape[1] - 1 - b]) / 2
                 for a, b in ((0, 1), (1, 0), (1, 1), (1, -1))]
        have = [np.isfinite(q) for q in pairs]
        count = sum(h.astype("uint8") for h in have)
        fix = want & (count > 0)
        if not fix.any():
            break
        z[fix] = sum(np.where(h, q, 0) for h, q in zip(have, pairs))[fix] / count[fix]
        want &= ~fix
    if not want.any():
        return z
    known = np.isfinite(z)
    near = ndimage.distance_transform_edt(~known, return_distances=False, return_indices=True)
    out = z.copy()
    out[want] = z[tuple(near[:, want])]
    rim = known & ndimage.binary_dilation(~known, np.ones((3, 3)))
    r, c = np.nonzero(rim)
    if len(r) > 3 and np.ptp(r) and np.ptp(c):
        q = np.column_stack(np.nonzero(want)).astype(float)
        v = LinearNDInterpolator(np.column_stack([r, c]).astype(float), z[rim])(q)
        ok = np.isfinite(v)
        q = q[ok].astype(int)
        out[q[:, 0], q[:, 1]] = v[ok]
    return out


def _frame(path, cell):
    with _reader(path) as f:
        h = f.header
        if not h.point_count:
            raise PaftaError(f"{Path(path).name} dosyasında nokta yok.")
        return *raster._grid((h.mins[0], h.mins[1], h.maxs[0] + cell * 1e-6, h.maxs[1] + cell * 1e-6), cell), crs_of(h)


def _cells(p, t, w, h):
    c = np.clip(((np.asarray(p.x) - t.c) / t.a).astype(int), 0, w - 1)
    r = np.clip(((np.asarray(p.y) - t.f) / t.e).astype(int), 0, h - 1)
    return r * w + c


def grid(path, cell, stat="mean", classes=None, drop=NOISE, value="z"):
    """Hücre başına en küçük, en büyük, ortalama ya da sayı."""
    t, w, h, crs = _frame(path, cell)
    if stat in ("min", "max"):
        out = np.full(w * h, np.inf if stat == "min" else -np.inf)
    else:
        out = np.zeros(w * h)
    count = np.zeros(w * h, "int64")
    for p in _chunks(path):
        kind = np.asarray(p.classification)
        ok = np.isin(kind, classes) if classes is not None else ~np.isin(kind, drop)
        p = p[ok]
        if not len(p):
            continue
        k, v = _cells(p, t, w, h), np.asarray(getattr(p, value)).astype(float)
        count += np.bincount(k, minlength=w * h)
        if stat == "min":
            np.minimum.at(out, k, v)
        elif stat == "max":
            np.maximum.at(out, k, v)
        elif stat == "mean":
            out += np.bincount(k, v, w * h)
    if not count.any():
        raise PaftaError("Seçilen sınıfta nokta yok. Zemin için önce “Zemini ayır” aracını çalıştır.")
    if stat == "count":
        out = count.astype(float)
    elif stat == "mean":
        out = np.divide(out, count, out=np.full(w * h, np.nan), where=count > 0)
    out = np.where(count > 0, out, 0 if stat == "count" else np.nan)
    return out.reshape(h, w), t, crs


MODELS = {"Zemin (sayısal arazi modeli)": "dtm", "Yüzey (bina ve ağaçlar dahil)": "dsm", "Zeminden yükseklik": "height",
          "Nokta yoğunluğu (nokta/m²)": "density", "Şiddet": "intensity"}


def model(path, out, cell=1.0, what="dtm", gap=20.0):
    """gap: bundan (m) geniş boşluklar doldurulmaz."""
    reach = max(gap / cell, 0)
    if what == "density":
        z, t, crs = grid(path, cell, "count", drop=())
        z = z / cell**2
    elif what == "intensity":
        z, t, crs = grid(path, cell, "mean", value="intensity")
    else:
        top = None
        if what in ("dsm", "height"):
            top, t, crs = grid(path, cell, "max")
            top = fill_gaps(top, min(reach, 3))      # yüzeyde yalnızca küçük boşluklar kapanır
        if what in ("dtm", "height"):
            z, t, crs = grid(path, cell, "mean", [2])
            z = fill_gaps(z, reach)
        z = top if what == "dsm" else np.maximum(top - z, 0) if what == "height" else z
    return raster._write(raster._target(out), z, t, crs)


# --- zemin ---------------------------------------------------------------------------
def ground_surface(path, cell=1.0, slope=0.15, window=18.0):
    """Basit biçimsel süzgeç (SMRF; Pingel ve ark. 2013): giderek büyüyen pencereyle açma, eğimden hızlı yükselenleri zeminden çıkarır."""
    low, t, crs = grid(path, cell, "min")
    empty = ~np.isfinite(low)
    z = fill_gaps(low)
    # Zeminin çok altında kalan tek tük hatalı noktalar bütün çevresini bozmasın
    pit = ndimage.grey_closing(z, footprint=np.ones((5, 5))) - z > 5 * cell
    if pit.any():
        z = fill_gaps(np.where(pit, np.nan, z))
    flat, thing = z, np.zeros(z.shape, bool)
    for r in range(1, max(1, int(np.ceil(window / cell))) + 1):
        y, x = np.ogrid[-r:r + 1, -r:r + 1]
        opened = ndimage.grey_erosion(flat, footprint=x**2 + y**2 <= r * r) if r < 4 else _disk(flat, r, np.minimum)
        opened = ndimage.grey_dilation(opened, footprint=x**2 + y**2 <= r * r) if r < 4 else _disk(opened, r, np.maximum)
        thing |= flat - opened > slope * r * cell
        flat = opened
    bare = np.where(thing | empty | pit, np.nan, z)
    if not np.isfinite(bare).any():
        raise PaftaError("Zemin bulunamadı. Eğim değerini büyüt.")
    return fill_gaps(bare), t, crs


def _disk(z, r, fn):
    """Büyük pencerede hızlı açma: sekizgen, yatay-dikey ve çapraz çizgilerin birleşimidir."""
    a = max(1, int(round(r * 0.41)))
    size = 2 * a + 1
    line = ndimage.minimum_filter1d if fn is np.minimum else ndimage.maximum_filter1d
    out = line(line(z, size, axis=0), size, axis=1)
    k = max(0, int(round((r - a) / 2)))
    return _diagonal(_diagonal(out, k, fn), k, fn, True) if k else out


def _diagonal(z, k, fn, other=False):
    """Çapraz doğrultuda -k..k penceresinin en küçüğü ya da en büyüğü. Pencere her adımda ikiye katlanır."""
    h, w = z.shape
    z = z[:, ::-1] if other else z
    out = np.pad(z, k, constant_values=np.inf if fn is np.minimum else -np.inf)
    have, size = 1, 2 * k + 1
    while have < size:
        step = min(have, size - have)
        new = out.copy()
        fn(out[:-step, :-step], out[step:, step:], out=new[:-step, :-step])
        out, have = new, have + step
    out = out[:h, :w]
    return out[:, ::-1] if other else out


def _bilinear(z, t, x, y):
    return ndimage.map_coordinates(z, [(y - t.f) / t.e - 0.5, (x - t.c) / t.a - 0.5], order=1, mode="nearest")


def _copy(path, out, change, crs=None):
    """Noktaları `change(parça) -> parça` işlevinden geçirip yeni dosyaya yazar. Yarım dosya bırakmaz."""
    out, path = Path(out), Path(path)
    if out.suffix.lower() not in EXT:
        raise PaftaError("Çıktı dosyasının uzantısı .laz ya da .las olmalı.")
    if out.exists():
        raise PaftaError(f"{out.name} zaten var. Başka bir ad seç.")
    if not out.is_absolute() or not out.parent.is_dir():
        raise PaftaError("Çıktı dosyasının tam yolunu yaz.")
    part, count = out.with_name(f".{out.stem}.{os.getpid()}{out.suffix}"), 0
    try:
        with _reader(path) as src:
            header = src.header
            if crs is not None:
                header.add_crs(crs)
            with laspy.open(str(part), mode="w", header=header, do_compress=out.suffix.lower() == ".laz") as dst:
                for p in src.chunk_iterator(CHUNK):
                    p = change(p)
                    if len(p):
                        dst.write_points(p)
                        count += len(p)
        if not count:
            raise PaftaError("Koşula uyan nokta yok.")
        os.replace(part, out)
    except OSError as exc:
        raise PaftaError(f"Nokta bulutu yazılamadı: {out}\n{exc}") from exc
    finally:
        part.unlink(missing_ok=True)
    layer = open_cloud(out)
    layer.path = str(out)
    return layer


def classify(path, out, cell=1.0, slope=0.15, window=18.0, height=0.5, plants=False):
    """Zemin noktalarını 2, diğerlerini 1 yapar; istenirse zeminden yüksekliğe göre 3, 4, 5 verir. Su ve gürültü sınıfları korunur."""
    if min(cell, slope, window, height) <= 0:
        raise PaftaError("Değerlerin hepsi sıfırdan büyük olmalı.")
    z, t, _ = ground_surface(path, cell, slope, window)
    gy, gx = np.gradient(z, cell) if min(z.shape) > 1 else (np.zeros(z.shape),) * 2
    steep = np.hypot(gx, gy)

    def change(p):
        x, y, h = _xyz(p).T
        above = h - _bilinear(z, t, x, y)
        near = height + 1.25 * cell / 2 * _bilinear(steep, t, x, y)
        old = np.asarray(p.classification)
        new = np.where(np.abs(above) <= near, 2, 1)
        if plants:
            new = np.where((new == 1) & (above > near), np.select([above < 0.5, above < 2], [3, 4], 5), new)
        p.classification = np.where(np.isin(old, (*NOISE, 9)), old, new).astype("uint8")
        return p
    return _copy(path, out, change)


def extract(path, out, classes="", area=None, every=1):
    """Sınıfa, alana göre süzer; her n. noktayı alır."""
    try:
        want = [int(v) for v in str(classes).replace(";", ",").split(",") if v.strip()]
    except ValueError:
        raise PaftaError("Sınıf numaralarını virgülle yaz. Örnek: 2, 6") from None
    every, shape = int(every), None
    if every < 1:
        raise PaftaError("Seyreltme en az 1 olmalı.")
    if area is not None:
        with _reader(path) as f:
            crs = crs_of(f.header)
        g = area.subset()
        shape = shapely.union_all((g.to_crs(crs) if crs is not None and g.crs is not None else g).geometry.values)
        shapely.prepare(shape)
    seen = [0]

    def change(p):
        ok = np.zeros(len(p), bool)
        ok[(-seen[0]) % every::every] = True
        seen[0] += len(p)
        if want:
            ok &= np.isin(np.asarray(p.classification), want)
        if shape is not None and ok.any():
            k = np.flatnonzero(ok)
            ok[k] = shapely.contains_xy(shape, np.asarray(p.x)[k], np.asarray(p.y)[k])
        return p[ok]
    return _copy(path, out, change)


def buildings(path, cell=1.0, least=20.0):
    """Bina sınıfındaki (6) noktalardan taban alanları; zeminden yükseklikleriyle."""
    top, t, crs = grid(path, cell, "max", [6])
    base, _, _ = grid(path, cell, "mean", [2])
    base = fill_gaps(base)
    mask = ndimage.binary_closing(np.isfinite(top), np.ones((3, 3)))
    mask = ndimage.binary_opening(mask | np.isfinite(top), np.ones((2, 2)))
    lab, n = ndimage.label(mask, np.ones((3, 3)))
    if not n:
        raise PaftaError("Bina bulunamadı.")
    k = np.arange(1, n + 1)
    inside = np.isfinite(top)
    roof = ndimage.median(top[inside], lab[inside], k)
    ground = ndimage.median(base, lab, k)
    shapes = [(shapely.geometry.shape(g), int(v)) for g, v in features.shapes(lab.astype("int32"), mask=mask, connectivity=8, transform=t)]
    rows = [(g.simplify(cell * 1.2), v) for g, v in shapes if g.area >= least]
    if not rows:
        raise PaftaError("Bu büyüklükte bina bulunamadı.")
    v = np.array([v for _, v in rows]) - 1
    return gpd.GeoDataFrame({"zemin_z": ground[v], "çatı_z": roof[v], "yükseklik": roof[v] - ground[v], "alan_m2": [g.area for g, _ in rows]},
                            geometry=[g for g, _ in rows], crs=crs)


def set_crs(path, out, text):
    """Koordinat sistemi yazılmamış dosyaya sistem ekler; koordinatları değiştirmez."""
    return _copy(path, out, lambda p: p, parse_crs(text))


# --- COPC: yalnızca gereken yeri okuma
class _Remote:
    """İnternetteki dosyanın istenen baytları. laspy'nin beklediği dosya arayüzü."""

    def __init__(self, url):
        self.url, self.at, self.taken = url, 0, 0

    def seek(self, at, whence=0):
        if whence == 2:
            raise OSError("Dosyanın sonundan okunamaz.")
        self.at = at + (self.at if whence == 1 else 0)
        return self.at

    def tell(self):
        return self.at

    def read(self, n=-1):
        if n == 0:
            return b""
        got = self.part(self.at, n if n > 0 else 65536)
        self.at += len(got)
        return got

    def part(self, at, n):
        ask = urllib.request.Request(self.url, headers={"User-Agent": "Pafta", "Range": f"bytes={at}-{at + n - 1}"})
        error = None
        for _ in range(3):
            try:
                with urllib.request.urlopen(ask, timeout=30) as r:
                    if r.status != 206:
                        raise PaftaError("Sunucu dosyayı parça parça vermiyor. Dosyayı indirip bilgisayarından aç.")
                    got = r.read(n + 1)
                    self.taken += len(got)
                    return got[:n]
            except urllib.error.HTTPError as exc:
                raise PaftaError(f"Dosya alınamadı ({exc.code}): {self.url[:120]}") from exc
            except OSError as exc:
                error = exc
        raise PaftaError(f"İnternetten okunamadı: {error}")

    def close(self):
        pass


def copc(source, out, area, spacing=0.0, most=60_000_000):
    """COPC dosyasının (yerel ya da internet adresi) yalnızca `area` içindeki noktalarını yeni dosyaya yazar. spacing: istenen nokta aralığı (dosya birimi; 0: hepsi)."""
    from laspy.copc import Bounds, CopcReader
    source, out = str(source).strip().strip('"'), Path(out)
    remote = re.match(r"https?://", source, re.I)
    if out.suffix.lower() not in EXT or not out.is_absolute() or not out.parent.is_dir():
        raise PaftaError("Çıktı için .laz ya da .las uzantılı tam bir dosya yolu yaz.")
    if out.exists():
        raise PaftaError(f"{out.name} zaten var. Başka bir ad seç.")
    if spacing < 0:
        raise PaftaError("Nokta aralığı eksi olamaz.")
    part = out.with_name(f".{out.stem}.{os.getpid()}{out.suffix}")
    try:
        with CopcReader(_Remote(source)) if remote else CopcReader.open(source) as r:
            crs, g = crs_of(r.header), area.subset()
            if crs is not None and g.crs is not None:
                g = g.to_crs(crs)
            shape = shapely.union_all(g.geometry.values)
            x0, y0, x1, y1 = shape.bounds
            low, high = r.header.mins, r.header.maxs
            if x1 < low[0] or x0 > high[0] or y1 < low[1] or y0 > high[1]:
                raise PaftaError("Çalışma alanı nokta bulutunun dışında." + ("" if crs is not None else " Dosyada koordinat sistemi yazmıyor; alan dosyanın koordinatlarında olmalı."))
            box = Bounds(mins=np.array([x0, y0]), maxs=np.array([x1, y1]))
            p = r.query(bounds=box, resolution=spacing or None)
            if len(p) > most:
                raise PaftaError(f"Bu alanda {len(p) / 1e6:.0f} milyon nokta var. Alanı küçült ya da nokta aralığını artır.")
            shapely.prepare(shape)
            p = p[shapely.contains_xy(shape, np.asarray(p.x), np.asarray(p.y))] if len(p) else p
            if not len(p):
                raise PaftaError("Çalışma alanında nokta yok.")
            header = laspy.LasHeader(point_format=r.header.point_format, version=r.header.version)
            header.scales, header.offsets = r.header.scales, r.header.offsets
            header.global_encoding = r.header.global_encoding
            for v in r.header.vlrs:
                if v.user_id == "LASF_Projection":
                    header.vlrs.append(v)
            with laspy.open(str(part), mode="w", header=header, do_compress=out.suffix.lower() == ".laz") as dst:
                dst.write_points(p)
        os.replace(part, out)
    except PaftaError:
        raise
    except MemoryError as exc:
        raise PaftaError("Bu alan belleğe sığmadı. Alanı küçült ya da nokta aralığını artır.") from exc
    except Exception as exc:
        raise PaftaError(f"COPC olarak okunamadı. Dosya .copc.laz biçiminde olmalı.\n{exc}") from exc
    finally:
        part.unlink(missing_ok=True)
