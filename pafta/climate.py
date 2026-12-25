"""İklim ve hava verisi: NetCDF ve GRIB dosyalarını zamanlı rastere çevirme, dönemlere göre özetleme, yerlerin zaman serisi.

Çevrilen raster bir GeoTIFF'tir; her bandı bir tarihtir ve tarihler PAFTA_ZAMAN etiketinde durur."""
import atexit
import json
import os
import re
import shutil
import tempfile
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio.errors import NotGeoreferencedWarning
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from rasterio.windows import Window

from .core import CRS, PaftaError

EXT = {".nc", ".nc4", ".cdf", ".grib", ".grib2", ".grb", ".grb2"}
MAX_CELLS, MAX_VALUES = 100_000_000, 4_000_000_000
PERIODS = {"Gün": "D", "Ay": "M", "Mevsim": "Q-NOV", "Yıl": "Y", "Yılın ayları (uzun yıllar)": None, "Bütün dönem": None}
HOW = ["ortalama", "toplam", "en düşük", "en yüksek"]
MONTHS = ["Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık"]
UNITS = {"degK": "K", "kelvin": "K", "Kelvin": "K", "degC": "°C", "C": "°C", "celsius": "°C", "Celsius": "°C", "degrees_C": "°C", "deg_C": "°C"}


class Variable:
    """Dosyadaki bir değişkenin tek düzeyi: bantları, tarihleri ve birimi."""

    def __init__(self, source, name, title, unit, level, bands, times):
        self.source, self.name, self.title, self.unit, self.level, self.bands, self.times = source, name, title, unit, level, bands, times

    @property
    def text(self):
        out = self.title or self.name
        if self.level:
            out += f" ({self.level})"
        if self.unit:
            out += f" [{self.unit}]"
        if self.times is not None and len(self.times) > 1:
            a, b = self.times[0], self.times[-1]
            out += f", {len(self.times)} zaman, {a:%d.%m.%Y} - {b:%d.%m.%Y}"
        elif len(self.bands) > 1:
            out += f", {len(self.bands)} bant"
        return out


def _ansi(path):
    """NetCDF okuyucusu Windows'ta dosya adını sistemin harf kümesiyle ister; ad ona sığıyor mu?"""
    if os.name != "nt":
        return True
    try:
        str(path).encode("mbcs")
    except UnicodeEncodeError:
        return False
    return True


_copies = {}


def _reachable(path):
    """Adı okunamayacak dosyanın geçici eşi; program kapanınca silinir."""
    path = Path(path)
    if path.suffix.lower() not in (".nc", ".nc4", ".cdf") or _ansi(path):
        return path
    info = path.stat()
    key = (str(path), info.st_mtime_ns, info.st_size)
    if key not in _copies:
        base = next((f for f in (tempfile.gettempdir(), os.environ.get("PUBLIC"), os.environ.get("ProgramData")) if f and _ansi(f)), None)
        try:
            folder = tempfile.mkdtemp(prefix="pafta_", dir=base)
            atexit.register(shutil.rmtree, folder, True)
            _copies[key] = Path(shutil.copyfile(path, Path(folder) / f"veri{path.suffix.lower()}"))
        except OSError as exc:
            raise PaftaError(f"{path.name} okunamadı. Dosyayı adı ve klasörü Türkçe harf içermeyen bir yere kopyalayıp yeniden dene.\n{exc}") from exc
    return _copies[key]


def _open(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        try:
            return rasterio.open(path)
        except rasterio.errors.RasterioError as exc:
            raise PaftaError(f"Veri okunamadı: {Path(str(path)).name}\n{exc}") from exc


def _list(text):
    return [v.strip() for v in str(text).strip().strip("{}").split(",") if v.strip()]


def decode(values, units, calendar="standard"):
    """“hours since 1900-01-01” biçimindeki sayıları tarihe çevirir; artık yılsız ve 360 günlü takvimleri de tanır. Çevrilemezse None."""
    m = re.match(r"\s*(\w+?)s?\s+since\s+(-?\d{1,4})-(\d{1,2})-(\d{1,2})(?:[T ]+(\d{1,2})(?::(\d{1,2}))?(?::(\d{1,2}(?:\.\d+)?))?)?", str(units), re.I)
    size = m and {"second": 1, "sec": 1, "minute": 60, "min": 60, "hour": 3600, "hr": 3600, "h": 3600, "day": 86400, "d": 86400, "month": 0, "year": -1}.get(m[1].lower())
    if size is None or not m:
        return None
    y, mo, d = int(m[2]), int(m[3]), int(m[4])
    base = int(m[5] or 0) * 3600 + int(m[6] or 0) * 60 + float(m[7] or 0)
    v = np.asarray(values, "float64")
    calendar = str(calendar or "standard").lower()
    try:
        if size <= 0:                       # ay ve yıl: takvim adımı
            whole = np.floor(v * (1 if size == 0 else 12) + 1e-9).astype(int) + y * 12 + mo - 1
            return pd.DatetimeIndex([pd.Timestamp(year=int(w // 12), month=int(w % 12) + 1, day=min(d, 28)) for w in whole])
        secs = np.round(v * size + base).astype("int64")
        days, rest = np.divmod(secs, 86400)
        if calendar in ("noleap", "365_day"):
            start = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30])
            days = days + y * 365 + start[mo - 1] + min(d, 28 if mo == 2 else 31) - 1
            year, day = np.divmod(days, 365)
            month = np.searchsorted(start, day, "right")
            dates = [pd.Timestamp(year=int(a), month=int(b), day=int(c) + 1) for a, b, c in zip(year, month, day - start[month - 1])]
        elif calendar == "360_day":
            days = days + (y * 12 + mo - 1) * 30 + d - 1
            dates = [pd.Timestamp(year=int(n // 360), month=int(n % 360 // 30) + 1, day=1) + pd.Timedelta(days=int(min(n % 30, 27 if n % 360 // 30 == 1 else 29))) for n in days]
        elif calendar in ("standard", "gregorian", "proleptic_gregorian", "none", ""):
            first = np.datetime64(f"{y:04d}-{mo:02d}-{d:02d}", "D")
            if calendar != "proleptic_gregorian" and first < np.datetime64("1582-10-15"):       # eski takvimle başlayan sayım
                a = (14 - mo) // 12
                julian = d + (153 * (mo + 12 * a - 3) + 2) // 5 + 365 * (y + 4800 - a) + (y + 4800 - a) // 4 - 32083
                first = np.datetime64("1970-01-01", "D") + np.timedelta64(julian - 2440588, "D")
            dates = first + days.astype("timedelta64[D]")
        else:
            return None
        return pd.DatetimeIndex(np.asarray(dates, "datetime64[s]")) + pd.to_timedelta(rest, unit="s")
    except (ValueError, OverflowError, pd.errors.OutOfBoundsDatetime):
        return None


RAW = {"GRIB_NORMALIZE_UNITS": "NO"}        # GDAL GRIB1'de birimi °C yazıp değeri Kelvin bırakıyor; çevirmeyi biz yaparız


@rasterio.env.ensure_env
def variables(path):
    """Dosyadaki haritaya dökülebilir değişkenler."""
    rasterio.env.setenv(**RAW)
    given, path = Path(path), _reachable(path)
    with _open(path) as src:
        grib, subs = src.driver == "GRIB", src.subdatasets
    out = _grib(path) if grib else [v for s in (subs or [str(path)]) for v in _netcdf(s)]
    if not out:
        raise PaftaError(f"{given.name} içinde haritaya dökülebilecek değişken bulunamadı.")
    return out


def _grib(path):
    groups = {}
    with _open(path) as src:
        for b in src.indexes:
            t = src.tags(b)
            groups.setdefault((t.get("GRIB_ELEMENT", "?"), t.get("GRIB_SHORT_NAME", "")), []).append((b, t))
    out = []
    for (name, level), items in groups.items():
        when = [re.match(r"\s*(-?\d+)", t.get("GRIB_VALID_TIME", "")) for _, t in items]
        times = pd.DatetimeIndex(pd.to_datetime([int(m[1]) for m in when], unit="s")) if all(when) else None
        t = items[0][1]
        unit = t.get("GRIB_UNIT", "").strip("[]")
        title = re.sub(r"\s*\[.*\]\s*$", "", t.get("GRIB_COMMENT", "")) or name
        order = np.argsort(times, kind="stable") if times is not None else range(len(items))
        out.append(Variable(str(path), name, title, UNITS.get(unit, unit), "" if level.endswith("-SFC") else level, [items[i][0] for i in order], times[order] if times is not None else None))
    return out


def _netcdf(source):
    with _open(source) as src:
        placed = not src.transform.is_identity or "GEOLOCATION" in src.tag_namespaces()
        if not placed or min(src.shape) < 2:
            return []
        t, b = src.tags(), src.tags(1)
        dims = _list(t.get("NETCDF_DIM_EXTRA", ""))
        each = {d: [] for d in dims}
        if dims:
            sizes = {d: _list(t.get(f"NETCDF_DIM_{d}_VALUES", "")) for d in dims}
            counts = [len(sizes[d]) for d in dims]
            if all(counts) and int(np.prod(counts)) == src.count:       # bant bant sormadan: son boyut en hızlı döner
                grid = np.unravel_index(np.arange(src.count), counts)
                each = {d: [sizes[d][i] for i in g] for d, g in zip(dims, grid)}
            else:
                for i in src.indexes:
                    tags = src.tags(i)
                    for d in dims:
                        each[d].append(tags.get(f"NETCDF_DIM_{d}", ""))
        count = src.count
    clock = next((d for d in dims if " since " in t.get(f"{d}#units", "")), None)
    times = None
    if clock:
        try:
            times = decode([float(v) for v in each[clock]], t[f"{clock}#units"], t.get(f"{clock}#calendar"))
        except ValueError:
            pass
    others = [d for d in dims if d != clock or times is None]
    level = [", ".join(f"{d} {each[d][i]}{' ' + u if (u := t.get(f'{d}#units', '')) and 'since' not in u else ''}" for d in others) for i in range(count)]
    name = b.get("NETCDF_VARNAME") or str(source).rsplit(":", 1)[-1]
    unit = b.get("units", "")
    out = []
    for text in dict.fromkeys(level):
        at = [i for i, x in enumerate(level) if x == text]
        when = times[at] if times is not None else None
        if when is not None and not when.is_monotonic_increasing:
            order = np.argsort(when, kind="stable")
            at, when = [at[i] for i in order], when[order]
        out.append(Variable(source, name, b.get("long_name") or b.get("standard_name") or name, UNITS.get(unit, unit), text, [i + 1 for i in at], when))
    return out


# --- rastere çevirme ------------------------------------------------------------
def _curved(src):
    """Eğri ızgaranın (iki boyutlu enlem ve boylam) düz ızgarası: (boylam, enlem, dönüşüm, yükseklik, genişlik)."""
    g = src.tags(ns="GEOLOCATION")
    axes = []
    for k in ("X", "Y"):
        with _open(g[f"{k}_DATASET"]) as s:
            axes.append(s.read(int(g.get(f"{k}_BAND", 1)), masked=True).astype("float64").filled(np.nan))
    x, y = axes
    x = np.where(x > 180, x - 360, x)
    w, s, e, n = np.nanmin(x), np.nanmin(y), np.nanmax(x), np.nanmax(y)
    cell = float(np.nanmedian(np.hypot(np.diff(y, axis=0)[:, :-1], np.diff(x, axis=0)[:, :-1] * np.cos(np.radians(y[:-1, :-1])))))
    if not np.isfinite(cell) or cell <= 0:
        raise PaftaError("Izgaranın enlem ve boylamları okunamadı.")
    return x, y, from_origin(w - cell / 2, n + cell / 2, cell, cell), int(np.ceil((n - s) / cell)) + 1, int(np.ceil((e - w) / cell)) + 1


class _Grid:
    """Kaynağın düz, kuzeyi yukarıda ve -180/180 boylamlı görünüşü; istenirse alana kırpılmış."""

    def __init__(self, src, area=None):
        self.src, self.curve = src, None
        if src.transform.is_identity and "GEOLOCATION" in src.tag_namespaces():
            x, y, tf, h, w = _curved(src)
            self.curve, self.crs, self.transform, self.shape = (x, y), CRS.from_epsg(4326), tf, (h, w)
            self.pieces, self.flip = None, False
            return
        t, h, w = src.transform, src.height, src.width
        if t.b or t.d:
            raise PaftaError("Döndürülmüş ızgara desteklenmiyor.")
        crs = CRS.from_user_input(src.crs) if src.crs else None
        degrees = crs.is_geographic if crs else -361 <= t.c and t.c + w * t.a <= 541 and max(abs(t.f), abs(t.f + h * t.e)) <= 91
        self.crs = CRS.from_epsg(4326) if degrees else crs
        self.flip = t.e > 0
        top, dy, left = t.f + (h * t.e if self.flip else 0), abs(t.e), t.c
        pieces = [(0, w)]
        if degrees:
            if left >= 180 - t.a:
                left -= 360
            elif left + w * t.a > 180 + t.a * .75:
                k = int(np.ceil((180 - left) / t.a - .5))       # 180. boylamı aşan sütunlar batıya geçer
                if abs(w * t.a - 360) < t.a:
                    pieces, left = [(k, w - k), (0, k)], left + k * t.a - 360
        r0, r1, c0, c1 = 0, h, 0, w
        if area is not None:
            a, s, b, n = area
            c0, c1 = max(0, int(np.floor((a - left) / t.a))), min(w, int(np.ceil((b - left) / t.a)))
            r0, r1 = max(0, int(np.floor((top - n) / dy))), min(h, int(np.ceil((top - s) / dy)))
            if c1 <= c0 or r1 <= r0:
                raise PaftaError("Seçilen alan bu verinin dışında kalıyor.")
        self.transform = from_origin(left + c0 * t.a, top - r0 * dy, t.a, dy)
        self.shape = (r1 - r0, c1 - c0)
        self.rows, self.pieces, at = (h - r1 if self.flip else r0), [], 0
        for off, n in pieces:
            lo, hi = max(c0, at), min(c1, at + n)
            if hi > lo:
                self.pieces.append((off + lo - at, hi - lo))
            at += n

    def read(self, band):
        src = self.src
        if self.curve:
            a = self._scaled(src.read(band, masked=True), band)
            out = np.full(self.shape, np.nan, "float32")
            reproject(a, out, src_geoloc_array=self.curve, src_crs=CRS.from_epsg(4326), dst_transform=self.transform, dst_crs=CRS.from_epsg(4326),
                      src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.bilinear)
            return out
        parts = [src.read(band, window=Window(c, self.rows, n, self.shape[0]), masked=True) for c, n in self.pieces]
        a = self._scaled(np.ma.concatenate(parts, axis=1), band)
        return a[::-1] if self.flip else a

    def _scaled(self, a, band):
        out = a.astype("float64") * (self.src.scales[band - 1] or 1) + (self.src.offsets[band - 1] or 0)
        out = out.filled(np.nan).astype("float32")
        out[np.abs(out) > 9e30] = np.nan        # boş değeri bildirilmemiş dosyalar
        return out


def _profile(shape, crs, transform, count):
    return {"driver": "GTiff", "dtype": "float32", "count": count, "height": shape[0], "width": shape[1], "crs": crs, "transform": transform, "nodata": np.nan,
            "compress": "deflate", "predictor": 3, "tiled": True, "blockxsize": 256, "blockysize": 256, "interleave": "band", "bigtiff": "if_safer"}


def label(t):
    return f"{t:%d.%m.%Y}" if t == t.normalize() else f"{t:%d.%m.%Y %H:%M}"


def _tag(dst, unit, times=None, title=""):
    tags = {"PAFTA_BIRIM": unit, "PAFTA_AD": title}
    if times is not None:
        tags["PAFTA_ZAMAN"] = json.dumps([t.isoformat() for t in times])
    dst.update_tags(**tags)


@rasterio.env.ensure_env
def convert(var, path, area=None, area_crs=None, celsius=True, report=lambda t: None):
    """Değişkeni zamanlı GeoTIFF'e yazar. `area`: (batı, güney, doğu, kuzey), `area_crs` sisteminde."""
    rasterio.env.setenv(**RAW)
    with _open(var.source) as src:
        grid = _Grid(src)
        if area is not None and not grid.curve:
            if grid.crs is not None and area_crs is not None and grid.crs != area_crs:
                area = rasterio.warp.transform_bounds(area_crs, grid.crs, *area, densify_pts=41)
            grid = _Grid(src, area)
        cells = grid.shape[0] * grid.shape[1]
        if cells > MAX_CELLS or cells * len(var.bands) > MAX_VALUES:
            raise PaftaError("Veri çok büyük. Haritayı ilgilendiğin yere yaklaştırıp yalnızca ekrandaki alanı al.")
        kelvin = celsius and var.unit == "K"
        unit = "°C" if kelvin else var.unit
        with rasterio.open(path, "w", **_profile(grid.shape, grid.crs, grid.transform, len(var.bands))) as dst:
            for i, b in enumerate(var.bands, 1):
                if i % 10 == 1:
                    report(f"{var.title or var.name}: {i} / {len(var.bands)}")
                a = grid.read(b)
                dst.write(a - np.float32(273.15) if kelvin else a, i)
                dst.set_band_description(i, label(var.times[i - 1]) if var.times is not None else (var.title or var.name) + (f" {i}" if len(var.bands) > 1 else ""))
            _tag(dst, unit, var.times, var.title)
    return path


# --- özet -----------------------------------------------------------------------
def _timed(layer):
    t = layer.moments()
    if t is None:
        raise PaftaError(f"{layer.name} zamanlı bir raster değil. Önce “Veri aç” ile bir NetCDF ya da GRIB dosyası aç.")
    return pd.DatetimeIndex(t)


def groups(times, period):
    """[(ad, başlangıç tarihi, bant sıraları)]"""
    if period == "Bütün dönem":
        return [(f"{label(times[0])} - {label(times[-1])}", None, np.arange(len(times)))]
    if period.startswith("Yılın"):
        return [(MONTHS[m - 1], None, np.flatnonzero(times.month == m)) for m in range(1, 13) if (times.month == m).any()]
    p = times.to_period(PERIODS[period])
    out = []
    for q in p.unique():
        at, t = np.flatnonzero(p == q), q.start_time
        name = {"Gün": f"{t:%d.%m.%Y}", "Ay": f"{t:%m.%Y}", "Yıl": f"{t:%Y}"}.get(period) or f"{('Kış', 'İlkbahar', 'Yaz', 'Sonbahar')[t.month % 12 // 3]} {q.end_time.year}"
        out.append((name, t, at))
    return out


def _reduce(src, rows, how):
    total = count = best = None
    for i in rows:
        a = src.read(int(i) + 1, masked=True).astype("float64").filled(np.nan)
        ok = np.isfinite(a)
        if count is None:
            count, total, best = np.zeros(a.shape, "int32"), np.zeros(a.shape), np.full(a.shape, np.nan)
        count += ok
        if how in ("ortalama", "toplam"):
            total += np.where(ok, a, 0)
        else:
            best = np.fmin(best, a) if how == "en düşük" else np.fmax(best, a)
    if how in ("ortalama", "toplam"):
        with np.errstate(invalid="ignore", divide="ignore"):
            best = np.where(count > 0, total / count if how == "ortalama" else total, np.nan)
    return best


def summarize(layer, path, period="Ay", how="ortalama", anomaly=False, report=lambda t: None):
    """Dönem başına bir bant. `anomaly`: yılın aynı döneminin uzun yıllar ortalamasından fark."""
    times = _timed(layer)
    found = groups(times, period)
    if anomaly and period not in ("Ay", "Mevsim", "Yıl"):
        raise PaftaError("Uzun yıllardan fark yalnızca ay, mevsim ve yıl için hesaplanır.")
    with rasterio.open(layer.raster) as src:
        unit, title = src.tags().get("PAFTA_BIRIM", ""), src.tags().get("PAFTA_AD", "")
        usual, season = {}, [t.month if period != "Yıl" and t is not None else 0 for _, t, _ in found]
        if anomaly:
            if max(season.count(s) for s in season) < 2:
                raise PaftaError("Fark için aynı dönemin en az iki yılı gerekir.")
            sums = {}
            for n, (name, _, rows) in enumerate(found):
                report(f"Uzun yıllar ortalaması: {name}")
                a = _reduce(src, rows, how)
                s = sums.setdefault(season[n], [np.zeros(a.shape), np.zeros(a.shape, "int32")])
                s[0] += np.nan_to_num(a)
                s[1] += np.isfinite(a)
            with np.errstate(invalid="ignore", divide="ignore"):
                usual = {k: np.where(c > 0, t / c, np.nan) for k, (t, c) in sums.items()}
        most = 0.0
        with rasterio.open(path, "w", **_profile(src.shape, src.crs, src.transform, len(found))) as dst:
            for i, (name, _, rows) in enumerate(found, 1):
                report(f"{period}: {name}")
                a = _reduce(src, rows, how)
                if anomaly:
                    a = a - usual[season[i - 1]]
                    if np.isfinite(a).any():
                        most = max(most, float(np.nanpercentile(np.abs(a), 98)))
                dst.write(a.astype("float32"), i)
                dst.set_band_description(i, name)
            _tag(dst, unit, [t for _, t, _ in found] if found[0][1] is not None else None, title)
            if anomaly and most > 0:
                dst.update_tags(1, PAFTA_SIFIR=str(most))
    return path


# --- zaman serisi ---------------------------------------------------------------
def series(layer, places, field=None, report=lambda t: None):
    """Her yer ve tarih için bir satır: ad, tarih, değer. Alanlarda içindeki hücrelerin ortalaması alınır."""
    times = _timed(layer)
    g = places.subset()
    g = g[g.geometry.notna() & ~g.geometry.is_empty]
    if not len(g):
        raise PaftaError(f"{places.name} katmanında yer yok.")
    if len(g) * len(times) > 5_000_000:
        raise PaftaError(f"{len(g)} yer ve {len(times)} tarih çok uzun bir tablo üretir. Yerleri seçerek azalt ya da önce veriyi aylara özetle.")
    names = g[field].astype("string").fillna("").tolist() if field else [str(i + 1) for i in range(len(g))]
    with rasterio.open(layer.raster) as src:
        geo = g.geometry.to_crs(src.crs) if src.crs is not None and g.crs is not None else g.geometry
        at = []
        for s in geo.values:
            cells = np.empty(0, int)
            if shapely.get_dimensions(s) == 2:
                cells = np.flatnonzero(geometry_mask([s], src.shape, src.transform, invert=True))
            if not len(cells):                      # nokta, çizgi ya da hücreden küçük alan
                p = shapely.point_on_surface(s)
                col, row = (int(np.floor(v)) for v in ~src.transform @ (p.x, p.y))
                cells = np.array([row * src.width + col]) if 0 <= col < src.width and 0 <= row < src.height else cells
            at.append(cells)
        if not any(len(c) for c in at):
            raise PaftaError("Yerlerin hiçbiri bu verinin alanında değil.")
        out = np.full((len(times), len(at)), np.nan)
        for i in range(len(times)):
            if i % 25 == 0:
                report(f"Tarihler okunuyor: {i + 1} / {len(times)}")
            a = src.read(i + 1, masked=True).astype("float64").filled(np.nan).ravel()
            for j, c in enumerate(at):
                v = a[c]
                v = v[np.isfinite(v)]
                if len(v):
                    out[i, j] = v.mean()
        unit = src.tags().get("PAFTA_BIRIM", "")
    n = len(at)
    return gpd.GeoDataFrame({"yer": pd.array(np.tile(names, len(times)), dtype="string"), "tarih": np.repeat(times.to_numpy(), n), "değer": out.ravel(), "birim": pd.array([unit] * out.size, dtype="string")}, geometry=[None] * out.size)
