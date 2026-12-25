"""Radar (SAR) işleme: Sentinel-1 kalibrasyonu ve konumlandırma, benek süzme, dB, su yüzeyi, radar indeksleri."""
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from pyproj import CRS, Transformer
from scipy import ndimage
from scipy.interpolate import CubicHermiteSpline, RBFInterpolator, RegularGridInterpolator

from . import heights
from .core import PaftaError
from .imagery import _crs, _image, _same_grid, tag_classes
from .raster import NODATA, _finish, _open, _profile, _target, _windows

KINDS = {"sigma0 (yer yüzeyi)": "sigmaNought", "gamma0 (bakış açısına dik)": "gamma", "beta0 (radar parlaklığı)": "betaNought"}
FILTERS = ("Lee", "ayrıntılı Lee (kenar korur)", "geliştirilmiş Lee", "Gamma-MAP", "Frost", "ortalama")


# --- Sentinel-1 GRD ----------------------------------------------------------------------------------------
def _grid_xml(path, vector, value):
    """Kalibrasyon ya da gürültü tablosu -> (satırlar, sütunlar, değerler) düzenli ızgara."""
    rows = []
    for v in ET.parse(path).getroot().iter(vector):
        pixel = np.array(v.findtext("pixel").split(), float)
        rows.append((float(v.findtext("line")), pixel, np.array(v.findtext(value).split(), float)))
    if not rows:
        return None
    rows.sort(key=lambda r: r[0])
    cols = max((r[1] for r in rows), key=len)
    lines, at = np.unique([r[0] for r in rows], return_index=True)
    return RegularGridInterpolator((lines, cols), np.array([np.interp(cols, rows[i][1], rows[i][2]) for i in at]), bounds_error=False, fill_value=None)


def _look(table, r, c):
    return table(np.column_stack([r.ravel(), c.ravel()])).reshape(r.shape)


def _measures(path):
    path = Path(str(path).strip().strip('"'))
    if path.is_dir():
        path = path / "manifest.safe"
    if not path.is_file():
        raise PaftaError(f"Dosya yok: {path}")
    root = path.parent
    out = {}
    for tif in sorted((root / "measurement").glob("*.tif*")) if (root / "measurement").is_dir() else []:
        m = re.search(r"-(vv|vh|hh|hv)(?:-|\.)", tif.name)
        cal = root / "annotation" / "calibration" / f"calibration-{tif.stem}.xml"
        if m and "-slc-" not in tif.name and cal.is_file():
            out[m.group(1).upper()] = tif, cal, cal.with_name(f"noise-{tif.stem}.xml")
    if not out:
        raise PaftaError("Sentinel-1 GRD dosyaları bulunamadı. Açılmış .SAFE klasöründeki manifest.safe dosyasını seç; measurement ve annotation klasörleri yanında olmalı.")
    return dict(sorted(out.items(), key=lambda kv: ["VV", "HH", "VH", "HV"].index(kv[0])))


class Orbit:
    """Uydunun yörüngesinden yer noktasının görüntüdeki yeri (menzil-Doppler)."""

    def __init__(self, xml):
        root = ET.parse(xml).getroot()
        clock = lambda text: np.datetime64(text.strip(), "ns")
        self.start = clock(root.findtext(".//productFirstLineUtcTime"))
        sec = lambda text: (clock(text) - self.start) / np.timedelta64(1, "ns") * 1e-9
        rows = [(sec(o.findtext("time")), *(float(o.findtext(f"{g}/{a}")) for g in ("position", "velocity") for a in "xyz")) for o in root.iter("orbit")]
        turn = [(sec(c.findtext("azimuthTime")), float(c.findtext("sr0")), [float(v) for v in c.findtext("srgrCoefficients").split()]) for c in root.iter("coordinateConversion") if c.findtext("sr0")]
        if len(rows) < 4 or not turn:
            raise PaftaError("Üründe yörünge bilgisi yok.")
        rows, turn = np.array(sorted(rows)), sorted(turn, key=lambda c: c[0])
        self.place = CubicHermiteSpline(rows[:, 0], rows[:, 1:4], rows[:, 4:7])
        self.speed, self.pull = self.place.derivative(), self.place.derivative(2)
        self.ends = rows[0, 0], rows[-1, 0]
        self.turn_time, self.sr0, self.turn = np.array([c[0] for c in turn]), np.array([c[1] for c in turn]), np.array([c[2] for c in turn])
        self.line, self.pixel = float(root.findtext(".//azimuthTimeInterval")), float(root.findtext(".//rangePixelSpacing"))

    def ground(self, slant, t):
        """Eğik menzil -> yer menzili (m); en yakın iki dönüşüm arasında zamana göre geçiş yapılır."""
        i = np.clip(np.searchsorted(self.turn_time, t) - 1, 0, max(0, len(self.turn_time) - 2))
        j = np.minimum(i + 1, len(self.turn_time) - 1)
        run = lambda k: sum(self.turn[k, n] * (slant - self.sr0[k])**n for n in range(self.turn.shape[1]))
        gap = np.where(j > i, self.turn_time[j] - self.turn_time[i], 1)
        w = np.clip((t - self.turn_time[i]) / gap, 0, 1)
        return run(i) * (1 - w) + run(j) * w

    def seen(self, lon, lat, height):
        """Boylam, enlem, elipsoit yüksekliği -> satır, sütun, uydunun yeri"""
        p = np.stack(Transformer.from_crs(4979, 4978, always_xy=True).transform(lon, lat, height), -1)
        t = np.full(len(p), self.turn_time.mean())
        for _ in range(12):                       # uydu, noktaya tam yandan baktığı ana kadar kaydırılır
            gap, v = p - self.place(t), self.speed(t)
            step = (gap * v).sum(-1) / ((v * v).sum(-1) - (gap * self.pull(t)).sum(-1))
            t = np.clip(t + step, *self.ends)
            if np.abs(step).max() < 1e-9:
                break
        at = self.place(t)
        slant = np.linalg.norm(p - at, axis=-1)
        return t / self.line, self.ground(slant, t) / self.pixel, p, at


class Relief:
    """Arazi düzeltmesi: harita hücresi ve yükseklikten radar satır-sütunu, eğimin parlaklığa etkisi."""
    STEP, MARGIN = 32, 3000.0

    def __init__(self, orbit, crs, t, width, height, dem, looks, report):
        cell = t.a
        self.pad = pad = int(np.ceil(self.MARGIN / cell))      # sırtlar komşu hücrelerin üstüne düşebilir
        self.t = t * Affine.translation(-pad, -pad)
        self.shape = height + 2 * pad, width + 2 * pad
        if self.shape[0] * self.shape[1] > 1.5e8:
            raise PaftaError("Arazi düzeltmesi için alan çok büyük. Çalışma alanı seç ya da hücreyi büyüt.")
        take = (lambda *a: heights.from_layer(dem, *a)) if dem is not None else (lambda *a: heights.download(*a, report))
        land = take(crs, self.t, self.shape[1], self.shape[0])
        self.known = np.isfinite(land)
        gy, gx = (np.arange(0, n + 2 * self.STEP, self.STEP, dtype=float) for n in self.shape)
        mx, my = np.meshgrid(self.t.c + (gx + .5) * cell, self.t.f - (gy + .5) * cell)
        to = Transformer.from_crs(crs, 4326, always_xy=True)
        lon, lat = to.transform(mx.ravel(), my.ravel())
        self.gy, self.gx = gy, gx
        lift = self._spread(heights.geoid(lon, lat).reshape(mx.shape), self.shape)
        self.h = (np.nan_to_num(land, nan=0.0) + lift).astype("float32")
        low, high = float(self.h.min()) - 1, float(self.h.max()) + 1
        self.levels = np.linspace(low, high, 3)
        node = [orbit.seen(lon, lat, np.full(len(lon), z)) for z in self.levels]
        self.rows, self.cols = (np.stack([n[i].reshape(mx.shape) for n in node]) for i in (0, 1))
        # yerden uyduya bakış yönü, harita eksenlerinde
        _, _, p, at = node[1]
        look = (at - p) / np.linalg.norm(at - p, axis=1)[:, None]
        a, b = np.radians(lon), np.radians(lat)
        east = np.column_stack([-np.sin(a), np.cos(a), 0 * a])
        north = np.column_stack([-np.sin(b) * np.cos(a), -np.sin(b) * np.sin(a), np.cos(b)])
        up = np.column_stack([np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)])
        e, n, u = ((look * v).sum(1) for v in (east, north, up))
        back = Transformer.from_crs(4326, crs, always_xy=True)
        x1, y1 = back.transform(lon, lat + 1e-4)
        dx, dy = x1 - mx.ravel(), y1 - my.ravel()
        size = np.hypot(dx, dy)
        self.look = np.stack([(e * dy + n * dx) / size, (n * dy - e * dx) / size, u]).reshape(3, *mx.shape)
        self.looks = looks
        self.ratio = None

    def _spread(self, table, shape, r0=0, c0=0, fine=1):
        """Kaba ızgaradaki değerler -> hücreler (fine: hücre başına bölme)"""
        rr = (r0 + (np.arange(shape[0] * fine) + .5) / fine - .5) / self.STEP
        cc = (c0 + (np.arange(shape[1] * fine) + .5) / fine - .5) / self.STEP
        i, j = np.floor(rr).astype(int).clip(0, len(table) - 2), np.floor(cc).astype(int).clip(0, table.shape[1] - 2)
        v, w = (rr - i)[:, None], (cc - j)[None]
        g = lambda a, b: table[np.ix_(a, b)]
        return (g(i, j) * (1 - w) + g(i, j + 1) * w) * (1 - v) + (g(i + 1, j) * (1 - w) + g(i + 1, j + 1) * w) * v

    def _where(self, h, r0, c0, fine=1):
        """Yükseklikleri verilen hücrelerin radar satır ve sütunu (üç yükseklikten ikinci derece geçiş)"""
        shape = h.shape[0] // fine, h.shape[1] // fine
        a, b, c = self.levels
        k = ((h - b) * (h - c) / ((a - b) * (a - c)), (h - a) * (h - c) / ((b - a) * (b - c)), (h - a) * (h - b) / ((c - a) * (c - b)))
        return tuple(sum(k[i] * self._spread(t[i], shape, r0, c0, fine) for i in range(3)) for t in (self.rows, self.cols))

    def at(self, out):
        """Çıktı penceresi -> satır, sütun, yüksekliği bilinen hücreler"""
        r0, c0 = int(out.row_off) + self.pad, int(out.col_off) + self.pad
        cut = slice(r0, r0 + int(out.height)), slice(c0, c0 + int(out.width))
        return (*self._where(self.h[cut].astype("float64"), r0, c0), self.known[cut])

    def shade(self, report):
        """Her radar hücresine düşen eğimli yüzeyin, aynı yer düz olsaydı düşecek yüzeye oranı (Small 2011)."""
        m, cell, fine = self.looks, self.t.a, 2
        r, c = self.rows[1], self.cols[1]
        self.r0, self.c0 = np.floor(self.rows.min() / m) - 2, np.floor(self.cols.min() / m) - 2
        shape = int(self.rows.max() / m - self.r0) + 4, int(self.cols.max() / m - self.c0) + 4
        slope, flat = np.zeros(shape[0] * shape[1]), np.zeros(shape[0] * shape[1])
        rows = 512
        for a in range(0, self.shape[0], rows):
            b = min(self.shape[0], a + rows)
            lo, hi = max(0, a - 1), min(self.shape[0], b + 1)
            part = np.pad(self.h[lo:hi].astype("float64"), ((int(lo == a), int(hi == b)), (1, 1)), mode="edge")
            yy = (np.arange((b - a) * fine) + .5) / fine + .5
            xx = (np.arange(self.shape[1] * fine) + .5) / fine + .5
            i, j = np.floor(yy).astype(int), np.floor(xx).astype(int)
            v, w = (yy - i)[:, None], (xx - j)[None]
            g = [part[np.ix_(i + p, j + q)] for p in (0, 1) for q in (0, 1)]
            h = (g[0] * (1 - w) + g[1] * w) * (1 - v) + (g[2] * (1 - w) + g[3] * w) * v
            hx = ((g[1] - g[0]) * (1 - v) + (g[3] - g[2]) * v) / cell
            hy = -((g[2] - g[0]) * (1 - w) + (g[3] - g[1]) * w) / cell
            e, n, u = (self._spread(t, (b - a, self.shape[1]), a, 0, fine) for t in self.look)
            face = np.maximum(u - hx * e - hy * n, 0)
            for total, z, weight in ((slope, h, face), (flat, np.full(h.shape, self.levels[1]), u)):
                p, q = self._where(z, a, 0, fine)
                p, q = (p / m - self.r0).ravel(), (q / m - self.c0).ravel()
                i, j = np.floor(p).astype(int), np.floor(q).astype(int)
                p, q, weight = p - i, q - j, weight.ravel()
                for di, dj, k in ((0, 0, (1 - p) * (1 - q)), (0, 1, (1 - p) * q), (1, 0, p * (1 - q)), (1, 1, p * q)):
                    total += np.bincount((i + di) * shape[1] + j + dj, k * weight, minlength=total.size)
            report(f"Eğimin etkisi hesaplanıyor: %{100 * b / self.shape[0]:.0f}")
        slope, flat = slope.reshape(shape), flat.reshape(shape)
        full = flat > np.median(flat[flat > 0]) * .5
        self.ratio = np.where(full, slope / np.maximum(flat, 1e-9), 1.0)

    def factor(self, r, c):
        return ndimage.map_coordinates(self.ratio, [r / self.looks - self.r0, c / self.looks - self.c0], order=1, mode="nearest")


RELIEF = ("konum ve eğim parlaklığı", "yalnızca konum", "düzeltme yok (düz arazi)")


def sentinel1(path_in, path, kind="sigma0 (yer yüzeyi)", cell=20.0, area=None, noise=True, crs=None, relief=RELIEF[2], dem=None, report=lambda t: None):
    """GRD ürününü kalibre eder, ısıl gürültüyü düşer ve haritaya oturtur. Değerler doğrusal güçtür (dB değil).
    relief: yer şeklinden gelen kaymayı (ve istenirse yamaç parlaklığını) giderir; dem verilmezse Copernicus 30 m yükseklikleri indirilir."""
    if relief == RELIEF[0]:
        kind = "gamma0 (bakış açısına dik)"
    files, path = _measures(path_in), _target(path)
    if not 10 <= cell <= 1000:
        raise PaftaError("Hücre boyutu 10 ile 1000 metre arasında olmalı.")
    opened = {k: rasterio.open(f[0]) for k, f in files.items()}
    try:
        first = next(iter(opened.values()))
        gcps, gcrs = first.gcps
        if len(gcps) < 10:
            raise PaftaError("Üründe konum noktaları yok.")
        lon, lat = np.array([g.x for g in gcps]), np.array([g.y for g in gcps])
        if crs is None:
            zone = int((lon.mean() + 180) // 6) + 1
            crs = CRS.from_epsg((32600 if lat.mean() >= 0 else 32700) + zone)
        to = Transformer.from_crs(CRS.from_user_input(gcrs), crs, always_xy=True)
        x, y = to.transform(lon, lat)
        x, y = np.array(x), np.array(y)
        x0, y0, x1, y1 = x.min(), y.min(), x.max(), y.max()
        if area is not None:
            b = area.gdf.to_crs(crs).total_bounds
            x0, y0, x1, y1 = max(x0, b[0]), max(y0, b[1]), min(x1, b[2]), min(y1, b[3])
            if x0 >= x1 or y0 >= y1:
                raise PaftaError("Çalışma alanı radar görüntüsünün dışında.")
        x0, y1 = np.floor(x0 / cell) * cell, np.ceil(y1 / cell) * cell
        width, height = int(np.ceil((x1 - x0) / cell)), int(np.ceil((y1 - y0) / cell))
        t = Affine(cell, 0, x0, 0, -cell, y1)
        # harita -> (satır, sütun): konum noktalarından geçen ince levha, kaba ızgarada hesaplanır
        mid, size = np.array([x.mean(), y.mean()]), max(np.ptp(x), np.ptp(y))
        rc = np.array([[g.row, g.col] for g in gcps])
        warp = RBFInterpolator((np.column_stack([x, y]) - mid) / size, rc, kernel="thin_plate_spline")
        step = 32
        gx, gy = np.arange(0, width + step * 2, step), np.arange(0, height + step * 2, step)
        mx, my = np.meshgrid(x0 + (gx + .5) * cell, y1 - (gy + .5) * cell)
        found = warp((np.column_stack([mx.ravel(), my.ravel()]) - mid) / size).reshape(*mx.shape, 2)
        back = RegularGridInterpolator((gy, gx), found)
        spacing = 10.0
        try:
            spacing = _spacing(files)
        except (OSError, ET.ParseError, ValueError):
            pass
        looks = max(1, round(cell / spacing))
        cal = {k: _grid_xml(f[1], "calibrationVector", KINDS[kind]) for k, f in files.items()}
        dark = {k: (_grid_xml(f[2], "noiseRangeVector", "noiseRangeLut") or _grid_xml(f[2], "noiseVector", "noiseLut")) if noise and f[2].is_file() else None for k, f in files.items()}
        land = None
        if relief != RELIEF[2]:
            tif, xml, _ = next(iter(files.values()))
            land = Relief(Orbit(xml.parents[1] / f"{tif.stem}.xml"), crs, t, width, height, dem, looks, report)
            if relief == RELIEF[0]:
                land.shade(report)
        with rasterio.open(path, "w", **_profile(width, height, t, crs, count=len(files))) as dst:
            blocks = list(_windows(width, height))
            for n, (out, _, _) in enumerate(blocks, 1):
                known = True
                if land:
                    r, c, known = land.at(out)
                else:
                    yy, xx = np.mgrid[out.row_off:out.row_off + out.height, out.col_off:out.col_off + out.width]
                    at = back(np.column_stack([yy.ravel(), xx.ravel()])).reshape(*yy.shape, 2)
                    r, c = at[..., 0], at[..., 1]
                inside = known & (r >= 0) & (c >= 0) & (r <= first.height - 1) & (c <= first.width - 1)
                res = np.full((len(files), *r.shape), NODATA)
                if inside.any():
                    pad = looks + 2
                    r0, r1 = max(0, int(r[inside].min()) - pad), min(first.height, int(r[inside].max()) + pad + 1)
                    c0, c1 = max(0, int(c[inside].min()) - pad), min(first.width, int(c[inside].max()) + pad + 1)
                    rr, cc = np.arange(r0, r1, 16), np.arange(c0, c1, 16)
                    rr, cc = np.r_[rr, r1 - 1], np.r_[cc, c1 - 1]
                    grid = np.meshgrid(rr, cc, indexing="ij")
                    for i, k in enumerate(files):
                        raw = opened[k].read(1, window=((r0, r1), (c0, c1))).astype("float64")
                        full = np.mgrid[r0:r1, c0:c1]
                        fine = lambda table: ndimage.map_coordinates(_look(table, *grid), [np.interp(full[0], rr, np.arange(len(rr))), np.interp(full[1], cc, np.arange(len(cc)))], order=1)
                        power = raw**2
                        if dark[k] is not None:
                            power = np.maximum(power - fine(dark[k]), 0)
                        power /= fine(cal[k])**2
                        good = (raw > 0).astype("float64")
                        if looks > 1:
                            part = ndimage.uniform_filter(good, looks, mode="nearest")
                            power = np.divide(ndimage.uniform_filter(power * good, looks, mode="nearest"), part, out=np.zeros_like(part), where=part > .3)
                            good = (part > .3).astype("float64")
                        where = [r - r0, c - c0]
                        val, ok = ndimage.map_coordinates(power, where, order=1, mode="nearest"), ndimage.map_coordinates(good, where, order=0, mode="constant") > 0
                        if land and land.ratio is not None:
                            tilt = land.factor(r, c)
                            ok &= tilt > .1                    # radar gölgesi: yamaç uyduyu görmüyor
                            val = val / np.maximum(tilt, .1)
                        res[i] = np.where(inside & ok, val, NODATA)
                dst.write(res.astype("float32"), window=out)
                report(f"Radar görüntüsü hazırlanıyor: %{100 * n / len(blocks):.0f}")
            for i, k in enumerate(files, 1):
                dst.set_band_description(i, k)
            dst.update_tags(PAFTA_RADAR=f"Sentinel-1 {kind}, doğrusal güç; arazi: {relief}")
    finally:
        for d in opened.values():
            d.close()
    return _finish(path)


def _spacing(files):
    tif, cal, _ = next(iter(files.values()))
    root = ET.parse(cal.parents[1] / f"{tif.stem}.xml").getroot()
    return float(root.find(".//rangePixelSpacing").text)


# --- değerler -----------------------------------------------------------------------------------------------
def _is_db(src):
    """Değerlerin dB olup olmadığını örnekten anlar: doğrusal güç eksi olamaz."""
    k = max(1, max(src.width, src.height) / 800)
    some = src.read(masked=True, out_shape=(src.count, max(1, int(src.height / k)), max(1, int(src.width / k)))).compressed()
    if not some.size:
        raise PaftaError("Görüntüde dolu piksel yok.")
    return bool((some < 0).mean() > .02)


def decibel(layer, path, back=False):
    path = _target(path, layer)
    with _open(layer) as src:
        if _is_db(src) != back:
            raise PaftaError("Değerler zaten doğrusal güçte." if back else "Değerler zaten dB görünüyor.")
        with rasterio.open(path, "w", **_profile(src.width, src.height, src.transform, _crs(src), count=src.count)) as dst:
            for out, _, _ in _windows(src.width, src.height):
                x, ok = _image(src, out)
                x = x.astype("float64")
                res = 10**(x / 10) if back else 10 * np.log10(np.maximum(x, 1e-10))
                dst.write(np.where(ok & (np.ones(1, bool) if back else (x > 0)), res, NODATA).astype("float32"), window=out)
            for i, d in enumerate(src.descriptions, 1):
                dst.set_band_description(i, d or f"Bant {i}")
    return _finish(path)


# --- benek süzme --------------------------------------------------------------------------------------------
def _local(z, ok, size=None, mask=None):
    """Boş hücreleri saymadan yerel ortalama ve varyans."""
    run = (lambda a: ndimage.uniform_filter(a, size, mode="constant")) if mask is None else (lambda a: ndimage.correlate(a, mask / mask.sum(), mode="constant"))
    w = np.maximum(run(ok.astype("float64")), 1e-9)
    f = np.where(ok, z, 0.0)
    mean = run(f) / w
    return mean, np.maximum(run(f * f) / w - mean**2, 0)


def looks_of(src, band=1, size=7):
    """Eşdeğer bakı sayısı: görüntünün en düzgün yerlerindeki ortalama²/varyans."""
    found = []
    r = np.random.default_rng(0)
    for _ in range(24):
        w, h = min(400, src.width), min(400, src.height)
        c0, r0 = r.integers(0, src.width - w + 1), r.integers(0, src.height - h + 1)
        z, ok = _image(src, rasterio.windows.Window(int(c0), int(r0), w, h), [band])
        if ok.mean() < .3:
            continue
        m, v = _local(z[0].astype("float64"), ok, size)
        found.append((m**2 / np.maximum(v, 1e-30))[ok & (m > 0)])
    if not found:
        return 4.0
    e = np.concatenate(found)
    e = e[(e > .3) & (e < 500)]
    if e.size < 50:
        return 4.0
    count, edge = np.histogram(np.log(e), 80)
    k = int(ndimage.gaussian_filter1d(count.astype(float), 2).argmax())
    return float(np.clip(np.exp((edge[k] + edge[k + 1]) / 2), .8, 200))


_LEAN = []


def _edges():
    """Ayrıntılı Lee'nin yarım pencereleri: 7 x 7'de sekiz yön."""
    if not _LEAN:
        y, x = np.mgrid[-3:4, -3:4]
        for a in range(8):
            t = np.radians(45 * a)
            _LEAN.append((x * np.cos(t) - y * np.sin(t) >= -1e-9).astype(float))
    return _LEAN


def _clean(z, ok, kind, size, looks):
    cu2 = 1 / looks
    if kind == FILTERS[1]:
        small, _ = _local(z, ok, 3)
        # kenarın yönü ortalamaların farkından; pikselin benzediği taraf seçilir
        shift = lambda dy, dx: ndimage.shift(small, (dy, dx), order=0, mode="nearest")
        flat = {0: (0, -2), 1: (2, -2), 2: (2, 0), 3: (2, 2), 4: (0, 2), 5: (-2, 2), 6: (-2, 0), 7: (-2, -2)}
        side = np.stack([shift(*flat[a]) for a in range(8)])
        slope = np.abs(side[:4] - side[4:])
        axis = slope.argmax(0)
        here = np.abs(np.take_along_axis(side, axis[None], 0)[0] - small)
        there = np.abs(np.take_along_axis(side, axis[None] + 4, 0)[0] - small)
        way = np.where(here <= there, axis, axis + 4)
        mean, var = np.zeros_like(z), np.zeros_like(z)
        for a, mask in enumerate(_edges()):
            on = way == a
            if on.any():
                m, v = _local(z, ok, mask=mask)
                mean[on], var[on] = m[on], v[on]
    else:
        mean, var = _local(z, ok, size)
    if kind == "ortalama":
        return mean
    ci2 = var / np.maximum(mean**2, 1e-30)
    if kind in FILTERS[:2]:
        real = np.maximum(var - mean**2 * cu2, 0) / (1 + cu2)
        return mean + np.divide(real, var, out=np.zeros_like(var), where=var > 0) * (z - mean)
    ci, cu = np.sqrt(ci2), np.sqrt(cu2)
    if kind == "geliştirilmiş Lee":
        top = np.sqrt(1 + 2 / looks)
        w = np.exp(-np.clip((ci - cu) / np.maximum(top - ci, 1e-6), 0, 50))
        return np.where(ci <= cu, mean, np.where(ci >= top, z, mean * w + z * (1 - w)))
    if kind == "Gamma-MAP":
        top = np.sqrt(2) * cu
        a = (1 + cu2) / np.maximum(ci2 - cu2, 1e-9)
        b = a - looks - 1
        d = np.maximum((mean * b)**2 + 4 * a * looks * mean * z, 0)
        return np.where(ci <= cu, mean, np.where(ci >= top, z, (b * mean + np.sqrt(d)) / (2 * a)))
    half, total, weight = size // 2, np.zeros_like(z), np.zeros_like(z)      # Frost
    f, g = np.pad(np.where(ok, z, 0.0), half), np.pad(ok.astype("float64"), half)
    h, w = z.shape
    for dy in range(-half, half + 1):
        for dx in range(-half, half + 1):
            k = np.exp(-np.minimum(ci2, 50) * np.hypot(dy, dx)) * g[half + dy:half + dy + h, half + dx:half + dx + w]
            total += k * f[half + dy:half + dy + h, half + dx:half + dx + w]
            weight += k
    return total / np.maximum(weight, 1e-30)


def despeckle(layer, path, kind="ayrıntılı Lee (kenar korur)", size=7, looks=0.0, report=lambda t: None):
    """Benek gürültüsünü azaltır. Doğrusal güç ya da dB alır, aynı birimde verir. looks 0 ise görüntüden bulunur."""
    path, size = _target(path, layer), int(size)
    if size % 2 == 0 or not 3 <= size <= 21:
        raise PaftaError("Pencere 3 ile 21 arasında tek sayı olmalı.")
    with _open(layer) as src:
        db = _is_db(src)
        if looks <= 0:
            if db:
                looks = 4.0
            else:
                looks = looks_of(src)
        blocks = list(_windows(src.width, src.height, max(size, 7)))
        with rasterio.open(path, "w", **_profile(src.width, src.height, src.transform, _crs(src), count=src.count)) as dst:
            for n, (out, read, cut) in enumerate(blocks, 1):
                x, ok = _image(src, read)
                x = 10**(x.astype("float64") / 10) if db else x.astype("float64")
                res = np.stack([_clean(b, ok, kind, size, looks) for b in x])[(slice(None), *cut)]
                if db:
                    res = 10 * np.log10(np.maximum(res, 1e-10))
                dst.write(np.where(ok[cut], res, NODATA).astype("float32"), window=out)
                report(f"Benek süzülüyor: %{100 * n / len(blocks):.0f}")
            for i, d in enumerate(src.descriptions, 1):
                if d:
                    dst.set_band_description(i, d)
            dst.update_tags(PAFTA_BENEK=f"{kind}, {size} x {size}, bakı sayısı {looks:.1f}")
    return _finish(path)


def temporal(layers, path, size=7):
    """Aynı yerin birden çok tarihini birlikte süzer (Quegan ve Yu): ayrıntı korunur, benek tarih sayısıyla azalır."""
    path = _target(path, *layers)
    if len(layers) < 2:
        raise PaftaError("En az iki tarih seç.")
    opened, same = _same_grid(layers)
    try:
        first = same[0]
        if any(_is_db(s) for s in same):
            raise PaftaError("Bu araç doğrusal güç değerleri ister. Önce “dB'den doğrusal güce” çevir.")
        with rasterio.open(path, "w", **_profile(first.width, first.height, first.transform, _crs(first), count=len(same))) as dst:
            for out, read, cut in _windows(first.width, first.height, int(size)):
                got = [_image(s, read, [1]) for s in same]
                ok = np.logical_and.reduce([g[1] for g in got])
                z = [g[0][0].astype("float64") for g in got]
                mean = [np.maximum(_local(v, ok, int(size))[0], 1e-12) for v in z]
                ratio = sum(v / m for v, m in zip(z, mean)) / len(z)
                dst.write(np.where(ok, np.stack([m * ratio for m in mean]), NODATA)[(slice(None), *cut)].astype("float32"), window=out)
            for i, l in enumerate(layers, 1):
                dst.set_band_description(i, l.name)
    finally:
        for s in reversed(opened):
            s.close()
    return _finish(path)


# --- ürünler ------------------------------------------------------------------------------------------------
def composite(layer, path):
    """İki kutuplu görüntüden: VV dB, VH dB, oran (dB) ve radar bitki indeksi."""
    path = _target(path, layer)
    with _open(layer) as src:
        if src.count < 2:
            raise PaftaError("İki kutup (VV ve VH ya da HH ve HV) gerekir; görüntüde tek bant var.")
        db = _is_db(src)
        with rasterio.open(path, "w", **_profile(src.width, src.height, src.transform, _crs(src), count=4)) as dst:
            for out, _, _ in _windows(src.width, src.height):
                x, ok = _image(src, out, [1, 2])
                x = 10**(x.astype("float64") / 10) if db else x.astype("float64")
                ok = ok & (x > 0).all(0)
                a, b = np.maximum(x, 1e-10)
                res = np.stack([10 * np.log10(a), 10 * np.log10(b), 10 * np.log10(a / b), 4 * b / (a + b)])
                dst.write(np.where(ok, res, NODATA).astype("float32"), window=out)
            names = [d or f"Bant {i}" for i, d in enumerate(src.descriptions[:2], 1)]
            for i, d in enumerate((f"{names[0]} (dB)", f"{names[1]} (dB)", "Oran (dB)", "Radar bitki indeksi"), 1):
                dst.set_band_description(i, d)
    return _finish(path)


def otsu(values, bins=256):
    """-> (eşik, sınıflar arası varyansın toplam varyansa oranı, eşiğin altındaki pay)"""
    lo, hi = np.percentile(values, (.1, 99.9))
    if hi <= lo:
        return float(lo), 0.0, 1.0
    count, edge = np.histogram(np.clip(values, lo, hi), bins, (lo, hi))
    p, m = count / count.sum(), (edge[:-1] + edge[1:]) / 2
    w, mu = np.cumsum(p), np.cumsum(p * m)
    total = mu[-1]
    between = np.divide((total * w - mu)**2, w * (1 - w), out=np.zeros(bins), where=(w > 1e-9) & (w < 1 - 1e-9))
    top = np.flatnonzero(between >= between.max() * (1 - 1e-9))
    k = int(top[len(top) // 2])
    return float(edge[k + 1]), float(between.max() / max((p * (m - total)**2).sum(), 1e-30)), float(w[k])


def water(layer, path, band=1, threshold=0.0, least=30):
    """Durgun su radar görüntüsünde karanlıktır. threshold 0 ise eşik (dB) su ve karanın birlikte göründüğü parçalardan bulunur."""
    import cv2
    from rasterio.features import sieve
    path, band = _target(path, layer), int(band)
    with _open(layer) as src:
        if not 1 <= band <= src.count:
            raise PaftaError(f"Görüntüde {src.count} bant var.")
        db = _is_db(src)
        if src.width * src.height > 4e8:
            raise PaftaError("Görüntü çok büyük. Önce çalışma alanına göre kes.")
        full = np.full((src.height, src.width), np.nan, "float32")
        for out, read, cut in _windows(src.width, src.height, 4):
            x, ok = _image(src, read, [band])
            x = 10**(x[0].astype("float64") / 10) if db else x[0].astype("float64")
            x = np.where(ok, x, _local(x, ok, 5)[0])
            m = cv2.medianBlur((10 * np.log10(np.maximum(x, 1e-10))).astype("float32"), 5)      # ortalama kıyıyı yer, ortanca korur
            full[out.toslices()] = np.where(ok, m, np.nan)[cut]
        if not threshold:
            found = []
            side = max(64, min(256, min(full.shape) // 2))
            for r in range(0, full.shape[0] - side + 1, side):
                for c in range(0, full.shape[1] - side + 1, side):
                    v = full[r:r + side, c:c + side]
                    v = v[np.isfinite(v)]
                    if v.size > side * side * .7:
                        t, split, low = otsu(v)
                        if split > .72 and .1 < low < .9:      # parçada gerçekten iki ayrı yüzey var
                            found.append(t)
            v = full[np.isfinite(full)]
            if not v.size:
                raise PaftaError("Görüntüde dolu piksel yok.")
            threshold = float(np.median(found)) if found else otsu(v)[0]
        res = np.where(np.isfinite(full), np.where(full < threshold, 2, 1), 0).astype("int32")
        if least > 1:
            res = np.where(res > 0, sieve(res, int(least), mask=res > 0), 0)
        with rasterio.open(path, "w", **_profile(src.width, src.height, src.transform, _crs(src), "int32", 0)) as dst:
            dst.write(res, 1)
            tag_classes(dst, [[1, "Kara", "#e5e0d0"], [2, "Su", "#2a78b5"]])
            dst.update_tags(PAFTA_ESIK=f"{threshold:.2f} dB")
    out = _finish(path)
    out.name = f"{layer.name} - su (eşik {threshold:.1f} dB)"
    return out
