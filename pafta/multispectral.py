"""Çok bantlı drone fotoğrafları (MicaSense, DJI): yansıtım ve bantları çakışık ortofoto.

Konumlandırma ve yüzey modeli tek bir bantla yapılır. Öteki bantların mercekleri birkaç santimetre
yandadır ve bozulmaları farklıdır; her bant için ana banda göre tek bir üçüncü derece dönüşüm,
uçuştan seçilen çekimlerdeki kenar görüntülerinin küçük parçalar halinde eşlenmesiyle bulunur.
"""
import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import rasterio
from PIL import Image

from . import raster
from .core import PaftaError
from .drone import EXT, Survey, _ratio

BANDS = {"blue": "Mavi", "green": "Yeşil", "red": "Kırmızı", "nir": "Yakın kızılötesi", "rededge": "Kırmızı kenar", "panchro": "Pankromatik"}
ORDER = ["blue", "green", "red", "nir", "rededge"]
SHORT = {"b": "blue", "g": "green", "r": "red", "re": "rededge", "nir": "nir"}
REFERENCE = ["panchro", "green", "red", "rededge", "nir", "blue"]
cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)         # MicaSense dosyalarındaki özel etiketler için uyarı yazmasın
DEGREE = [(i, j) for i in range(4) for j in range(4 - i)]


@dataclass
class Shot:
    """Bir çekimin tek bandı."""
    path: str
    band: str
    group: str
    width: int
    height: int
    focal: float
    black: float = 0.0
    gain: float = 1.0
    exposure: float = 0.0           # saniye
    sun: float = 0.0                # ışık algılayıcısı
    maker: str = ""
    rows: tuple = ()                # MicaSense satır düzeltmesi
    shade: tuple = field(default=(), repr=False)    # kenar kararması

    @property
    def calibrated(self):
        return bool(self.maker and self.sun > 0 and self.exposure > 0)


def _xmp(path):
    raw = Path(path).read_bytes()
    a = raw.find(b"<x:xmpmeta")
    b = raw.find(b"</x:xmpmeta>", a)
    return "" if a < 0 or b < 0 else raw[a:b].decode("utf-8", "replace")


def _value(text, name):
    """XMP değeri: öznitelik ya da öğe; listeler virgülle birleşir."""
    m = re.search(rf'[\w-]+:{name}="([^"]*)"', text) or re.search(rf"<([\w-]+:{name})>(.*?)</\1>", text, re.S)
    if m is None:
        return ""
    v = m.group(m.lastindex)
    items = re.findall(r"<rdf:li>(.*?)</rdf:li>", v, re.S)
    return ",".join(items) if items else v.strip()


def _numbers(text, name):
    return tuple(float(v) for v in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", _value(text, name)))


def _first(text, name, default=0.0):
    return (_numbers(text, name) or (default,))[0]


def read_shot(path):
    """Tek bantlı fotoğraf; çok bantlı kamera fotoğrafı değilse None."""
    path = Path(path)
    if path.suffix.lower() not in (".tif", ".tiff"):
        return None
    try:
        with Image.open(path) as im:
            w, h = im.size
            if len(im.getbands()) != 1:
                return None
            exif = im.getexif()
            sub = exif.get_ifd(0x8769)
    except Exception as exc:
        raise PaftaError(f"Fotoğraf okunamadı: {path.name}\n{exc}") from exc
    text = _xmp(path)
    name = re.sub(r"[^a-z]", "", _value(text, "BandName").lower())
    tail = re.search(r"^(.*?)_(?:MS_)?(NIR|RE|R|G|B|\d)$", path.stem, re.I)
    if name not in BANDS:
        name = SHORT.get(tail.group(2).lower(), "") if tail else ""
    if not name:
        return None
    f, res, unit = _ratio(sub.get(0x920A)), _ratio(sub.get(0xA20E)), {3: 10.0, 4: 1.0}.get(sub.get(0xA210), 25.4)
    focal = f * res / unit if f > 0 and res > 0 else _first(text, "CalibratedFocalLength")
    black = exif.get(50714)
    black = float(np.mean([_ratio(v) for v in np.atleast_1d(black)])) if black is not None else _first(text, "BlackLevel")
    iso = _ratio(sub.get(0x8833) or np.atleast_1d(sub.get(0x8827) or np.nan)[0])
    s = Shot(str(path), name, "", w, h, focal if focal > .3 * w else 0.0, black, iso / 100 if iso > 0 else 1.0, max(np.nan_to_num(_ratio(sub.get(0x829A))), 0.0))
    s.group = _value(text, "CaptureId") or _value(text, "CaptureUUID") or str(path.parent / (tail.group(1) if tail else path.stem))
    rows = _numbers(text, "RadiometricCalibration")
    if len(rows) == 3:
        s.maker, s.rows, s.sun = "MicaSense", rows, .01 * (_first(text, "HorizontalIrradiance") or _first(text, "Irradiance"))      # µW/cm² -> W/m²
        powers, c = _numbers(text, "VignettingPolynomial2DName"), _numbers(text, "VignettingPolynomial2D")
        if c and len(powers) == 2 * len(c):
            s.shade = tuple(zip(powers[::2], powers[1::2], c))
    elif _value(text, "SensorGainAdjustment"):
        s.maker, s.sun = "DJI", _first(text, "Irradiance") / (_first(text, "SensorGainAdjustment") or 1)
        s.gain, s.exposure = _first(text, "SensorGain", 1.0) or 1.0, _first(text, "ExposureTime") / 1e6 or s.exposure
        s.shade = _numbers(text, "VignettingData")
        s.rows = (_first(text, "CalibratedOpticalCenterX", w / 2), _first(text, "CalibratedOpticalCenterY", h / 2))
    return s


def reflectance(shot):
    """Yansıtım (0-1). Işık ölçümü yoksa yalnızca pozlamaya göre düzeltilmiş göreli değer."""
    im = cv2.imdecode(np.fromfile(shot.path, np.uint8), cv2.IMREAD_UNCHANGED)
    if im is None or im.ndim != 2:
        raise PaftaError(f"Fotoğraf okunamadı: {Path(shot.path).name}")
    top = 65535.0 if im.dtype == np.uint16 else 255.0
    v = (im.astype("f4") - shot.black) / top
    h, w = v.shape
    x, y = np.arange(w, dtype="f4"), np.arange(h, dtype="f4")[:, None]
    if shot.maker == "MicaSense":
        a, b, c = shot.rows
        if shot.shade:
            v /= np.maximum(sum((k * (x / w)**i) * (y / h)**j for i, j, k in shot.shade), .1)
        if shot.exposure:
            v *= a / shot.gain / (shot.exposure + b * y - c * shot.exposure * y)
        return v * np.pi / shot.sun if shot.calibrated else v
    if shot.maker == "DJI":
        r = np.hypot(x - shot.rows[0], y - shot.rows[1])
        if shot.shade:
            v *= 1 + sum(k * r**(i + 1) for i, k in enumerate(shot.shade))
        if shot.exposure:
            v /= shot.gain * shot.exposure
        return v / shot.sun if shot.calibrated else v
    return v / (shot.gain * shot.exposure * 100) if shot.exposure else v


def captures(paths):
    """Çekimler: {bant: Shot} listesi."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as pool:
        shots = [s for s in pool.map(read_shot, paths) if s]
    groups = {}
    for s in shots:
        groups.setdefault(s.group, {})[s.band] = s
    return list(groups.values())


def looks_multispectral(paths):
    """Seçilen dosyaların çoğu tek bantlı kamera fotoğrafı mı? Birkaç örneğe bakar."""
    paths = [p for p in paths if Path(p).suffix.lower() in EXT]
    some = paths[::max(1, len(paths) // 10)][:12]
    hits = 0
    for p in some:
        try:
            hits += read_shot(p) is not None
        except PaftaError:
            pass
    return bool(some) and hits > len(some) / 2


def _tone(path):
    im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise PaftaError(f"Fotoğraf okunamadı: {Path(path).name}")
    low, high = np.percentile(im[::8, ::8], [.5, 99.7])
    return float(low), float(max(high, low + 1))


# --- bantları çakıştırma
def _basis(u, v, size):
    x, y = 2 * u / size[0] - 1, 2 * v / size[1] - 1
    return np.stack([x**i * y**j for i, j in DEGREE], -1)


class Match:
    """Ana banttaki pikselden öteki banttaki piksele dönüşüm."""

    def __init__(self, ref, shot):
        self.size, self.inner = (ref.width, ref.height), (shot.width, shot.height)
        k = shot.focal / ref.focal if ref.focal and shot.focal else shot.width / ref.width
        self.k = k
        self.coef = np.zeros((len(DEGREE), 2))
        self.coef[DEGREE.index((0, 0))] = (shot.width - 1) / 2, (shot.height - 1) / 2
        self.coef[DEGREE.index((1, 0)), 0], self.coef[DEGREE.index((0, 1)), 1] = k * ref.width / 2, k * ref.height / 2
        self.error, self.count = np.nan, 0

    def __call__(self, u, v):
        """Bant pikselleri; Horner düzeniyle, büyük dizilerde az bellek."""
        x, y = (np.asarray(2 * t / s - 1, "f4") for t, s in ((u, self.size[0]), (v, self.size[1])))
        out = []
        for c in self.coef.T.astype("f4"):
            q = dict(zip(DEGREE, c))
            total = np.zeros_like(x)
            for i in range(3, -1, -1):
                row = np.zeros_like(x)
                for j in range(3 - i, -1, -1):
                    row = row * y + q[i, j]
                total = total * x + row
            out.append(total)
        return out


def _edges(im):
    im = cv2.GaussianBlur(im, (0, 0), 1.2)
    g = cv2.magnitude(cv2.Sobel(im, cv2.CV_32F, 1, 0), cv2.Sobel(im, cv2.CV_32F, 0, 1))
    g /= cv2.GaussianBlur(g, (0, 0), 25) + 1e-6 + .05 * g.mean()
    return np.minimum(g, 6)


def register(pairs):
    """pairs: [(ana Shot, bant Shot)]. Bütün çekimlerden tek dönüşüm."""
    m = Match(*pairs[0])
    w, h = int(m.size[0] * m.k), int(m.size[1] * m.k)          # ana görüntü, bandın çözünürlüğünde
    gu, gv = np.meshgrid((np.arange(w, dtype="f4") + .5) / m.k - .5, (np.arange(h, dtype="f4") + .5) / m.k - .5)

    def load(s):
        low, high = _tone(s.path)
        im = cv2.imdecode(np.fromfile(s.path, np.uint8), cv2.IMREAD_UNCHANGED).astype("f4")
        return np.clip((im - low) / (high - low), 0, 1)
    images = [(_edges(cv2.resize(load(a), (w, h), interpolation=cv2.INTER_AREA)), _edges(load(b))) for a, b in pairs]

    def moved():
        x, y = m(gu, gv)
        ok = (x > 2) & (y > 2) & (x < m.inner[0] - 3) & (y < m.inner[1] - 3)
        return x, y, ok
    # kaba kayma: bütün görüntü, her çekimin oyu
    x, y, _ = moved()
    win = cv2.createHanningWindow((w, h), cv2.CV_32F)
    votes = np.array([cv2.phaseCorrelate(a, cv2.remap(b, x, y, cv2.INTER_LINEAR), win)[0] for a, b in images])
    m.coef[DEGREE.index((0, 0))] += np.median(votes, 0)
    for size, terms in ((192, 1), (128, 2), (96, 3), (96, 3)):
        x, y, ok = moved()
        win = cv2.createHanningWindow((size, size), cv2.CV_32F)
        rows = []
        for a, b in images:
            q = cv2.remap(b, x, y, cv2.INTER_LINEAR)
            for r in np.linspace(0, h - size, max(3, int(1.3 * h / size))).astype(int):
                for c in np.linspace(0, w - size, max(3, int(1.3 * w / size))).astype(int):
                    box = np.s_[r:r + size, c:c + size]
                    if not ok[box].all():
                        continue
                    (dx, dy), sure = cv2.phaseCorrelate(a[box], q[box], win)
                    if sure > .08 and np.hypot(dx, dy) < size / 6:
                        i, j = r + size // 2, c + size // 2
                        rows.append((gu[i, j], gv[i, j], x[i, j] + dx, y[i, j] + dy))
        if len(rows) < 30:
            raise PaftaError(f"“{BANDS[pairs[0][1].band]}” bandı öteki bantlarla çakıştırılamadı. Fotoğraflar tekdüze ya da bulanık olabilir.")
        rows = np.array(rows, float)
        use = [n for n, (i, j) in enumerate(DEGREE) if i + j <= terms]
        A, weight = _basis(rows[:, 0], rows[:, 1], m.size)[:, use], np.ones(len(rows))
        for _ in range(15):
            coef = np.linalg.lstsq(A * weight[:, None], rows[:, 2:] * weight[:, None], rcond=None)[0]
            miss = np.hypot(*(rows[:, 2:] - A @ coef).T)
            scale = 1.5 * np.median(miss) + .05
            weight = np.where(miss < 4 * scale, 1 / np.sqrt(1 + (miss / scale)**2), 0)
        m.coef[:] = 0
        m.coef[use] = coef
        m.error, m.count = float(np.median(miss)), len(rows)
    return m


def prepare(paths, crs=None, quality="Normal", report=lambda text: None, control=None):
    """Ana bandın Survey'i ve eklenen .shots, .bands."""
    report("Bantlar ayrılıyor")
    groups = captures(paths)
    if not groups:
        raise PaftaError("Çok bantlı kamera fotoğrafı bulunamadı. MicaSense ve DJI'nin bant başına bir .tif dosyası gerekir.")
    have = {b for g in groups for b in g if sum(b in q for q in groups) > .5 * len(groups)}
    ref = next((b for b in REFERENCE if b in have), None)
    bands = [b for b in ORDER if b in have]
    if ref is None or len(bands) < 2:
        raise PaftaError("Çekimlerde en az iki bant olmalı.")
    full = {g[ref].path: g for g in groups if have <= set(g)}
    s = Survey(list(full), crs, quality, report, control)
    for p in s.photos:
        p.tone = _tone(p.path)
    s.shots, s.bands, s.reference = [full[p.path] for p in s.photos], bands, ref
    return s


def align_bands(s, count=14):
    """Her bandın ana banda dönüşümü; konumu bulunan çekimlerden."""
    used = [g for g, p in zip(s.shots, s.photos) if p.R is not None]
    some = [used[i] for i in np.unique(np.linspace(0, len(used) - 1, min(count, len(used))).astype(int))]
    s.match = {}
    for b in s.bands:
        if b != s.reference:
            s.report(f"Bantlar çakıştırılıyor: {BANDS[b]}")
            s.match[b] = register([(g[s.reference], g[b]) for g in some])
    return s


def ortho(s, folder, cell=0.0):
    """Yansıtım ortofotosu (.tif, her bant 0-1)."""
    index = {id(p): g for p, g in zip(s.photos, s.shots)}
    shots = [index[id(p)] for p in s.used]
    k = min((s.match[b].k for b in s.match), default=1.0)
    cell, w, h, t = s.ortho_grid(cell or float(f"{1.2 * s.ground() / min(k, 1):.2g}"))
    size = [(p.width, p.height) for p in s.used]

    def small(b):
        def load(p, scale):
            pw, ph = round(p.width * scale), round(p.height * scale)
            u, v = np.meshgrid((np.arange(pw, dtype="f4") + .5) / scale - .5, (np.arange(ph, dtype="f4") + .5) / scale - .5)
            if b in s.match:
                u, v = s.match[b](u, v)
            im = cv2.GaussianBlur(np.maximum(reflectance(index[id(p)][b]), 0), (0, 0), 2)
            return cv2.remap(im, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return load
    s.report("Fotoğrafların parlaklığı dengeleniyor")
    gain = np.array([s._gains(small(b), haze=.01) for b in s.bands]).T
    cache = {}

    def sample(k, u, v):
        if k not in cache:
            while len(cache) >= 10:
                cache.pop(next(iter(cache)))
            cache[k] = [reflectance(shots[k][b]) for b in s.bands]
        else:
            cache[k] = cache.pop(k)
        out, seen = np.empty((*u.shape, len(s.bands)), "f4"), np.ones(u.shape, bool)
        inside = (u > -1) & (v > -1) & (u < size[k][0]) & (v < size[k][1])     # dönüşüm görüntü dışında anlamsız
        a, c = np.where(inside, u, 0), np.where(inside, v, 0)
        for n, (b, im) in enumerate(zip(s.bands, cache[k])):
            x, y = s.match[b](a, c) if b in s.match else (a, c)
            seen &= (x > 1) & (y > 1) & (x < im.shape[1] - 2) & (y < im.shape[0] - 2)
            out[..., n] = cv2.remap(im, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * gain[k, n]
        return out, seen & inside
    path = Path(folder) / "ortofoto.tif"
    prof = raster._profile(w, h, t, rasterio.crs.CRS.from_user_input(s.crs.to_wkt()), "float32", np.nan, len(s.bands))
    with rasterio.open(path, "w", **prof) as dst:
        for window, color, on in s.blend(cell, w, h, len(s.bands), sample):
            dst.write(np.where(on, np.moveaxis(np.maximum(color, 0), -1, 0), np.nan).astype("f4"), window=window)
        for i, b in enumerate(s.bands, 1):
            dst.set_band_description(i, BANDS[b])
    raster._finish(str(path))
    s.ortho_cell = cell
    return path


def rows(s):
    """Rapora eklenen satırlar."""
    done = all(g[b].calibrated for g in s.shots for b in s.bands)
    return [("Işık algılayıcısıyla yansıtım (1: var, 0: göreli değer)", float(done))] + [
        (f"{BANDS[b]}: çakışma hatası (piksel)", round(m.error, 3)) for b, m in s.match.items()]
