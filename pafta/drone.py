"""Drone fotoğraflarından nokta bulutu, yüzey modeli (DSM) ve ortofoto.

Adımlar: EXIF konumu -> SIFT ile eşleştirme -> artımlı konumlandırma -> GPS ağırlıklı ışın demeti
dengelemesi -> çift çift yoğun eşleştirme (SGBM) -> hücre hücre ortanca yükseklik -> ortofoto.
Hesaplar, başlangıcı ilk fotoğrafın yanında olan metre birimli yerel sistemde yapılır.
"""
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from PIL import Image
from pyproj import CRS, Transformer
from rasterio.fill import fillnodata
from rasterio.transform import from_origin
from rasterio.windows import Window
from scipy import linalg, sparse
from scipy.spatial import cKDTree

from . import raster
from .core import Layer, PaftaError, open_raster, open_vector

EXT = {".jpg", ".jpeg", ".tif", ".tiff", ".png"}
QUALITY = {"Hızlı önizleme": (1200, 700), "Normal": (2000, 1300), "Yüksek": (3200, 2200)}     # (eşleştirme, yoğun) uzun kenar
MAX_PHOTOS = 1500
log = logging.getLogger(__name__)


@dataclass
class Photo:
    path: str
    width: int
    height: int
    focal: float            # piksel
    camera: str
    lon: float = np.nan
    lat: float = np.nan
    alt: float = np.nan
    pos: np.ndarray = None  # GPS, yerel sistem
    R: np.ndarray = None    # dünya -> kamera
    C: np.ndarray = None
    cam: int = 0
    keys: np.ndarray = field(default=None, repr=False)
    desc: np.ndarray = field(default=None, repr=False)
    tone: tuple = None      # 16 bitlik fotoğrafın 0-255'e çevrilen aralığı

    @property
    def name(self):
        return Path(self.path).name


def _ratio(v):
    try:
        return float(v)
    except (TypeError, ValueError, ZeroDivisionError):
        return np.nan


def _degrees(v, ref):
    d = [_ratio(x) for x in v]
    out = d[0] + d[1] / 60 + (d[2] if len(d) > 2 else 0) / 3600
    return -out if str(ref).strip("\x00 ").upper() in ("S", "W") else out


def read_photo(path):
    try:
        with Image.open(path) as im:
            w, h = im.size
            exif = im.getexif()
            sub, gps = exif.get_ifd(0x8769), exif.get_ifd(0x8825)
    except Exception as exc:
        raise PaftaError(f"Fotoğraf okunamadı: {Path(path).name}\n{exc}") from exc
    f35, f = _ratio(sub.get(0xA405)), _ratio(sub.get(0x920A))
    if f35 > 0:
        focal = f35 / 36 * max(w, h)
    else:           # odak düzlemi çözünürlüğünden
        res, unit = _ratio(sub.get(0xA20E)), {3: 10.0, 4: 1.0}.get(sub.get(0xA210), 25.4)
        focal = f * res / unit if f > 0 and res > 0 else .8 * max(w, h)
        if not .3 * max(w, h) < focal < 10 * max(w, h):
            focal = .8 * max(w, h)
    p = Photo(str(path), w, h, focal, f"{str(exif.get(0x0110, '')).strip()}|{w}x{h}|{f:.1f}")
    if 2 in gps and 4 in gps:
        try:
            p.lat, p.lon = _degrees(gps[2], gps.get(1, "N")), _degrees(gps[4], gps.get(3, "E"))
            p.alt = _ratio(gps.get(6, 0)) * (-1 if gps.get(5) in (1, b"\x01") else 1)
        except (IndexError, TypeError):
            pass
    if p.lat == 0 and p.lon == 0:
        p.lat = p.lon = np.nan
    return p


def image(photo, scale=1.0, gray=False):
    raw = np.fromfile(photo.path, np.uint8)         # cv2.imread Windows'ta Türkçe yolları açamaz
    if photo.tone:
        im = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    else:
        im = cv2.imdecode(raw, (cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR) | cv2.IMREAD_IGNORE_ORIENTATION)
    if im is None:
        raise PaftaError(f"Fotoğraf okunamadı: {photo.name}")
    if photo.tone:
        low, high = photo.tone
        im = np.clip((im.astype("f4") - low) * (255 / (high - low)), 0, 255).astype("u1")
        im = im if gray else cv2.merge([im] * 3)
    return im if scale == 1 else cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


# --- eşleştirme
def _features(photo, size, count=8000):
    s = min(1.0, size / max(photo.width, photo.height))
    g = image(photo, s, True)
    k, d = cv2.SIFT_create(count, contrastThreshold=.02).detectAndCompute(g, None)
    if d is None or len(k) < 50:
        photo.keys, photo.desc = np.empty((0, 2)), np.empty((0, 128), "f4")
        return
    # aynı noktanın farklı yönlü kopyaları tek noktadır
    xy = np.array([p.pt for p in k])
    photo.keys = (xy + .5) / s - .5
    d = np.sqrt(d / np.maximum(d.sum(1, keepdims=True), 1e-9))
    photo.desc = d.astype("f4")


def _pairs(photos, near=12):
    xyz = np.array([p.pos for p in photos])
    k = min(near + 1, len(photos))
    idx = cKDTree(xyz).query(xyz, k)[1]
    return sorted({(min(i, j), max(i, j)) for i, row in enumerate(idx) for j in np.atleast_1d(row) if i != j})


def normal(p, k, xy):
    """Piksel -> bozulması giderilmiş ışın (x/z, y/z)."""
    f, cx, cy, k1, k2 = k
    q = (np.asarray(xy, float) - [cx, cy]) / f
    out = q.copy()
    for _ in range(8):
        r2 = (out**2).sum(1, keepdims=True)
        out = q / (1 + k1 * r2 + k2 * r2 * r2)
    return out


def _match(a, b, ka, kb):
    if len(a.desc) < 50 or len(b.desc) < 50:
        return None
    m = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 4}, {"checks": 48})
    ab, ba = m.knnMatch(a.desc, b.desc, 2), m.knnMatch(b.desc, a.desc, 1)
    back = np.array([r[0].trainIdx if r else -1 for r in ba])
    good = np.array([(r[0].queryIdx, r[0].trainIdx) for r in ab if len(r) == 2 and r[0].distance < .8 * r[1].distance and back[r[0].trainIdx] == r[0].queryIdx], int).reshape(-1, 2)
    if len(good) < 25:
        return None
    x, y = normal(a, ka, a.keys[good[:, 0]]), normal(b, kb, b.keys[good[:, 1]])
    E, mask = cv2.findEssentialMat(x, y, np.eye(3), cv2.RANSAC, .9999, 2.5 / ka[0], maxIters=2000)
    if E is None or E.shape != (3, 3):
        return None
    keep = mask.ravel() > 0
    return (good[keep], E) if keep.sum() >= 20 and keep.mean() > .25 else None


def _tracks(photos, matches):
    """Eşleşmeleri zincirler; bir fotoğrafta iki kez görünen zincir atılır. -> (foto, anahtar, zincir)"""
    base = np.concatenate([[0], np.cumsum([len(p.keys) for p in photos])])
    a = np.concatenate([base[i] + m[:, 0] for (i, _), (m, _) in matches.items()])
    b = np.concatenate([base[j] + m[:, 1] for (_, j), (m, _) in matches.items()])
    n = base[-1]
    lab = sparse.csgraph.connected_components(sparse.coo_matrix((np.ones(len(a)), (a, b)), (n, n)), directed=False)[1]
    used = np.unique(np.concatenate([a, b]))
    owner, lab = np.searchsorted(base, used, "right") - 1, lab[used]
    order = np.lexsort((owner, lab))
    used, owner, lab = used[order], owner[order], lab[order]
    twice = (np.diff(lab) == 0) & (np.diff(owner) == 0)
    bad = np.isin(lab, lab[1:][twice])
    used, owner, lab = used[~bad], owner[~bad], lab[~bad]
    return owner, used - base[owner], np.unique(lab, return_inverse=True)[1]


# --- ışın demeti dengelemesi
def rodrigues(w):
    """(n, 3) dönme vektörü -> (n, 3, 3)"""
    t = np.linalg.norm(w, axis=1)[:, None, None]
    K = np.zeros((len(w), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -w[:, 2], w[:, 1], -w[:, 0]
    K = K - K.transpose(0, 2, 1)
    with np.errstate(all="ignore"):
        s, c = np.where(t > 1e-9, np.sin(t) / t, 1), np.where(t > 1e-9, (1 - np.cos(t)) / t**2, .5)
    return np.eye(3) + s * K + c * (K @ K)


def project(R, C, k, X):
    """Her satır kendi kamerasıyla. k: (n, 5) f, cx, cy, k1, k2. -> piksel, derinlik"""
    q = np.einsum("nij,nj->ni", R, X - C)
    with np.errstate(all="ignore"):
        x, y = q[:, 0] / q[:, 2], q[:, 1] / q[:, 2]
    r2 = x * x + y * y
    d = 1 + k[:, 3] * r2 + k[:, 4] * r2 * r2
    return np.column_stack([k[:, 0] * x * d + k[:, 1], k[:, 0] * y * d + k[:, 2]]), q[:, 2]


def adjust(R, C, K, group, X, obs, prior=None, fixed=None, rounds=15, free=True, loss=2.0):
    """Schur tümleyenli Levenberg-Marquardt. obs: (kamera, nokta, uv). prior: (konumlar, ağırlıklar). fixed: (nokta no, konum, ağırlık).

    Döner: R, C, K, X, artıklar (piksel)."""
    cam, pt, uv = obs
    n, m, g = len(R), len(X), len(K)
    R, C, K, X = R.copy(), C.copy(), K.copy(), X.copy()
    nc = 6 * n + 5 * g
    rows = np.arange(len(cam))
    start = K.copy()

    def residual(R, C, K, X):
        p, z = project(R[cam], C[cam], K[group[cam]], X[pt])
        r = np.where((z > 0)[:, None], p - uv, 1e3)
        return np.nan_to_num(r, nan=1e3)

    def cost(r, C, K, X):
        e = np.hypot(*r.T)
        out = np.where(e < loss, e * e, 2 * loss * e - loss * loss).sum()
        if prior is not None:
            out += (((C - prior[0]) * prior[1])**2).sum()
        if fixed is not None:
            out += (((X[fixed[0]] - fixed[1]) * fixed[2])**2).sum()
        return out + (((K - start) * weak)**2).sum()
    weak = np.column_stack([20 / start[:, 0], np.full(g, .05), np.full(g, .05), np.full(g, 10.0), np.full(g, 10.0)]) * (1 if free else 1e7)
    r = residual(R, C, K, X)
    now, lam = cost(r, C, K, X), 1e-4
    for _ in range(rounds):
        Rc, k = R[cam], K[group[cam]]
        q = np.einsum("nij,nj->ni", Rc, X[pt] - C[cam])
        z = np.where(q[:, 2] > 1e-6, q[:, 2], 1e-6)
        x, y = q[:, 0] / z, q[:, 1] / z
        r2 = x * x + y * y
        d, e = 1 + k[:, 3] * r2 + k[:, 4] * r2 * r2, 2 * (k[:, 3] + 2 * k[:, 4] * r2)
        f = k[:, 0]
        A = np.empty((len(cam), 2, 2))
        A[:, 0, 0], A[:, 0, 1], A[:, 1, 0], A[:, 1, 1] = f * (d + x * x * e), f * x * y * e, f * x * y * e, f * (d + y * y * e)
        B = np.zeros((len(cam), 2, 3))
        B[:, 0, 0] = B[:, 1, 1] = 1 / z
        B[:, 0, 2], B[:, 1, 2] = -x / z, -y / z
        J = A @ B
        S = np.zeros((len(cam), 3, 3))
        S[:, 0, 1], S[:, 0, 2], S[:, 1, 2] = q[:, 2], -q[:, 1], q[:, 0]     # -[q]x
        S = S - S.transpose(0, 2, 1)
        Jp = J @ Rc
        Ji = np.zeros((len(cam), 2, 5))
        Ji[:, 0, 0], Ji[:, 1, 0], Ji[:, 0, 1], Ji[:, 1, 2] = x * d, y * d, 1, 1
        Ji[:, 0, 3], Ji[:, 1, 3], Ji[:, 0, 4], Ji[:, 1, 4] = f * x * r2, f * y * r2, f * x * r2 * r2, f * y * r2 * r2
        err = np.hypot(*r.T)
        w = np.sqrt(np.where(err < loss, 1, loss / np.maximum(err, 1e-12)))[:, None]
        Jc = np.concatenate([J @ S, -Jp, Ji], axis=2) * w[:, :, None]
        Jp, rw = Jp * w[:, :, None], r * w
        cols = np.column_stack([6 * cam[:, None] + np.arange(6), 6 * n + 5 * group[cam][:, None] + np.arange(5)])
        big = sparse.csr_matrix((Jc.ravel(), (np.repeat(np.arange(2 * len(cam)), 11), np.repeat(cols, 2, axis=0).ravel())), (2 * len(cam), nc))
        U = (big.T @ big).toarray()
        gc = big.T @ rw.ravel()
        V = np.zeros((m, 3, 3))
        np.add.at(V, pt, np.einsum("nki,nkj->nij", Jp, Jp))
        gp = np.zeros((m, 3))
        np.add.at(gp, pt, np.einsum("nki,nk->ni", Jp, rw))
        if prior is not None:
            i = (6 * np.arange(n)[:, None] + [3, 4, 5]).ravel()
            U[i, i] += (prior[1]**2).ravel()
            gc[i] += ((C - prior[0]) * prior[1]**2).ravel()
        if fixed is not None:
            for a in range(3):
                np.add.at(V[:, a, a], fixed[0], fixed[2][:, a]**2)
            np.add.at(gp, fixed[0], (X[fixed[0]] - fixed[1]) * fixed[2]**2)
        i = 6 * n + np.arange(5 * g)
        U[i, i] += weak.ravel()**2
        gc[i] += ((K - start) * weak**2).ravel()
        points = sparse.csr_matrix((Jp.ravel(), (np.repeat(np.arange(2 * len(cam)), 3), np.repeat(3 * pt[:, None] + np.arange(3), 2, axis=0).ravel())), (2 * len(cam), 3 * m))
        W = (big.T @ points).tocsr()
        while True:
            Vd = V.copy()
            for a in range(3):
                Vd[:, a, a] += lam * V[:, a, a] + 1e-9
            inv = np.linalg.inv(Vd)
            block = sparse.bsr_matrix((inv, np.arange(m), np.arange(m + 1)), (3 * m, 3 * m)).tocsr()
            T = W @ block
            H = U - (T @ W.T).toarray()
            H[np.arange(nc), np.arange(nc)] += lam * np.diag(U) + 1e-9
            try:
                dc = -linalg.cho_solve(linalg.cho_factor(H), gc - T @ gp.ravel())
            except linalg.LinAlgError:
                lam *= 10
                if lam > 1e8:
                    return R, C, K, X, r
                continue
            dp = -np.einsum("nij,nj->ni", inv, gp + (W.T @ dc).reshape(-1, 3))
            step = dc[:6 * n].reshape(-1, 6)
            R1, C1, K1, X1 = rodrigues(step[:, :3]) @ R, C + step[:, 3:], K + dc[6 * n:].reshape(-1, 5), X + dp
            r1 = residual(R1, C1, K1, X1)
            new = cost(r1, C1, K1, X1)
            if new < now:
                break
            lam *= 10
            if lam > 1e8:
                return R, C, K, X, r
        gain = (now - new) / now
        R, C, K, X, r, now, lam = R1, C1, K1, X1, r1, new, max(lam / 10, 1e-9)
        if gain < 1e-5:
            break
    return R, C, K, X, r


def triangulate(R, C, x, cam, pt, count):
    """Doğrusal üçgenleme; her nokta için bütün ışınlara en yakın yer. x: bozulmasız ışınlar."""
    d = np.einsum("nji,nj->ni", R[cam], np.column_stack([x, np.ones(len(x))]))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    P = np.eye(3) - d[:, :, None] * d[:, None, :]
    A, b = np.zeros((count, 3, 3)), np.zeros((count, 3))
    np.add.at(A, pt, P)
    np.add.at(b, pt, np.einsum("nij,nj->ni", P, C[cam]))
    # ışınlar arasındaki en büyük açı
    mean = np.zeros((count, 3))
    np.add.at(mean, pt, d)
    mean /= np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-12)
    spread = np.zeros(count)
    np.maximum.at(spread, pt, np.degrees(np.arccos(np.clip((d * mean[pt]).sum(1), -1, 1))))
    ok = spread > .75
    X = np.full((count, 3), np.nan)
    X[ok] = np.linalg.solve(A[ok], b[ok][:, :, None])[:, :, 0]
    return X


def similarity(a, b):
    """a -> b benzerlik dönüşümü (ölçek, dönme, öteleme)."""
    ma, mb = a.mean(0), b.mean(0)
    u, s, vt = np.linalg.svd((b - mb).T @ (a - ma) / len(a))
    d = np.array([1, 1, np.sign(np.linalg.det(u @ vt))])
    R = u @ np.diag(d) @ vt
    c = (s * d).sum() / ((a - ma)**2).sum(1).mean()
    return c, R, mb - c * R @ ma


class Survey:
    """Bir uçuşun fotoğrafları ve hesap sonuçları."""

    def __init__(self, paths, crs=None, quality="Normal", report=lambda text: None, control=None):
        files = sorted({str(p) for p in paths if Path(p).suffix.lower() in EXT})
        if len(files) < 3:
            raise PaftaError("En az üç fotoğraf gerekir.")
        if len(files) > MAX_PHOTOS:
            raise PaftaError(f"En çok {MAX_PHOTOS} fotoğraf işlenir; {len(files)} seçildi. Uçuşu bölerek çalıştır.")
        self.report, (self.sparse_size, self.dense_size) = report, QUALITY[quality]
        self.threads = max(1, (os.cpu_count() or 2) - 0)
        self.report("Fotoğraf bilgileri okunuyor")
        photos = [read_photo(p) for p in files]
        self.skipped = [p.name for p in photos if not np.isfinite(p.lat + p.lon)]
        photos = [p for p in photos if np.isfinite(p.lat + p.lon)]
        if len(photos) < 3:
            raise PaftaError("Fotoğrafların en az üçünde GPS konumu olmalı. Konumlar fotoğrafın içinde (EXIF) bulunur; "
                             "mesajlaşma uygulamaları bu bilgiyi siler, dosyaları doğrudan drone'dan kopyala.")
        lon, lat = np.median([p.lon for p in photos]), np.median([p.lat for p in photos])
        if crs is None:
            crs = CRS.from_epsg((32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1)
        self.crs = CRS(crs)
        if not self.crs.is_projected or abs(self.crs.axis_info[0].unit_conversion_factor - 1) > 1e-9:
            raise PaftaError("Sonuç için metre birimli bir koordinat sistemi seç.")
        x, y = Transformer.from_crs(4326, self.crs, always_xy=True).transform([p.lon for p in photos], [p.lat for p in photos])
        z = np.nan_to_num([p.alt for p in photos])
        xyz = np.column_stack([x, y, z])
        self.origin = np.floor(np.median(xyz, axis=0))
        for p, v in zip(photos, xyz - self.origin):
            p.pos = v
        size = np.ptp(xyz[:, :2], axis=0).max()
        if size > 30_000:
            raise PaftaError("Fotoğraflar birbirinden çok uzak. Aynı uçuşa ait olduklarından emin ol.")
        spread = np.linalg.svd(xyz[:, :2] - xyz[:, :2].mean(0), compute_uv=False)
        self.strip = len(photos) < 3 or spread[1] < .08 * spread[0]
        if self.strip and control is None:
            raise PaftaError("Fotoğraflar tek bir hat üzerinde; bu durumda eğim belirlenemez. En az iki uçuş hattı ya da yer kontrol noktası dosyası gerekir.")
        cams = {c: i for i, c in enumerate(dict.fromkeys(p.camera for p in photos))}
        self.K = np.zeros((len(cams), 5))
        for p in photos:
            p.cam = cams[p.camera]
            self.K[p.cam] = [p.focal, (p.width - 1) / 2, (p.height - 1) / 2, 0, 0]
        self.photos = photos
        self.control = self._read_control(control) if control else None

    # --- yer kontrol noktaları
    def _read_control(self, path):
        """Satır: X Y Z piksel_x piksel_y fotoğraf [ad]. İlk satır EPSG:xxxx olabilir."""
        text = Path(path).read_text(encoding="utf-8-sig", errors="replace").splitlines()
        lines = [t.replace("\t", " ").strip() for t in text if t.strip() and not t.startswith("#")]
        crs = self.crs
        if lines and lines[0].upper().startswith("EPSG"):
            try:
                crs = CRS(lines.pop(0).strip())
            except Exception as exc:
                raise PaftaError(f"Kontrol dosyasındaki koordinat sistemi anlaşılmadı: {exc}") from exc
        names = {p.name.lower(): i for i, p in enumerate(self.photos)}
        rows = []
        for n, t in enumerate(lines, 1):
            c = t.split()
            try:
                x, y, z, u, v = (float(k.replace(",", ".")) for k in c[:5])
            except (ValueError, IndexError):
                raise PaftaError(f"Kontrol dosyasının {n}. satırı anlaşılmadı: {t[:80]}\nBiçim: X Y Z piksel_x piksel_y fotoğraf") from None
            if len(c) > 5 and c[5].lower() in names:
                rows.append((x, y, z, u, v, names[c[5].lower()], c[6] if len(c) > 6 else f"{x:.3f},{y:.3f}"))
        g = pd.DataFrame(rows, columns=["x", "y", "z", "u", "v", "photo", "name"])
        if g["name"].nunique() < 3:
            raise PaftaError("En az üç kontrol noktasının seçilen fotoğraflarda işaretlenmiş olması gerekir.")
        g["x"], g["y"] = Transformer.from_crs(crs, self.crs, always_xy=True).transform(g["x"], g["y"])
        g[["x", "y", "z"]] -= self.origin
        return g

    # --- konumlandırma
    def align(self):
        ps = self.photos
        with ThreadPoolExecutor(self.threads) as pool:
            for n, _ in enumerate(pool.map(lambda p: _features(p, self.sparse_size), ps), 1):
                if n % 5 == 0 or n == len(ps):
                    self.report(f"Fotoğraflarda ayrıntı aranıyor: {n}/{len(ps)}")
            pairs = _pairs(ps)
            matches = {}
            found = pool.map(lambda ij: _match(ps[ij[0]], ps[ij[1]], self.K[ps[ij[0]].cam], self.K[ps[ij[1]].cam]), pairs)
            for n, (ij, m) in enumerate(zip(pairs, found), 1):
                if m is not None:
                    matches[ij] = m
                if n % 10 == 0 or n == len(pairs):
                    self.report(f"Fotoğraflar eşleştiriliyor: {n}/{len(pairs)}")
        if not matches:
            raise PaftaError("Fotoğraflar birbiriyle eşleşmedi. Bindirme en az %60 olmalı; su, kar ve hareketli yüzeyler eşleşmez.")
        cam, key, pt = _tracks(ps, matches)
        uv = np.empty((len(cam), 2))
        for i, p in enumerate(ps):
            uv[cam == i] = p.keys[key[cam == i]]
            p.desc = None
        self._grow(cam, pt, uv, matches)
        return self

    def _rays(self, cam, uv):
        out = np.empty_like(uv)
        g = np.array([p.cam for p in self.photos])[cam]
        for k in range(len(self.K)):
            out[g == k] = normal(None, self.K[k], uv[g == k])
        return out

    def _start(self, matches):
        """Tabanı yeterli, eşleşmesi çok olan ilk çift."""
        best = []
        for (i, j), (m, E) in matches.items():
            a, b = self.photos[i], self.photos[j]
            x, y = normal(a, self.K[a.cam], a.keys[m[:, 0]]), normal(b, self.K[b.cam], b.keys[m[:, 1]])
            H, mask = cv2.findHomography(x, y, cv2.RANSAC, 3 / self.K[a.cam][0])
            move = np.median(np.hypot(*(x - y).T))
            best.append((len(m) * min(move, .5), i, j))
        for _, i, j in sorted(best, reverse=True)[:20]:
            m, E = matches[i, j]
            a, b = self.photos[i], self.photos[j]
            x, y = normal(a, self.K[a.cam], a.keys[m[:, 0]]), normal(b, self.K[b.cam], b.keys[m[:, 1]])
            n, R, t, mask = cv2.recoverPose(E, x, y, np.eye(3))[:4]
            if n > .7 * len(m):
                return i, j, R, (-R.T @ t).ravel()
        raise PaftaError("Başlangıç için uygun fotoğraf çifti bulunamadı. Bindirmeyi ve netliği denetle.")

    def _grow(self, cam, pt, uv, matches):
        ps, count = self.photos, pt.max() + 1
        n = len(ps)
        group = np.array([p.cam for p in ps])
        R, C, done = np.tile(np.eye(3), (n, 1, 1)), np.zeros((n, 3)), np.zeros(n, bool)
        i, j, R[j], C[j] = self._start(matches)
        done[[i, j]] = True
        placed, alive = False, np.ones(len(cam), bool)
        X = np.full((count, 3), np.nan)

        def refresh(share=150, rounds=6, limits=(4.0,)):
            """Üçgenle, seçilmiş noktalarla dengele, kaba hataları at."""
            nonlocal X
            for limit in limits:
                on = alive & done[cam]
                on &= np.bincount(pt[on], minlength=count)[pt] >= 2
                X = triangulate(R, C, self._rays(cam[on], uv[on]), cam[on], pt[on], count)
                p, z = project(R[cam], C[cam], self.K[group[cam]], np.nan_to_num(X[pt]))
                good = on & np.isfinite(X[pt, 0]) & (z > 0) & (np.hypot(*(p - uv).T) < 10 * limit)
                good &= np.bincount(pt[good], minlength=count)[pt] >= 2
                if good.sum() < 40:
                    raise PaftaError("Konumlandırma ilerlemedi; fotoğraflar arasında yeterli ortak nokta yok.")
                part = good & self._choose(cam, pt, good, n, count, share)[pt]
                who, c = np.unique(cam[part], return_inverse=True)
                which, q = np.unique(pt[part], return_inverse=True)
                prior = None
                if placed:
                    far = np.array([p.pos for p in ps])[who]
                    prior = far, np.tile([self.gps[0], self.gps[0], self.gps[1]], (len(who), 1))
                r, cc, k, x, e = adjust(R[who], C[who], self.K, group[who], X[which], (c, q, uv[part]), prior, None, rounds, free=len(who) >= 5)
                R[who], C[who], self.K = r, cc, k
                X = triangulate(R, C, self._rays(cam[good], uv[good]), cam[good], pt[good], count)
                p, z = project(R[cam], C[cam], self.K[group[cam]], np.nan_to_num(X[pt]))
                wrong = good & ((np.hypot(*(p - uv).T) > limit) | (z <= 0) | ~np.isfinite(X[pt, 0]))
                alive[wrong] = False
                X[np.bincount(pt[good & ~wrong], minlength=count) < 2] = np.nan
        self.gps = 1 / 2.0, 1 / 4.0         # EXIF konumunun beklenen hatası: yatay 2 m, düşey 4 m
        refresh()
        while not done.all():
            seen = np.isfinite(X[pt, 0]) & alive
            have = np.bincount(cam[seen], minlength=n) * ~done
            if have.max() < 20:
                break
            ready = np.nonzero(have >= max(20, .6 * have.max()))[0]
            ready = ready[np.argsort(-have[ready])][:max(2, done.sum() // 3)]
            fresh = 0
            for k in ready:
                on = seen & (cam == k)
                rays = self._rays(cam[on], uv[on])
                ok, rv, tv, inl = cv2.solvePnPRansac(X[pt[on]], rays, np.eye(3), None, iterationsCount=500, reprojectionError=6 / self.K[group[k]][0], confidence=.999, flags=cv2.SOLVEPNP_SQPNP)
                if not ok or inl is None or len(inl) < 15:
                    continue
                sel = inl.ravel()
                rv, tv = cv2.solvePnPRefineLM(X[pt[on]][sel], rays[sel], np.eye(3), None, rv, tv)
                R[k] = cv2.Rodrigues(rv)[0]
                C[k] = (-R[k].T @ tv).ravel()
                done[k], fresh = True, fresh + 1
            if not fresh:
                break
            if not placed and done.sum() >= 5 and self._wide(done):
                R, C, placed = self._place(R, C, done)
            refresh()
            self.report(f"Fotoğraflar konumlandırılıyor: {done.sum()}/{n}")
        if done.sum() < 3:
            raise PaftaError("Fotoğrafların çoğu konumlandırılamadı. Bindirme ya da netlik yetersiz.")
        if not placed:
            R, C, placed = self._place(R, C, done)
        self.gps = 1 / 1.5, 1 / 3.0
        alive[:] = True             # erken atılan iyi gözlemler geri dönsün
        self.report("Son dengeleme yapılıyor")
        refresh(400, 15, (6.0, 2.5, 1.5))
        on = alive & done[cam] & np.isfinite(X[pt, 0])
        on &= np.bincount(pt[on], minlength=count)[pt] >= 2
        who, c = np.unique(cam[on], return_inverse=True)
        which, q = np.unique(pt[on], return_inverse=True)
        points, obs = X[which], (c, q, uv[on])
        self.controls = None
        if self.control is not None:
            R, C, points = self._tie(R, C, who, group, points, obs)
        p, _ = project(R[who][c], C[who][c], self.K[group[who]][c], points[q])
        self.error = float(np.sqrt((((p - uv[on])**2).sum(1)).mean()))
        for k in range(n):
            ps[k].R, ps[k].C = (R[k], C[k]) if done[k] else (None, None)
        self.lost = [ps[k].name for k in range(n) if not done[k]]
        self.points, self.seen = points, (who[c], q, uv[on])
        d = (C - np.array([p.pos for p in ps]))[done]
        self.shift = np.sqrt((d**2).mean(0))
        self.used = [p for p in ps if p.R is not None]

    @staticmethod
    def _choose(cam, pt, good, n, count, share):
        """Dengelemeye girecek noktalar: önce çok fotoğrafta görünenler, her fotoğrafta en az `share` tane."""
        idx = np.nonzero(good)[0]
        length = np.bincount(pt[idx], minlength=count)
        jitter = np.random.default_rng(0).random(count)         # eşit uzunluktakiler kareye dağılsın
        order = idx[np.lexsort((-(length[pt[idx]] + jitter[pt[idx]]), cam[idx]))]
        first = np.concatenate([[0], np.cumsum(np.bincount(cam[order], minlength=n))])
        rank = np.arange(len(order)) - first[cam[order]]
        out = np.zeros(count, bool)
        out[pt[order[rank < share]]] = True
        return out

    def _wide(self, done):
        xy = np.array([p.pos[:2] for p in self.photos])[done]
        s = np.linalg.svd(xy - xy.mean(0), compute_uv=False)
        return s[1] > .15 * s[0]

    def _place(self, R, C, done):
        gps = np.array([p.pos for p in self.photos])
        use = np.nonzero(done)[0]
        c, Q, t = similarity(C[use], gps[use])
        e = np.linalg.norm(c * C[use] @ Q.T + t - gps[use], axis=1)     # kaba GPS hatası olanlar dışarıda bırakılır
        good = use[e <= max(3 * np.median(e), 1e-6)]
        if len(good) >= 4:
            c, Q, t = similarity(C[good], gps[good])
        return R @ Q.T, c * C @ Q.T + t, True

    def _tie(self, R, C, who, group, points, obs):
        """Yer kontrol noktalarına bağlar: önce benzerlik, sonra ağırlıklı dengeleme."""
        g = self.control[self.control["photo"].isin(who)]
        g = g[g.groupby("name")["photo"].transform("nunique") >= 2]
        names, idx = np.unique(g["name"], return_inverse=True)
        if len(names) < 3:
            raise PaftaError("Kontrol noktalarının en az üçü, konumlanan en az iki fotoğrafta işaretli olmalı.")
        true = g.groupby("name")[["x", "y", "z"]].first().loc[names].to_numpy()
        cam, uv = g["photo"].to_numpy(), g[["u", "v"]].to_numpy(float)
        X = triangulate(R, C, self._rays(cam, uv), cam, idx, len(names))
        ok = np.isfinite(X[:, 0])
        if ok.sum() < 3:
            raise PaftaError("Kontrol noktaları konumlanamadı. İşaretleri denetle.")
        c, Q, t = similarity(X[ok], true[ok])
        R, C, points, X = R @ Q.T, c * C @ Q.T + t, c * points @ Q.T + t, c * X @ Q.T + t
        place = {k: i for i, k in enumerate(who)}
        cc = np.concatenate([obs[0], [place[k] for k in cam]])
        pp = np.concatenate([obs[1], len(points) + idx])
        allx = np.vstack([points, np.where(ok[:, None], X, true)])
        fixed = len(points) + np.arange(len(names)), true, np.full((len(names), 3), 1 / .02)
        r, cn, self.K, allx, _ = adjust(R[who], C[who], self.K, group[who], allx, (cc, pp, np.vstack([obs[2], uv])), None, fixed, 25)
        R[who], C[who] = r, cn
        found = triangulate(R, C, self._rays(cam, uv), cam, idx, len(names))
        self.controls = pd.DataFrame({"ad": names, "dx_m": found[:, 0] - true[:, 0], "dy_m": found[:, 1] - true[:, 1], "dz_m": found[:, 2] - true[:, 2]})
        self.control_xyz = true
        return R, C, allx[:len(points)]

    # --- yoğun eşleştirme
    def ground(self):
        """Bir pikselin yerdeki boyu (m)."""
        cam, pt, _ = self.seen
        z = [np.median(((self.points[pt[cam == i]] - p.C) @ p.R.T)[:, 2]) / self.K[p.cam][0] for i, p in enumerate(self.photos) if p.R is not None]
        return float(np.median(z))

    def _stereo_pairs(self):
        ps, C = self.used, np.array([p.C for p in self.used])
        depth = self.ground() * np.median([self.K[p.cam][0] for p in ps])
        tree, out = cKDTree(C), set()
        for i, p in enumerate(ps):
            d, j = tree.query(C[i], min(10, len(ps)))
            axis = p.R[2]
            good = [(abs(b / depth - .25), k) for b, k in zip(d[1:], j[1:]) if .06 < b / depth < .7 and axis @ ps[k].R[2] > .94]
            out |= {(min(i, k), max(i, k)) for _, k in sorted(good)[:3]}
        return sorted(out)

    def _dense(self, i, j, near, far):
        """Bir çiftin yerel sistemdeki noktaları ve renkleri."""
        a, b = self.used[i], self.used[j]
        base = b.C - a.C
        length = np.linalg.norm(base)
        ex = base / length
        ez = a.R[2] + b.R[2]
        ez = ez - (ez @ ex) * ex
        ez /= np.linalg.norm(ez)
        Q = np.array([ex, np.cross(ez, ex), ez])            # dünya -> düzeltilmiş görüntü
        s = min(1.0, self.dense_size / max(a.width, a.height))
        f = self.K[a.cam][0] * s
        # ilk fotoğrafın köşelerini kapsayan düzeltilmiş görüntü
        k = self.K[a.cam]
        corner = np.array([(x, y) for x in np.linspace(0, a.width - 1, 9) for y in np.linspace(0, a.height - 1, 9)])
        ray = np.column_stack([normal(a, k, corner), np.ones(len(corner))]) @ a.R @ Q.T
        ray = ray[:, :2] / ray[:, 2:]
        lo, hi = np.floor(ray.min(0) * f), np.ceil(ray.max(0) * f)
        w, h = (hi - lo).astype(int) + 1
        if w * h > 4 * self.dense_size**2 or min(w, h) < 50:
            return None
        low = int(np.floor(f * length / far)) - 2
        most = min(w // 2, 1024) // 16 * 16
        span = min(int(np.ceil((f * length / near - low + 2) / 16)) * 16, most)     # sığmazsa en yakın yükseklikler taranmaz
        if span < 16:
            return None
        xx, yy = np.meshgrid(np.arange(w) + lo[0], np.arange(h) + lo[1])
        rays = np.stack([xx / f, yy / f, np.ones_like(xx)], -1).astype("f4")

        def warp(p):
            k = self.K[p.cam]
            q = rays @ (p.R @ Q.T).T.astype("f4")
            x, y = q[..., 0] / q[..., 2], q[..., 1] / q[..., 2]
            r2 = np.minimum(x * x + y * y, 4)
            d = 1 + k[3] * r2 + k[4] * r2 * r2
            im = image(p, s)
            mx, my = ((k[0] * x * d + k[1] + .5) * s - .5).astype("f4"), ((k[0] * y * d + k[2] + .5) * s - .5).astype("f4")
            inside = (mx > 1) & (my > 1) & (mx < im.shape[1] - 2) & (my < im.shape[0] - 2) & (q[..., 2] > 0)
            return cv2.remap(im, mx, my, cv2.INTER_LINEAR), inside
        (left, ok), (right, _) = warp(a), warp(b)
        g1, g2 = (cv2.createCLAHE(2.0, (8, 8)).apply(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)) for x in (left, right))
        block = 5
        m = cv2.StereoSGBM_create(low, span, block, 8 * block**2, 32 * block**2, 1, 31, 8, 100, 2, cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        disp = m.compute(g1, g2).astype("f4") / 16
        ok &= disp > max(low, .5)
        d = disp[ok]
        z = f * length / d
        pts = np.column_stack([rays[ok][:, 0] * z, rays[ok][:, 1] * z, z]) @ Q + a.C
        good = (z > near) & (z < far)
        return pts[good].astype("f4"), left[ok][good][:, ::-1]

    def model(self, folder, cell=0.0, cloud=True):
        """Yoğun noktalar, .laz bulutu ve yüzey modeli (DSM)."""
        pairs = self._stereo_pairs()
        if not pairs:
            raise PaftaError("Yoğun eşleştirme için uygun fotoğraf çifti yok.")
        scale = max(1.0, max(self.used[0].width, self.used[0].height) / self.dense_size)
        fine = self.ground() * scale
        cell = cell or float(f"{2 * fine:.2g}")
        xy = self.points[:, :2]
        lo, hi = np.percentile(xy, .2, axis=0), np.percentile(xy, 99.8, axis=0)
        pad = .05 * (hi - lo)
        lo, hi = np.floor((lo - pad + self.origin[:2]) / cell) * cell - self.origin[:2], hi + pad
        w, h = np.ceil((hi - lo) / cell).astype(int)
        raster._limit(w, h)
        zlo, zhi = np.percentile(self.points[:, 2], [.1, 99.9])
        room = .3 * (zhi - zlo) + 5
        zlo, zhi = zlo - room, zhi + room
        top = lo[1] + h * cell
        parts, writer = [], None
        n_points = 0
        cam, pt, _ = self.seen
        where = {id(p): i for i, p in enumerate(self.photos)}

        def reach(i, j):
            """Çiftin taranacağı uzaklıklar: kendi gördüğü bağlantı noktalarından, payıyla."""
            p, q = self.used[i], self.used[j]
            z = self.points[np.unique(pt[(cam == where[id(p)]) | (cam == where[id(q)])]), 2]
            z = z[(z > zlo) & (z < zhi)]
            a, b = np.percentile(z, [1, 99]) if len(z) > 20 else (zlo, zhi)
            drop = p.C[2]
            more = .5 * (b - a) + .1 * (drop - (a + b) / 2)
            return max(drop - min(b + more, zhi), .1 * (drop - zlo)), 1.05 * (drop - max(a - more, zlo - .2 * (drop - zlo)))
        if cloud:
            import laspy
            head = laspy.LasHeader(point_format=2, version="1.2")
            head.offsets, head.scales = self.origin, [.001] * 3
            try:
                head.add_crs(self.crs)
            except Exception:       # laspy'nin yazamadığı sistemlerde bulut yine de oluşur
                log.warning("nokta bulutuna koordinat sistemi yazılamadı", exc_info=True)
            writer = laspy.open(str(Path(folder) / "nokta_bulutu.laz"), "w", header=head)
        try:
            with ThreadPoolExecutor(min(self.threads, 3)) as pool:
                def job(ij):
                    return self._dense(*ij, *reach(*ij))
                for step in range(0, len(pairs), 6):
                    for got in pool.map(job, pairs[step:step + 6]):
                        if got is None or not len(got[0]):
                            continue
                        p, color = got
                        keep = (p[:, 2] > zlo) & (p[:, 2] < zhi)
                        c, r = ((p[:, 0] - lo[0]) / cell).astype(int), ((top - p[:, 1]) / cell).astype(int)
                        keep &= (p[:, 0] >= lo[0]) & (c < w) & (p[:, 1] <= top) & (r >= 0) & (r < h)
                        p, color, key = p[keep], color[keep], (r * w + c)[keep].astype("i4")
                        if not len(p):
                            continue
                        order = np.lexsort((p[:, 2], key))
                        k, first, size = np.unique(key[order], return_index=True, return_counts=True)
                        mid = order[first + size // 2]
                        parts.append((k, p[mid, 2]))
                        if writer is not None:
                            rec = laspy.ScaleAwarePointRecord.zeros(len(mid), header=head)
                            q = p[mid].astype(float) + self.origin
                            rec.x, rec.y, rec.z = q.T
                            rec.red, rec.green, rec.blue = (color[mid].astype("u2") * 257).T
                            writer.write_points(rec)
                            n_points += len(mid)
                    self.report(f"Yoğun eşleştirme: {min(step + 6, len(pairs))}/{len(pairs)}")
        finally:
            if writer is not None:
                writer.close()
        if not parts:
            raise PaftaError("Yoğun eşleştirmeden nokta çıkmadı. Fotoğraflar bulanık ya da yüzey tekdüze olabilir.")
        self.report("Yüzey modeli oluşturuluyor")
        key, z = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
        del parts
        order = np.lexsort((z, key))
        key, z = key[order], z[order]
        k, first, size = np.unique(key, return_index=True, return_counts=True)
        mid = (z[first + (size - 1) // 2] + z[first + size // 2]) / 2
        dsm = np.full(w * h, np.nan, "f4")
        dsm[k] = mid
        dsm = dsm.reshape(h, w)
        # yalnız tek çiftten gelen ve çevresinden kopuk hücreler gürültüdür
        soft = cv2.medianBlur(np.nan_to_num(dsm, nan=float(np.median(mid))), 5)
        many = np.zeros(w * h, "i4")
        many[k] = size
        dsm[(many.reshape(h, w) < 2) & (np.abs(dsm - soft) > 4 * cell + .5)] = np.nan
        ok = np.isfinite(dsm)
        inside = cv2.morphologyEx(ok.astype("u1"), cv2.MORPH_CLOSE, np.ones((25, 25), "u1")) > 0
        full = fillnodata(np.where(ok, dsm, 0).astype("f4"), ok.astype("u1"), max_search_distance=40, smoothing_iterations=0)
        dsm = np.where(ok, dsm, np.where(inside & (full != 0), full, np.nan))
        self.dsm, self.corner, self.cell = dsm, np.array([lo[0], top]), cell
        self.cloud_points = n_points
        path = Path(folder) / "yuzey_modeli.tif"
        raster._write(str(path), dsm.astype(float) + self.origin[2], from_origin(lo[0] + self.origin[0], top + self.origin[1], cell, cell), rasterio.crs.CRS.from_user_input(self.crs.to_wkt()))
        return path

    # --- ortofoto
    def _gains(self, load=None, haze=5.0):
        """Fotoğraflar arasındaki parlaklık farkını ortak noktalardan dengeler. load(fotoğraf, ölçek): gri görüntü."""
        load = load or (lambda p, s: image(p, s, True))
        cam, pt, uv = self.seen
        index = {id(p): i for i, p in enumerate(self.photos)}
        small, tone = {}, np.zeros(len(cam))
        for p in self.used:
            i = index[id(p)]
            s = 400 / max(p.width, p.height)
            g = cv2.GaussianBlur(load(p, s), (0, 0), 2)
            on = cam == i
            x = np.clip((uv[on] * s).astype(int), 0, [g.shape[1] - 1, g.shape[0] - 1])
            tone[on] = np.log(g[x[:, 1], x[:, 0]].astype(float) + haze)
            small[i] = on
        order = {index[id(p)]: k for k, p in enumerate(self.used)}
        c = np.array([order.get(i, -1) for i in range(len(self.photos))])[cam]
        n = len(self.used)
        gain = np.zeros(n)
        for _ in range(30):         # sırayla nokta ortalaması ve fotoğraf farkı
            v = tone + gain[c]
            mean = np.bincount(pt, v) / np.maximum(np.bincount(pt), 1)
            gain += .9 * np.bincount(c, mean[pt] - v, n) / np.maximum(np.bincount(c, minlength=n), 1)
            gain -= gain.mean()
        return np.exp(np.clip(gain, -.7, .7))

    def ortho_grid(self, cell=0.0):
        cell = cell or float(f"{1.2 * self.ground():.2g}")
        h0, w0 = self.dsm.shape
        w, h = int(w0 * self.cell / cell), int(h0 * self.cell / cell)
        if w * h > 1_500_000_000:
            raise PaftaError("Ortofoto çok büyük oluyor. Hücre boyutunu büyüt.")
        return cell, w, h, from_origin(self.corner[0] + self.origin[0], self.corner[1] + self.origin[1], cell, cell)

    def ortho(self, folder, cell=0.0):
        cell, w, h, t = self.ortho_grid(cell)
        gain, cache = self._gains(), {}
        path = Path(folder) / "ortofoto.tif"
        prof = raster._profile(w, h, t, None, "uint8", None, 4)
        prof |= {"crs": rasterio.crs.CRS.from_user_input(self.crs.to_wkt()), "photometric": "RGB", "alpha": "YES"}

        def sample(k, u, v):
            if k not in cache:
                while len(cache) >= 12:
                    cache.pop(next(iter(cache)))
                cache[k] = image(self.used[k])  # 8 bit BGR; parlaklık düzeltmesi örneklemeden sonra
            else:
                cache[k] = cache.pop(k)
            got = cv2.remap(cache[k], u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            return got[:, :, ::-1] * gain[k], None
        with raster._masked(), rasterio.open(path, "w", **prof) as dst:
            for window, color, on in self.blend(cell, w, h, 3, sample):
                out = np.zeros((4, *on.shape), "u1")
                out[:3] = np.where(on, np.clip(np.moveaxis(color, -1, 0) + .5, 0, 255), 0).astype("u1")
                out[3] = on * 255
                dst.write(out, window=window)
        raster._finish(str(path))
        self.ortho_cell = cell
        return path

    def blend(self, cell, w, h, count, sample):
        """Ortofotoyu parça parça üretir: (pencere, bantlar, dolu yerler). sample(foto no, u, v) -> (bantlar, geçerli yerler ya da None)."""
        filled = np.where(np.isfinite(self.dsm), self.dsm, 0).astype("f4")
        valid = np.isfinite(self.dsm).astype("f4")
        C = np.array([p.C for p in self.used])

        def look(k, X, good):
            """Noktaların fotoğraftaki yeri ve ağırlığı: en dik bakan fotoğraf baskındır, geçiş yumuşaktır."""
            p = self.used[k]
            q = (X - p.C) @ p.R.T
            f, cx, cy, k1, k2 = self.K[p.cam]
            with np.errstate(all="ignore"):
                x, y = q[..., 0] / q[..., 2], q[..., 1] / q[..., 2]
                r2 = x * x + y * y
                d = 1 + k1 * r2 + k2 * r2 * r2
                u, v = (np.nan_to_num(np.clip(t, -9e3, 9e4), nan=-9e3) for t in (f * x * d + cx, f * y * d + cy))
            edge = np.minimum(np.minimum(u, p.width - 1 - u) / p.width, np.minimum(v, p.height - 1 - v) / p.height)
            on = good & (q[..., 2] > 0) & (edge > .005) & (r2 < 4)
            vec = p.C - X
            slope = (vec[..., 0]**2 + vec[..., 1]**2) / np.maximum(vec[..., 2], 1e-3)**2
            return u, v, np.where(on, np.minimum(edge * 20, 1) / (slope + .01)**4, 0).astype("f4")
        size = 1024
        blocks = [(x, y) for n, y in enumerate(range(0, h, size)) for x in list(range(0, w, size))[::1 if n % 2 == 0 else -1]]
        for n, (x0, y0) in enumerate(blocks, 1):
            bw, bh = min(size, w - x0), min(size, h - y0)
            gx, gy = (np.arange(x0, x0 + bw) + .5) * cell, (np.arange(y0, y0 + bh) + .5) * cell
            mx, my = (v.astype("f4") for v in np.meshgrid(gx / self.cell - .5, gy / self.cell - .5))
            good = cv2.remap(valid, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT) > 0
            if not good.any():
                continue
            weight = np.maximum(cv2.remap(valid, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), 1e-3)
            z = cv2.remap(filled, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) / weight
            X = np.stack(np.broadcast_arrays(self.corner[0] + gx[None], self.corner[1] - gy[:, None], z), -1)
            total, color = np.zeros((bh, bw), "f4"), np.zeros((bh, bw, count), "f4")
            mid = X[bh // 2, bw // 2, :2]
            reach = np.hypot(bw, bh) * cell / 2
            far = np.hypot(*(C[:, :2] - mid).T)
            close = far.min()
            near = [k for k in np.argsort(far) if far[k] <= close + 2 * reach + 1.2 * np.median(C[:, 2] - np.median(self.points[:, 2]))]
            # seyrek örnekte hiçbir yerde %2 pay alamayan fotoğraf açılmaz
            rows, cols = (np.unique(np.r_[0:n_:24, n_ - 1]) for n_ in (bh, bw))
            thin = np.ix_(rows, cols)
            rough = np.array([look(k, X[thin], good[thin])[2] for k in near])
            keep = (rough > .02 * rough.sum(0)).any((1, 2))
            if not keep.any():  # yalnızca ince bir kenar dolu
                keep[:] = True
            for k in np.array(near)[keep]:
                u, v, wt = look(k, X, good)
                if not wt.any():
                    continue
                got, seen = sample(k, u.astype("f4"), v.astype("f4"))
                if seen is not None:
                    wt = wt * seen
                total += wt
                color += got * wt[..., None]
            on = total > 0
            color /= np.maximum(total, 1e-12)[..., None]
            yield Window(x0, y0, bw, bh), color, on
            if n % 4 == 0 or n == len(blocks):
                self.report(f"Ortofoto: {n}/{len(blocks)}")

    # --- sonuçlar
    def cameras(self):
        rows, geo = [], []
        for p in self.photos:
            ok = p.R is not None
            c = (p.C if ok else p.pos) + self.origin
            move = np.linalg.norm(p.C - p.pos) if ok else np.nan
            tilt = np.degrees(np.arccos(np.clip(-p.R[2, 2], -1, 1))) if ok else np.nan
            rows.append((p.name, "Kullanıldı" if ok else "Eşleşmedi", round(float(c[2]), 2), round(float(tilt), 1), round(float(move), 2)))
            geo.append(shapely.Point(*c[:2]))
        return gpd.GeoDataFrame(rows, columns=["fotoğraf", "durum", "kot_m", "eğiklik_derece", "gps_farkı_m"], geometry=geo, crs=self.crs)

    def summary(self):
        rows = [("Kullanılan fotoğraf", len(self.used)), ("Eşleşmeyen fotoğraf", len(self.lost)), ("Konumu olmayan fotoğraf", len(self.skipped)),
                ("Piksel boyu (cm)", round(self.ground() * 100, 2)), ("Bağlantı noktası", len(self.points)), ("Yeniden izdüşüm hatası (piksel)", round(self.error, 3)),
                ("GPS farkı, yatay (m)", round(float(np.hypot(*self.shift[:2])), 2)), ("GPS farkı, düşey (m)", round(float(self.shift[2]), 2))]
        if self.controls is not None:
            for c, name in (("dx_m", "doğu"), ("dy_m", "kuzey"), ("dz_m", "kot")):
                rows.append((f"Kontrol noktası hatası, {name} (m)", round(float(np.sqrt(np.nanmean(self.controls[c]**2))), 3)))
        return pd.DataFrame([(a, float(b)) for a, b in rows], columns=["ölçü", "değer"])


def process(paths, folder, crs=None, quality="Normal", dsm_cell=0.0, ortho_cell=0.0, control=None, cloud=True, model3d=False, multispectral=None, report=lambda text: None):
    """Bütün adımlar. multispectral: None ise fotoğraflardan anlaşılır. Döner: katmanlar (üstteki önce değil; ortofoto, yüzey modeli, fotoğraflar, rapor)."""
    folder = Path(folder)
    if not folder.is_dir():
        raise PaftaError(f"Klasör yok: {folder}")
    taken = [n for n in ("ortofoto.tif", "ndvi.tif", "yuzey_modeli.tif", "nokta_bulutu.laz", "model.glb", "model.obj") if (folder / n).exists()]
    if taken:
        raise PaftaError(f"Klasörde {', '.join(taken)} zaten var. Boş bir klasör seç.")
    from . import multispectral as ms
    if multispectral is None:
        multispectral = ms.looks_multispectral(paths)
    if multispectral:
        s = ms.prepare(paths, crs, quality, report, control).align()
        ms.align_bands(s)       # çakışmayan bant uzun hesaptan önce anlaşılsın
    else:
        s = Survey(paths, crs, quality, report, control).align()
    dsm = open_raster(str(s.model(folder, dsm_cell, cloud)))
    ortho = open_raster(str(ms.ortho(s, folder, ortho_cell) if multispectral else s.ortho(folder, ortho_cell)))
    ortho.name, dsm.name, dsm.visible = "Ortofoto", "Yüzey modeli", False
    note = s.summary()
    if multispectral:
        note = pd.concat([note, pd.DataFrame(ms.rows(s), columns=note.columns)], ignore_index=True)
    cams = Layer("Fotoğraf konumları", s.cameras())
    cams.visible, cams.size = False, 5.0
    table = Layer("Drone raporu", gpd.GeoDataFrame(note, geometry=[None] * len(note)))
    out = [ortho, dsm, cams, table]
    if multispectral and {"red", "nir"} <= set(s.bands):
        from . import imagery
        report("Bitki indeksi (NDVI) hesaplanıyor")
        ndvi = imagery.index(ortho, folder / "ndvi.tif", next(iter(imagery.INDICES)), {"red": s.bands.index("red") + 1, "nir": s.bands.index("nir") + 1})
        ndvi.name, ndvi.visible = "NDVI", False
        out.insert(1, ndvi)
    if model3d:
        from . import meshmodel
        parts = meshmodel.build(s, report=report)
        report("3B model kaydediliyor")
        meshmodel.write_glb(folder / "model.glb", parts, s.crs, s.origin)
        meshmodel.write_obj(folder / "model.obj", parts, s.crs, s.origin)
        solid = open_vector(folder / "model.glb")
        solid.name = "3B model"
        out.append(solid)
    if s.controls is not None:
        g = gpd.GeoDataFrame(s.controls.round(3), geometry=shapely.points(s.control_xyz[:, :2] + s.origin[:2]), crs=s.crs)
        out.append(Layer("Kontrol noktaları", g))
    return out, s
