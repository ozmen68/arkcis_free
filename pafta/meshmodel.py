"""Drone fotoğraflarından kaplamalı 3B model ve .glb/.obj dosyaları.

Yüzey modeli, düz yerlerde seyrek, bina ve duvarlarda sık üçgenlere bölünür. Her üçgen, onu en dik ve en yakından
gören, önü açık fotoğrafla kaplanır. Çatı altı gibi hiçbir fotoğrafın görmediği yerler bu yöntemle oluşmaz."""
import functools
import json
import os
import struct
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pyproj import CRS, Transformer
from scipy import sparse
from scipy.spatial import Delaunay

from . import gltf
from .core import Layer, PaftaError

EXT = ".glb"
SIZE = 4096             # doku karesi (piksel)
PAD = 3
KEEP = 6                # üçgen başına aday fotoğraf


def triangulate(z, cell, most=400_000, step=24):
    """Yükseklik ızgarasından üçgenler. z: NaN boşluk. -> köşeler (sütun, satır, z), yüzler"""
    from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
    from vtkmodules.vtkCommonDataModel import vtkImageData
    from vtkmodules.vtkFiltersHybrid import vtkGreedyTerrainDecimation
    ok = np.isfinite(z)
    if ok.sum() < 9:
        raise PaftaError("Yüzey modelinde 3B model için yeterli hücre yok.")
    h, w = z.shape
    low = float(np.nanmin(z)) - 50 * cell       # boşluğun kenarı keskin kalsın
    full = np.where(ok, z, low).astype("f4")
    img = vtkImageData()
    img.SetDimensions(w, h, 1)
    img.GetPointData().SetScalars(numpy_to_vtk(full.ravel(), deep=1))
    g = vtkGreedyTerrainDecimation()
    g.SetInputData(img)
    g.SetErrorMeasureToNumberOfTriangles()
    g.SetNumberOfTriangles(min(most, 2 * (w - 1) * (h - 1)))
    g.Update()
    p = vtk_to_numpy(g.GetOutput().GetPoints().GetData())[:, :2].round().astype(int)
    # uzun üçgenlerde doku kayar: seyrek yerlere düzenli köşeler eklenir
    yy, xx = np.meshgrid(np.unique(np.r_[0:h:step, h - 1]), np.unique(np.r_[0:w:step, w - 1]), indexing="ij")
    key = np.unique(np.r_[p[:, 1] * w + p[:, 0], (yy * w + xx).ravel()])
    c, r = key % w, key // w
    v = np.column_stack([c, r, full[r, c]]).astype(float)
    f = Delaunay(v[:, :2]).simplices
    f = f[ok[r, c][f].all(1)]
    mid = v[f][:, :, :2].mean(1).round().astype(int)
    f = f[ok[mid[:, 1], mid[:, 0]]]
    a, b, d = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    turn = (b[:, 0] - a[:, 0]) * (d[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (d[:, 0] - a[:, 0])
    f = f[np.abs(turn) > 1e-9]
    turn = turn[np.abs(turn) > 1e-9]
    f[turn > 0] = f[turn > 0][:, ::-1]          # satırlar aşağı doğru: yüzler yukarı baksın
    used, f = np.unique(f, return_inverse=True)
    return v[used], f.reshape(-1, 3)


def neighbours(f):
    """Her yüzün üç kenarındaki komşu yüz; yoksa -1."""
    n = len(f)
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    order = np.lexsort(e.T)
    same = np.flatnonzero((e[order[1:]] == e[order[:-1]]).all(1))
    out = np.full(3 * n, -1)
    a, b = order[same], order[same + 1]
    out[a], out[b] = b % n, a % n
    return out.reshape(3, n).T


class Views:
    """Fotoğrafların yüzleri görme sırası ve önünün açık olup olmadığı."""

    def __init__(self, survey, v, f):
        self.s, self.v, self.f = survey, v, f
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        n = np.cross(b - a, c - a)
        self.n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        self.mid = (a + b + c) / 3
        self.high = float(np.nanmax(survey.dsm))
        self.ground = np.where(np.isfinite(survey.dsm), survey.dsm, -1e9).astype("f4")

    def project(self, k, X):
        """-> piksel, fotoğrafın içinde mi"""
        from .drone import project
        p = self.s.used[k]
        uv, z = project(p.R[None], p.C[None], self.s.K[p.cam][None], X)
        q = (uv - self.s.K[p.cam][1:3]) / self.s.K[p.cam][0]
        on = (z > 0) & (uv[:, 0] > 2) & (uv[:, 1] > 2) & (uv[:, 0] < p.width - 3) & (uv[:, 1] < p.height - 3) & ((q**2).sum(1) < 4)
        return uv, on

    def clear(self, k, rows):
        """Yüzün ortasından fotoğrafa giden ışın yüzeye çarpmıyor mu?"""
        s, eye = self.s, self.s.used[k].C
        a = self.mid[rows] + self.n[rows] * s.cell * 1.2 + [0, 0, .3 * s.cell]
        way = eye - a
        end = np.clip((self.high - a[:, 2]) / np.maximum(way[:, 2], 1e-6), 0, 1)     # en yüksek yerin üstünde engel olmaz
        flat = np.hypot(*way[:, :2].T) * end / s.cell
        count = int(np.clip(np.ceil(flat.max(initial=1)), 1, 160))
        ok = np.ones(len(rows), bool)
        h, w = self.ground.shape
        for t in (np.arange(1, count + 1) / count)**1.5:
            q = a + way * (end * t)[:, None]
            c, r = ((q[:, 0] - s.corner[0]) / s.cell).astype(int), ((s.corner[1] - q[:, 1]) / s.cell).astype(int)
            on = (c >= 0) & (r >= 0) & (c < w) & (r < h)
            ok &= ~(on & (self.ground[np.clip(r, 0, h - 1), np.clip(c, 0, w - 1)] > q[:, 2] + .4 * s.cell))
        return ok

    def choose(self, rounds=8, bond=.12):
        """Her yüz için fotoğraf numarası (-1: hiçbiri). Komşu yüzlerde aynı fotoğraf yeğlenir."""
        n = len(self.f)
        score, cand = np.zeros((n, KEEP), "f4"), np.full((n, KEEP), -1, "i4")
        rows = np.arange(n)
        for k, p in enumerate(self.s.used):
            _, on = self.project(k, self.v)
            on = np.flatnonzero(on[self.f].all(1))
            if not len(on):
                continue
            way = p.C - self.mid[on]
            far = np.linalg.norm(way, axis=1)
            face = (self.n[on] * way).sum(1) / far
            val = np.where(face > .1, face * self.s.K[p.cam][0] / far, 0)
            slot = score[on].argmin(1)
            better = val > score[on, slot]
            on, slot, val = on[better], slot[better], val[better]
            score[on, slot], cand[on, slot] = val, k
        for k in range(len(self.s.used)):       # önü kapalı adaylar düşer
            on, slot = np.nonzero(cand == k)
            for part in np.array_split(np.arange(len(on)), len(on) // 200_000 + 1):
                if len(part):
                    bad = part[~self.clear(k, on[part])]
                    score[on[bad], slot[bad]] *= 1e-3       # başka seçenek yoksa yine kullanılır
        top = score.max(1)
        self.hidden = int(((top > 0) & (top < 1e-3 * np.median(top[top > 0]) * 3)).sum()) if (top > 0).any() else n
        val = np.where(cand >= 0, score / np.maximum(top, 1e-12)[:, None], -9)
        label = cand[rows, val.argmax(1)]
        near = neighbours(self.f)
        rng = np.random.default_rng(0)
        for _ in range(rounds):
            around = np.where(near >= 0, label[near], -2)
            same = (around[:, None, :] == cand[:, :, None]).sum(2)
            new = cand[rows, (val + bond * same).argmax(1)]
            move = rng.random(n) < .6
            label = np.where(move, new, label)
        self.near = near
        return label


def pack(w, h, size):
    """Dikdörtgenleri karelere raf raf dizer. -> kare numarası, x, y"""
    order = np.lexsort((-w, -h))
    page, x, y = (np.zeros(len(w), int) for _ in range(3))
    k = left = top = shelf = 0
    for i in order.tolist():
        if left + w[i] > size:
            left, top, shelf = 0, top + shelf, 0
        if top + h[i] > size:
            k, left, top, shelf = k + 1, 0, 0, 0
        page[i], x[i], y[i] = k, left, top
        left += w[i]
        shelf = max(shelf, h[i])
    return page, x, y


def build(survey, most=400_000, textures=12, report=lambda text: None):
    """-> [(köşeler, yüzler, doku koordinatları, doku)], yerel sistemde; doku koordinatı sol üstten"""
    s = survey
    report("3B model: üçgenler oluşturuluyor")
    ok = np.isfinite(s.dsm)
    fill = np.where(ok, s.dsm, np.nanmedian(s.dsm)).astype("f4")
    z = np.where(ok & (cv2.erode(ok.astype("u1"), np.ones((3, 3), "u1")) > 0), cv2.medianBlur(fill, 5), s.dsm).astype(float)      # keskin kenar korunur, tek tük sıçrama gider
    skip = max(1, int(np.ceil(np.sqrt(z.size / 6e6))))
    z = z[::skip, ::skip]
    v, f = triangulate(z, s.cell * skip, most)
    v = np.column_stack([s.corner[0] + (v[:, 0] * skip + .5) * s.cell, s.corner[1] - (v[:, 1] * skip + .5) * s.cell, v[:, 2]])
    report("3B model: her yüz için fotoğraf seçiliyor")
    views = Views(s, v, f)
    label = views.choose()
    f, near, label = f[label >= 0], views.near, label
    if not len(f):
        raise PaftaError("3B modeli kaplayacak fotoğraf bulunamadı.")
    new = np.full(len(label), -1)
    new[label >= 0] = np.arange(len(f))
    near, mid = np.where(near[label >= 0] >= 0, new[near[label >= 0]], -1), views.mid[label >= 0]
    label = label[label >= 0]
    # aynı fotoğraftan gelen bitişik yüzler tek parça olur
    tile = np.floor(mid[:, :2] / (500 * s.ground())).astype(int)
    a = np.repeat(np.arange(len(f)), 3)
    b = near.ravel()
    link = (b >= 0) & (label[a] == label[b]) & (tile[a] == tile[b]).all(1)
    n, part = sparse.csgraph.connected_components(sparse.coo_matrix((np.ones(link.sum(), "u1"), (a[link], b[link])), (len(f),) * 2), False)
    key, corner = np.unique(part[:, None].astype("i8") * len(v) + f, return_inverse=True)
    corner = corner.reshape(-1, 3)
    own, at = key // len(v), key % len(v)
    who = np.zeros(n, int)
    who[part] = label
    uv = np.empty((len(key), 2))
    for k in np.unique(label):
        on = who[own] == k
        uv[on] = views.project(k, v[at[on]])[0]
    box = lambda how, start, q: (lambda out: (how.at(out, own, q), out)[1])(np.full((n, 2), start))
    lo, hi = box(np.minimum, np.inf, uv), box(np.maximum, -np.inf, uv)
    scale = min(1.0, np.sqrt(.8 * textures * SIZE**2 / ((hi - lo + 2 * PAD + 1).prod(1)).sum()), (SIZE - 4 * PAD) / (hi - lo).max())
    while True:
        first = np.floor((lo + .5) * scale - .5).astype(int) - PAD
        side = np.ceil((hi + .5) * scale - .5).astype(int) + PAD + 1 - first
        page, px, py = pack(*side.T, SIZE)
        if page.max() < textures or scale < .02:
            break
        scale *= .93
    place = np.column_stack([px, py])
    tex = (uv + .5) * scale - first[own] + place[own]
    sheets = [np.zeros((SIZE, SIZE, 3), "u1") for _ in range(page.max() + 1)]
    gain = s._gains()
    from .drone import image
    photos = np.unique(who)
    for i, k in enumerate(photos, 1):
        im = image(s.used[k], scale)[:, :, ::-1]
        im = cv2.convertScaleAbs(im, alpha=float(gain[k]))
        h, w = im.shape[:2]
        for j in np.flatnonzero(who == k):
            r, c = np.arange(side[j, 1]) + first[j, 1], np.arange(side[j, 0]) + first[j, 0]
            sheets[page[j]][py[j]:py[j] + side[j, 1], px[j]:px[j] + side[j, 0]] = im[np.clip(r, 0, h - 1)[:, None], np.clip(c, 0, w - 1)]
        if i % 5 == 0 or i == len(photos):
            report(f"3B model dokusu: {i}/{len(photos)}")
    out = []
    for k, sheet in enumerate(sheets):
        rows = page[part] == k
        used, faces = np.unique(corner[rows], return_inverse=True)
        tall = int(min(SIZE, 256 * np.ceil((py + side[:, 1])[page == k].max() / 256)))       # boş alt kısım yazılmaz
        out.append((v[at[used]], faces.reshape(-1, 3), tex[used] / [SIZE, tall], sheet[:tall]))
    return out


# --- dosyalar
def _jpeg(img):
    ok, raw = cv2.imencode(".jpg", img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise PaftaError("Doku kaydedilemedi.")
    return raw.tobytes()


def write_glb(path, parts, crs, origin):
    """glTF 2.0 (tek dosya). Y yukarı; konum ve koordinat sistemi `extras` içinde."""
    blob, views, access, meshes = bytearray(), [], [], []

    def put(raw, target=None):
        blob.extend(b"\0" * (-len(blob) % 4))
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(raw), **({"target": target} if target else {})})
        blob.extend(raw)
        return len(views) - 1

    images = []
    for p, f, uv, img in parts:
        q = np.column_stack([p[:, 0], p[:, 2], -p[:, 1]]).astype("<f4")
        i = len(access)
        access += [{"bufferView": put(q.tobytes(), 34962), "componentType": 5126, "count": len(q), "type": "VEC3", "min": q.min(0).tolist(), "max": q.max(0).tolist()},
                   {"bufferView": put(uv.astype("<f4").tobytes(), 34962), "componentType": 5126, "count": len(q), "type": "VEC2"},
                   {"bufferView": put(f.astype("<u4").tobytes(), 34963), "componentType": 5125, "count": f.size, "type": "SCALAR"}]
        meshes.append({"attributes": {"POSITION": i, "TEXCOORD_0": i + 1}, "indices": i + 2, "material": len(images)})
        images.append({"bufferView": put(_jpeg(img)), "mimeType": "image/jpeg"})
    n = len(images)
    head = {"asset": {"version": "2.0", "generator": "Pafta", "extras": {"crs": CRS(crs).to_wkt(), "origin": [float(o) for o in origin]}},
            "extensionsUsed": ["KHR_materials_unlit"], "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": "3B model"}], "meshes": [{"primitives": meshes}],
            "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": i}, "metallicFactor": 0, "roughnessFactor": 1}, "extensions": {"KHR_materials_unlit": {}}} for i in range(n)],
            "textures": [{"source": i, "sampler": 0} for i in range(n)], "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
            "images": images, "accessors": access, "bufferViews": views}
    blob.extend(b"\0" * (-len(blob) % 4))
    head["buffers"] = [{"byteLength": len(blob)}]
    text = json.dumps(head, ensure_ascii=False).encode()
    text += b" " * (-len(text) % 4)
    with open(path, "wb") as out:
        out.write(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(text) + 8 + len(blob)))
        out.write(struct.pack("<I4s", len(text), b"JSON") + text)
        out.write(struct.pack("<I4s", len(blob), b"BIN\0"))
        out.write(blob)


def read_glb(path):
    """.glb -> parçalar, koordinat sistemi (dosyada yoksa None), başlangıç noktası"""
    raw = Path(path).read_bytes()
    head, _ = gltf.split(raw)
    size = struct.unpack("<I", raw[12:16])[0]
    try:
        where = head["asset"]["extras"]
        crs, origin = CRS(where["crs"]), np.array(where["origin"], float)
    except (ValueError, KeyError, TypeError):           # başka programın modeli
        parts = gltf.Glb(raw, (Path(path).parent, Path(path).parent)).parts()
        if not parts:
            raise PaftaError(f"{Path(path).name} içinde yüzey yok.") from None
        return gltf.ground(parts)
    base = 28 + size
    chunk = lambda i: raw[base + head["bufferViews"][i]["byteOffset"]:][:head["bufferViews"][i]["byteLength"]]
    arr = lambda i, t, k: np.frombuffer(chunk(head["accessors"][i]["bufferView"]), t).reshape(-1, k)
    out = []
    for m in head["meshes"][0]["primitives"]:
        q = arr(m["attributes"]["POSITION"], "<f4", 3).astype(float)
        img = cv2.imdecode(np.frombuffer(chunk(head["images"][m["material"]]["bufferView"]), "u1"), cv2.IMREAD_COLOR)[:, :, ::-1]
        out.append((np.column_stack([q[:, 0], -q[:, 2], q[:, 1]]), arr(m["indices"], "<u4", 3).astype("i8"), arr(m["attributes"]["TEXCOORD_0"], "<f4", 2), np.ascontiguousarray(img)))
    return out, crs, origin


def write_obj(path, parts, crs, origin):
    """OBJ, MTL ve JPG dokular. Başlangıç noktası ve koordinat sistemi aynı adlı .txt dosyasında."""
    path = Path(path)
    stem = path.stem
    with open(path, "w", encoding="utf-8", newline="\n") as out, open(path.with_suffix(".mtl"), "w", encoding="utf-8", newline="\n") as mat:
        out.write(f"mtllib {stem}.mtl\n")
        start = 1
        for i, (p, f, uv, img) in enumerate(parts, 1):
            name = f"{stem}_{i}.jpg"
            (path.parent / name).write_bytes(_jpeg(img))
            mat.write(f"newmtl doku{i}\nKa 1 1 1\nKd 1 1 1\nillum 1\nmap_Kd {name}\n\n")
            pd.DataFrame(p.round(3)).assign(a="v")[["a", 0, 1, 2]].to_csv(out, sep=" ", header=False, index=False, lineterminator="\n")
            pd.DataFrame(np.column_stack([uv[:, 0], 1 - uv[:, 1]]).round(6)).assign(a="vt")[["a", 0, 1]].to_csv(out, sep=" ", header=False, index=False, lineterminator="\n")
            out.write(f"usemtl doku{i}\n")
            g = (f + start).astype(str).astype(object)
            pd.DataFrame(g + "/" + g).assign(a="f")[["a", 0, 1, 2]].to_csv(out, sep=" ", header=False, index=False, lineterminator="\n")
            start += len(p)
    auth = CRS(crs).to_authority()
    path.with_suffix(".txt").write_text(f"Koordinat sistemi: {':'.join(auth) if auth else CRS(crs).to_wkt()}\nBaşlangıç (X Y Z): {origin[0]:.3f} {origin[1]:.3f} {origin[2]:.3f}\n"
                                        "OBJ dosyasındaki koordinatlara bu başlangıç eklenir.\n", encoding="utf-8")


# --- katman ve sahne
def is_model(layer):
    return layer.kind == "vector" and is_file(layer.path)


def is_file(path):
    path = str(path or "")
    if path.lower().endswith(EXT):
        return True
    if not path.lower().endswith(".json"):
        return False
    try:
        return _tiles(path, os.path.getmtime(path))
    except OSError:
        return False


@functools.lru_cache(64)
def _tiles(path, _):
    return gltf.is_tileset(path)


def open_model(path):
    """Haritada modelin sınırı, 3B sahnede kendisi görünen katman."""
    parts, crs, origin = load(path)
    edge = shapely.union_all([_outline(p, f) for p, f, _, _ in parts])
    edge = shapely.transform(edge, lambda c: c + origin[:2])
    name = Path(path).parent.name if Path(path).name.lower() == "tileset.json" else Path(path).stem
    layer = Layer(name, gpd.GeoDataFrame({"ad": [name], "üçgen": [sum(len(f) for _, f, _, _ in parts)]}, geometry=[edge], crs=crs))
    layer.opacity = .35
    return layer


def _outline(p, f):
    """Yüzlerin plandaki dış sınırı."""
    n = neighbours(f)
    e = np.stack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], 1)[n < 0]
    lines = shapely.linestrings(p[e][:, :, :2])
    found = shapely.get_parts(shapely.polygonize(lines))
    if not len(found):
        return shapely.box(*p[:, :2].min(0), *p[:, :2].max(0))
    return shapely.make_valid(shapely.union_all(found))


def load(path):
    try:
        return _load(str(path), os.path.getmtime(path))
    except OSError as exc:
        raise PaftaError(f"3B model dosyası bulunamadı: {path}") from exc


@functools.lru_cache(2)
def _load(path, _):
    if path.lower().endswith(EXT):
        return read_glb(path)
    from .core import progress
    return gltf.tileset(path, lambda t: progress[0](t))[:3]


@functools.lru_cache(16)
def _own(path, _):
    """Pafta'nın drone fotoğraflarından ürettiği model mi? Zemini de içerir, altındaki arazi gizlenir."""
    if not path.lower().endswith(EXT):
        return False
    with open(path, "rb") as f:
        return b'"generator": "Pafta"' in f.read(4096)


def meshes(model, layer):
    """Sahne için yüzler."""
    from .scene3d import Mesh
    out = []
    x0, y0, x1, y1 = model.extent
    parts, crs, origin = load(layer.path)
    crs = crs or layer.gdf.crs          # konumu dosyada yazmayan modelde kullanıcının seçtiği sistem
    move = None if crs is None or crs == CRS(model.crs) else Transformer.from_crs(crs, model.crs, always_xy=True)
    for p, f, uv, img in parts:
        q = p + origin
        if move is not None:
            q[:, 0], q[:, 1] = move.transform(q[:, 0], q[:, 1])
        on = (q[:, 0] >= x0) & (q[:, 0] <= x1) & (q[:, 1] >= y0) & (q[:, 1] <= y1)
        f = f[on[f].all(1)]
        if len(f):
            if img.shape[:2] == (2, 2):         # kaplamasız yüz: düz renk, sahnenin ışığıyla
                out.append(Mesh(layer.name, q, f, colors=np.broadcast_to(img[0, 0], (len(q), 3)).copy()))
            else:
                out.append(Mesh(layer.name, q, f, uv=np.column_stack([uv[:, 0], 1 - uv[:, 1]]), texture=img))
    if out and _own(str(layer.path), os.path.getmtime(layer.path)):
        geo = (layer.gdf.geometry.to_crs(model.crs) if layer.gdf.crs is not None else layer.gdf.geometry).values
        h, w = model.ground.shape
        step = max((x1 - x0) / (w - 1), (y1 - y0) / (h - 1))
        inner = shapely.buffer(shapely.union_all(geo), -1.5 * step)
        xx, yy = np.meshgrid(np.linspace(x0, x1, w), np.linspace(y1, y0, h))
        hide = shapely.contains_xy(inner, xx.ravel(), yy.ravel()).reshape(h, w)
        model.known = (np.ones((h, w), bool) if model.known is None else model.known) & ~hide
    return out
