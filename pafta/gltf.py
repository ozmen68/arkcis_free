"""glTF 2.0 (.glb) ve 3D Tiles (tileset.json) okuma.

Karoların en ayrıntılısından başlanır; üçgen sınırı aşılırsa daha kaba düzey seçilir. Yer merkezli koordinatlar
bölgenin UTM dilimine ve deniz seviyesinden yüksekliğe çevrilir."""
import base64
import json
import re
import struct
from pathlib import Path
from urllib.parse import unquote, urlparse

import cv2
import numpy as np
from pyproj import CRS, Transformer

from .core import PaftaError

MOST = 4_000_000        # üçgen
TYPES = {5120: "<i1", 5121: "<u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
KNOWN = {"KHR_draco_mesh_compression", "KHR_mesh_quantization", "KHR_materials_unlit", "KHR_texture_transform", "EXT_texture_webp", "CESIUM_RTC", "EXT_mesh_features",
         "EXT_structural_metadata", "EXT_mesh_gpu_instancing", "CESIUM_primitive_outline", "KHR_materials_pbrSpecularGlossiness", "KHR_materials_specular", "KHR_materials_ior"}
UP = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)          # Y yukarı -> Z yukarı


def is_tileset(path):
    path = Path(path)
    if path.suffix.lower() != ".json" or not path.is_file():
        return False
    with open(path, "rb") as f:
        head = f.read(65536)
    if b'"geometricError"' in head and b'"asset"' in head:
        return True
    return path.name.lower() == "tileset.json"


def split(raw):
    """.glb -> başlık (dict), ikili gövde"""
    try:
        kind, version, _ = struct.unpack("<4sII", raw[:12])
        if kind != b"glTF":
            raise PaftaError("glTF dosyası değil.")
        if version != 2:
            raise PaftaError(f"glTF {version}.0 desteklenmiyor; 2.0 olmalı.")
        size = struct.unpack("<I", raw[12:16])[0]
        head = json.loads(raw[20:20 + size])
    except (struct.error, ValueError) as exc:
        raise PaftaError(f"Dosya bozuk: {exc}") from exc
    return head, raw[28 + size:]


def _plain(raw):
    """Metin biçimindeki .gltf"""
    try:
        head = json.loads(raw)
        if head["asset"]["version"].startswith("2"):
            return head
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise PaftaError("glTF dosyası bozuk.") from exc
    raise PaftaError(f"glTF {head['asset']['version']} desteklenmiyor; 2.0 olmalı.")


class Glb:
    def __init__(self, raw, folder=None):
        self.head, self.body = split(raw) if raw[:4] == b"glTF" else (_plain(raw), b"")
        self.folder = folder
        unknown = set(self.head.get("extensionsRequired", [])) - KNOWN
        if unknown:
            raise PaftaError(f"Bu sıkıştırma ya da ek özellik desteklenmiyor: {', '.join(sorted(unknown))}")
        self.images = {}

    def _uri(self, uri):
        if uri.startswith("data:"):
            return base64.b64decode(uri.partition(",")[2])
        return inside(self.folder, uri).read_bytes()

    def _buffer(self, i):
        b = self.head["buffers"][i]
        return self._uri(b["uri"]) if "uri" in b else self.body

    def view(self, i):
        v = self.head["bufferViews"][i]
        start = v.get("byteOffset", 0)
        return self._buffer(v["buffer"])[start:start + v["byteLength"]], v.get("byteStride")

    def array(self, i):
        a = self.head["accessors"][i]
        kind, k, n = np.dtype(TYPES[a["componentType"]]), WIDTH[a["type"]], a["count"]
        if "bufferView" in a:
            raw, stride = self.view(a["bufferView"])
            raw = raw[a.get("byteOffset", 0):]
            size = kind.itemsize * k
            if stride and stride != size:
                out = np.lib.stride_tricks.as_strided(np.frombuffer(raw, "u1", stride * (n - 1) + size), (n, size), (stride, 1)).copy().view(kind)
            else:
                out = np.frombuffer(raw, kind, n * k)
            out = out.reshape(n, k)
        else:
            out = np.zeros((n, k), kind)
        if "sparse" in a:
            s, out = a["sparse"], out.copy()
            at = np.frombuffer(self.view(s["indices"]["bufferView"])[0][s["indices"].get("byteOffset", 0):], TYPES[s["indices"]["componentType"]], s["count"])
            out[at] = np.frombuffer(self.view(s["values"]["bufferView"])[0][s["values"].get("byteOffset", 0):], kind, s["count"] * k).reshape(-1, k)
        if a.get("normalized") and kind.kind in "iu":
            out = np.maximum(out / np.iinfo(kind).max, -1.0)
        return out

    def image(self, i):
        if i not in self.images:
            t = self.head["textures"][i]
            source = t.get("source", (t.get("extensions", {}).get("EXT_texture_webp") or {}).get("source"))
            img = None
            if source is not None:
                m = self.head["images"][source]
                raw = self.view(m["bufferView"])[0] if "bufferView" in m else self._uri(m["uri"])
                img = cv2.imdecode(np.frombuffer(raw, "u1"), cv2.IMREAD_COLOR)
            self.images[i] = None if img is None else np.ascontiguousarray(img[:, :, ::-1])
        return self.images[i]

    def _surface(self, p, n, uvs, colours):
        """-> doku koordinatı, görüntü"""
        m = self.head.get("materials", [{}])[p["material"]] if "material" in p else {}
        old = m.get("extensions", {}).get("KHR_materials_pbrSpecularGlossiness")
        look = m.get("pbrMetallicRoughness", {}) if old is None else {"baseColorFactor": old.get("diffuseFactor", [1, 1, 1, 1]), **({"baseColorTexture": old["diffuseTexture"]} if "diffuseTexture" in old else {})}
        colour = np.array(look.get("baseColorFactor", [1, 1, 1, 1])[:3], float)
        t = look.get("baseColorTexture")
        if t is not None:
            move = t.get("extensions", {}).get("KHR_texture_transform", {})
            uv, img = uvs.get(move.get("texCoord", t.get("texCoord", 0))), self.image(t["index"])
            if uv is not None and img is not None:
                uv = uv[:, :2] * move.get("scale", [1, 1])
                a = move.get("rotation", 0.0)
                uv = np.column_stack([np.cos(a) * uv[:, 0] + np.sin(a) * uv[:, 1], -np.sin(a) * uv[:, 0] + np.cos(a) * uv[:, 1]]) + move.get("offset", [0, 0])
                return uv.astype("f4"), img
        if colours is not None:
            colour = colour * np.asarray(colours[:, :3], float).mean(0) / (1 if colours.dtype.kind == "f" else np.iinfo(colours.dtype).max)
        rgb = np.where(colour <= .0031308, colour * 12.92, 1.055 * np.clip(colour, 0, None) ** (1 / 2.4) - .055)      # glTF renkleri doğrusaldır
        return np.zeros((n, 2), "f4"), np.full((2, 2, 3), np.clip(rgb * 255, 0, 255).round(), "u1")

    def _primitive(self, p):
        mode, packed = p.get("mode", 4), p.get("extensions", {}).get("KHR_draco_mesh_compression")
        if mode not in (4, 5, 6):
            return None
        a = p["attributes"]
        if packed:
            try:
                import DracoPy
            except ImportError as exc:
                raise PaftaError("Draco bileşeni bu kurulumda yok.") from exc
            d = DracoPy.decode(self.view(packed["bufferView"])[0])
            get = lambda k: np.asarray(d.get_attribute_by_unique_id(packed["attributes"][k])["data"]) if k in packed["attributes"] else None
            v, f = get("POSITION"), np.asarray(d.faces).reshape(-1, 3)
        else:
            get = lambda k: self.array(a[k]) if k in a else None
            v = get("POSITION")
            f = self.array(p["indices"]).ravel() if "indices" in p else np.arange(len(v))
            f = f.astype("i8")
            if mode == 4:
                f = f[:len(f) // 3 * 3].reshape(-1, 3)
            elif mode == 5:
                f = np.stack([f[:-2], f[1:-1], f[2:]], 1)
                f[1::2] = f[1::2][:, [1, 0, 2]]
            else:
                f = np.stack([np.full(len(f) - 2, f[0]), f[1:-1], f[2:]], 1)
        if v is None or not len(f):
            return None
        uvs = {i: get(f"TEXCOORD_{i}") for i in range(2)}
        return (np.asarray(v, float), f.astype("i8"), *self._surface(p, len(v), uvs, get("COLOR_0")))

    def parts(self):
        """[(köşe, yüz, doku koordinatı, görüntü)], Y yukarı düzeninden Z yukarıya çevrilmiş."""
        out, nodes = [], self.head.get("nodes", [])
        rtc = np.eye(4)
        rtc[:3, 3] = self.head.get("extensions", {}).get("CESIUM_RTC", {}).get("center", [0, 0, 0])
        meshes = {}

        def visit(i, m, deep):
            if deep > 100:
                raise PaftaError("Model düğümleri bozuk.")
            n = nodes[i]
            m = m @ _local(n)
            if "mesh" in n:
                if n["mesh"] not in meshes:
                    meshes[n["mesh"]] = [q for q in map(self._primitive, self.head["meshes"][n["mesh"]]["primitives"]) if q]
                spots = self._copies(n)
                for v, f, uv, img in meshes[n["mesh"]]:
                    for s in spots:
                        out.append((_apply(m @ s, v), f, uv, img))
            for c in n.get("children", []):
                visit(c, m, deep + 1)
        scenes = self.head.get("scenes")
        roots = scenes[self.head.get("scene", 0)].get("nodes", []) if scenes else range(len(nodes))
        for i in roots:
            visit(i, rtc @ UP, 0)
        return out

    def _copies(self, n):
        a = n.get("extensions", {}).get("EXT_mesh_gpu_instancing", {}).get("attributes")
        if not a:
            return [np.eye(4)]
        got = {k: self.array(a[k]) for k in ("TRANSLATION", "ROTATION", "SCALE") if k in a}
        return [_local({k.lower(): v[i] for k, v in got.items()}) for i in range(len(next(iter(got.values()))))]


def _local(n):
    if "matrix" in n:
        return np.array(n["matrix"], float).reshape(4, 4).T
    x, y, z, w = n.get("rotation", [0, 0, 0, 1])
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m = np.eye(4)
    m[:3, :3] = r * np.asarray(n.get("scale", [1, 1, 1]), float)
    m[:3, 3] = n.get("translation", [0, 0, 0])
    return m


def _apply(m, v):
    return v @ m[:3, :3].T + m[:3, 3]


def inside(folder, uri):
    """Karo adresinin dosyası. Model klasörünün dışını ya da interneti gösteren adres açılmaz."""
    if folder is None or urlparse(uri).scheme:
        raise PaftaError(f"Model başka bir yerdeki dosyayı istiyor: {uri[:80]}")
    base = Path(folder[0]).resolve()
    path = (Path(folder[1]) / unquote(uri.partition("?")[0])).resolve()
    if not path.is_relative_to(base):
        raise PaftaError(f"Model kendi klasörünün dışındaki bir dosyayı istiyor: {uri[:80]}")
    return path


# --- 3D Tiles --------------------------------------------------------------------------------------
def tile(raw, folder):
    """Bir karonun içeriği -> parçalar"""
    kind = raw[:4]
    if kind == b"glTF" or raw.lstrip()[:1] == b"{":
        return Glb(raw, folder).parts()
    if kind == b"b3dm":
        a, b, c, d = struct.unpack("<4I", raw[12:28])
        table = json.loads(raw[28:28 + a] or b"{}") if a else {}
        center = table.get("RTC_CENTER", [0, 0, 0])
        if isinstance(center, dict):
            center = np.frombuffer(raw[28 + a + center["byteOffset"]:], "<f4", 3)
        return [(v + np.asarray(center, float), *rest) for v, *rest in Glb(raw[28 + a + b + c + d:], folder).parts()]
    if kind == b"cmpt":
        out, at = [], 16
        for _ in range(struct.unpack("<I", raw[12:16])[0]):
            size = struct.unpack("<I", raw[at + 8:at + 12])[0]
            out += tile(raw[at:at + size], folder)
            at += max(size, 16)
        return out
    raise Skipped(kind.decode("latin-1"))


class Skipped(Exception):
    pass


def _contents(t):
    found = [t["content"]] if t.get("content") else []
    return [c.get("uri") or c.get("url") for c in found + t.get("contents", []) if c.get("uri") or c.get("url")]


def tileset(path, report=lambda t: None):
    """-> parçalar, koordinat sistemi (bilinmiyorsa None), başlangıç noktası, atlanan karo sayısı"""
    path = Path(path)
    base, skipped, reasons = path.parent, [0], {}

    def document(p):
        try:
            return json.loads(p.read_text(encoding="utf-8-sig"))["root"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise PaftaError(f"{p.name}: 3D Tiles dosyası okunamadı.") from exc

    def load(t, here, m, chain):
        out, more = [], []
        if "implicitTiling" in t:
            skipped[0] += 1
            reasons["örtük (implicit) karolama"] = 1
            return out, more
        for uri in _contents(t):
            try:
                p = inside((base, here), uri)
                if p.suffix.lower() == ".json":
                    if p in chain:
                        raise PaftaError("kendine dönen karo bağlantısı")
                    more.append((document(p), p.parent, m, (*chain, p)))
                    continue
                out += [(_apply(m, v), f, uv, img) for v, f, uv, img in tile(p.read_bytes(), (base, p.parent))]
            except (Skipped, PaftaError, OSError, KeyError, IndexError, ValueError, struct.error) as exc:
                skipped[0] += 1
                text = {"pnts": "nokta bulutu karosu", "i3dm": "çoğaltılmış nesne karosu"}.get(str(exc), str(exc)) if isinstance(exc, (Skipped, PaftaError)) else f"{type(exc).__name__}: {exc}"
                reasons[text] = reasons.get(text, 0) + 1
        return out, more
    root = document(path)
    front, kept, total, done = [(root, base, np.eye(4), "REPLACE", (path.resolve(),))], [], 0, 0
    while front:                    # katman katman iner; çocukları sınıra sığmayan karo kaba hâliyle kalır
        nxt = []
        for t, here, parent, refine, chain in front:
            m = parent @ (np.array(t["transform"], float).reshape(4, 4).T if t.get("transform") else np.eye(4))
            refine = t.get("refine", refine).upper()
            mine, linked = load(t, here, m, chain)
            done += 1
            if done % 25 == 0:
                report(f"3D karolar okunuyor: {done}")
            children = [(c, here, m, refine, chain) for c in t.get("children", [])] + [(c, h, k, refine, way) for c, h, k, way in linked]
            total += sum(len(p[1]) for p in mine)
            item = {"parts": mine, "refine": refine}
            kept.append(item)
            if children:
                nxt.append((item, children))
        front = []
        for item, children in nxt:
            if total >= MOST:
                break
            front += children
            if item["refine"] == "REPLACE" and item["parts"]:       # ayrıntılısı okunacak, kabası bırakılır
                total -= sum(len(p[1]) for p in item["parts"])
                item["coarse"], item["parts"] = item["parts"], []
    parts = [p for item in kept for p in item["parts"]]
    if not parts:                   # ayrıntılı karoların hiçbiri okunamadıysa kabası gösterilir
        parts = [p for item in kept for p in item.get("coarse", [])]
    if not parts:
        why = "; ".join(f"{k} ({n})" for k, n in list(reasons.items())[:3])
        raise PaftaError("3D Tiles içinde açılabilecek yüzey yok." + (f"\n{why}" if why else ""))
    parts, crs, origin = ground(parts)
    return parts, crs, origin, skipped[0]


def ground(parts):
    """Yer merkezli (EPSG:4978) köşeleri UTM ve deniz seviyesine çevirir; öyle değilse koordinatlar olduğu gibi kalır."""
    middle = np.mean([v.mean(0) for v, *_ in parts], 0)
    crs = None
    if 6.2e6 < np.linalg.norm(middle) < 6.5e6:
        from .heights import geoid
        lon, lat, _ = Transformer.from_crs(4978, 4979, always_xy=True).transform(*middle)
        crs = CRS.from_epsg((32600 if lat >= 0 else 32700) + min(60, int((lon + 180) // 6) + 1))
        flat, plan = Transformer.from_crs(4978, 4979, always_xy=True), Transformer.from_crs(4326, crs, always_xy=True)
        lift, out = float(geoid([lon], [lat])[0]), []
        for v, *rest in parts:
            x, y, z = flat.transform(*v.T)
            out.append((np.column_stack([*plan.transform(x, y), z - lift]), *rest))
        parts = out
    low = np.min([v.min(0) for v, *_ in parts], 0)
    origin = np.floor(low)
    return [(v - origin, *rest) for v, *rest in parts], crs, origin
