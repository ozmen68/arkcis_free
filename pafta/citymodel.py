"""3B kent modelleri: CityGML (1, 2, 3) ve CityJSON okuma, CityJSON yazma.

Her nesnenin en ayrıntılı gösterimi alınır. Çatı, duvar ve zemin yüzeyleri biliniyorsa ayrı kayıt olur; kayıtları `kimlik` alanı birleştirir."""
import json
import re
from pathlib import Path
from xml.etree import ElementTree

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pyproj import CRS, Transformer

from .core import Layer, PaftaError

KINDS = {"Building": "Bina", "BuildingPart": "Bina", "Bridge": "Köprü", "Tunnel": "Tünel", "Road": "Yol", "Railway": "Demiryolu", "Square": "Meydan", "Track": "Patika",
         "TransportationComplex": "Yol", "WaterBody": "Su", "PlantCover": "Bitki örtüsü", "SolitaryVegetationObject": "Ağaç", "LandUse": "Arazi kullanımı",
         "CityFurniture": "Kent mobilyası", "GenericCityObject": "Diğer", "GenericOccupiedSpace": "Diğer", "ReliefFeature": "Arazi", "TINRelief": "Arazi", "OtherConstruction": "Yapı"}
FACES = {"RoofSurface": "Çatı", "WallSurface": "Duvar", "GroundSurface": "Taban", "OuterCeilingSurface": "Dış tavan", "OuterFloorSurface": "Dış döşeme", "ClosureSurface": "Kapama",
         "Window": "Pencere", "WindowSurface": "Pencere", "Door": "Kapı", "DoorSurface": "Kapı", "TrafficArea": "Trafik alanı", "AuxiliaryTrafficArea": "Yan alan",
         "WaterSurface": "Su yüzeyi", "WaterGroundSurface": "Su tabanı"}
COLORS = {"Çatı": "#b5483a", "Duvar": "#e3d6bf", "Taban": "#8c8c86", "Dış tavan": "#c9bda6", "Dış döşeme": "#a89f8d", "Kapama": "#cfd4d8", "Pencere": "#7fb0d0", "Kapı": "#7a5236",
          "Trafik alanı": "#6d7278", "Yan alan": "#a5b18c", "Su yüzeyi": "#4f8fc4", "Su tabanı": "#35638c", "Diğer": "#cdc6b8"}
FIELDS = {"class": "sınıf", "function": "işlev", "usage": "kullanım", "measuredHeight": "yükseklik_m", "storeysAboveGround": "kat", "storeysBelowGround": "bodrum",
          "yearOfConstruction": "yapım_yılı", "dateOfConstruction": "yapım_yılı", "roofType": "çatı_tipi", "name": "ad", "description": "açıklama"}
NUMBERS = ("yükseklik_m", "kat", "bodrum", "yapım_yılı")
HIDDEN = {"boundedBy", "boundary", "consistsOfBuildingPart", "buildingPart", "outerBuildingInstallation", "buildingInstallation", "address", "appearance", "appearanceMember"}


def sniff(path):
    """'gml', 'json' ya da None"""
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in (".gml", ".xml", ".json", ".jsonl", ".citygml") or not path.is_file():
        return None
    with open(path, "rb") as f:
        head = f.read(65536 if ext in (".gml", ".xml", ".citygml") else 4096)
        if ext in (".json", ".jsonl") and b"CityJSON" not in head:         # tür satırı dosyanın sonunda olabilir
            f.seek(max(0, path.stat().st_size - 4096))
            head = f.read()
    if ext in (".json", ".jsonl"):
        return "json" if re.search(rb'"type"\s*:\s*"CityJSON', head) else None
    return "gml" if b"opengis.net/citygml" in head else None


def open_model(path):
    rows, crs, skipped = (_gml if sniff(path) == "gml" else _json)(path)
    if not rows:
        raise PaftaError("Dosyada açılabilecek 3B yüzey yok." + (f" {skipped} nesne yalnızca hazır şablonla (ağaç, direk gibi) tanımlı." if skipped else ""))
    data = pd.DataFrame([{k: v for k, v in r.items() if k != "geometry"} for r in rows])
    first = [c for c in ("kimlik", "tür", "yüzey", "ad") if c in data]
    data = data[[*first, *(c for c in data if c not in first)]]
    for c in NUMBERS:
        if c in data:
            v = pd.to_numeric(data[c].astype("string").str.extract(r"(-?\d+(?:\.\d+)?)")[0], errors="coerce")
            if v.notna().sum() == data[c].notna().sum():
                data[c] = v
    layer = Layer(Path(path).name.split(".")[0], gpd.GeoDataFrame(data, geometry=[r["geometry"] for r in rows], crs=crs))
    names = [n for n in COLORS if n in set(data["yüzey"])]
    if len(names) > 1:
        layer.cat_field, layer.cats = "yüzey", [[n, COLORS[n]] for n in names]
    layer.skipped_models = skipped
    return layer


def horizontal(text):
    """srsName ya da referenceSystem metninden yatay koordinat sistemi."""
    for code in re.findall(r"(?:EPSG|epsg)[:/]+(?:[\d.]*[:/])?(\d{4,6})", str(text or "")):
        try:
            crs = CRS.from_epsg(int(code))
        except Exception:
            continue
        if crs.is_compound:
            crs = crs.sub_crs_list[0]
        if crs.is_geographic and len(crs.axis_info) == 3:
            crs = crs.to_2d()
        if crs.is_projected or crs.is_geographic:
            return crs
    return None


def _swapped(crs, box):
    """Dosya önce kuzeyi yazmış mı? Koordinatların sistemin geçerli olduğu yere düşmesine bakılır."""
    if crs is None or crs.area_of_use is None:
        return False
    a = crs.area_of_use

    def fits(x, y):
        lon, lat = (x, y) if crs.is_geographic else Transformer.from_crs(crs, 4326, always_xy=True).transform(x, y)
        return np.isfinite([lon, lat]).all() and a.west - 1 <= lon <= a.east + 1 and a.south - 1 <= lat <= a.north + 1
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return not fits(x, y) and fits(y, x)


def _finish(rows, crs):
    """Nesne başına (satır, yüz listesi) -> MultiPolygon Z satırları; gerekiyorsa eksenleri çevirir."""
    if not rows:
        return []
    every = np.vstack([ring for _, faces in rows for face in faces for ring in face[:1]])
    flip = _swapped(crs, (*every[:, :2].min(0), *every[:, :2].max(0)))
    out = []
    for row, faces in rows:
        if flip:
            faces = [[r[:, [1, 0, 2]] for r in face] for face in faces]
        polys = [shapely.Polygon(f[0], f[1:]) for f in faces]
        out.append({**row, "geometry": shapely.MultiPolygon(polys)})
    return out


def _ring(c):
    c = np.asarray(c, "float64")
    if len(c) and not np.array_equal(c[0], c[-1]):
        c = np.vstack([c, c[:1]])
    return c if len(c) >= 4 else None


# --- CityGML ---------------------------------------------------------------------------------------
def _local(e):
    return e.tag.rpartition("}")[2] if isinstance(e.tag, str) else ""


def _coords(ring):
    parts, size = [], 3
    for e in ring.iter():
        n = _local(e)
        if n in ("posList", "pos", "coordinates") and e.text:
            if n == "posList" and e.get("srsDimension"):
                size = int(e.get("srsDimension"))
            parts.append(np.array(re.split(r"[\s,]+", e.text.strip()), "float64"))
    if not parts:
        return None
    if parts[0].size == 2 and len(parts) > 1:
        size = 2
    v = np.concatenate(parts)
    if v.size % size:
        return None
    v = v.reshape(-1, size)
    return _ring(v if size == 3 else np.column_stack([v, np.zeros(len(v))]))


def _face(poly):
    rings = []
    for part in poly:
        name = _local(part)
        if name in ("exterior", "interior", "outerBoundaryIs", "innerBoundaryIs"):
            c = _coords(part)
            if c is None:
                if name in ("exterior", "outerBoundaryIs"):
                    return None
                continue
            rings.append(c)
    return rings or None


def _walk(e, kind, lod, solid, found):
    name = _local(e)
    kind = FACES.get(name, kind)
    m = re.match(r"lod(\d)", name)
    if m:
        lod, solid = int(m[1]), "Solid" in name
    if name in ("Polygon", "Triangle", "Rectangle", "PolygonPatch"):
        face = _face(e)
        if face:
            found.append((lod, kind, solid, face))
        return
    for child in e:
        _walk(child, kind, lod, solid, found)


def _attributes(e):
    out = {}
    for child in e:
        name = _local(child)
        if name in HIDDEN or name.startswith("lod"):
            continue
        if name in FIELDS and child.text and child.text.strip():
            out.setdefault(FIELDS[name], child.text.strip())
        elif name.endswith("Attribute") or name == "genericAttribute":
            inner = child if child.get("name") else next(iter(child), child)
            key = inner.get("name") or next((x.text for x in inner if _local(x) == "name"), None)
            value = next((x.text for x in inner if _local(x) == "value"), None)
            if key and value and value.strip():
                out.setdefault(key.strip(), value.strip())
        elif name == "height" and "yükseklik_m" not in out:                    # CityGML 3
            value = next((x.text for x in child.iter() if _local(x) == "value" and x.text), None)
            if value:
                out["yükseklik_m"] = value.strip()
    return out


def _gml(path):
    rows, name, skipped, depth, member = [], None, 0, 0, None
    root = None
    try:
        for event, e in ElementTree.iterparse(str(path), events=("start", "end")):
            local = _local(e)
            if event == "start":
                depth += 1
                root = e if root is None else root
                if name is None and e.get("srsName"):
                    name = e.get("srsName")
                if member is None and local in ("cityObjectMember", "featureMember", "featureMembers"):
                    member = depth
                continue
            depth -= 1
            if member is None or depth + 1 != member:
                continue
            member = None
            for thing in e:
                got = _object(thing)
                rows += got
                skipped += not got and any("ImplicitRepresentation" in _local(x) for x in thing.iter())
            root.clear()
    except ElementTree.ParseError as exc:
        raise PaftaError(f"CityGML dosyası bozuk: {exc}") from exc
    except ValueError as exc:
        raise PaftaError(f"CityGML dosyasında okunamayan koordinat var: {exc}") from exc
    crs = horizontal(name)
    return _finish(rows, crs), crs, skipped


def _object(e):
    found = []
    _walk(e, None, -1, False, found)
    if not found:
        return []
    best = max(f[0] for f in found)
    found = [f for f in found if f[0] == best]
    if any(f[1] for f in found):                    # aynı yüzler katı gövdede bir kez daha yazılmış olabilir
        found = [f for f in found if f[1] or not f[2]]
    row = {"kimlik": next((v for k, v in e.attrib.items() if k.rpartition("}")[2] == "id"), None), "tür": KINDS.get(_local(e), _local(e)), "ayrıntı": f"LoD{best}" if best >= 0 else None, **_attributes(e)}
    groups = {}
    for _, kind, _, face in found:
        groups.setdefault(kind or "Diğer", []).append(face)
    return [({**row, "yüzey": k}, faces) for k, faces in groups.items()]


# --- CityJSON --------------------------------------------------------------------------------------
def _json(path):
    try:
        text = Path(path).read_text(encoding="utf-8")
        docs = [json.loads(text)] if Path(path).suffix.lower() == ".json" else [json.loads(t) for t in text.splitlines() if t.strip()]
        crs = horizontal((docs[0].get("metadata") or {}).get("referenceSystem"))
        rows, skipped = [], 0
        move = docs[0].get("transform")
        for d in docs:
            if not d.get("CityObjects"):
                continue
            v = np.asarray(d["vertices"], "float64").reshape(-1, 3)
            t = d.get("transform") or move
            if t:
                v = v * t["scale"] + t["translate"]
            got, n = _objects(d["CityObjects"], v)
            rows += got
            skipped += n
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise PaftaError(f"CityJSON dosyası okunamadı: {type(exc).__name__}: {exc}") from exc
    return _finish(rows, crs), crs, skipped


def _objects(things, v):
    rows, skipped = [], 0

    def top(key):
        seen = set()
        while things[key].get("parents") and key not in seen and things[key]["parents"][0] in things:
            seen.add(key)
            key = things[key]["parents"][0]
        return key
    for key, o in things.items():
        shapes = [g for g in o.get("geometry") or [] if g["type"] != "GeometryInstance"]
        if not shapes:
            skipped += bool(o.get("geometry"))
            continue
        g = max(shapes, key=lambda s: float(s.get("lod", 0)))
        depth = {"MultiSurface": 0, "CompositeSurface": 0, "Solid": 1, "MultiSolid": 2, "CompositeSolid": 2}.get(g["type"])
        if depth is None:
            continue
        kinds, values = (g.get("semantics") or {}).get("surfaces", []), (g.get("semantics") or {}).get("values")
        groups = {}

        def dig(b, s, level):
            for i, part in enumerate(b):
                now = s[i] if isinstance(s, list) and i < len(s) else None
                if level:
                    dig(part, now, level - 1)
                    continue
                rings = [r for r in (_ring(v[ring]) for ring in part) if r is not None]
                if rings:
                    kind = kinds[now]["type"].lstrip("+") if isinstance(now, int) and now < len(kinds) else None
                    groups.setdefault(FACES.get(kind, "Diğer"), []).append(rings)
        dig(g["boundaries"], values, depth)
        root = top(key)
        info = {**(things[root].get("attributes") or {}), **(o.get("attributes") or {})}
        row = {"kimlik": root, "tür": KINDS.get(things[root]["type"].lstrip("+"), things[root]["type"].lstrip("+")), "ayrıntı": f"LoD{g.get('lod', '?')}",
               **{FIELDS.get(k, k): (a if isinstance(a, (str, int, float, bool)) or a is None else json.dumps(a, ensure_ascii=False)) for k, a in info.items()}}
        rows += [({**row, "yüzey": k}, faces) for k, faces in groups.items()]
    return rows, skipped


def write(layer, path, height=None, dem=None, name=None):
    """CityJSON 2.0. Z değerli alanlar olduğu gibi (LoD2), düz alanlar `height` alanı ya da sayısıyla yükseltilerek (LoD1) yazılır."""
    if not str(path).lower().endswith(".json"):
        raise PaftaError("Dosyanın uzantısı .city.json olmalı.")
    g = layer.subset()
    if g.crs is None:
        raise PaftaError("Katmanın koordinat sistemi tanımsız.")
    if g.crs.is_geographic:
        g = g.to_crs(g.estimate_utm_crs())
    epsg = g.crs.to_epsg()
    if epsg is None:
        raise PaftaError("CityJSON için katmanın koordinat sisteminin EPSG kodu olmalı. Önce koordinat dönüştür.")
    solid = bool(shapely.has_z(g.geometry.values).any())
    known = "yüzey" in g and "kimlik" in g and solid
    turkish = {v: k for k, v in reversed(FACES.items())}
    things, pool, points = {}, {}, []

    def at(c):
        key = tuple(np.round(c, 3))
        if key not in pool:
            pool[key] = len(points)
            points.append(key)
        return pool[key]

    def ring(c):
        k = [at(q) for q in c[:-1]]
        return [a for i, a in enumerate(k) if a != k[i - 1]]
    fields = [c for c in g.columns if c not in (g.geometry.name, "kimlik", "yüzey", "tür")]
    if not solid:
        tall = _tall(g, height)
        base = np.zeros(len(g)) if dem is None else _base(g, dem)
    n = 0
    for i, (_, r) in enumerate(g.iterrows()):
        s = r[g.geometry.name]
        if s is None or s.is_empty or s.geom_type not in ("Polygon", "MultiPolygon"):
            continue
        faces, kinds = [], []
        for p in shapely.get_parts(s):
            if solid:
                f = [ring(shapely.get_coordinates(q, include_z=True)) for q in (p.exterior, *p.interiors)]
                f = [q for q in f if len(q) >= 3]
                if f:
                    faces.append(f)
                    kinds.append(turkish.get(r["yüzey"], "WallSurface") if known else None)
                continue
            if not np.isfinite(tall[i]) or tall[i] <= 0 or not np.isfinite(base[i]):
                continue
            p = shapely.geometry.polygon.orient(shapely.force_2d(p))
            rings = [shapely.get_coordinates(q)[:, :2] for q in (p.exterior, *p.interiors)]
            low, high = base[i], base[i] + tall[i]
            faces.append([ring(np.column_stack([c[::-1], np.full(len(c), low)])) for c in rings])
            faces.append([ring(np.column_stack([c, np.full(len(c), high)])) for c in rings])
            kinds += ["GroundSurface", "RoofSurface"]
            for c in rings:
                for a, b in zip(c[:-1], c[1:]):
                    faces.append([[at((*a, low)), at((*b, low)), at((*b, high)), at((*a, high))]])
                    kinds.append("WallSurface")
        if not faces:
            continue
        key = str(r["kimlik"]) if known and pd.notna(r["kimlik"]) else f"bina-{i + 1}"
        if key not in things:
            n += 1
            things[key] = {"type": "Building", "attributes": {str(f): _plain(r[f]) for f in fields if pd.notna(r[f])},
                           "geometry": [{"type": "MultiSurface", "lod": "2.0" if solid else "1.2", "boundaries": [], "semantics": {"surfaces": [], "values": []}}]}
        shape = things[key]["geometry"][0]
        names = [q["type"] for q in shape["semantics"]["surfaces"]]
        for f, k in zip(faces, kinds):
            if k is not None and k not in names:
                names.append(k)
                shape["semantics"]["surfaces"].append({"type": k})
            shape["boundaries"].append(f)
            shape["semantics"]["values"].append(None if k is None else names.index(k))
    if not things:
        raise PaftaError("Yazılacak bina yok. Yükseklik alanını denetle.")
    for o in things.values():
        if not o["geometry"][0]["semantics"]["surfaces"]:
            del o["geometry"][0]["semantics"]
    v = np.array(points)
    start = np.floor(v.min(0))
    whole = np.round((v - start) / .001).astype("int64")
    body = {"type": "CityJSON", "version": "2.0", "transform": {"scale": [.001] * 3, "translate": start.tolist()},
            "metadata": {"referenceSystem": f"https://www.opengis.net/def/crs/EPSG/0/{epsg}", "title": name or layer.name, "geographicalExtent": [*v.min(0).tolist(), *v.max(0).tolist()]},
            "CityObjects": things, "vertices": whole.tolist()}
    try:
        with open(path, "x", encoding="utf-8") as f:
            json.dump(body, f, ensure_ascii=False, separators=(",", ":"))
    except FileExistsError as exc:
        raise PaftaError(f"{Path(path).name} zaten var. Başka bir ad seç.") from exc
    except OSError as exc:
        raise PaftaError(f"Dosya yazılamadı: {exc}") from exc
    return n


def _plain(v):
    v = v.item() if hasattr(v, "item") else v
    return v if isinstance(v, (int, float, bool, str)) else str(v)


def _tall(g, height):
    if height is None:
        raise PaftaError("Düz alanlar için bina yüksekliği alanını ya da sabit yüksekliği seç.")
    from .scene3d import heights_of
    return heights_of(g, height)


def _base(g, dem):
    from . import raster
    spots = Layer("x", gpd.GeoDataFrame(geometry=g.geometry.representative_point(), crs=g.crs))
    got = raster.sample(dem, spots)
    return pd.to_numeric(got[got.columns.difference([got.geometry.name])[-1]], errors="coerce").to_numpy("float64")
