"""Yapı modeli (IFC, BIM) açma: her yapı elemanı sınıfı, katı, malzemesi ve 3B yüzeyiyle bir kayıt olur."""
import os
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pyproj import CRS, Transformer

from .core import Layer, PaftaError

CLASSES = {"IfcWall": ("Duvar", "#e3d6bf"), "IfcCurtainWall": ("Giydirme cephe", "#9fc3d8"), "IfcSlab": ("Döşeme", "#a9a9a2"), "IfcRoof": ("Çatı", "#b5483a"), "IfcWindow": ("Pencere", "#7fb0d0"),
           "IfcDoor": ("Kapı", "#8a5a36"), "IfcColumn": ("Kolon", "#7d8791"), "IfcBeam": ("Kiriş", "#6b7f95"), "IfcMember": ("Taşıyıcı parça", "#8794a3"), "IfcPlate": ("Levha", "#a5c4cf"),
           "IfcStair": ("Merdiven", "#c79a4b"), "IfcRamp": ("Rampa", "#c9b06a"), "IfcRailing": ("Korkuluk", "#5e6b73"), "IfcCovering": ("Kaplama", "#d8cbb8"), "IfcFooting": ("Temel", "#77706a"),
           "IfcPile": ("Kazık", "#665f59"), "IfcFurnishingElement": ("Mobilya", "#b78fb8"), "IfcFlowSegment": ("Boru ve kanal", "#4f9e8f"), "IfcFlowFitting": ("Bağlantı parçası", "#6fb3a5"),
           "IfcFlowTerminal": ("Tesisat ucu", "#3f7f9e"), "IfcEnergyConversionDevice": ("Isıtma ve enerji aygıtı", "#c96f3a"), "IfcFlowMovingDevice": ("Pompa ve fan", "#b85f7a"),
           "IfcFlowController": ("Vana ve denetim", "#8f6fb0"), "IfcFlowStorageDevice": ("Depo", "#5a8f5a"), "IfcDistributionElement": ("Tesisat", "#4f9e8f"),
           "IfcTransportElement": ("Asansör ve taşıma", "#94803d"), "IfcReinforcingElement": ("Donatı", "#a0522d"), "IfcSite": ("Arazi", "#8fa878"), "IfcGeographicElement": ("Çevre öğesi", "#7fa35f")}
OTHER = ("Diğer", "#b9b9b9")
SKIP = ("IfcSpace", "IfcOpeningElement", "IfcVirtualElement", "IfcAnnotation", "IfcGrid", "IfcSpatialZone")
MOST = 3_000_000        # üçgen


def is_ifc(path):
    return str(path).lower().endswith(".ifc")


def _open(path):
    try:
        import ifcopenshell
        return ifcopenshell.open(str(path))
    except ImportError as exc:
        raise PaftaError("IFC bileşeni bu kurulumda yok.") from exc
    except Exception as exc:
        raise PaftaError(f"IFC dosyası okunamadı: {Path(path).name}\n{exc}") from exc


def place(file):
    """(koordinat sistemi, metre -> harita dönüşümü, açıklama). Dosyada konum yoksa (None, None, '')."""
    import ifcopenshell.util.unit as units
    try:
        unit = units.calculate_unit_scale(file)
    except Exception:
        unit = 1.0
    try:
        moves = file.by_type("IfcMapConversion")
    except RuntimeError:            # IFC2X3'te böyle bir sınıf yok
        moves = []
    for m in moves:
        crs = _crs(m.TargetCRS)
        if crs is None:
            continue
        k = (m.Scale or 1.0) / unit if m.Scale else 1.0
        if not .9 < k < 1.1:        # sık yapılan yanlış: birim iki kez ya da hiç hesaba katılmamış
            k = 1.0
        a = np.arctan2(m.XAxisOrdinate or 0.0, 1.0 if m.XAxisAbscissa is None else m.XAxisAbscissa)
        return crs, _mover(k, a, (m.Eastings, m.Northings, m.OrthogonalHeight or 0.0)), "harita koordinatı"
    for s in file.by_type("IfcSite"):
        if s.RefLatitude and s.RefLongitude:
            lat, lon = (_angle(v) for v in (s.RefLatitude, s.RefLongitude))
            if not (-80 < lat < 84 and -180 <= lon <= 180) or (lat == 0 and lon == 0):
                continue
            crs = CRS.from_epsg((32600 if lat >= 0 else 32700) + int((lon + 180) // 6) % 60 + 1)
            east, north = Transformer.from_crs(4326, crs, always_xy=True).transform(lon, lat)
            here = _origin(s, unit)
            turn = _north(file)
            move = _mover(1.0, turn, (0, 0, 0))
            return crs, (lambda p, move=move, shift=np.array([east, north, 0.0]) - move(here[None] * [1, 1, 0])[0]: move(p) + shift), "arsanın enlem ve boylamı"
    return None, None, ""


def _crs(target):
    from .citymodel import horizontal
    for text in (getattr(target, "Name", None), getattr(target, "MapProjection", None), getattr(target, "Description", None)):
        crs = horizontal(text)
        if crs is None and text:
            try:
                crs = CRS.from_user_input(text)
            except Exception:
                continue
        if crs is not None and crs.is_projected:
            return crs
    return None


def _angle(v):
    v = list(v) + [0, 0, 0, 0]
    return v[0] + v[1] / 60 + (v[2] + v[3] / 1e6) / 3600


def _origin(site, unit):
    import ifcopenshell.util.placement as placement
    if site.ObjectPlacement is None:
        return np.zeros(3)
    return np.asarray(placement.get_local_placement(site.ObjectPlacement), "float64")[:3, 3] * unit


def _north(file):
    """Model ekseninin doğuya göre dönüklüğü (radyan)."""
    for c in file.by_type("IfcGeometricRepresentationContext", include_subtypes=False):
        if c.TrueNorth is not None:
            x, y = c.TrueNorth.DirectionRatios[:2]
            return np.pi / 2 - np.arctan2(y, x)
    return 0.0


def _mover(k, a, shift):
    c, s = np.cos(a) * k, np.sin(a) * k
    turn = np.array([[c, s, 0], [-s, c, 0], [0, 0, k]])
    return lambda p: p @ turn + np.asarray(shift, "float64")


def kind_of(item):
    for name, found in CLASSES.items():
        if item.is_a(name):
            return found
    return OTHER


def open_model(path, crs=None, at=None, turn=0.0, report=lambda text: None):
    """at: modelin sıfır noktasının (x, y, z) yeri; verilirse dosyadaki konumun yerine geçer. turn: saat yönünün tersine derece."""
    import ifcopenshell.geom
    import ifcopenshell.util.element as elements
    file = _open(path)
    if at is not None:
        move, how = _mover(1.0, np.radians(turn), at), "elle"
    else:
        found, move, how = place(file)
        crs = found if found is not None else crs
        if move is None:
            move = _mover(1.0, 0.0, (0, 0, 0))
    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)
    skip = [t for t in SKIP if _has(file, t)]
    kwargs = {"exclude": [e for t in skip for e in file.by_type(t)]} if skip else {}
    if kwargs and not kwargs["exclude"]:
        kwargs = {}
    try:
        shapes = ifcopenshell.geom.iterator(settings, file, max(1, (os.cpu_count() or 2) - 1), **kwargs)
        more = shapes.initialize()
    except Exception as exc:
        raise PaftaError(f"IFC geometrisi hesaplanamadı: {exc}") from exc
    rows, geo, total = [], [], 0
    while more:
        s = shapes.get()
        p, f = np.array(s.geometry.verts, "float64").reshape(-1, 3), np.array(s.geometry.faces, "int64").reshape(-1, 3)
        item = file.by_guid(s.guid)
        if len(f) and not any(item.is_a(t) for t in SKIP):
            total += len(f)
            if total > MOST:
                raise PaftaError("Model çok ayrıntılı (3 milyondan çok üçgen). BIM programından daha sade ya da bölünmüş dışa aktar.")
            q = move(p)
            size = np.linalg.norm(np.cross(q[f[:, 1]] - q[f[:, 0]], q[f[:, 2]] - q[f[:, 0]]), axis=1) / 2
            f = f[size > 1e-10]
            if len(f):
                geo.append(shapely.multipolygons(shapely.polygons(q[f[:, [0, 1, 2, 0]]])))
                name, _ = kind_of(item)
                kat = elements.get_container(item)
                stuff = elements.get_material(item, should_skip_usage=True)
                volume = float(np.einsum("ij,ij->i", p[f[:, 0]], np.cross(p[f[:, 1]], p[f[:, 2]])).sum() / 6) if _closed(f, p) else None
                rows.append({"kimlik": s.guid, "tür": name, "ad": item.Name, "kat": kat.Name if kat is not None else None, "malzeme": _material(stuff), "ifc_sınıfı": item.is_a(),
                             "alt_kot": round(float(q[:, 2].min()), 3), "üst_kot": round(float(q[:, 2].max()), 3), "hacim_m3": None if volume is None else round(abs(volume), 4)})
                if len(rows) % 200 == 0:
                    report(f"{len(rows)} eleman okundu…")
        more = shapes.next()
    if not rows:
        raise PaftaError("IFC dosyasında 3B gövdesi olan eleman bulunamadı.")
    data = pd.DataFrame(rows)
    data["hacim_m3"] = data["hacim_m3"].astype("float64")
    layer = Layer(Path(path).stem, gpd.GeoDataFrame(data, geometry=geo, crs=crs))
    colors = {**dict(CLASSES.values()), OTHER[0]: OTHER[1]}
    seen = set(data["tür"])
    layer.cat_field, layer.cats = "tür", [[n, c] for n, c in colors.items() if n in seen]
    layer.placed = how
    return layer


def _has(file, name):
    try:
        file.by_type(name)
        return True
    except RuntimeError:
        return False


def _closed(f, p):
    """Her kenar iki yüzde mi? Aynı yerdeki köşeler birleştirilir."""
    _, same = np.unique(np.round(p, 6), axis=0, return_inverse=True)
    g = same.ravel()[f]
    e = np.sort(np.vstack([g[:, [0, 1]], g[:, [1, 2]], g[:, [2, 0]]]), 1)
    return bool((np.unique(e, axis=0, return_counts=True)[1] % 2 == 0).all())


def _material(m):
    if m is None:
        return None
    if m.is_a("IfcMaterial"):
        return m.Name
    names = []
    for key, inner in (("MaterialLayers", "Material"), ("MaterialConstituents", "Material"), ("MaterialProfiles", "Material"), ("Materials", None)):
        for part in getattr(m, key, None) or []:
            part = getattr(part, inner) if inner else part
            if part is not None and part.Name and part.Name not in names:
                names.append(part.Name)
    return ", ".join(names) or getattr(m, "Name", None)
