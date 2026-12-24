"""Veritabanına kayıt bazında yazma.

Katman baştan yazılmaz; yalnızca değişen kayıt ve alanlar güncellenir. Böylece alt türler, ilişkiler,
değer listeleri, GlobalID'ler, eğriler ve bu programın tanımadığı diğer bilgiler yerinde kalır.
"""
import ctypes as C
import sqlite3
import uuid
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio
import shapely

from . import gdb
from .core import PaftaError, open_vector

ADVICE = "\nVerini korumak için bunun yerine Dışa aktar'ı kullan."
AUTO = ("shape_length", "shape_area", "st_length(shape)", "st_area(shape)")
WRITABLE = ("OFTInteger", "OFTInteger64", "OFTReal", "OFTString", "OFTDate", "OFTTime", "OFTDateTime")


@dataclass
class Plan:
    fields: dict = field(default_factory=dict)      # değişen alan -> satır numaraları
    geometry: np.ndarray = None                     # geometrisi değişen satırlar
    added: np.ndarray = None
    deleted: np.ndarray = None                      # veritabanı kayıt numaraları
    new_fields: list = field(default_factory=list)
    dropped: list = field(default_factory=list)
    data: object = None
    fids: np.ndarray = None
    global_id: str = ""
    locked: list = field(default_factory=list)      # yazılamayan türdeki alanlar; dokunulmaz

    def __bool__(self):
        return bool(self.fields or self.new_fields or self.dropped or len(self.geometry) or len(self.added)
                    or len(self.deleted))

    def __str__(self):
        parts = [f"{len(r)} kayıtta {f}" for f, r in self.fields.items()]
        parts += [f"{len(v)} {t}" for v, t in ((self.geometry, "geometri"), (self.added, "yeni kayıt"),
                                               (self.deleted, "silinen kayıt")) if len(v)]
        return ", ".join(parts + self.new_fields + self.dropped)


def _changed(a, b, loose):
    """İki sütunun farklı olduğu satırlar."""
    na, nb = a.isna().to_numpy(), b.isna().to_numpy()
    out = na != nb
    both = np.flatnonzero(~na & ~nb)
    if not len(both):
        return out
    x, y = a.iloc[both], b.iloc[both]
    num = [pd.api.types.is_numeric_dtype(s.dtype) for s in (x, y)]
    if all(num):
        if any(pd.api.types.is_float_dtype(s.dtype) for s in (x, y)):
            u, v = x.to_numpy("float64"), y.to_numpy("float64")
            # doğrulamada 32 bitlik ondalık alanların yuvarlaması hata sayılmaz
            diff = ~np.isclose(u, v, rtol=1e-6, atol=0) if loose else u != v
        else:
            diff = x.to_numpy("int64") != y.to_numpy("int64")
    elif all(pd.api.types.is_datetime64_any_dtype(s.dtype) for s in (x, y)):
        u, v = (pd.to_datetime(s, utc=True).to_numpy("datetime64[us]").astype("int64") for s in (x, y))
        diff = np.abs(u - v) > (1_000_000 if loose else 0)
    else:
        diff = x.astype(str).to_numpy() != y.astype(str).to_numpy()
    out[both] = diff
    return out


def difference(base, layer, verify=False, skip=()):
    """`base` (veritabanındaki hal) ile `layer` arasındaki fark.

    Doğrulamada kayıtlar sıra ile eşlenir, çünkü yeni kayıtların numarasını veritabanı verir."""
    a, b = base.gdf, layer.gdf
    low = {str(c).lower(): c for c in base.fields}
    ignore = {s.lower() for s in skip} | (set(AUTO) if str(base.path).lower().endswith(".gdb") else set())
    p = Plan(data=b, fids=layer.fids)
    if verify:
        order = np.argsort(np.where(layer.fids < 0, np.iinfo("int64").max, layer.fids), kind="stable")
        if len(a) != len(b):
            p.geometry = p.added = np.empty(0, int)
            p.deleted = np.arange(abs(len(a) - len(b)) or 1)
            return p
        left, right = np.argsort(base.fids, kind="stable"), order
        p.added = p.deleted = np.empty(0, int)
    else:
        where = pd.Index(base.fids).get_indexer(layer.fids)
        if ((where < 0) & (layer.fids != -1)).any():
            raise PaftaError("Kayıt numaraları kaynakla eşleşmiyor." + ADVICE)
        right = np.flatnonzero(where >= 0)
        left = where[right]
        p.added = np.flatnonzero(layer.fids == -1)
        p.deleted = np.setdiff1d(base.fids, layer.fids[layer.fids != -1])
    for c in layer.fields:
        if str(c).lower() in ignore:
            continue
        if str(c).lower() not in low:
            p.new_fields.append(c)
            continue
        rows = right[_changed(a[low[str(c).lower()]].iloc[left], b[c].iloc[right], verify)]
        if len(rows):
            p.fields[c] = rows
    have = {str(c).lower() for c in layer.fields}
    p.dropped = [c for k, c in low.items() if k not in have and k not in ignore]
    ga, gb = a.geometry.to_numpy(object)[left], b.geometry.to_numpy(object)[right]
    na, nb = shapely.is_missing(ga) | shapely.is_empty(ga), shapely.is_missing(gb) | shapely.is_empty(gb)
    if verify:  # çoklu türe yükseltme ve depolama ızgarası fark sayılmaz
        same = np.array([x or y or shapely.equals_exact(_plain(g), _plain(h), _tolerance(base))
                         for x, y, g, h in zip(na, nb, ga, gb)], bool)
    else:
        same = shapely.equals_identical(ga, gb)
    p.geometry = right[(na != nb) | (~na & ~nb & ~same)]
    return p


def _plain(geom):
    """Halka yönü, başlangıç noktası ve tek/çoklu tür farkını yok sayan biçim."""
    return shapely.normalize(shapely.geometrycollections(shapely.get_parts(geom)))


def _tolerance(layer):
    return 1e-6 if layer.gdf.crs is not None and layer.gdf.crs.is_geographic else 1e-3


def _definition(path, name):
    try:
        items = pyogrio.read_dataframe(path, layer="GDB_Items", read_geometry=False)
    except Exception as exc:
        raise PaftaError("Bu veritabanı ArcGIS 9 biçiminde; açılabilir ama değiştirilemez." + ADVICE) from exc
    row = items[items["Name"] == name]
    if len(row) != 1 or not isinstance(row["Definition"].iloc[0], str):
        raise PaftaError("Katman tanımı veritabanında bulunamadı." + ADVICE)
    return ET.fromstring(row["Definition"].iloc[0])


def plan(layer, info):
    """Yapılacak değişiklikleri çıkarır; güvenle yazılamayacak olanlarda açıklamalı hata verir."""
    path = Path(layer.path)
    name = layer.sublayer or info["layer_name"]
    if layer.fids is None or len(layer.fids) != len(layer.gdf):
        raise PaftaError("Kayıtların kaynaktaki karşılığı bilinmiyor." + ADVICE)
    glob, member, origin = "", False, False
    if path.suffix.lower() == ".gdb":
        if any(path.glob("*.lock")):
            raise PaftaError(f"{path.name} başka bir programda (örneğin ArcGIS Pro) açık. Onu kapatıp yeniden dene.")
        root = _definition(path, name)
        glob = (root.findtext("GlobalIDFieldName") or "") if root.findtext("HasGlobalID") == "true" else ""
        members = root.find("ControllerMemberships")
        member = members is not None and len(members) > 0
        if root.findtext("Versioned") == "true":
            raise PaftaError("Katman sürümlü; bu sürüm bunu koruyamıyor." + ADVICE)
        origin = any(r.left == name for r in gdb.relationships(path))
    else:
        if any(Path(f"{path}{s}").exists() for s in ("-wal", "-journal")):
            raise PaftaError(f"{path.name} başka bir programda açık görünüyor. Onu kapatıp yeniden dene.")
        con = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
        try:
            if con.execute("select count(*) from sqlite_master where type='table' and name='gpkgext_relations'").fetchone()[0]:
                origin = con.execute("select count(*) from gpkgext_relations where base_table_name=? or "
                                     "related_table_name=?", (name, name)).fetchone()[0] > 0
        finally:
            con.close()
    base = open_vector(path, name)
    if (base.gdf.crs is None) != (layer.gdf.crs is None) or (base.gdf.crs is not None and base.gdf.crs != layer.gdf.crs):
        raise PaftaError("Koordinat sistemi değişmiş; kaynakta değiştirilemez." + ADVICE)
    kinds = dict(zip(info["fields"], info["ogr_types"]))
    locked = [f for f, t in kinds.items() if t not in WRITABLE]
    p = difference(base, layer, skip=locked)
    p.global_id, p.locked = glob, locked
    gtype = str(info["geometry_type"] or "")
    has_m = gtype.endswith((" M", " ZM")) or gtype.startswith("Measured")
    curved = any(w in gtype for w in ("Curve", "Surface", "Compound", "Circular", "TIN", "GeometryCollection"))
    if locked and any(f not in layer.gdf for f in locked):
        p.dropped += [f for f in locked if f not in layer.gdf]
    if glob and any(str(f).lower() == glob.lower() for f in [*p.fields, *p.dropped]):
        raise PaftaError("GlobalID değerleri değiştirilemez." + ADVICE)
    if len(p.geometry) and (has_m or curved):
        raise PaftaError(f"Katmanda eğri, 3B yüzey (multipatch) ya da M değeri var ({gtype}); geometri değişikliği kaynağa yazılamaz." + ADVICE)
    if len(p.added) and has_m:
        raise PaftaError("Katmanda M değeri var; yeni nesne kaynağa yazılamaz." + ADVICE)
    if member and (len(p.geometry) or len(p.added) or len(p.deleted)):
        raise PaftaError("Katman bir topoloji ya da ağın parçası. Öznitelikler kaydedilebilir, geometri değişikliği "
                         "kaydedilemez." + ADVICE)
    if origin and len(p.deleted):
        raise PaftaError("Katman bir ilişkinin parçası; kayıt silmek bağlı kayıtları sahipsiz bırakır." + ADVICE)
    return p


def _ogr_type(col, ext):
    if pd.api.types.is_bool_dtype(col.dtype):
        return gdb.INTEGER
    if pd.api.types.is_integer_dtype(col.dtype):
        if ext == ".gpkg":
            return gdb.INTEGER64
        return gdb.REAL if (col.dropna().abs() >= 2**31).any() else gdb.INTEGER
    if pd.api.types.is_float_dtype(col.dtype):
        return gdb.REAL
    return 11 if pd.api.types.is_datetime64_any_dtype(col.dtype) else gdb.STRING


def _set(g, feature, index, value, kind):
    if value is None or value is pd.NaT or value is pd.NA or value != value:
        g.OGR_F_SetFieldNull(feature, index)
    elif kind in (gdb.INTEGER, gdb.INTEGER64):
        g.OGR_F_SetFieldInteger64(feature, index, int(value))
    elif kind == gdb.REAL:
        g.OGR_F_SetFieldDouble(feature, index, float(value))
    elif isinstance(value, pd.Timestamp):
        zone = "+00" if value.tzinfo else ""
        value = value.tz_convert("UTC") if value.tzinfo else value
        text = value.strftime("%Y/%m/%d %H:%M:%S") + f".{value.microsecond // 1000:03d}{zone}"
        g.OGR_F_SetFieldString(feature, index, text.encode())
    else:
        g.OGR_F_SetFieldString(feature, index, str(value).encode())


def apply(path, name, p):
    """Planı verilen dosyaya uygular."""
    data = p.data
    geoms = data.geometry.to_numpy(object)
    with gdb._open(path, update=True) as (g, ds):
        def ok(code):
            if code != 0:
                raise PaftaError(f"Kayıt yazılamadı.\n{gdb._message(g)}")

        lyr = gdb._layer(g, ds, name)
        batch = Path(path).suffix.lower() == ".gpkg"
        if batch:
            ok(g.OGR_L_StartTransaction(lyr))
        defn = g.OGR_L_GetLayerDefn(lyr)
        for c in p.dropped:
            ok(g.OGR_L_DeleteField(lyr, g.OGR_FD_GetFieldIndex(defn, str(c).encode())))
        for c in p.new_fields:
            f = g.OGR_Fld_Create(str(c).encode(), _ogr_type(data[c], Path(path).suffix.lower()))
            try:
                ok(g.OGR_L_CreateField(lyr, f, 1))
            finally:
                g.OGR_Fld_Destroy(f)
        defn = g.OGR_L_GetLayerDefn(lyr)
        index, kind, values = {}, {}, {}
        for c in data.columns:
            i = g.OGR_FD_GetFieldIndex(defn, str(c).encode())
            if c == data.geometry.name or i < 0 or str(c).lower() == p.global_id.lower():
                continue
            t = g.OGR_Fld_GetType(g.OGR_FD_GetFieldDefn(defn, i))
            if t in (gdb.INTEGER, gdb.INTEGER64, gdb.REAL, gdb.STRING, 9, 10, 11):
                index[c], kind[c], values[c] = i, t, data[c].astype(object).to_numpy()
        want = g.OGR_L_GetGeomType(lyr)
        multi = want % 1000 in (4, 5, 6)

        def put_geometry(feature, geom):
            handle = C.c_void_p()
            if geom is not None and not geom.is_empty:
                raw = shapely.to_wkb(geom, flavor="iso")
                if g.OGR_G_CreateFromWkb(raw, None, C.byref(handle), len(raw)) != 0:
                    raise PaftaError("Geometri yazılamadı.")
                if multi:
                    handle = C.c_void_p(g.OGR_G_ForceTo(handle, want, None))
            ok(g.OGR_F_SetGeometryDirectly(feature, handle))

        for fid in p.deleted:
            ok(g.OGR_L_DeleteFeature(lyr, int(fid)))
        todo = {}
        for c, rows in p.fields.items():
            for r in rows:
                todo.setdefault(int(r), []).append(c)
        for c in p.new_fields:
            for r in np.flatnonzero(data[c].notna().to_numpy() & (p.fids >= 0)):
                todo.setdefault(int(r), []).append(c)
        moved = {int(r) for r in p.geometry}
        for r in sorted(todo.keys() | moved):
            feature = g.OGR_L_GetFeature(lyr, int(p.fids[r]))
            if not feature:
                raise PaftaError("Güncellenecek kayıt bulunamadı.")
            try:
                for c in todo.get(r, ()):
                    if c not in index:
                        raise PaftaError(f"“{c}” alanı yazılamıyor.")
                    _set(g, feature, index[c], values[c][r], kind[c])
                if r in moved:
                    put_geometry(feature, geoms[r])
                ok(g.OGR_L_SetFeature(lyr, feature))
            finally:
                g.OGR_F_Destroy(feature)
        gid = g.OGR_FD_GetFieldIndex(defn, p.global_id.encode()) if p.global_id else -1
        for r in p.added:
            feature = g.OGR_F_Create(defn)
            try:
                for c, i in index.items():
                    if str(c).lower() not in AUTO:
                        _set(g, feature, i, values[c][r], kind[c])
                if gid >= 0:  # kopyalanan nesne kendi kimliğini alır
                    g.OGR_F_SetFieldString(feature, gid, f"{{{str(uuid.uuid4()).upper()}}}".encode())
                put_geometry(feature, geoms[r])
                ok(g.OGR_L_CreateFeature(lyr, feature))
            finally:
                g.OGR_F_Destroy(feature)
        if batch:
            ok(g.OGR_L_CommitTransaction(lyr))
        ok(g.OGR_L_SyncToDisk(lyr))
