"""Veritabanı kuralları: değer listeleri (domain) ve ilişkiler.

pyogrio bu bilgileri sunmadığı için aynı GDAL kitaplığı doğrudan çağrılır.
"""
import ctypes as C
import functools
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import pyogrio

from .core import PaftaError

V, S = C.c_void_p, C.c_char_p
INTEGER, REAL, STRING, INTEGER64 = 0, 2, 4, 12
CODED, RANGE = 0, 1
SUPPORTED = (".gdb", ".gpkg")


@dataclass
class Domain:
    """Bir alana girilebilecek değerler: kod listesi ya da sayı aralığı."""
    name: str
    description: str = ""
    type: int = STRING
    codes: dict = field(default_factory=dict)  # kod -> açıklama
    low: float | None = None
    high: float | None = None

    @property
    def is_range(self):
        return not self.codes

    def label(self, value):
        return self.codes.get(value, value) if self.codes else value

    def problem(self, value):
        """Değer kurala uymuyorsa açıklaması, uyuyorsa None."""
        if value is None or value != value:
            return None
        if self.codes:
            return None if value in self.codes else f"“{value}”, {self.name} listesinde yok."
        if (self.low is not None and value < self.low) or (self.high is not None and value > self.high):
            return f"{value}, {self.name} aralığının dışında ({self.low} – {self.high})."
        return None


@dataclass
class Relationship:
    name: str
    left: str
    right: str
    left_field: str
    right_field: str


class _Coded(C.Structure):
    _fields_ = [("code", S), ("value", S)]


class _Raw(C.Union):
    _fields_ = [("i", C.c_int), ("i64", C.c_longlong), ("r", C.c_double), ("pad", C.c_char * 32)]


@functools.cache
def _lib():
    root = Path(pyogrio.__file__).resolve().parent
    found = [p for d in (root.parent / "pyogrio.libs", root / ".dylibs", root)
             for pat in ("libgdal*", "gdal*.dll") if d.is_dir() for p in d.glob(pat)]
    if not found:
        raise PaftaError("GDAL kitaplığı bulunamadı.")
    g = C.CDLL(str(found[0]))
    ptr = C.POINTER
    for name, result, args in (
            ("GDALOpenEx", V, [S, C.c_uint, V, V, V]), ("GDALClose", C.c_int, [V]), ("CPLGetLastErrorMsg", S, []),
            ("CPLErrorReset", None, []), ("CPLPushErrorHandler", None, [V]), ("CPLPopErrorHandler", None, []),
            ("VSIFree", None, [V]), ("CSLDestroy", None, [V]), ("CSLAddString", V, [V, S]),
            ("GDALDatasetGetFieldDomainNames", ptr(S), [V, V]), ("GDALDatasetGetFieldDomain", V, [V, S]),
            ("GDALDatasetAddFieldDomain", C.c_bool, [V, V, ptr(V)]),
            ("GDALDatasetUpdateFieldDomain", C.c_bool, [V, V, ptr(V)]),
            ("GDALDatasetDeleteFieldDomain", C.c_bool, [V, S, ptr(V)]),
            ("GDALDatasetGetLayerByName", V, [V, S]), ("OGR_L_GetLayerDefn", V, [V]),
            ("OGR_FD_GetFieldCount", C.c_int, [V]), ("OGR_FD_GetFieldIndex", C.c_int, [V, S]),
            ("OGR_FD_GetFieldDefn", V, [V, C.c_int]), ("OGR_Fld_GetNameRef", S, [V]), ("OGR_Fld_GetType", C.c_int, [V]),
            ("OGR_Fld_GetDomainName", S, [V]), ("OGR_Fld_SetDomainName", None, [V, S]),
            ("OGR_Fld_Create", V, [S, C.c_int]), ("OGR_Fld_Destroy", None, [V]),
            ("OGR_L_AlterFieldDefn", C.c_int, [V, C.c_int, V, C.c_int]),
            ("OGR_FldDomain_GetName", S, [V]), ("OGR_FldDomain_GetDescription", S, [V]),
            ("OGR_FldDomain_GetDomainType", C.c_int, [V]), ("OGR_FldDomain_GetFieldType", C.c_int, [V]),
            ("OGR_FldDomain_Destroy", None, [V]),
            ("OGR_CodedFldDomain_Create", V, [S, S, C.c_int, C.c_int, ptr(_Coded)]),
            ("OGR_CodedFldDomain_GetEnumeration", ptr(_Coded), [V]),
            ("OGR_RangeFldDomain_Create", V, [S, S, C.c_int, C.c_int, V, C.c_bool, V, C.c_bool]),
            ("OGR_RangeFldDomain_GetMin", ptr(_Raw), [V, V]), ("OGR_RangeFldDomain_GetMax", ptr(_Raw), [V, V]),
            ("OGR_L_GetFeature", V, [V, C.c_longlong]), ("OGR_L_SetFeature", C.c_int, [V, V]),
            ("OGR_L_CreateFeature", C.c_int, [V, V]), ("OGR_L_DeleteFeature", C.c_int, [V, C.c_longlong]),
            ("OGR_L_CreateField", C.c_int, [V, V, C.c_int]), ("OGR_L_DeleteField", C.c_int, [V, C.c_int]),
            ("OGR_L_GetGeomType", C.c_int, [V]), ("OGR_L_SyncToDisk", C.c_int, [V]),
            ("OGR_L_StartTransaction", C.c_int, [V]), ("OGR_L_CommitTransaction", C.c_int, [V]),
            ("OGR_F_Create", V, [V]), ("OGR_F_Destroy", None, [V]), ("OGR_F_GetFID", C.c_longlong, [V]),
            ("OGR_F_SetFieldNull", None, [V, C.c_int]), ("OGR_F_SetFieldInteger64", None, [V, C.c_int, C.c_longlong]),
            ("OGR_F_SetFieldDouble", None, [V, C.c_int, C.c_double]), ("OGR_F_SetFieldString", None, [V, C.c_int, S]),
            ("OGR_F_SetGeometryDirectly", C.c_int, [V, V]),
            ("OGR_G_CreateFromWkb", C.c_int, [S, V, ptr(V), C.c_int]), ("OGR_G_ForceTo", V, [V, C.c_int, V]),
            ("GDALDatasetGetRelationshipNames", ptr(S), [V, V]), ("GDALDatasetGetRelationship", V, [V, S]),
            ("GDALDatasetAddRelationship", C.c_bool, [V, V, ptr(V)]),
            ("GDALDatasetDeleteRelationship", C.c_bool, [V, S, ptr(V)]),
            ("GDALRelationshipCreate", V, [S, S, S, C.c_int]), ("GDALDestroyRelationship", None, [V]),
            ("GDALRelationshipGetLeftTableName", S, [V]), ("GDALRelationshipGetRightTableName", S, [V]),
            ("GDALRelationshipGetLeftTableFields", ptr(S), [V]), ("GDALRelationshipGetRightTableFields", ptr(S), [V]),
            ("GDALRelationshipSetLeftTableFields", None, [V, V]), ("GDALRelationshipSetRightTableFields", None, [V, V])):
        f = getattr(g, name)
        f.restype, f.argtypes = result, args
    g.GDALAllRegister()
    return g


@dataclass
class Rules:
    """Bir katmanın alan kuralları: alan listeleri ve alt türler."""
    fields: dict = field(default_factory=dict)       # alan -> Domain
    subtype_field: str = ""
    subtypes: dict = field(default_factory=dict)     # kod -> ad
    by_subtype: dict = field(default_factory=dict)   # kod -> {alan: Domain}

    def __bool__(self):
        return bool(self.fields or self.subtypes)

    def domain(self, column, subtype=None):
        if self.subtypes and column == self.subtype_field:
            return Domain("Alt tür", type=INTEGER, codes=self.subtypes)
        own = self.by_subtype.get(subtype, {})
        return own.get(column) or self.fields.get(column)


def parse_subtypes(xml, known):
    """Esri'nin yayımladığı geodatabase XML şemasındaki alt tür tanımını okur."""
    root = ET.fromstring(xml)
    text = lambda node, tag: next((e.text or "" for e in node.iter(tag)), "")
    name, names, by = text(root, "SubtypeFieldName"), {}, {}
    for s in root.iter("Subtype"):
        code = int(text(s, "SubtypeCode"))
        names[code] = text(s, "SubtypeName")
        by[code] = {text(f, "FieldName"): known[text(f, "DomainName")] for f in s.iter("SubtypeFieldInfo")
                    if text(f, "DomainName") in known}
    return (name, names, by) if name and names else ("", {}, {})


def rules(path, layer):
    known = domains(path)
    out = Rules({c: known[d] for c, d in field_domains(path, layer).items() if d in known})
    if Path(path).suffix.lower() == ".gdb":
        try:
            items = pyogrio.read_dataframe(path, layer="GDB_Items", read_geometry=False)
        except Exception:  # ArcGIS 9 biçiminde bu tablo yok
            return out
        text = items.loc[items["Name"] == layer, "Definition"].dropna()
        if len(text) == 1:
            out.subtype_field, out.subtypes, out.by_subtype = parse_subtypes(text.iloc[0], known)
    return out


def supported(path):
    return Path(path).suffix.lower() in SUPPORTED


@contextmanager
def _open(path, update=False):
    if not supported(path):
        raise PaftaError("Değer listesi ve ilişkiler yalnızca .gdb ve GeoPackage içinde tutulabilir.")
    g = _lib()
    g.CPLErrorReset()
    g.CPLPushErrorHandler(C.cast(g.CPLQuietErrorHandler, V))
    ds = g.GDALOpenEx(str(path).encode(), 0x04 | int(update), None, None, None)
    try:
        if not ds:
            raise PaftaError(f"Veritabanı açılamadı: {Path(path).name}\n{_message(g)}")
        yield g, ds
    finally:
        if ds:
            g.GDALClose(ds)
        g.CPLPopErrorHandler()


def _message(g):
    return (g.CPLGetLastErrorMsg() or b"").decode("utf-8", "replace")


def _names(g, raw):
    out, i = [], 0
    while raw and raw[i]:
        out.append(raw[i].decode())
        i += 1
    if raw:
        g.CSLDestroy(C.cast(raw, V))
    return out


def _text(raw):
    return (raw or b"").decode("utf-8", "replace")


def _call(g, func, *args):
    why = V()
    if not func(*args, C.byref(why)):
        reason = C.string_at(why.value).decode("utf-8", "replace") if why.value else _message(g)
        if why.value:
            g.VSIFree(why)
        raise PaftaError(f"Veritabanı değiştirilemedi.\n{reason}")


def _read(g, h):
    kind = g.OGR_FldDomain_GetFieldType(h)
    d = Domain(_text(g.OGR_FldDomain_GetName(h)), _text(g.OGR_FldDomain_GetDescription(h)), kind)
    shape = g.OGR_FldDomain_GetDomainType(h)
    cast = {INTEGER: int, INTEGER64: int, REAL: float}.get(kind, str)
    if shape == CODED:
        rows, i = g.OGR_CodedFldDomain_GetEnumeration(h), 0
        while rows and rows[i].code is not None:
            code = _text(rows[i].code)
            d.codes[cast(code)] = _text(rows[i].value) if rows[i].value is not None else code
            i += 1
        return d if d.codes else None
    if shape == RANGE and kind in (INTEGER, INTEGER64, REAL):
        part = {INTEGER: "i", INTEGER64: "i64", REAL: "r"}[kind]
        lo, hi = g.OGR_RangeFldDomain_GetMin(h, None), g.OGR_RangeFldDomain_GetMax(h, None)
        d.low = getattr(lo[0], part) if lo else None
        d.high = getattr(hi[0], part) if hi else None
        return d
    return None


def domains(path):
    """{ad: Domain}. Desteklenmeyen türler (ör. metin kalıbı) atlanır."""
    with _open(path) as (g, ds):
        found = [_read(g, g.GDALDatasetGetFieldDomain(ds, n.encode()))
                 for n in _names(g, g.GDALDatasetGetFieldDomainNames(ds, None))]
        return {d.name: d for d in found if d}


def field_domains(path, layer):
    """{alan: domain adı}"""
    with _open(path) as (g, ds):
        defn = g.OGR_L_GetLayerDefn(_layer(g, ds, layer))
        out = {}
        for i in range(g.OGR_FD_GetFieldCount(defn)):
            f = g.OGR_FD_GetFieldDefn(defn, i)
            if g.OGR_Fld_GetDomainName(f):
                out[_text(g.OGR_Fld_GetNameRef(f))] = _text(g.OGR_Fld_GetDomainName(f))
        return out


def _layer(g, ds, name):
    h = g.GDALDatasetGetLayerByName(ds, name.encode())
    if not h:
        raise PaftaError(f"“{name}” katmanı bulunamadı.")
    return h


def write_domain(path, d):
    """Değer listesini ekler; aynı adda varsa günceller."""
    if not d.name.strip():
        raise PaftaError("Değer listesine bir ad ver.")
    if not d.codes and (d.low is None or d.high is None or d.low > d.high):
        raise PaftaError("En az bir kod ya da geçerli bir aralık gir.")
    if not d.codes and d.type == STRING:
        raise PaftaError("Aralık yalnızca sayı alanlarında kullanılabilir.")
    known = domains(path)
    with _open(path, update=True) as (g, ds):
        name, desc = d.name.encode(), d.description.encode()
        if d.codes:
            rows = (_Coded * (len(d.codes) + 1))()
            for i, (code, text) in enumerate(d.codes.items()):
                rows[i] = _Coded(str(code).encode(), str(text).encode())
            h = g.OGR_CodedFldDomain_Create(name, desc, d.type, 0, rows)
        else:
            part = {INTEGER: "i", INTEGER64: "i64", REAL: "r"}[d.type]
            cast = float if d.type == REAL else int
            lo, hi = _Raw(), _Raw()
            setattr(lo, part, cast(d.low))
            setattr(hi, part, cast(d.high))
            h = g.OGR_RangeFldDomain_Create(name, desc, d.type, 0, C.byref(lo), True, C.byref(hi), True)
        if not h:
            raise PaftaError(f"Değer listesi oluşturulamadı.\n{_message(g)}")
        try:
            _call(g, g.GDALDatasetUpdateFieldDomain if d.name in known else g.GDALDatasetAddFieldDomain, ds, h)
        finally:
            g.OGR_FldDomain_Destroy(h)


def delete_domain(path, name):
    with _open(path, update=True) as (g, ds):
        _call(g, g.GDALDatasetDeleteFieldDomain, ds, name.encode())


def assign_domain(path, layer, column, name):
    """Alana değer listesi bağlar; `name` boşsa bağı kaldırır."""
    with _open(path, update=True) as (g, ds):
        lyr = _layer(g, ds, layer)
        defn = g.OGR_L_GetLayerDefn(lyr)
        i = g.OGR_FD_GetFieldIndex(defn, column.encode())
        if i < 0:
            raise PaftaError(f"“{column}” alanı bulunamadı.")
        kind = g.OGR_Fld_GetType(g.OGR_FD_GetFieldDefn(defn, i))
        if name:
            h = g.GDALDatasetGetFieldDomain(ds, name.encode())
            if not h:
                raise PaftaError(f"“{name}” değer listesi bulunamadı.")
            if g.OGR_FldDomain_GetFieldType(h) != kind:
                raise PaftaError(f"“{name}” listesinin türü “{column}” alanının türüyle aynı değil.")
        f = g.OGR_Fld_Create(column.encode(), kind)
        try:
            g.OGR_Fld_SetDomainName(f, (name or "").encode())
            if g.OGR_L_AlterFieldDefn(lyr, i, f, 0x40) != 0:
                raise PaftaError(f"Liste alana bağlanamadı.\n{_message(g)}")
        finally:
            g.OGR_Fld_Destroy(f)


def relationships(path):
    with _open(path) as (g, ds):
        out = []
        for n in _names(g, g.GDALDatasetGetRelationshipNames(ds, None)):
            h = g.GDALDatasetGetRelationship(ds, n.encode())
            left = _names(g, g.GDALRelationshipGetLeftTableFields(h))
            right = _names(g, g.GDALRelationshipGetRightTableFields(h))
            out.append(Relationship(n, _text(g.GDALRelationshipGetLeftTableName(h)),
                                    _text(g.GDALRelationshipGetRightTableName(h)),
                                    left[0] if left else "", right[0] if right else ""))
        return out


def add_relationship(path, r):
    """Bire çok ilişki ekler."""
    if Path(path).suffix.lower() != ".gdb":
        raise PaftaError("Bire çok ilişki şimdilik yalnızca .gdb içinde oluşturulabilir.")
    with _open(path, update=True) as (g, ds):
        for table, column in ((r.left, r.left_field), (r.right, r.right_field)):
            if g.OGR_FD_GetFieldIndex(g.OGR_L_GetLayerDefn(_layer(g, ds, table)), column.encode()) < 0:
                raise PaftaError(f"“{table}” içinde “{column}” alanı yok.")
        h = g.GDALRelationshipCreate(r.name.encode(), r.left.encode(), r.right.encode(), 1)  # GRC_ONE_TO_MANY
        lists = [g.CSLAddString(None, c.encode()) for c in (r.left_field, r.right_field)]
        try:
            g.GDALRelationshipSetLeftTableFields(h, lists[0])
            g.GDALRelationshipSetRightTableFields(h, lists[1])
            _call(g, g.GDALDatasetAddRelationship, ds, h)
        finally:
            for x in lists:
                g.CSLDestroy(x)
            g.GDALDestroyRelationship(h)


def delete_relationship(path, name):
    with _open(path, update=True) as (g, ds):
        _call(g, g.GDALDatasetDeleteRelationship, ds, name.encode())
