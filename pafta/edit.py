"""Geometri düzenleme, alan hesaplama, tablo birleştirme ve kaynağa güvenli kayıt."""
from __future__ import annotations

import ast
import operator
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely
from pyproj import Transformer
from shapely.ops import split as _split

from .core import PaftaError, Layer, add_measures, attribute_mask, to_float, export, open_vector, source_stamp
from .core import _model as core_model, _rules as core_rules


# --- geri alma --------------------------------------------------------------
class History:
    """Katman içeriğinin önceki hallerini tutar. Veri paylaşıldığı için kopyalar hafiftir."""

    def __init__(self, limit=100):
        self.limit, self.undo_list, self.redo_list = limit, [], []

    def push(self, layer):
        self.undo_list.append((layer, *layer.state()))
        del self.undo_list[:-self.limit]
        self.redo_list.clear()

    def _swap(self, src, dst):
        if not src:
            return None
        layer, *state = src.pop()
        dst.append((layer, *layer.state()))
        layer.restore(*state)
        return layer

    def undo(self):
        return self._swap(self.undo_list, self.redo_list)

    def redo(self):
        return self._swap(self.redo_list, self.undo_list)

    def drop(self, layer=None):
        for stack in (self.undo_list, self.redo_list):
            stack[:] = [s for s in stack if layer is not None and s[0] is not layer]


# --- köşeler ----------------------------------------------------------------
def coords(geom):
    return shapely.get_coordinates(geom, include_z=shapely.has_z(geom))


def chains(geom):
    """Koordinat sırasındaki zincirler: (başlangıç, adet, kapalı mı)."""
    out, pos = [], 0

    def walk(g):
        nonlocal pos
        if g.geom_type == "Polygon":
            for ring in (g.exterior, *g.interiors):
                n = len(ring.coords)
                out.append((pos, n, True))
                pos += n
        elif hasattr(g, "geoms"):
            for part in g.geoms:
                walk(part)
        else:
            n = shapely.get_num_coordinates(g)
            out.append((pos, n, False))
            pos += n
    walk(geom)
    return out


def _rebuild(geom, parts):
    """`parts`: chains() sırasında yeni koordinat dizileri."""
    it = iter(parts)

    def make(g):
        if g.geom_type == "Polygon":
            shell = next(it)
            return shapely.Polygon(shell, [next(it) for _ in g.interiors])
        if hasattr(g, "geoms"):
            return type(g)([make(p) for p in g.geoms])
        return type(g)(next(it))
    return make(geom)


def _locate(geom, i):
    for k, (start, n, closed) in enumerate(chains(geom)):
        if start <= i < start + n:
            return k, i - start, n, closed
    raise PaftaError("Köşe bulunamadı.")


def move_vertex(geom, i, x, y):
    xy = coords(geom).copy()
    _, j, n, closed = _locate(geom, i)
    xy[i, :2] = x, y
    if closed and j in (0, n - 1):
        xy[i + (n - 1 if j == 0 else -(n - 1)), :2] = x, y
    return _checked(shapely.set_coordinates(shapely.from_wkb(shapely.to_wkb(geom)), xy)
                    if xy.shape[1] == 2 else _rebuild(geom, [xy[s:s + n] for s, n, _ in chains(geom)]))


def insert_vertex(geom, x, y):
    """Noktayı en yakın kenara ekler."""
    xy, best = coords(geom), None
    for k, (start, n, _) in enumerate(chains(geom)):
        for j in range(n - 1):
            seg = shapely.LineString(xy[start + j:start + j + 2, :2])
            d = seg.distance(shapely.Point(x, y))
            if best is None or d < best[0]:
                best = (d, k, j)
    if best is None:
        raise PaftaError("Nokta nesnesine köşe eklenmez.")
    parts = [xy[s:s + n] for s, n, _ in chains(geom)]
    _, k, j = best
    new = np.r_[[x, y], parts[k][j:j + 2, 2:].mean(axis=0)] if xy.shape[1] == 3 else np.array([x, y])
    parts[k] = np.insert(parts[k], j + 1, new, axis=0)
    return _checked(_rebuild(geom, parts))


def delete_vertex(geom, i):
    k, j, n, closed = _locate(geom, i)
    if n <= (4 if closed else 2):
        raise PaftaError("Bu köşe silinirse nesne bozulur. Nesneyi silmek için seçip Sil'i kullan.")
    xy = coords(geom)
    parts = [xy[s:s + m] for s, m, _ in chains(geom)]
    if closed and j in (0, n - 1):
        ring = parts[k][1:-1]
        parts[k] = np.vstack((ring, ring[:1]))
    else:
        parts[k] = np.delete(parts[k], j, axis=0)
    return _checked(_rebuild(geom, parts))


def _checked(geom):
    if geom.is_empty or not np.isfinite(geom.bounds).all():
        raise PaftaError("Düzenleme geçersiz bir geometri oluşturdu.")
    return geom


# --- nesneler ---------------------------------------------------------------
def to_layer(points, map_crs, layer_crs):
    pts = np.asarray(points, float).reshape(-1, 2)
    if map_crs is None or layer_crs is None or map_crs == layer_crs:
        return pts
    out = np.column_stack(Transformer.from_crs(map_crs, layer_crs, always_xy=True).transform(pts[:, 0], pts[:, 1]))
    if not np.isfinite(out).all():
        raise PaftaError("Bu konum katmanın koordinat sistemine çevrilemiyor.")
    return out


def new_layer(name, geom_type, crs, fields=()):
    """`fields`: (ad, tür) çiftleri; tür: metin, tamsayı, ondalık, tarih."""
    dtypes = {"metin": "str", "tamsayı": "Int64", "ondalık": "float64", "tarih": "datetime64[ms]"}
    data = {}
    for field, kind in fields:
        if field.lower() in {f.lower() for f in data} | {"geometry", "fid", "objectid", ""}:
            raise PaftaError(f"Alan adı kullanılamaz ya da yineleniyor: {field}")
        data[field] = pd.Series([], dtype=dtypes[kind])
    gdf = gpd.GeoDataFrame(data, geometry=gpd.GeoSeries([], crs=crs))
    return Layer(name, gdf, geom_type=geom_type)


def make_geometry(kind, points):
    pts = [tuple(p) for p in points]
    pts = [p for i, p in enumerate(pts) if i == 0 or p != pts[i - 1]]
    if kind == "Point":
        return shapely.Point(pts[-1])
    if kind == "LineString":
        if len(pts) < 2:
            raise PaftaError("Çizgi için en az iki nokta gerekir.")
        return shapely.LineString(pts)
    if len(set(pts)) < 3:
        raise PaftaError("Alan için en az üç nokta gerekir.")
    geom = shapely.Polygon(pts)
    if not geom.is_valid:
        raise PaftaError("Çizilen alan kendini kesiyor. Yeniden çiz.")
    return geom


def add_features(layer, geoms, rows=None, values=None):
    """Yeni nesneleri ekler; `rows` verilirse öznitelikler o satırlardan kopyalanır, `values` alanlara yazılır."""
    old = layer.gdf
    name = old.geometry.name
    if rows is None:
        add = old.iloc[:0].copy()
        for c in layer.fields:  # boş değer tutabilen türler
            if old[c].dtype.kind in "iu" and isinstance(old[c].dtype, np.dtype):
                old = old.assign(**{c: old[c].astype("Int64")}) if isinstance(c, str) else old
            elif old[c].dtype == bool:
                old = old.assign(**{c: old[c].astype("boolean")}) if isinstance(c, str) else old
        add = old.iloc[:0].reindex(range(len(geoms)))
        add = add.astype({c: old[c].dtype for c in layer.fields})
    else:
        add = old.iloc[rows].reset_index(drop=True)
    for c, v in (values or {}).items():
        add[c] = pd.Series([v] * len(add), index=add.index, dtype=old[c].dtype)
    add = add.set_geometry(gpd.GeoSeries(list(geoms), index=add.index, crs=old.crs).rename(name))
    if not len(old):
        out = add
    else:
        out = gpd.GeoDataFrame(pd.concat([old, add], ignore_index=True), geometry=name, crs=old.crs)
    out = out[list(old.columns)]
    selected = np.r_[np.zeros(len(old), bool), np.ones(len(geoms), bool)]
    layer.edit(out, selected, np.r_[np.arange(len(old)), np.full(len(geoms), -1)])


def set_geometries(layer, rows, geoms):
    arr = layer.gdf.geometry.to_numpy(dtype=object).copy()
    for i, g in zip(rows, geoms):
        arr[i] = g
    layer.edit(layer.gdf.set_geometry(
        gpd.GeoSeries(arr, index=layer.gdf.index, crs=layer.gdf.crs).rename(layer.gdf.geometry.name)), layer.selected)


def delete_selected(layer):
    if not layer.selected.any():
        raise PaftaError("Önce silinecek nesneleri seç.")
    count = int(layer.selected.sum())
    layer.edit(layer.gdf[~layer.selected], source=np.flatnonzero(~layer.selected))
    return count


def move_selected(layer, start, end, map_crs):
    rows = [i for i in np.flatnonzero(layer.selected) if layer.gdf.geometry.iat[i] is not None]
    if not rows:
        raise PaftaError("Önce taşınacak nesneleri seç.")
    delta = np.subtract(end, start)
    geo = layer.gdf.geometry.iloc[rows]
    direct = map_crs is None or geo.crs is None or geo.crs == map_crs
    if not direct:
        geo = geo.to_crs(map_crs)
    moved = geo.translate(*delta)
    set_geometries(layer, rows, moved if direct else moved.to_crs(layer.gdf.crs))


def split_features(layer, line):
    """Seçili nesneleri, seçim yoksa çizginin geçtiği tüm nesneleri böler."""
    if not line.is_simple:
        raise PaftaError("Bölme çizgisi kendini kesiyor. Yeniden çiz.")
    geoms = layer.gdf.geometry.to_numpy(dtype=object)
    rows = np.flatnonzero(layer.selected) if layer.selected.any() else range(len(geoms))
    replace, extra, source = {}, [], []
    for i in rows:
        g = geoms[i]
        if g is None or shapely.get_dimensions(g) < 1 or not g.intersects(line):
            continue
        pieces, rest = [], []
        for part in shapely.get_parts(g):
            cut = list(_split(part, line).geoms) if part.is_valid else [part]
            (pieces if len(cut) > 1 else rest).extend(cut)
        if pieces:
            replace[i] = shapely.union_all([pieces[0], *rest]) if rest else pieces[0]
            extra += pieces[1:]
            source += [i] * (len(pieces) - 1)
    if not replace:
        raise PaftaError("Çizgi hiçbir nesneyi boydan boya kesmiyor.")
    old = layer.gdf
    arr = geoms.copy()
    for i, g in replace.items():
        arr[i] = g
    name = old.geometry.name
    base = old.set_geometry(gpd.GeoSeries(arr, index=old.index, crs=old.crs).rename(name))
    add = old.iloc[source].set_geometry(gpd.GeoSeries(extra, index=old.index[source], crs=old.crs).rename(name))
    out = gpd.GeoDataFrame(pd.concat([base, add], ignore_index=True), geometry=name, crs=old.crs)
    selected = np.zeros(len(out), bool)
    selected[list(replace)] = True
    selected[len(old):] = True
    layer.edit(out, selected, np.r_[np.arange(len(old)), np.full(len(extra), -1)])
    return len(replace), len(extra) + len(replace)


def merge_selected(layer):
    rows = [i for i in np.flatnonzero(layer.selected) if layer.gdf.geometry.iat[i] is not None]
    if len(rows) < 2:
        raise PaftaError("Birleştirmek için en az iki nesne seç.")
    geoms = layer.gdf.geometry.iloc[rows].make_valid()
    if len(set(shapely.get_dimensions(geoms.to_numpy()))) > 1:
        raise PaftaError("Farklı türde nesneler birleştirilemez.")
    arr = layer.gdf.geometry.to_numpy(dtype=object).copy()
    arr[rows[0]] = geoms.union_all()
    out = layer.gdf.set_geometry(gpd.GeoSeries(arr, index=layer.gdf.index, crs=layer.gdf.crs)
                                 .rename(layer.gdf.geometry.name))
    keep = np.ones(len(out), bool)
    keep[rows[1:]] = False
    selected = np.zeros(len(out), bool)
    selected[rows[0]] = True
    layer.edit(out[keep], selected[keep], np.flatnonzero(keep))
    return len(rows)


def snap(layers, crs, x, y, tol, skip=None):
    """Tolerans içindeki en yakın köşe, yoksa en yakın kenar noktası; bulunamazsa None."""
    pt, box = shapely.Point(x, y), shapely.box(x - tol, y - tol, x + tol, y + tol)
    vertex, edge = (tol, None), (tol, None)
    for layer in layers:
        if not layer.visible or layer.kind != "vector":
            continue
        arr, tree, _ = layer.geoms(crs)
        for i in tree.query(box, predicate="intersects")[:200]:
            if skip == (layer, i):
                continue
            g = arr[i]
            xy = shapely.get_coordinates(g)
            d = np.hypot(xy[:, 0] - x, xy[:, 1] - y)
            j = int(d.argmin())
            if d[j] <= vertex[0]:
                vertex = (d[j], tuple(xy[j]))
            if vertex[1] is None and shapely.get_dimensions(g) > 0:
                line = shapely.boundary(g) if shapely.get_dimensions(g) == 2 else g
                near = shapely.get_coordinates(shapely.shortest_line(line, pt))
                if len(near) and (dist := float(np.hypot(near[0, 0] - x, near[0, 1] - y))) <= edge[0]:
                    edge = (dist, tuple(near[0]))
    return vertex[1] or edge[1]


# --- alanlar ----------------------------------------------------------------
FIELD_TYPES = ["metin", "tamsayı", "ondalık", "tarih"]


def _name_ok(layer, name):
    name = name.strip()
    if not name or name.lower() in {str(c).lower() for c in layer.gdf.columns} | {"fid", "objectid"}:
        raise PaftaError(f"Alan adı boş, ayrılmış ya da zaten var: {name or '(boş)'}")
    return name


def add_field(layer, name, kind):
    name = _name_ok(layer, name)
    n = len(layer.gdf)
    values = {"metin": pd.Series([None] * n, dtype="str"), "tamsayı": pd.Series([None] * n, dtype="Int64"),
              "ondalık": pd.Series([np.nan] * n), "tarih": pd.Series([pd.NaT] * n, dtype="datetime64[ms]")}[kind]
    out = layer.gdf.copy(deep=False)
    out.insert(len(layer.fields), name, values)
    layer.edit(out, layer.selected)


def delete_field(layer, name):
    layer.edit(layer.gdf.drop(columns=[name]), layer.selected)
    if layer.label_field == name:
        layer.label_field = None
    if layer.cat_field == name:
        layer.categorize(None)
    if layer.symbol and (f"[{name}]" in str(layer.symbol.get("rules")) or name == layer.symbol.get("field")
                         or name in [f[0] if isinstance(f, (list, tuple)) else f for f in layer.symbol.get("fields", [])]):
        layer.symbol = None
    if f"[{name}]" in layer.filter:
        layer.filter = ""
    if layer.grad and layer.grad["field"] == name:
        layer.grad = None


_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv, ast.Pow: operator.pow}
_CMP = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
        ast.Gt: operator.gt, ast.GtE: operator.ge}
HELP = ("Alan adlarını köşeli ayraçla yaz: [nüfus] / [alan_m2] * 10000\n"
        "İşlevler: alan(), uzunluk(), x(), y(), yuvarla(a, 2), büyük(a), küçük(a), metin(a), sayı(a), "
        "eğer(koşul, a, b), boşsa(a, b)")


def evaluate(gdf, text):
    """Güvenli ifade değerlendirici: yalnızca aritmetik, karşılaştırma ve listelenen işlevler."""
    names, src, rest = {}, "", text
    while "[" in rest:
        head, _, tail = rest.partition("[")
        field, close, rest = tail.partition("]")
        if not close or field not in gdf.columns or field == gdf.geometry.name:
            raise PaftaError(f"Alan bulunamadı: {field}")
        key = f"_f{len(names)}"
        names[key] = field
        src += head + key
    src += rest

    def upper(v):
        return str(v).replace("i", "İ").replace("ı", "I").upper()

    def lower(v):
        return str(v).replace("I", "ı").replace("İ", "i").lower()

    def series(v):
        return v if isinstance(v, pd.Series) else pd.Series([v] * len(gdf), index=gdf.index)

    def as_text(v):
        s = series(v)
        return s.map(lambda x: x if isinstance(x, str) else f"{x:g}" if isinstance(x, float) else str(x),
                     na_action="ignore").astype("str")

    def number(v):
        def one(x):
            try:
                return to_float(x) if isinstance(x, str) else float(x)
            except (ValueError, TypeError):
                return np.nan
        return series(v).map(one, na_action="ignore").astype("float64")

    def when(c, a, b):
        return series(a).where(series(c).fillna(False).astype(bool), series(b))

    def measure(col):
        m = add_measures(gdf)
        if col not in m:
            raise PaftaError("Bu ölçü katmanın geometri türünde yok.")
        return m[col]

    def centre(axis):
        p = gdf.geometry.representative_point()
        return p.x if axis == "x" else p.y

    funcs = {"alan": lambda: measure("alan_m2"), "uzunluk": lambda: measure("uzunluk_m"),
             "x": lambda: centre("x"), "y": lambda: centre("y"),
             "yuvarla": lambda a, n=0: number(a).round(int(n)),
             "büyük": lambda a: series(a).map(upper, na_action="ignore"),
             "küçük": lambda a: series(a).map(lower, na_action="ignore"),
             "uyar": lambda a, op, text="": pd.Series(attribute_mask(pd.DataFrame({"a": series(a)}), "a", op, text), index=gdf.index),
             "metin": as_text, "sayı": number, "eğer": when,
             "boşsa": lambda a, b: series(a).where(series(a).notna(), series(b))}

    def run(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, str)):
            return float(node.value) if isinstance(node.value, int) and abs(node.value) > 2**53 else node.value
        if isinstance(node, ast.Name) and node.id in names:
            return gdf[names[node.id]]
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
            a, b = run(node.left), run(node.right)
            is_text = [isinstance(v, str) or (isinstance(v, pd.Series) and not pd.api.types.is_numeric_dtype(v.dtype)
                                              and not pd.api.types.is_datetime64_any_dtype(v.dtype)) for v in (a, b)]
            if any(is_text):
                if not isinstance(node.op, ast.Add):
                    raise PaftaError("Metinle yalnızca + (yan yana ekleme) kullanılabilir. Sayıya çevirmek için sayı() kullan.")
                return as_text(a) + as_text(b)
            if isinstance(node.op, ast.Pow) and not isinstance(a, pd.Series):
                a = float(a)
            return _BIN[type(node.op)](a, b)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.Not)):
            v = run(node.operand)
            return -v if isinstance(node.op, ast.USub) else ~series(v).fillna(False).astype(bool)
        if isinstance(node, ast.BoolOp):
            vals = [series(run(v)).fillna(False).astype(bool) for v in node.values]
            out = vals[0]
            for v in vals[1:]:
                out = out & v if isinstance(node.op, ast.And) else out | v
            return out
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _CMP:
            return _CMP[type(node.ops[0])](run(node.left), run(node.comparators[0]))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in funcs and not node.keywords:
            return funcs[node.func.id](*[run(a) for a in node.args])
        raise PaftaError("İfadede desteklenmeyen bir bölüm var.\n" + HELP)

    try:
        return series(run(ast.parse(src.strip(), mode="eval").body))
    except PaftaError:
        raise
    except SyntaxError as exc:
        raise PaftaError("İfade anlaşılamadı.\n" + HELP) from exc
    except Exception as exc:
        raise PaftaError(f"İfade hesaplanamadı: {exc}") from exc


def condition(gdf, text):
    """Koşul ifadesi: satır başına doğru ya da yanlış."""
    got = evaluate(gdf, text)
    if len(got) and not pd.api.types.is_bool_dtype(got.dtype):
        raise PaftaError("Koşul doğru ya da yanlış sonuç vermeli. Örnek: [nüfus] > 1000 and [il] == \"Ankara\"")
    return got.fillna(False).to_numpy(bool)


def condition_text(field, op, text):
    """Formda seçilen koşulun ifadesi."""
    if "]" in str(field):
        raise PaftaError("Adında ] olan alan süzgeçte kullanılamaz.")
    return f"uyar([{field}], {op!r}, {str(text)!r})"


def calculate(layer, field, text):
    """Seçim varsa yalnızca seçili satırları doldurur."""
    sel = layer.selected if layer.selected.any() else np.ones(len(layer.gdf), bool)
    if layer.passed() is not None:
        sel = sel & layer.passed()
    part = layer.gdf[sel]
    values = evaluate(part, text)
    col = layer.gdf[field]
    try:
        if pd.api.types.is_bool_dtype(col.dtype):
            values = values.astype("boolean")
            col = col.astype("boolean")
        elif pd.api.types.is_integer_dtype(col.dtype):
            num = pd.to_numeric(values).astype("float64").replace([np.inf, -np.inf], np.nan)
            if ((num % 1).fillna(0) != 0).any():
                raise PaftaError(f"{field} tamsayı alanı, sonuç ondalıklı. yuvarla(...) kullan ya da ondalık alan seç.")
            values, col = num.astype("Int64"), col.astype("Int64")
        elif pd.api.types.is_float_dtype(col.dtype):
            values = pd.to_numeric(values).astype("float64").replace([np.inf, -np.inf], np.nan)
        elif pd.api.types.is_datetime64_any_dtype(col.dtype):
            values = pd.to_datetime(values).astype(col.dtype)
        else:
            values = values.map(lambda v: v if isinstance(v, str) else f"{v:g}" if isinstance(v, float) else str(v),
                                na_action="ignore").astype("str")
            col = col.astype("str")
    except PaftaError:
        raise
    except (ValueError, TypeError) as exc:
        raise PaftaError(f"Sonuç {field} alanının türüne uymuyor.") from exc
    col = col.copy()
    col[sel] = values
    out = layer.gdf.copy(deep=False)
    out[field] = col
    layer.edit(out, layer.selected)
    return int(sel.sum())


def join_table(layer, other, key, other_key):
    """Ortak alana göre öznitelik ekler. Diğer tabloda yinelenen anahtarların ilki kullanılır."""
    def norm(s):
        def one(v):
            if isinstance(v, (float, np.floating)) and float(v).is_integer():
                v = int(v)
            return str(v).strip()
        return s.map(one, na_action="ignore").astype("str")
    right = other.gdf[[f for f in other.fields if f != other_key]].copy()
    right["_k"] = norm(other.gdf[other_key])
    right = right[right["_k"].notna()]
    dup = int(right["_k"].duplicated().sum())
    right = right.drop_duplicates("_k").set_index("_k")
    used = {str(c).lower() for c in layer.gdf.columns}
    rename = {}
    for c in right.columns:
        new, n = str(c), 2
        while new.lower() in used:
            new, n = f"{c}_{n}", n + 1
        used.add(new.lower())
        rename[c] = new
    right = right.rename(columns=rename)
    keys = norm(layer.gdf[key])
    hit = keys.isin(right.index)
    if not hit.any():
        raise PaftaError("Eşleşen kayıt yok. Anahtar alanları kontrol et.")
    for c in right.columns:  # eşleşmeyen satırlar boş kalabilsin
        if right[c].dtype.kind in "iu" and isinstance(right[c].dtype, np.dtype):
            right[c] = right[c].astype("Int64")
        elif right[c].dtype == bool:
            right[c] = right[c].astype("boolean")
    add = right.reindex(keys)
    add.index = layer.gdf.index
    out = layer.gdf.copy(deep=False)
    for c in add.columns:
        out.insert(len(out.columns) - 1, c, add[c])
    layer.edit(out, layer.selected)
    return int(hit.sum()), dup


# --- kaynağa kayıt ----------------------------------------------------------
SAVEABLE = {".shp", ".geojson", ".json", ".gpkg", ".gdb"}


def check_saveable(layer):
    """Yazınca bilgi kaybedecek katmanlarda açıklamalı hata verir."""
    advice = "\nVerini korumak için bunun yerine Dışa aktar'ı kullan."
    if not layer.path or layer.raster:
        raise PaftaError("Bu katmanın kaynak dosyası yok." + advice)
    path = Path(layer.path)
    ext = path.suffix.lower()
    if ext not in SAVEABLE:
        raise PaftaError(f"{ext} biçiminde kaynağa kayıt desteklenmiyor." + advice)
    if not path.exists():
        raise PaftaError(f"Kaynak dosya yerinde yok: {path}" + advice)
    if core_model(path):
        raise PaftaError(f"{path.name} bir 3B kent ya da yapı modeli; üzerine yazılırsa yüzey ve nesne yapısı kaybolur." + advice)
    if layer.stamp is None or source_stamp(path) != layer.stamp:
        raise PaftaError(f"{path.name} açıldıktan sonra başka bir program tarafından değiştirilmiş." + advice)
    info = pyogrio.read_info(path, layer=layer.sublayer) if layer.sublayer else pyogrio.read_info(path)
    if ext == ".shp":
        with open(path, "rb") as fh:
            if fh.read(36)[32:] == b"\x1f\0\0\0":
                raise PaftaError("Katman 3B yüzeylerden (multipatch) oluşuyor; Shapefile kaynağına geri yazılamıyor." + advice)
    if ext in (".gdb", ".gpkg"):
        from . import rowsave
        rowsave.plan(layer, info)
        return info
    gtype = str(info["geometry_type"] or "")
    if any(w in gtype for w in (" M", " ZM", "Curve", "Surface", "Compound", "Circular", "TIN")) or gtype.startswith("Measured"):
        raise PaftaError(f"Katmanda eğri ya da M değeri var ({gtype}); kayıtta kaybolur." + advice)
    if any(t.endswith("List") or t == "OFTBinary" for t in info["ogr_types"]):
        raise PaftaError("Katmanda bu sürümün yazamadığı türde alan var." + advice)
    return info


def save_to_source(layer, siblings=()):
    """`siblings`: projedeki katmanlar; aynı dosyadan açılanlar kayıttan sonra eskimiş sayılmaz.

    Önce geçici kopyaya yazar ve doğrular, eskisini yedekler, sonra yer değiştirir. Yedek yolunu döndürür."""
    info = check_saveable(layer)
    path = Path(layer.path)
    ext = path.suffix.lower()
    data = layer.gdf.copy(deep=False)
    kinds = dict(zip(info["fields"], info["dtypes"]))
    for c in layer.fields:  # kaynaktaki tamsayı genişliğini koru
        want = str(kinds.get(c, ""))
        if want.startswith("int") and pd.api.types.is_integer_dtype(data[c].dtype):
            lim = np.iinfo(want)
            vals = data[c].dropna()
            if len(vals) == 0 or (vals.min() >= lim.min and vals.max() <= lim.max):
                data[c] = data[c].astype(want.replace("int", "Int"))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = path.with_name(f"{path.stem}_yedek_{stamp}{ext if ext != '.shp' else ''}")
    base, n = backup, 2
    while backup.exists():  # önceki yedeğin üzerine yazma
        backup, n = base.with_name(f"{base.stem}_{n}{base.suffix}"), n + 1
    work = Path(tempfile.mkdtemp(prefix=".pafta_", dir=path.parent))
    moved = []
    try:
        new = work / path.name
        if ext == ".gdb":
            shutil.copytree(path, new)
        elif ext == ".gpkg":
            shutil.copy2(path, new)
        name = layer.sublayer or info["layer_name"]
        if ext in (".gdb", ".gpkg"):  # yalnızca değişen kayıtlar yazılır; alt tür, ilişki, GlobalID korunur
            from . import rowsave
            todo = rowsave.plan(layer, info)
            rowsave.apply(new, name, todo)
            back = open_vector(new, name)
            left = rowsave.difference(back, layer, verify=True, skip=[*todo.locked, todo.global_id])
            if left:
                raise PaftaError(f"Yazılan dosya doğrulanamadı ({left}). Kaynak dosya değiştirilmedi.")
        else:
            export(data, new, name, geom_type=layer.geom_type, replace=True,
                   multi=str(info["geometry_type"]).startswith("Multi"))
            back = open_vector(new)
        same = (len(back.gdf) == len(data)
                and int(back.gdf.geometry.notna().sum()) == int((data.geometry.notna() & ~data.geometry.is_empty).sum())
                and {str(f).lower() for f in back.fields} == {str(f).lower() for f in layer.fields})
        if not same:
            raise PaftaError("Yazılan dosya doğrulanamadı (kayıt ya da alan sayısı farklı). Kaynak dosya değiştirilmedi.")
        if source_stamp(path) != layer.stamp:
            raise PaftaError("Kaynak dosya bu sırada değişti. Kayıt durduruldu.")
        if ext == ".shp":
            backup.mkdir()
            old = [p for p in path.parent.iterdir() if p.is_file() and p.name.lower().startswith(path.stem.lower() + ".")
                   and p.name[len(path.stem):].lower() in _SHP_PARTS]
            pairs = [(p, backup / p.name) for p in old]
            fresh = [(p, path.parent / p.name) for p in work.iterdir()]
        else:
            pairs, fresh = [(path, backup)], [(new, path)]
        for src, dst in pairs + fresh:
            os.rename(src, dst)
            moved.append((src, dst))
    except Exception as exc:
        for src, dst in reversed(moved):
            os.rename(dst, src)
        if ext == ".shp" and backup.is_dir() and not any(backup.iterdir()):
            backup.rmdir()
        if isinstance(exc, PaftaError):
            raise
        raise PaftaError(f"Kaydedilemedi, kaynak dosya olduğu gibi duruyor.\n{exc}") from exc
    finally:
        shutil.rmtree(work, ignore_errors=True)
    for other in siblings:
        if other is not layer and other.path and Path(other.path) == path \
                and other.sublayer != layer.sublayer and other.stamp == layer.stamp:
            other.stamp = source_stamp(path)
    selected = layer.selected
    layer.fids = back.fids
    layer.set_data(back.gdf)  # veritabanının yeniden hesapladığı değerleri al
    layer.selected = selected
    layer.stamp, layer.dirty = source_stamp(path), False
    return backup


def change_database(path, layers, change):
    """Veritabanı kuralını kopyada değiştirir, eskisini yedekler, sonra yer değiştirir.

    Açık katmanların kaynağı bu sırada değişmiş görünmesin diye izleri yenilenir. Yedek yolunu döndürür."""
    path = Path(path)
    mine = [l for l in layers if l.path and Path(l.path) == path and l.stamp is not None]
    if any(path.glob("*.lock")) if path.is_dir() else any(Path(f"{path}{s}").exists() for s in ("-wal", "-journal")):
        raise PaftaError(f"{path.name} başka bir programda açık. Onu kapatıp yeniden dene.")
    before = source_stamp(path)
    if any(l.stamp != before for l in mine):
        raise PaftaError(f"{path.name} açıldıktan sonra başka bir program tarafından değiştirilmiş. Katmanı yeniden ekle.")
    base = path.with_name(f"{path.stem}_yedek_{datetime.now():%Y%m%d_%H%M%S}{path.suffix}")
    backup, n = base, 2
    while backup.exists():
        backup, n = base.with_name(f"{base.stem}_{n}{base.suffix}"), n + 1
    work = Path(tempfile.mkdtemp(prefix=".pafta_", dir=path.parent))
    try:
        new = work / path.name
        (shutil.copytree if path.is_dir() else shutil.copy2)(path, new)
        change(new)
        if source_stamp(path) != before:
            raise PaftaError("Kaynak dosya bu sırada değişti. İşlem durduruldu.")
        os.rename(path, backup)
        try:
            os.rename(new, path)
        except OSError:
            os.rename(backup, path)
            raise
    except OSError as exc:
        raise PaftaError(f"Veritabanı değiştirilemedi, dosya olduğu gibi duruyor.\n{exc}") from exc
    finally:
        shutil.rmtree(work, ignore_errors=True)
    for l in mine:
        l.stamp, l.rules = source_stamp(path), core_rules(l)
    return backup


_SHP_PARTS = {".shp", ".shx", ".dbf", ".prj", ".cpg", ".sbn", ".sbx", ".qix", ".shp.xml", ".fbn", ".fbx", ".ain", ".aih"}
