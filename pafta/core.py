"""Veri katmanları, analiz araçları ve proje dosyası. Arayüzden bağımsızdır."""
from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import rasterio
import shapely
from pyproj import CRS, Geod
from rasterio.enums import Resampling

PALETTE = ["#2a78b5", "#e07b39", "#3f9b62", "#b5485d", "#7a62b3", "#b59a2a",
           "#2f9c9c", "#8c5a3c", "#d060a0", "#5b6b7a", "#7fae2e", "#4650a8"]
RASTER_EXT = {".tif", ".tiff", ".img", ".jp2", ".vrt", ".asc", ".dem", ".hgt", ".png", ".jpg", ".jpeg"}
VECTOR_EXT = {".shp", ".gpkg", ".geojson", ".json", ".kml", ".dxf", ".gml", ".fgb", ".csv", ".gdb"}
EXPORT_DRIVERS = {".gpkg": "GPKG", ".shp": "ESRI Shapefile", ".geojson": "GeoJSON", ".json": "GeoJSON",
                  ".gdb": "OpenFileGDB", ".csv": "CSV"}
MAX_CATEGORIES = 30
OTHER_COLOR = "#a0a0a0"


class PaftaError(Exception):
    """Kullanıcıya olduğu gibi gösterilebilen hata."""


def parse_crs(text) -> CRS:
    try:
        text = str(text).strip()
        return CRS.from_epsg(int(text)) if text.isdigit() else CRS.from_user_input(text)
    except Exception as exc:
        raise PaftaError(f"Koordinat sistemi anlaşılamadı: {text}. Örnek: 4326 veya 5254") from exc


def crs_label(crs) -> str:
    if crs is None:
        return "Tanımsız"
    code = crs.to_epsg()
    return f"{crs.name} (EPSG:{code})" if code else crs.name


class Layer:
    _next = 0
    STYLE = ("name", "color", "width", "size", "opacity", "visible", "label_field", "cat_field", "cats")

    def __init__(self, name, gdf=None, path=None, sublayer=None, raster=None, geom_type=None):
        self.name = name
        self.path = str(path) if path else None
        self.sublayer = sublayer
        self.raster = raster
        self.color = PALETTE[Layer._next % len(PALETTE)]
        Layer._next += 1
        self.width, self.size, self.opacity, self.visible = 1.0, 7.0, 1.0, True
        self.label_field = self.cat_field = None
        self.cats: list = []
        self.dirty = path is None
        self.stretch = None
        self.history = None
        self.stamp = None  # kaynağın açıldığı andaki hali
        self.geom_type = geom_type  # boş katmanda da türü bilmek için: Point, LineString, Polygon
        self.set_data(gdf)

    # --- veri -----------------------------------------------------------
    def set_data(self, gdf):
        self.gdf = None if gdf is None else gdf.reset_index(drop=True)
        self.selected = np.zeros(0 if gdf is None else len(gdf), dtype=bool)
        self._cache = {}

    def state(self):
        return self.gdf, self.selected.copy(), self.dirty

    def restore(self, gdf, selected, dirty):
        self.gdf, self.selected, self._cache = gdf, selected.copy(), {}
        self.dirty = True

    def edit(self, gdf, selected=None):
        """Geri alınabilir değişiklik."""
        if self.history is not None:
            self.history.push(self)
        self.gdf = gdf.reset_index(drop=True)
        self.selected = np.zeros(len(gdf), bool) if selected is None else np.asarray(selected, bool).copy()
        self._cache = {}
        self.dirty = True

    @property
    def kind(self):
        if self.raster:
            return "raster"
        return "vector" if self.geom_type or self.gdf.geometry.notna().any() else "table"

    @property
    def crs(self):
        if self.raster:
            with rasterio.open(self.raster) as src:
                return CRS.from_user_input(src.crs) if src.crs else None
        return self.gdf.crs

    @property
    def fields(self):
        return [] if self.gdf is None else [c for c in self.gdf.columns if c != self.gdf.geometry.name]

    def geometry_name(self):
        if self.kind != "vector":
            return {"raster": "Raster", "table": "Tablo"}[self.kind]
        kinds = {t.replace("Multi", "") for t in self.gdf.geom_type.dropna().unique()}
        names = {"Point": "Nokta", "LineString": "Çizgi", "Polygon": "Alan"}
        if not kinds and self.geom_type:
            kinds = {self.geom_type}
        return names.get(next(iter(kinds)), "Karışık") if len(kinds) == 1 else "Karışık"

    def geoms(self, crs):
        """Harita koordinat sistemindeki geometriler ve uzamsal dizin."""
        key = crs.to_wkt() if crs else None
        if key not in self._cache:
            geo = self.gdf.geometry
            if crs and geo.crs and geo.crs != crs:
                geo = geo.to_crs(crs)
            arr = shapely.force_2d(geo.to_numpy(dtype=object).copy())
            bounds = shapely.bounds(arr)
            bad = ~np.isfinite(bounds).all(axis=1)
            arr[bad] = None
            bounds[bad] = np.nan
            self._cache = {key: (arr, shapely.STRtree(arr), bounds)}
        return self._cache[key]

    def extent(self, crs):
        if self.kind == "table":
            return None
        if self.raster:
            with rasterio.open(self.raster) as src:
                box = src.bounds
                if crs and src.crs and CRS.from_user_input(src.crs) != crs:
                    return rasterio.warp.transform_bounds(src.crs, crs, *box)
                return tuple(box)
        b = self.geoms(crs)[2]
        if np.isnan(b).all():
            return None
        return (np.nanmin(b[:, 0]), np.nanmin(b[:, 1]), np.nanmax(b[:, 2]), np.nanmax(b[:, 3]))

    # --- görünüm --------------------------------------------------------
    def categorize(self, field):
        self.cat_field, self.cats = field, []
        if field:
            values = self.gdf[field].dropna().astype(str).value_counts().index[:MAX_CATEGORIES]
            self.cats = [[v, PALETTE[i % len(PALETTE)]] for i, v in enumerate(sorted(values))]

    def feature_colors(self):
        if not self.cat_field or self.cat_field not in self.gdf:
            return None
        values = self.gdf[self.cat_field]
        return values.astype(str).where(values.notna()).map(dict(self.cats)).fillna(OTHER_COLOR).to_numpy()

    def raster_stretch(self):
        """%2-98 aralığına göre gösterim sınırları (bir kez hesaplanır)."""
        if self.stretch is None:
            with rasterio.open(self.raster) as src:
                bands = [1, 2, 3] if src.count >= 3 else [1]
                shape = (len(bands), min(512, src.height), min(512, src.width))
                data = src.read(bands, out_shape=shape, masked=True, resampling=Resampling.nearest)
                out = []
                for band in data:
                    vals = band.compressed()
                    vals = vals[np.isfinite(vals)]
                    if src.dtypes[0] == "uint8":
                        out.append((0.0, 255.0))
                    elif len(vals):
                        lo, hi = np.percentile(vals, [2, 98])
                        out.append((float(lo), float(hi if hi > lo else lo + 1)))
                    else:
                        out.append((0.0, 1.0))
                self.stretch = (bands, out)
        return self.stretch

    # --- öznitelik ------------------------------------------------------
    def set_value(self, row, field, text):
        """Metni alanın türüne çevirip yazar."""
        col = self.gdf[field]
        text = text.strip()
        try:
            if text == "":
                value = None
            elif pd.api.types.is_bool_dtype(col.dtype):
                value = {"evet": True, "true": True, "1": True, "hayır": False, "false": False, "0": False}[text.lower()]
            elif pd.api.types.is_integer_dtype(col.dtype):
                value = int(text)
            elif pd.api.types.is_float_dtype(col.dtype):
                value = to_float(text)
            elif pd.api.types.is_datetime64_any_dtype(col.dtype):
                value = pd.Timestamp(text)
            else:
                value = text
            new = self.gdf.copy(deep=False)
            if value is None and isinstance(col.dtype, np.dtype) and col.dtype.kind in "iub":
                new[field] = col.astype("boolean" if col.dtype.kind == "b" else "Int64")
            new.loc[row, field] = value
        except (ValueError, KeyError, TypeError) as exc:
            raise PaftaError(f"“{text}” değeri {field} alanının türüne uymuyor.") from exc
        cache = self._cache
        self.edit(new, self.selected)
        self._cache = cache  # geometri değişmedi

    def subset(self):
        """Seçim varsa yalnızca seçili nesneler, yoksa tümü."""
        return self.gdf[self.selected] if self.selected.any() else self.gdf


def to_float(text):
    text = text.strip()
    if "," in text:
        text = text.replace(".", "").replace(",", ".")
    return float(text)


# --- açma ve kaydetme ----------------------------------------------------
def list_sublayers(path):
    try:
        return [(str(n), t) for n, t in pyogrio.list_layers(path)]
    except Exception as exc:
        raise PaftaError(f"Dosya açılamadı: {Path(path).name}\n{exc}") from exc


def _shp_encoding(path):
    """Kod sayfası bildirmeyen eski Shapefile'larda Türkçe Windows kodlaması kullan."""
    path = Path(path)
    if path.suffix.lower() != ".shp" or any(path.with_suffix(e).exists() for e in (".cpg", ".CPG")):
        return None
    for ext in (".dbf", ".DBF"):
        dbf = path.with_suffix(ext)
        if dbf.exists():
            with open(dbf, "rb") as fh:
                head = fh.read(30)
            return "cp1254" if len(head) == 30 and head[29] in (0, 0x57) else None
    return None


def open_vector(path, sublayer=None) -> Layer:
    path = str(path)
    try:
        opts = {}
        if sublayer is not None:
            opts["layer"] = sublayer
        enc = _shp_encoding(path)
        if enc:
            opts["encoding"] = enc
        stamp = source_stamp(path)
        data = pyogrio.read_dataframe(path, **opts)
        info = pyogrio.read_info(path, **opts)
        for field, kind in zip(info["fields"], info["dtypes"]):
            # boş değer içeren tamsayılar ondalığa dönüşmesin
            if field in data and data[field].dtype.kind == "f" and str(kind).startswith(("int", "bool")):
                data[field] = data[field].astype("boolean" if str(kind) == "bool" else "Int64")
    except Exception as exc:
        raise PaftaError(f"Veri okunamadı: {Path(path).name}\n{exc}") from exc
    if not isinstance(data, gpd.GeoDataFrame):
        data = _points_from_table(data)
    name = sublayer if sublayer and Path(path).suffix.lower() in (".gdb", ".gpkg", ".kml", ".dxf") else Path(path).stem
    base = str(info["geometry_type"] or "").replace("Multi", "").replace("2.5D ", "").split(" ")[0]
    layer = Layer(name, data, path=path, sublayer=sublayer,
                  geom_type=base if base in ("Point", "LineString", "Polygon") else None)
    layer.stamp = stamp
    return layer


def source_stamp(path):
    """Kaynağın değişip değişmediğini anlamak için son yazma zamanı ve boyut."""
    path = Path(path)
    if path.is_dir():
        files = [f for f in path.iterdir() if f.suffix.lower() != ".lock"]
    elif path.suffix.lower() == ".shp":
        files = [f for e in (".shp", ".dbf", ".DBF") if (f := path.with_suffix(e)).exists()]
    else:
        files = [path]
    stats = sorted({(f.name.lower(), f.stat().st_mtime_ns, f.stat().st_size) for f in files})
    return tuple(stats)


def _points_from_table(df):
    lower = {str(c).lower(): c for c in df.columns}
    for x, y, crs in (("lon", "lat", 4326), ("longitude", "latitude", 4326), ("boylam", "enlem", 4326),
                      ("x", "y", None)):
        if x in lower and y in lower:
            xs = pd.to_numeric(df[lower[x]], errors="coerce")
            ys = pd.to_numeric(df[lower[y]], errors="coerce")
            if (xs.notna() & ys.notna()).any():
                geo = gpd.GeoSeries(gpd.points_from_xy(xs, ys), index=df.index, crs=crs)
                geo[xs.isna() | ys.isna()] = None
                return gpd.GeoDataFrame(df, geometry=geo)
    return gpd.GeoDataFrame(df, geometry=gpd.GeoSeries([None] * len(df), index=df.index))


def open_raster(path) -> Layer:
    try:
        with rasterio.open(path):
            pass
    except Exception as exc:
        raise PaftaError(f"Raster okunamadı: {Path(path).name}\n{exc}") from exc
    return Layer(Path(path).stem, path=path, raster=str(path))


def _writable(gdf, ext):
    out = gdf.copy()
    geo = out.geometry.name
    reserved = {".gpkg": ("fid", "ogc_fid"), ".gdb": ("fid", "objectid", "shape")}.get(ext, ())
    rename = {c: f"{c}_1" for c in out.columns if c != geo and str(c).lower() in reserved}
    return out.rename(columns=rename)


def export(gdf, path, layer_name=None, geom_type=None, replace=False, multi=False):
    """Yeni dosyaya yazar. `replace` verilmedikçe var olan bir katmanın üzerine yazmaz."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in EXPORT_DRIVERS:
        raise PaftaError(f"Desteklenmeyen çıktı türü: {ext or path.name}")
    if not replace:
        layer_name = re.sub(r"\W+", "_", layer_name or path.stem).strip("_") or "katman"
    if path.exists() and not replace:
        if ext not in (".gdb", ".gpkg"):
            raise PaftaError(f"{path.name} zaten var. Başka bir ad seç.")
        if layer_name.lower() in {n.lower() for n, _ in list_sublayers(path)}:
            raise PaftaError(f"{path.name} içinde “{layer_name}” katmanı zaten var. Başka bir ad seç.")
    data = _writable(gdf, ext)
    opts = {"driver": EXPORT_DRIVERS[ext]}
    if ext == ".gdb":  # 64 bit tamsayı eski ArcGIS sürümlerinde yok; sığıyorsa 32 bit yaz
        for c in data.columns:
            if str(data[c].dtype).lower() == "int64" and not (data[c].dropna().abs() >= 2**31).any():
                data[c] = data[c].astype("int32" if data[c].dtype == "int64" else "Int32")
        auto = [c for c in data.columns if str(c).lower() in ("shape_length", "shape_area")]
        if auto:  # veritabanı bu alanları kendisi hesaplar
            data = data.drop(columns=auto)
            opts["CREATE_SHAPE_AREA_AND_LENGTH_FIELDS"] = "YES"
    if ext in (".gdb", ".gpkg"):
        opts["layer"] = layer_name
    if ext == ".shp":
        opts["encoding"] = "UTF-8"
    if ext in (".geojson", ".json") and data.crs and data.crs.to_epsg() != 4326:
        data = data.to_crs(4326)
    if ext == ".csv" or (geom_type is None and data.geometry.isna().all()):
        data = pd.DataFrame(data.drop(columns=data.geometry.name))
    elif data.geometry.isna().all():
        opts["geometry_type"] = ("Multi" if multi else "") + geom_type
    elif multi:
        opts["promote_to_multi"] = True
    try:
        pyogrio.write_dataframe(data, path, **opts)
    except Exception as exc:
        raise PaftaError(f"Kaydedilemedi: {path.name}\n{exc}") from exc
    return layer_name


# --- analiz ---------------------------------------------------------------
def _valid(gdf):
    out = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    if out.empty:
        raise PaftaError("Seçilen katmanda geometri yok.")
    bad = ~out.geometry.is_valid
    if bad.any():
        out.loc[bad, out.geometry.name] = out.geometry[bad].make_valid()
    return out


def _pair(a, b):
    a, b = _valid(a), _valid(b)
    if a.crs and b.crs:
        b = b.to_crs(a.crs)
    elif a.crs is not None or b.crs is not None:
        raise PaftaError("Katmanlardan birinin koordinat sistemi tanımsız. Önce onu tanımla.")
    return a, b


def _result(gdf):
    if gdf.empty:
        raise PaftaError("Sonuç boş: katmanlar bu koşulda örtüşmüyor.")
    return gdf.reset_index(drop=True)


def buffer(a, metres, merge=False):
    a = _valid(a)
    if a.crs is None:
        raise PaftaError("Tampon için katmanın koordinat sistemi tanımlı olmalı.")
    src = a.crs
    unit = src.axis_info[0].unit_conversion_factor if src.is_projected else None
    work = a if unit else a.to_crs(a.estimate_utm_crs())
    out = work.set_geometry(work.geometry.buffer(metres / (unit or 1.0)))
    if merge:
        out = gpd.GeoDataFrame({"id": [1]}, geometry=[out.geometry.union_all()], crs=out.crs)
    out = out[~out.geometry.is_empty]
    return _result(out.to_crs(src))


def clip(a, b):
    a, b = _pair(a, b)
    return _result(gpd.clip(a, b.geometry.union_all(), keep_geom_type=True))


def overlay(a, b, how):
    a, b = _pair(a, b)
    if how == "union" and not (a.geom_type.str.contains("Polygon").all() and b.geom_type.str.contains("Polygon").all()):
        raise PaftaError("Birleşim (union) yalnızca alan katmanlarında çalışır.")
    return _result(gpd.overlay(a, b, how=how, keep_geom_type=True))


def dissolve(a, field=None):
    a = _valid(a)
    geo = a.geometry.name
    if not field:
        return gpd.GeoDataFrame({"adet": [len(a)]}, geometry=[a.geometry.union_all()], crs=a.crs)
    out = a[[field, geo]].dissolve(by=field, dropna=False, as_index=False)
    out["adet"] = a.groupby(field, dropna=False).size().to_numpy()
    return _result(out)


def spatial_join(a, b):
    a, b = _pair(a, b)
    return _result(gpd.sjoin(a, b, how="left", predicate="intersects", rsuffix="2")
                   .drop(columns=["index_2"], errors="ignore"))


def reproject(a, crs):
    if a.crs is None:
        raise PaftaError("Katmanın koordinat sistemi tanımsız. Önce onu tanımla.")
    return _result(a.to_crs(parse_crs(crs)))


def centroid(a):
    a = _valid(a)
    return a.set_geometry(a.geometry.representative_point()).reset_index(drop=True)


def merge(a, b):
    a, b = _pair(a, b)
    if b.geometry.name != a.geometry.name:
        b = b.rename_geometry(a.geometry.name)
    return gpd.GeoDataFrame(pd.concat([a, b], ignore_index=True), geometry=a.geometry.name, crs=a.crs)


def add_measures(a):
    """Elipsoit üzerinde alan (m²) ve uzunluk (m)."""
    if a.crs is None:
        raise PaftaError("Ölçüm için koordinat sistemi tanımlı olmalı.")
    out = a.copy()
    geod = Geod(ellps="GRS80")
    area, length = [], []
    for g in out.geometry.to_crs(4326):
        dim = -1 if g is None or g.is_empty else shapely.get_dimensions(g)
        if dim == 2:
            g = shapely.geometry.polygon.orient(g) if g.geom_type == "Polygon" else shapely.MultiPolygon(
                [shapely.geometry.polygon.orient(p) for p in g.geoms]) if g.geom_type == "MultiPolygon" else g
            s, p = geod.geometry_area_perimeter(g)
            area.append(abs(s)), length.append(p)
        else:
            area.append(np.nan)
            length.append(geod.geometry_length(g) if dim == 1 else np.nan)
    if not np.isnan(area).all():
        out["alan_m2"] = area
    if not np.isnan(length).all():
        out["uzunluk_m"] = length
    return out


OPERATORS = ["=", "≠", ">", "≥", "<", "≤", "içerir", "ile başlar", "boş", "dolu"]


def attribute_mask(gdf, field, op, text=""):
    col = gdf[field]
    if op == "boş":
        return (col.isna() | (col.astype(str) == "")).to_numpy(bool)
    if op == "dolu":
        return ~attribute_mask(gdf, field, "boş")
    text = str(text).strip()
    if op in ("içerir", "ile başlar"):
        s = col.astype(str).map(_fold).where(col.notna(), "")
        t = _fold(text)
        return s.map(lambda v: t in v if op == "içerir" else v.startswith(t)).to_numpy(bool)
    if pd.api.types.is_numeric_dtype(col.dtype) and not pd.api.types.is_bool_dtype(col.dtype):
        try:
            left, right = col.astype(float), to_float(text)
        except ValueError as exc:
            raise PaftaError(f"{field} sayısal bir alan. Bir sayı yaz.") from exc
    elif pd.api.types.is_datetime64_any_dtype(col.dtype):
        try:
            left, right = col, pd.Timestamp(text, tz=getattr(col.dtype, "tz", None))
        except ValueError as exc:
            raise PaftaError("Tarihi YYYY-AA-GG biçiminde yaz.") from exc
    else:
        left, right = col.astype(str).map(_fold), _fold(text)
    result = {"=": left == right, "≠": left != right, ">": left > right,
              "≥": left >= right, "<": left < right, "≤": left <= right}[op]
    return (result & col.notna()).to_numpy(bool)


def _fold(text):
    """Türkçe büyük/küçük harf duyarsız karşılaştırma."""
    return str(text).replace("I", "ı").replace("İ", "i").lower()


def location_mask(a, b, predicate="intersects"):
    if (a.crs is None) != (b.crs is None):
        raise PaftaError("Katmanlardan birinin koordinat sistemi tanımsız. Önce onu tanımla.")
    other = b.geometry.to_crs(a.crs) if a.crs else b.geometry
    arr = a.geometry.to_numpy(dtype=object)
    hits = shapely.STRtree(other.to_numpy(dtype=object)).query(arr, predicate=predicate)[0]
    mask = np.zeros(len(a), dtype=bool)
    mask[np.unique(hits)] = True
    return mask


# --- proje ----------------------------------------------------------------
def save_project(path, layers, crs, extent):
    path = Path(path)
    data_path = path.with_name(path.stem + "_veri.gpkg")
    memory = [l for l in layers if l.dirty and not l.raster]
    stored = {}
    if memory:
        fd, tmp = tempfile.mkstemp(suffix=".gpkg", dir=path.parent)
        os.close(fd)
        os.unlink(tmp)
        try:
            for i, layer in enumerate(memory):
                stored[id(layer)] = export(layer.gdf, tmp, f"k{i}_{layer.name}", geom_type=layer.geom_type)
            os.replace(tmp, data_path)
        finally:
            Path(tmp).unlink(missing_ok=True)
    items = []
    for layer in layers:
        item = {k: getattr(layer, k) for k in Layer.STYLE}
        source = data_path if id(layer) in stored else Path(layer.path)
        try:
            item["path"] = os.path.relpath(source, path.parent)
        except ValueError:  # Windows'ta farklı sürücü
            item["path"] = str(source)
        item["sublayer"] = stored.get(id(layer), layer.sublayer)
        item["raster"] = bool(layer.raster)
        item["crs"] = layer.gdf.crs.to_wkt() if layer.gdf is not None and layer.gdf.crs else None
        items.append(item)
    body = {"pafta": 1, "crs": crs.to_wkt() if crs else None, "extent": extent, "layers": items}
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(body, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def load_project(path):
    """(katmanlar, crs, görünüm, açılamayanlar)"""
    path = Path(path)
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
        items = body["layers"]
    except (ValueError, KeyError, OSError) as exc:
        raise PaftaError(f"Proje dosyası okunamadı: {path.name}") from exc
    layers, missing = [], []
    for item in items:
        source = (path.parent / item["path"]).resolve()
        try:
            if not source.exists():
                raise PaftaError("dosya bulunamadı")
            layer = open_raster(source) if item["raster"] else open_vector(source, item["sublayer"])
        except PaftaError as exc:
            missing.append(f"{item['name']}: {exc}")
            continue
        for key in Layer.STYLE:
            setattr(layer, key, item[key])
        if source.name == path.stem + "_veri.gpkg":
            layer.dirty = True  # veri yalnızca projeyle birlikte saklanıyor
        elif layer.gdf is not None and layer.gdf.crs is None and item.get("crs"):
            layer.gdf = layer.gdf.set_crs(CRS.from_wkt(item["crs"]))
        layers.append(layer)
    crs = CRS.from_wkt(body["crs"]) if body.get("crs") else None
    return layers, crs, body.get("extent"), missing
