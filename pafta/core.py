"""Veri katmanları, analiz araçları ve proje dosyası. Arayüzden bağımsızdır."""
from __future__ import annotations

import copy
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
from pyproj import CRS, Geod, Transformer
from rasterio.enums import Resampling

from . import osm, symbology

PALETTE = ["#2a78b5", "#e07b39", "#3f9b62", "#b5485d", "#7a62b3", "#b59a2a",
           "#2f9c9c", "#8c5a3c", "#d060a0", "#5b6b7a", "#7fae2e", "#4650a8"]
RASTER_EXT = {".tif", ".tiff", ".img", ".jp2", ".vrt", ".asc", ".dem", ".hgt", ".png", ".jpg", ".jpeg", ".bag", ".dt0", ".dt1", ".dt2"}
CLOUD_EXT = {".las", ".laz"}
VECTOR_EXT = {".shp", ".gpkg", ".geojson", ".json", ".kml", ".dxf", ".gml", ".fgb", ".csv", ".gdb", ".osm", ".pbf", ".las", ".laz", ".glb", ".ifc", ".citygml", ".jsonl",
              ".xlsx", ".ods", ".gpx", ".tab", ".mif", ".000", ".dgn", ".mbtiles", ".pmtiles"}


def is_raster(path):
    """Dosya raster olarak mı açılır? MBTiles paketi iki türden de olabilir."""
    ext = Path(path).suffix.lower()
    if ext == ".mbtiles":
        from . import tilepack
        return not tilepack.is_vector(path)
    return ext in RASTER_EXT


# Deniz haritalarında (S-57) her iskandil ayrı nokta olsun, derinliği alana yazılsın
pyogrio.set_gdal_config_options({"OGR_S57_OPTIONS": "SPLIT_MULTIPOINT=ON,ADD_SOUNDG_DEPTH=ON,RETURN_PRIMITIVES=OFF"})
EXPORT_DRIVERS = {".gpkg": "GPKG", ".shp": "ESRI Shapefile", ".geojson": "GeoJSON", ".json": "GeoJSON",
                  ".gdb": "OpenFileGDB", ".csv": "CSV", ".xlsx": "XLSX", ".ods": "ODS", ".kml": "LIBKML", ".gml": "GML", ".dxf": "DXF",
                  ".fgb": "FlatGeobuf", ".gpx": "GPX", ".tab": "MapInfo File"}
SHEETS = (".csv", ".xlsx", ".ods")      # geometri taşımaz; nokta katmanında x ve y sütunu eklenir
EXPORT_FILTER = ("GeoPackage (*.gpkg);;Shapefile (*.shp);;GeoJSON (*.geojson);;Dosya veritabanı (*.gdb);;Excel (*.xlsx);;CSV (*.csv);;Google Earth (*.kml);;"
                 "AutoCAD (*.dxf);;GML (*.gml);;FlatGeobuf (*.fgb);;GPS (*.gpx);;MapInfo (*.tab);;OpenDocument tablosu (*.ods)")
MAX_CATEGORIES = 30
OTHER_COLOR = "#a0a0a0"
DEFAULT_VIEW = (25.5, 35.6, 45.0, 42.3)  # Türkiye; dünya ölçekli çevrimiçi katmanların ilk görünümü


progress = [lambda text: None]      # uzun araçlar ilerlemeyi buradan bildirir; arayüz işi başlatırken değiştirir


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
    STYLE = ("name", "color", "width", "size", "opacity", "visible", "label_field", "cat_field", "cats", "grad",
             "fill", "pattern", "line_style", "marker", "label_expr", "label_size", "label_color", "label_along",
             "min_scale", "max_scale", "raster_ramp", "raster_reverse", "attribution", "stretch", "raster_classes", "time_field", "filter", "symbol", "water")

    def __init__(self, name, gdf=None, path=None, sublayer=None, raster=None, geom_type=None,
                 online=False, attribution=""):
        self.name = name
        self.path = str(path) if path else None
        self.sublayer = sublayer
        self.raster = raster
        self.color = PALETTE[Layer._next % len(PALETTE)]
        Layer._next += 1
        self.width, self.size, self.opacity, self.visible = 1.0, 7.0, 1.0, True
        self.label_field = self.cat_field = None
        self.cats: list = []
        self.grad = None          # dereceli gösterim: field, kind, method, n, ramp, reverse, edges, colors, sizes
        self.fill, self.pattern, self.line_style, self.marker = 0.55, "dolu", "düz", "daire"
        self.label_expr, self.label_size, self.label_color = "", 12, "#1c2430"
        self.label_along = False  # çizgi etiketi çizgi boyunca yazılır
        self.min_scale = self.max_scale = 0  # paydalar; 0 sınırsız. min: en uzak, max: en yakın
        self.raster_ramp, self.raster_reverse = "Gri", False
        self.raster_classes = None  # sınıflı raster: [[değer, ad, renk]]
        self.water = None           # su baskını rasterinde gösterilen düzey (flood.py)
        self.online, self.attribution = online, attribution
        self.dirty = path is None and not online
        self.stretch = None
        self.history = None
        self.stamp = None  # kaynağın açıldığı andaki hali
        self.source = None  # postgis.Source
        self.rules = None  # gdb.Rules: değer listeleri ve alt türler
        self.fids = None   # veritabanındaki kayıt numaraları; yeni nesnede -1
        self.geom_type = geom_type  # boş katmanda da türü bilmek için: Point, LineString, Polygon
        self.filter = ""            # katman süzgeci: yalnızca koşula uyan kayıtlar görünür ve işlenir
        self._passed = None
        self.symbol, self._drawn = None, {}      # diagrams.py: ısı haritası, pasta, kural ve benzerleri; hesabı çizim kopyalarıyla ortak saklanır
        self.time_field = None      # zaman çubuğunun izlediği alan
        self._moments = None
        self.window = self._masked = self._times = None     # (başlangıç ya da None, bitiş): yalnızca bu aralık görünür
        self.set_data(gdf)

    # --- veri -----------------------------------------------------------
    def set_data(self, gdf):
        self.gdf = None if gdf is None else gdf.reset_index(drop=True)
        self.selected = np.zeros(0 if gdf is None else len(gdf), dtype=bool)
        self._cache = {}

    def state(self):
        return self.gdf, self.selected.copy(), self.dirty, self.fids

    def restore(self, gdf, selected, dirty, fids=None):
        self.gdf, self.selected, self._cache, self.fids = gdf, selected.copy(), {}, fids
        self.dirty = True

    def edit(self, gdf, selected=None, source=None):
        """Geri alınabilir değişiklik. Kayıt sayısı değişiyorsa `source` her satırın eski sırasını verir, yeniyse -1."""
        if self.history is not None:
            self.history.push(self)
        if self.fids is not None and source is not None:
            source = np.asarray(source, dtype="int64")
            self.fids = np.where(source >= 0, np.r_[self.fids, -1][source], -1)
        elif self.fids is not None and len(gdf) != len(self.fids):
            self.fids = None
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
        if self.online:
            return CRS.from_epsg(3857)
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
        shown = self.shown()
        if shown is None:
            return self._geoms(crs, key)
        hit = self._masked
        state = (self.window, self.time_field, self.filter, id(self.gdf), key)
        if hit is None or hit[0] != state or hit[1] is not self._cache:
            off = ~shown
            arr, _, bounds = self._geoms(crs, key)
            arr, bounds = arr.copy(), bounds.copy()
            arr[off], bounds[off] = None, np.nan
            hit = self._masked = (state, self._cache, (arr, shapely.STRtree(arr), bounds))
        return hit[2]

    def shown(self):
        """Zaman çubuğunun ve süzgecin bıraktığı satırlar; ikisi de yoksa None."""
        mask = self.passed()
        if self.window is not None and self.time_field in self.gdf.columns:
            mask = self.in_window() if mask is None else mask & self.in_window()
        return mask

    def passed(self):
        """Süzgece uyan satırlar; süzgeç yoksa None. Alanı silinmiş süzgeç hiçbir şeyi gizlemez."""
        if not self.filter or self.gdf is None:
            return None
        hit = self._passed
        if hit is None or hit[0] is not self.gdf or hit[1] != self.filter:
            from .edit import condition
            try:
                mask = condition(self.gdf, self.filter)
            except PaftaError:
                mask = None
            hit = self._passed = (self.gdf, self.filter, mask)
        return hit[2]

    def filtered(self):
        """Süzgeç varsa yalnızca uyan kayıtları taşıyan bağımsız kopya, yoksa kendisi. Araçlar ve paylaşım bunu kullanır."""
        mask = self.passed()
        if mask is None:
            return self
        twin = copy.copy(self)
        twin.gdf, twin.selected, twin._cache = self.gdf[mask].reset_index(drop=True), self.selected[mask], {}
        twin.fids = None if self.fids is None else np.asarray(self.fids)[mask]
        twin.filter, twin._masked, twin._passed, twin._times, twin._drawn, twin.history = "", None, None, None, {}, None
        return twin

    def set_filter(self, text):
        """Süzgeci denetleyip uygular; gizlenen kayıtların seçimi kalkar."""
        from .edit import condition
        text = text.strip()
        if text and self.gdf is not None:
            condition(self.gdf, text)
        self.filter = text
        mask = self.passed()
        if mask is not None:
            self.selected = self.selected & mask

    def when(self):
        """Zaman alanı tarih olarak; veri değişene kadar saklanır."""
        from . import timestat
        hit = self._times
        if hit is None or hit[0] is not self.gdf or hit[1] != self.time_field:
            hit = self._times = (self.gdf, self.time_field, timestat.times(self.gdf[self.time_field]).to_numpy())
        return hit[2]

    def in_window(self):
        """Zaman çubuğunun gösterdiği satırlar. Tarihi boş olanlar gizlenir."""
        try:
            t = self.when()
        except PaftaError:
            return np.zeros(len(self.gdf), bool)
        low, high = self.window
        with np.errstate(invalid="ignore"):
            return (t < np.datetime64(high)) & (True if low is None else t >= np.datetime64(low))

    def _geoms(self, crs, key):
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        geo = self.gdf.geometry
        if crs and geo.crs and geo.crs != crs:
            geo = geo.to_crs(crs)
        arr = shapely.force_2d(geo.to_numpy(dtype=object).copy())
        bounds = shapely.bounds(arr)
        bad = ~np.isfinite(bounds).all(axis=1)
        arr[bad] = None
        bounds[bad] = np.nan
        cache = self._cache  # çizim iş parçacığının kopyası aynı sözlüğü paylaşır
        result = cache[key] = (arr, shapely.STRtree(arr), bounds)
        for old in [k for k in list(cache) if k != key]:
            cache.pop(old, None)
        return result

    def snapshot(self):
        """Arka planda çizim için tutarlı kopya."""
        twin = copy.copy(self)
        twin.selected = self.selected.copy()
        return twin

    def extent(self, crs):
        if self.kind == "table":
            return None
        if self.online:
            return rasterio.warp.transform_bounds("EPSG:4326", crs or "EPSG:3857", *DEFAULT_VIEW)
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
            self.grad = None
            values = self.gdf[field].dropna().astype(str).value_counts().index[:MAX_CATEGORIES]
            self.cats = [[v, PALETTE[i % len(PALETTE)]] for i, v in enumerate(sorted(values))]

    def graduate(self, field, kind="color", method="Eşit adet", n=5, ramp="Mavi", reverse=False, sizes=(4, 24)):
        values = pd.to_numeric(self.gdf[field], errors="coerce").astype("float64")
        edges = symbology.breaks(values, method, int(n))
        if not edges:
            raise PaftaError(f"{field} alanında sayısal değer yok.")
        k = max(1, len(edges) - 1)
        self.cat_field, self.cats = None, []
        self.grad = {"field": field, "kind": kind, "method": method, "n": int(n), "ramp": ramp, "reverse": reverse,
                     "edges": edges, "colors": symbology.ramp_hex(ramp, k, reverse),
                     "sizes": [float(s) for s in np.linspace(sizes[0], sizes[1], k)]}

    def _classes(self):
        values = pd.to_numeric(self.gdf[self.grad["field"]], errors="coerce").astype("float64")
        return symbology.classify(values, self.grad["edges"])

    def feature_sizes(self):
        """Dereceli boyut: nokta çapı; çizgide kalınlık bunun beşte biridir."""
        if self.symbol or not self.grad or self.grad["kind"] != "size" or self.grad["field"] not in self.gdf:
            return None
        return np.array([*self.grad["sizes"], 3.0])[self._classes()]

    def legend(self):
        """(ad, renk, boyut) satırları; tek sembolde boş."""
        if self.symbol:
            from . import diagrams
            return diagrams.legend(self)
        if self.cat_field:
            rows = [(v, c, None) for v, c in self.cats]
            if self.gdf is not None and self.cat_field in self.gdf:
                seen = self.gdf[self.cat_field].dropna().astype(str)
                if self.gdf[self.cat_field].isna().any() or not seen.isin([v for v, _ in self.cats]).all():
                    rows.append(("Diğer", OTHER_COLOR, None))
            return rows
        if self.grad:
            e = self.grad["edges"]
            text = [f"{_number(a)} – {_number(b)}" for a, b in zip(e[:-1], e[1:])]
            if self.grad["kind"] == "size":
                return [(t, self.color, s) for t, s in zip(text, self.grad["sizes"])]
            return [(t, c, None) for t, c in zip(text, self.grad["colors"])]
        if self.raster_classes:
            return [(name, color, None) for _, name, color in self.raster_classes]
        if self.water is not None:
            from . import flood
            return flood.legend(self)
        return []

    def in_scale(self, scale):
        return not (self.min_scale and scale > self.min_scale) and not (self.max_scale and scale < self.max_scale)

    def feature_colors(self):
        if self.symbol:
            from . import diagrams
            return diagrams.colors(self)
        if self.grad and self.grad["kind"] == "color" and self.grad["field"] in self.gdf:
            return np.array([*self.grad["colors"], OTHER_COLOR], dtype=object)[self._classes()]
        if not self.cat_field or self.cat_field not in self.gdf:
            return None
        values = self.gdf[self.cat_field]
        return values.astype(str).where(values.notna()).map(dict(self.cats)).fillna(OTHER_COLOR).to_numpy()

    def raster_stretch(self, bands=None, percent=2.0):
        """Gösterilen bantlar ve sınırları: uçtaki % `percent` atılır (bir kez hesaplanır)."""
        if self.online:
            return [1, 2, 3], [(0.0, 255.0)] * 3
        if self.stretch is None or bands:
            with rasterio.open(self.raster) as src:
                fixed = not bands and src.dtypes[0] == "uint8"
                bands = list(bands or ([1, 2, 3] if src.count >= 3 else [1]))
                shape = (len(bands), min(512, src.height), min(512, src.width))
                data = src.read(bands, out_shape=shape, masked=True, resampling=Resampling.nearest)
                out = []
                for band in data:
                    vals = band.compressed()
                    vals = vals[np.isfinite(vals)]
                    if fixed:
                        out.append((0.0, 255.0))
                    elif len(vals):
                        lo, hi = np.percentile(vals, [percent, 100 - percent])
                        out.append((float(lo), float(hi if hi > lo else lo + 1)))
                    else:
                        out.append((0.0, 1.0))
                self.stretch = (bands, out)
        return self.stretch

    def moments(self):
        """Zamanlı rasterde bantların tarihleri, değilse None."""
        if not self.raster or self.online:
            return None
        if self._moments is None:
            try:
                with rasterio.open(self.raster) as src:
                    text = src.tags().get("PAFTA_ZAMAN")
                    found = np.array(json.loads(text), "datetime64[ns]") if text else ()
                    self._moments = found if len(found) == src.count else ()
            except (OSError, ValueError, rasterio.errors.RasterioError):
                self._moments = ()
        return self._moments if len(self._moments) else None

    def moment_band(self):
        """Zaman çubuğunun gösterdiği bant: aralığın son tarihi. Çubuk kapalıysa None, aralıkta veri yoksa 0."""
        t = self.moments() if self.window is not None else None
        if t is None:
            return None
        low, high = self.window
        ok = t < np.datetime64(high)
        if low is not None:
            ok &= t >= np.datetime64(low)
        return int(np.flatnonzero(ok)[-1]) + 1 if ok.any() else 0

    # --- öznitelik ------------------------------------------------------
    def domain(self, row, field):
        """Hücre için geçerli değer listesi ya da None."""
        if not self.rules:
            return None
        code = None
        if self.rules.subtypes and self.rules.subtype_field in self.gdf:
            code = self.gdf[self.rules.subtype_field].iat[row]
            code = None if pd.isna(code) else int(code)
        return self.rules.domain(field, code)

    def rule_problems(self):
        """Değer listesine ya da aralığa uymayan satırların maskesi."""
        bad = np.zeros(len(self.gdf), bool)
        if self.rules:
            names = {*self.rules.fields, *(f for d in self.rules.by_subtype.values() for f in d), self.rules.subtype_field}
            for f in names & set(self.fields):
                bad |= [bool((d := self.domain(i, f)) and not pd.isna(v) and d.problem(v))
                        for i, v in enumerate(self.gdf[f])]
        return bad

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
            rule = self.domain(row, field)
            problem = rule.problem(value) if rule else None
            if problem:
                raise PaftaError(problem)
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
        """Seçim varsa yalnızca seçili nesneler, yoksa süzgece uyanların tümü."""
        mask = self.passed()
        if self.selected.any():
            return self.gdf[self.selected if mask is None else self.selected & mask]
        return self.gdf if mask is None else self.gdf[mask]


def fmt(v, digits=2):
    """Türkçe yazım: 1.234,50"""
    return f"{v:,.{digits}f}".replace(",", "\0").replace(".", ",").replace("\0", ".")


def _number(v):
    text = f"{v:,.2f}".rstrip("0").rstrip(".") if abs(v) < 1e12 else f"{v:g}"
    return text.replace(",", "\0").replace(".", ",").replace("\0", ".")


def to_float(text):
    text = text.strip()
    if "," in text:
        text = text.replace(".", "").replace(",", ".")
    return float(text)


# --- açma ve kaydetme ----------------------------------------------------
def _model(path):
    """Kent ya da yapı modeli dosyasını açan modül; başka dosyada None."""
    from . import citymodel, ifcmodel, meshmodel
    return ifcmodel if ifcmodel.is_ifc(path) else meshmodel if meshmodel.is_file(path) else citymodel if citymodel.sniff(path) else None


def list_sublayers(path):
    if Path(path).suffix.lower() in CLOUD_EXT:
        return [(Path(path).stem, "Point")]
    if _model(path):
        return [(Path(path).stem, "Polygon")]
    try:
        found = [(str(n), t) for n, t in pyogrio.list_layers(path)]
        if Path(path).suffix.lower() in osm.EXT:
            return [(osm.ROADS, "LineString"), (osm.ADDRESSES, "Point"), *found]
        return found
    except Exception as exc:
        raise PaftaError(f"Dosya açılamadı: {Path(path).name}\n{exc}") from exc


def _encoding(path):
    """Kod sayfası bildirmeyen eski dosyalarda Türkçe Windows kodlaması; bilgisayarın diline bağlı kalmaz."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".csv":
        with open(path, "rb") as fh:
            head = fh.read(4_000_000)
        try:
            head[:head.rfind(b"\n") + 1 or None].decode("utf-8")
            return "UTF-8"
        except UnicodeDecodeError:
            return "cp1254"
    if ext in (".tab", ".mif"):
        with open(path, "rb") as fh:
            return "cp1254" if b"neutral" in fh.read(300).lower() else None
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
    name = sublayer if sublayer and Path(path).suffix.lower() in (".gdb", ".gpkg", ".kml", ".dxf") else Path(path).stem
    opts = {}
    if sublayer is not None:
        opts["layer"] = sublayer
    try:
        enc = _encoding(path)
        if enc:
            opts["encoding"] = enc
        stamp = source_stamp(path)
        if Path(path).suffix.lower() in osm.EXT and (sublayer or osm.ROADS) in osm.READ:
            layer = Layer(f"{Path(path).name.split('.')[0]} - {sublayer or osm.ROADS}", osm.READ[sublayer or osm.ROADS](path),
                          geom_type="Point" if sublayer == osm.ADDRESSES else "LineString")
            layer.attribution = "© OpenStreetMap katkıcıları"
        elif Path(path).suffix.lower() in CLOUD_EXT:
            from . import cloud
            layer, sublayer = cloud.open_cloud(path), None
        elif _model(path):
            layer, sublayer = _model(path).open_model(path), None
        else:
            layer = layer_from_source(path, name, **opts)
    except Exception as exc:
        raise PaftaError(f"Veri okunamadı: {Path(path).name}\n{exc}") from exc
    layer.path, layer.sublayer, layer.stamp, layer.dirty = path, sublayer, stamp, False
    layer.rules = _rules(layer)
    return layer


def _rules(layer):
    from . import gdb
    if not gdb.supported(layer.path):
        return None
    try:
        name = layer.sublayer or pyogrio.read_info(layer.path)["layer_name"]
        return gdb.rules(layer.path, name) or None
    except Exception:  # kurallar okunamasa da veri açılabilsin
        return None


def layer_from_source(source, name, **opts) -> Layer:
    by_id = Path(str(source)).suffix.lower() in (".gdb", ".gpkg")
    try:
        data = pyogrio.read_dataframe(source, fid_as_index=by_id, **opts)
    except shapely.errors.GEOSException:
        from . import multipatch
        data = multipatch.read(source, fid_as_index=by_id, **opts)
    fids = data.index.to_numpy(dtype="int64") if by_id else None
    data = data.reset_index(drop=True)
    info = pyogrio.read_info(source, **{k: v for k, v in opts.items() if k != "max_features"})
    for field, kind in zip(info["fields"], info["dtypes"]):
        # boş değer içeren tamsayılar ondalığa dönüşmesin
        if field in data and data[field].dtype.kind == "f" and str(kind).startswith(("int", "bool")):
            data[field] = data[field].astype("boolean" if str(kind) == "bool" else "Int64")
    if not isinstance(data, gpd.GeoDataFrame):
        data = _points_from_table(data)
    base = str(info["geometry_type"] or "").replace("Multi", "").replace("2.5D ", "").split(" ")[0]
    layer = Layer(name, data, geom_type=base if base in ("Point", "LineString", "Polygon") else None)
    layer.fids = fids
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


def raster_values(layer, x, y, crs):
    """Noktadaki bant değerleri: [(bant adı, metin)]; raster dışında boş liste."""
    with rasterio.open(layer.raster) as src:
        if crs is not None and src.crs is not None:
            x, y = Transformer.from_crs(crs, CRS.from_user_input(src.crs), always_xy=True).transform(x, y)
        if not np.isfinite([x, y]).all():
            return []
        col, row = (int(np.floor(v)) for v in ~src.transform @ (x, y))
        if not (0 <= col < src.width and 0 <= row < src.height):
            return []
        data = src.read(window=rasterio.windows.Window(col, row, 1, 1), masked=True)[:, 0, 0]
        out, unit = [], src.tags().get("PAFTA_BIRIM", "")
        now = layer.moment_band() or (layer.raster_stretch()[0][0] if layer.moments() is not None else None)
        if now:                                     # zamanlı veri: yüzlerce bant yerine gösterilen tarih ve aralık
            full = data.compressed()[np.isfinite(data.compressed())]
            shown = "boş" if np.ma.is_masked(data[now - 1]) else f"{_number(float(data[now - 1]))} {unit}".strip()
            return [(src.descriptions[now - 1] or f"{now}. bant", shown)] + ([(f"{len(full)} tarihte en düşük, ortalama, en yüksek", " / ".join(
                _number(float(x)) for x in (full.min(), full.mean(), full.max())))] if len(full) > 1 else [])
        for i, v in enumerate(data):
            text = "boş" if np.ma.is_masked(v) else _number(float(v))
            if layer.raster_classes and not np.ma.is_masked(v):
                text = next((f"{n} ({text})" for c, n, _ in layer.raster_classes if c == float(v)), text)
            out.append((src.descriptions[i] or (f"{i + 1}. bant" if src.count > 1 else "Değer"), text))
        return out


def value_classes(path, most=256):
    """Rasterdeki farklı değerlerden sınıf listesi: [[değer, ad, renk]]"""
    found = set()
    with rasterio.open(path) as src:
        if src.count != 1:
            raise PaftaError("Yalnızca tek bantlı raster sınıflı gösterilebilir.")
        for _, window in src.block_windows(1):
            found |= set(np.unique(src.read(1, window=window, masked=True).compressed()).tolist())
            if len(found) > most:
                raise PaftaError(f"Bu rasterde {most} değerden fazlası var; sınıflı göstermek için önce yeniden sınıflandır.")
    if not found:
        raise PaftaError("Rasterde dolu hücre yok.")
    return [[float(v), f"{v:g}", PALETTE[i % len(PALETTE)]] for i, v in enumerate(sorted(found))]


def fold(text):
    """Aramada büyük/küçük harf ve Türkçe karakter farkını yok sayar."""
    return str(text).translate(str.maketrans("İIıŞşĞğÜüÖöÇç", "iiissgguuoocc")).lower()


def is_number(values):
    return pd.api.types.is_numeric_dtype(values.dtype) and not pd.api.types.is_bool_dtype(values.dtype)


_ALPHABET = {c: i for i, c in enumerate("0123456789aâbcçdefgğhıiîjklmnoöpqrsştuüûvwxyz")}


def sort_key(text):
    """Türkçe alfabeye göre sıralama anahtarı."""
    return [_ALPHABET.get(c, ord(c) + 100 if c.isalpha() else -1) for c in str(text).replace("I", "ı").replace("İ", "i").lower()]


def round_step(value):
    """1, 2 ya da 5 ile başlayan yakın yuvarlak sayı (değeri aşmaz)."""
    ten = 10.0 ** np.floor(np.log10(value))
    return float(max(k for k in (1, 2, 5) if k * ten <= value * (1 + 1e-9)) * ten)


def _overall(path, most=16):
    """Bantların tümüne uyan sınırlar; eşit aralıklı en çok `most` banttan hesaplanır."""
    with rasterio.open(path) as src:
        bands = sorted({int(b) for b in np.linspace(1, src.count, min(most, src.count)).round()})
        v = src.read(bands, out_shape=(len(bands), min(256, src.height), min(256, src.width)), masked=True).compressed()
    v = v[np.isfinite(v)]
    if not len(v):
        return 0.0, 1.0
    lo, hi = np.percentile(v, [1, 99])
    return float(lo), float(hi if hi > lo else lo + 1)


def _positive(text):
    try:
        v = float(text)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) and v > 0 else None


def open_raster(path) -> Layer:
    try:
        with rasterio.open(path):
            pass
    except Exception as exc:
        raise PaftaError(f"Raster okunamadı: {Path(path).name}\n{exc}") from exc
    layer = Layer(Path(path).stem, path=path, raster=str(path))
    with rasterio.open(path) as src:
        described, timed = src.descriptions, src.tags().get("PAFTA_ZAMAN") is not None or src.tags().get("PAFTA_AD") is not None
        classes = src.tags(1).get("PAFTA_SINIFLAR") if src.count == 1 else None
    if classes:
        layer.raster_classes = [[float(v), str(n), str(c)] for v, n, c in json.loads(classes)]
    names = [str(d or "").lower() for d in described]
    if len(names) > 2 and all(sum(n.startswith(c) for n in names) == 1 for c in ("kırmızı", "yeşil", "mavi")):     # doğal renk
        layer.raster_stretch([next(i for i, n in enumerate(names, 1) if n.startswith(c)) for c in ("kırmızı", "yeşil", "mavi")])
    with rasterio.open(path) as src:
        layer.attribution = src.tags().get("KAYNAK", "")
        middle = _positive(src.tags(1).get("PAFTA_SIFIR"))
        wet = src.tags().get("PAFTA_SU")
    if timed and not middle:                        # iklim verisi: bütün tarihler aynı renk ölçeğinde
        layer.raster_ramp, layer.stretch = "Algısal", ([1], [_overall(path)])
    if middle:                                       # artı ve eksi değerli veri: rengin ortası sıfır
        layer.raster_ramp, layer.stretch = "Kırmızı-Mavi", ([1], [(-middle, middle)])
    layer.raster_stretch()  # her çizimde yeniden hesaplanmasın
    if wet:
        from . import flood
        found = flood.info(layer)
        layer.water = flood.suggest(found)[0] if found else None
    return layer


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
    if ext in (".shp", ".csv", ".tab"):
        opts["encoding"] = "UTF-8"
    if ext == ".csv":
        opts["WRITE_BOM"] = "YES"       # Excel Türkçe harfleri ancak böyle tanır
    if ext == ".tab":
        opts["ENCODING"] = "UTF-8"
    if ext in (".geojson", ".json", ".kml", ".gpx") and data.crs and data.crs.to_epsg() != 4326:
        data = data.to_crs(4326)
    if ext == ".kml":       # Google Earth'ün gösterdiği ad
        own = next((c for c in data.columns if str(c).lower() in ("ad", "adı", "isim", "name")), None)
        if own is not None:
            data = data.rename(columns={own: "Name"}) if str(own).lower() == "name" else data.assign(Name=data[own].astype("string"))
    if ext == ".dxf":       # çizim biçimi öznitelik taşımaz
        data = data[[data.geometry.name]]
    if ext == ".gpx":
        if not data.geom_type.dropna().isin(["Point", "LineString", "MultiLineString"]).all():
            raise PaftaError("GPX yalnızca nokta ve çizgi taşır.")
        data = data.explode(index_parts=False).rename(columns={c: "name" for c in data.columns if str(c).lower() in ("ad", "adı", "isim", "name")})
        data = data[[c for c in ("name", data.geometry.name) if c in data]]
    if ext in SHEETS and data.geom_type.dropna().eq("Point").all() and data.geometry.notna().any() and not {"x", "y", "boylam", "enlem"} & {str(c).lower() for c in data.columns}:
        names = ("boylam", "enlem") if data.crs and data.crs.to_epsg() == 4326 else ("x", "y")
        data = data.assign(**{names[0]: data.geometry.x, names[1]: data.geometry.y})
    if ext in SHEETS or (geom_type is None and data.geometry.isna().all()):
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
def save_project(path, layers, crs, extent, layouts=(), name="Harita 1", others=(), active=0, history=(), extra=None):
    """`others`: ilk harita dışındaki haritalar, (ad, katmanlar, crs, görünüm) olarak."""
    path = Path(path)
    groups = [layers, *(o[1] for o in others)]
    layers = [l for g in groups for l in g]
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
        if layer.online:
            items.append({**item, "online": layer.raster})
            continue
        if layer.source is not None and id(layer) not in stored:
            items.append({**item, "postgis": layer.source.spec()})  # parola yazılmaz
            continue
        source = data_path if id(layer) in stored else Path(layer.path)
        try:
            item["path"] = os.path.relpath(source, path.parent)
        except ValueError:  # Windows'ta farklı sürücü
            item["path"] = str(source)
        item["sublayer"] = stored.get(id(layer), layer.sublayer)
        item["raster"] = bool(layer.raster)
        item["crs"] = layer.gdf.crs.to_wkt() if layer.gdf is not None and layer.gdf.crs else None
        items.append(item)
    ends = np.cumsum([len(g) for g in groups])
    parts = [items[e - len(g):e] for e, g in zip(ends, groups)]
    body = {"pafta": 1, "name": name, "crs": crs.to_wkt() if crs else None, "extent": extent, "layers": parts[0],
            "layouts": list(layouts), "active": active, "history": list(history),
            "maps": [{"name": n, "crs": c.to_wkt() if c else None, "extent": e, "layers": part}
                     for (n, _, c, e), part in zip(others, parts[1:])], "extra": extra or {}}
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(body, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def project_history(path):
    """Projedeki işlem geçmişi."""
    try:
        found = json.loads(Path(path).read_text(encoding="utf-8")).get("history", [])
        return found if isinstance(found, list) else []
    except (ValueError, AttributeError, OSError):
        return []


def project_extra(path):
    """Projedeki kalite kuralları ve iş akışları."""
    try:
        found = json.loads(Path(path).read_text(encoding="utf-8")).get("extra", {})
        return found if isinstance(found, dict) else {}
    except (ValueError, AttributeError, OSError):
        return {}


def project_servers(path):
    """Projedeki PostGIS bağlantıları; parolaları sormak için."""
    from . import postgis
    try:
        body = json.loads(Path(path).read_text(encoding="utf-8"))
        items = [i for g in (body, *body.get("maps", [])) for i in g["layers"]]
        return list(dict.fromkeys(postgis.server_of(i["postgis"]) for i in items if i.get("postgis")))
    except (ValueError, KeyError, TypeError, OSError):  # bozuk dosyayı load_project açıklar
        return []


def load_project(path):
    """İlk harita: (katmanlar, crs, görünüm, açılamayanlar, sayfa düzenleri)"""
    maps, missing, layouts, _ = load_maps(path)
    return (*maps[0][1:], missing, layouts)


def load_maps(path):
    """([(ad, katmanlar, crs, görünüm)], açılamayanlar, sayfa düzenleri, etkin harita)"""
    path = Path(path)
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
        groups = [body, *body.get("maps", [])]
        maps, missing = [], []
        for n, g in enumerate(groups, 1):
            layers, bad = _load_layers(path, g["layers"])
            missing += bad
            maps.append((g.get("name") or f"Harita {n}", layers, CRS.from_wkt(g["crs"]) if g.get("crs") else None, g.get("extent")))
    except (ValueError, KeyError, OSError) as exc:
        raise PaftaError(f"Proje dosyası okunamadı: {path.name}") from exc
    return maps, missing, body.get("layouts", []), min(int(body.get("active", 0)), len(maps) - 1)


def _load_layers(path, items):
    layers, missing = [], []
    for item in items:
        if item.get("online"):
            layer = Layer(item["name"], raster=item["online"], online=True)
            _apply_style(layer, item)
            layers.append(layer)
            continue
        if item.get("postgis"):
            from . import postgis
            try:
                layer = postgis.from_spec(item["postgis"])
            except PaftaError as exc:
                missing.append(f"{item['name']}: {exc}")
                continue
            _apply_style(layer, item)
            layers.append(layer)
            continue
        source = (path.parent / item["path"]).resolve()
        try:
            if not source.exists():
                raise PaftaError("dosya bulunamadı")
            layer = open_raster(source) if item["raster"] else open_vector(source, item["sublayer"])
        except PaftaError as exc:
            missing.append(f"{item['name']}: {exc}")
            continue
        _apply_style(layer, item)
        if source.name == path.stem + "_veri.gpkg":
            layer.dirty = True  # veri yalnızca projeyle birlikte saklanıyor
        elif layer.gdf is not None and layer.gdf.crs is None and item.get("crs"):
            layer.gdf = layer.gdf.set_crs(CRS.from_wkt(item["crs"]))
        layers.append(layer)
    return layers, missing


def _apply_style(layer, item):
    for key in Layer.STYLE:
        if key in item:  # eski sürüm projelerinde olmayan ayarlar varsayılan kalır
            setattr(layer, key, item[key])
