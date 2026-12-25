"""Araç kutusu: bütün araçların tek listesi. Menüler, modeller, toplu işlem ve Python aynı yoldan çalışır.

Alan türleri
  raster, vector, points, roads, polygons, table, cloud : katman; dördüncü değer doluysa katman boş bırakılabilir
  rasters : en az iki rasterden oluşan sıralı liste
  fields:katman : bir ya da daha çok sayı alanı
  field, number_field (":b" eki bağlı olduğu katmanı değiştirir) : alan adı; dördüncü değer doluysa boş olabilir
  number, cell (veri biriminde), cell_m (metre), check, choice, text, lines, formula, file : değer"""
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import core, edit, hazardtools, imagetools, nettools, network, rastertools, sectortools, stattools, surveytools, tools3d
from .core import Layer, PaftaError

LAYERS = ("raster", "vector", "points", "roads", "polygons", "table", "cloud")
SHAPES = {"points": "Nokta", "roads": "Çizgi", "polygons": "Alan"}
WHAT = {"raster": "raster", "vector": "vektör", "points": "nokta", "roads": "çizgi", "polygons": "alan", "table": "tablo ya da vektör", "cloud": "nokta bulutu"}


@dataclass
class Tool:
    id: str
    group: str
    title: str
    note: str
    params: list
    fn: object
    suffix: str = None      # doluysa raster dosyası üretir
    ramp: str = None
    origin: str = "Pafta"
    menu: bool = field(default=True, repr=False)

    def param(self, key):
        return next((p for p in self.params if p[0] == key), None)

    def layer_params(self):
        return [p for p in self.params if p[2] in LAYERS]

    def parent(self, kind):
        """Alan türünün bağlı olduğu katman parametresi."""
        if ":" in kind:
            return kind.split(":")[1]
        found = self.layer_params()
        return next((p[0] for p in found if p[2] != "raster"), found[0][0])


def _filter(gdf, mask):
    out = gdf[np.asarray(mask, bool)].reset_index(drop=True)
    if not len(out):
        raise PaftaError("Koşula uyan kayıt yok.")
    return out


def _filter_expr(gdf, text):
    mask = edit.evaluate(gdf, text)
    if np.isscalar(mask) or str(getattr(mask, "dtype", "")).lower() not in ("bool", "boolean"):
        raise PaftaError("İfade doğru ya da yanlış üretmeli. Örnek: [nüfus] > 1000")
    return _filter(gdf, mask.fillna(False) if hasattr(mask, "fillna") else mask)


def _computed(v):
    layer = Layer("x", v["a"].subset().reset_index(drop=True).copy())
    if v["name"] not in layer.fields:
        edit.add_field(layer, v["name"], v["kind"])
    edit.calculate(layer, v["name"], v["text"])
    return layer.gdf


def _joined(v):
    layer = Layer("x", v["a"].subset().reset_index(drop=True).copy())
    edit.join_table(layer, v["b"], v["key"], v["okey"])
    return layer.gdf


def _export(v):
    path = Path(v["file"])
    if not path.is_absolute():
        raise PaftaError("Dosyanın tam yolunu yaz.")
    core.export(v["a"].subset(), path, v["a"].name if path.suffix.lower() in (".gdb", ".gpkg") else None)


A, B = ("a", "Katman", "vector", None), ("b", "Diğer katman", "vector", None)
_VECTOR = {
    "buffer": ("Tampon bölge", "Nesnelerin çevresinde verilen uzaklıkta alan oluşturur.",
               [A, ("metres", "Uzaklık (m)", "number", 100.0), ("merge", "Sonuçları birleştir", "check", False)],
               lambda v: core.buffer(v["a"].subset(), v["metres"], v["merge"])),
    "clip": ("Kes", "Katmanı diğer katmanın sınırına göre keser.", [A, B], lambda v: core.clip(v["a"].subset(), v["b"].subset())),
    "intersection": ("Kesişim", "Ortak bölgeleri iki katmanın öznitelikleriyle çıkarır.", [A, B],
                     lambda v: core.overlay(v["a"].subset(), v["b"].subset(), "intersection")),
    "union": ("Birleşim", "İki alan katmanını tüm parçalarıyla üst üste bindirir.", [A, B],
              lambda v: core.overlay(v["a"].subset(), v["b"].subset(), "union")),
    "difference": ("Fark", "Diğer katmanla örtüşen bölgeleri siler.", [A, B],
                   lambda v: core.overlay(v["a"].subset(), v["b"].subset(), "difference")),
    "dissolve": ("Kaynaştır", "Aynı değere sahip nesneleri tek nesnede toplar.",
                 [A, ("field", "Gruplama alanı", "field", "Tümünü tek nesne yap")],
                 lambda v: core.dissolve(v["a"].subset(), v["field"])),
    "sjoin": ("Konuma göre birleştir", "Kesişen nesnelerin özniteliklerini ekler.", [A, B],
              lambda v: core.spatial_join(v["a"].subset(), v["b"].subset())),
    "merge": ("Katmanları birleştir", "İki katmanın kayıtlarını tek katmanda toplar.", [A, B],
              lambda v: core.merge(v["a"].subset(), v["b"].subset())),
    "centroid": ("Alan içi nokta", "Her nesne için içinde kalan bir nokta üretir.", [A], lambda v: core.centroid(v["a"].subset())),
    "measures": ("Alan ve uzunluk ekle", "Elipsoit üzerinde m² ve m değerlerini tabloya ekler.", [A],
                 lambda v: core.add_measures(v["a"].subset())),
    "reproject": ("Koordinat dönüştür", "Koordinatları başka bir sisteme çevirir.",
                  [A, ("crs", "Hedef EPSG kodu", "text", "5254")], lambda v: core.reproject(v["a"].subset(), v["crs"])),
}
T = ("a", "Katman", "table", None)
_DATA = {
    "filter": ("Özniteliğe göre süz", "Koşula uyan kayıtları yeni katmana alır.",
               [T, ("field", "Alan", "field", None), ("op", "Koşul", "choice", [(o, o) for o in core.OPERATORS]),
                ("text", "Değer", "text", "")],
               lambda v: _filter(v["a"].subset(), core.attribute_mask(v["a"].subset(), v["field"], v["op"], v["text"]))),
    "filter_expression": ("İfadeyle süz", "Örnek: [nüfus] > 1000 and [tür] == 'köy'", [T, ("text", "İfade", "text", "")],
                          lambda v: _filter_expr(v["a"].subset(), v["text"])),
    "filter_location": ("Konuma göre süz", "Diğer katmanla seçilen ilişkideki nesneleri yeni katmana alır.",
                        [A, B, ("predicate", "İlişki", "choice", [("kesişen", "intersects"), ("içinde kalan", "within"),
                                                                 ("içeren", "contains")])],
                        lambda v: _filter(v["a"].subset(), core.location_mask(v["a"].subset(), v["b"].subset(), v["predicate"]))),
    "compute": ("Alan hesapla (yeni katman)", edit.HELP,
                [T, ("name", "Alan adı", "text", "sonuç"), ("kind", "Yeni alansa türü", "choice", [(k, k) for k in edit.FIELD_TYPES]),
                 ("text", "İfade", "text", "")], _computed),
    "join": ("Tablo birleştir (yeni katman)", "Anahtarı eşleşen kayıtların alanlarını ekler.",
             [T, ("b", "Diğer tablo", "table", None), ("key", "Katmanın anahtarı", "field", None),
              ("okey", "Diğer tablonun anahtarı", "field:b", None)], _joined),
    "export": ("Dosyaya yaz", "Uzantıya göre .gdb, .gpkg, .shp, .geojson ya da .csv yazar. Var olan dosyanın üzerine yazmaz.",
               [T, ("file", "Dosya", "file", "")], _export),
}

ALL = {}


def register(tool):
    if tool.id in ALL:
        raise PaftaError(f"“{tool.id}” kimlikli bir araç zaten var.")
    keys = [p[0] for p in tool.params]
    if len(set(keys)) != len(keys):
        raise PaftaError(f"{tool.title}: aynı parametre adı iki kez kullanılmış.")
    ALL[tool.id] = tool


for _group, _items in (("Vektör analizi", _VECTOR), ("Veri", _DATA)):
    for _key, (_title, _note, _params, _fn) in _items.items():
        register(Tool(_key, _group, _title, _note, _params, lambda v, p, fn=_fn: fn(v)))
for _prefix, _family, _items in (("raster_", "Raster: ", rastertools.TOOLS), ("image_", "Görüntü: ", imagetools.TOOLS),
                                 ("3d_", "3B: ", tools3d.TOOLS), ("stat_", "İstatistik: ", stattools.TOOLS), ("sector_", "Sektör: ", sectortools.RASTERS), ("hazard_", "Arazi ve afet: ", hazardtools.RASTERS)):
    for _key, (_group, _title, _note, _params, _fn, _suffix, _ramp) in _items.items():
        register(Tool(_prefix + _key, _family + _group, _title, _note, _params, _fn, _suffix, _ramp))
for _prefix, _family, _items in (("net_", "Ağ ve konum: ", nettools.TOOLS), ("sector_", "Sektör: ", sectortools.TOOLS), ("survey_", "Ölçme ve imar: ", surveytools.TOOLS), ("hazard_", "Arazi ve afet: ", hazardtools.TOOLS)):
    for _key, (_group, _title, _note, _params, _fn) in _items.items():
        register(Tool(_prefix + _key, _family + _group, _title, _note, _params, lambda v, p, fn=_fn: fn(v)))


def get(tool_id):
    if tool_id not in ALL:
        raise PaftaError(f"“{tool_id}” adlı araç yok.")
    return ALL[tool_id]


def fits(layer, kind):
    """Katman bu parametreye verilebilir mi?"""
    if kind == "raster":
        return bool(layer.raster) and not layer.online
    if kind == "table":
        return layer.gdf is not None
    if kind == "cloud":
        return layer.kind == "vector" and Path(layer.path or "").suffix.lower() in core.CLOUD_EXT
    return layer.kind == "vector" and (kind == "vector" or layer.geometry_name() == SHAPES[kind])


def suggested_cell(layer, metres=False):
    """metres: katman derece birimindeyse bile metre döndürür."""
    if layer is None or layer.gdf is None or not len(layer.gdf):
        return 1.0
    b = layer.gdf.total_bounds
    if metres and layer.gdf.crs is not None and np.isfinite(b).all():
        try:
            work = network.work_crs(layer.gdf)
            b = layer.gdf.geometry.to_crs(work).total_bounds
        except (RuntimeError, ValueError):      # alanın dışındaki koordinatlar
            pass
    side = max(b[2] - b[0], b[3] - b[1])
    return core.round_step(side / 250) if np.isfinite(side) and side > 0 else 1.0


def field_names(layer, kind):
    return [str(f) for f in layer.fields if not kind.startswith(("number_field", "fields:")) or core.is_number(layer.gdf[f])]


def check(tool, values):
    """Eksikleri varsayılanla doldurur, türleri denetler. Anlaşılır hata verir."""
    unknown = set(values) - {p[0] for p in tool.params}
    if unknown:
        raise PaftaError(f"{tool.title}: bilinmeyen parametre {', '.join(sorted(unknown))}. "
                         f"Geçerli olanlar: {', '.join(p[0] for p in tool.params)}")
    out = {}
    for key, label, kind, arg in tool.params:
        v = values.get(key)
        where = f"{tool.title}: “{label}”"
        if kind in LAYERS:
            if v is None:
                if not arg:
                    raise PaftaError(f"{where} seçilmedi.")
            elif not isinstance(v, Layer) or not fits(v, kind):
                raise PaftaError(f"{where} bir {WHAT[kind]} katmanı olmalı.")
            else:
                v = v.filtered()
        elif kind == "rasters":
            v = list(v or [])
            if len(v) < 2 or not all(isinstance(x, Layer) and fits(x, "raster") for x in v):
                raise PaftaError(f"{where} için en az iki raster seç.")
        elif kind.startswith("fields"):
            parent = values.get(tool.parent(kind))
            v = [x.strip() for x in v.split(",") if x.strip()] if isinstance(v, str) else list(v or [])
            if not v:
                raise PaftaError(f"{where} için en az bir alan seç.")
            if isinstance(parent, Layer):
                known = {f: f for f in field_names(parent, kind)}
                bad = [str(x) for x in v if str(x) not in known]
                if bad:
                    raise PaftaError(f"{where}: {parent.name} katmanında sayı alanı değil ya da yok: {', '.join(bad)}")
                v = list(dict.fromkeys(str(x) for x in v))
        elif kind.startswith(("field", "number_field")):
            parent = values.get(tool.parent(kind))
            if v in (None, ""):
                v = None
                if not arg:
                    raise PaftaError(f"{where} seçilmedi.")
            elif parent is not None:
                match = next((f for f in parent.fields if str(f) == str(v)), None)
                if match is None:
                    raise PaftaError(f"{where}: {parent.name} katmanında “{v}” alanı yok.")
                v = match
        elif kind in ("number", "cell", "cell_m"):
            if v is None:
                v = suggested_cell(values.get(tool.parent(kind)), kind == "cell_m") if kind != "number" else arg
            if isinstance(v, str):
                try:
                    v = core.to_float(v)
                except ValueError:
                    raise PaftaError(f"{where} sayı olmalı: {v}") from None
            if isinstance(v, bool) or not np.isfinite(v):
                raise PaftaError(f"{where} sayı olmalı.")
            v = float(v)
        elif kind == "check":
            v = arg if v is None else bool(v)
        elif kind == "choice":
            v = arg[0][1] if v is None else next((d for t, d in arg if v in (t, d)), None)
            if v is None:
                raise PaftaError(f"{where}: “{values[key]}” geçersiz. Seçenekler: {', '.join(t for t, _ in arg)}")
        elif kind in ("formula", "file", "open"):     # dosya türünde dördüncü değer yalnızca uzantıdır
            v = "" if v is None else str(v)
        else:
            v = str(arg or "") if v is None else str(v)
        out[key] = v
    return out


def execute(tool_id, values, path=None, name=None, rasters=()):
    """Aracı çalıştırır, katman listesi döndürür. Yarım kalan çıktı var olan dosyanın yerini almaz.

    `path`: raster üreten araçların çıktı dosyası. `rasters`: raster hesaplayıcıdaki adların karşılıkları."""
    tool = get(tool_id)
    values = check(tool, values)
    given = [x for v in values.values() for x in (v if isinstance(v, list) else [v]) if isinstance(x, Layer)]
    used, source = [*given, *rasters], given[0] if given else None
    name = name or (f"{source.name} - {tool.title}" if source else None)
    if any(p[2] == "formula" for p in tool.params):
        values["rasters"] = list(rasters)
    if not tool.suffix:
        return _layers(tool.fn(values, None), name or tool.title)
    if not path:
        raise PaftaError(f"{tool.title}: çıktı dosyası seçilmedi.")
    final = Path(path)
    if final.suffix.lower() not in (".tif", ".tiff"):
        final = final.with_name(final.name + ".tif")
    if not final.parent.is_dir():
        raise PaftaError(f"Klasör yok: {final.parent}")
    if any(l.raster and not l.online and Path(l.raster).resolve() == final.resolve() for l in used):
        raise PaftaError("Çıktı, girdi rasterinin üzerine yazılamaz. Başka bir ad seç.")
    part = final.with_name(f".{final.stem}.{os.getpid()}.tif")
    try:
        result = tool.fn(values, str(part))
        result, *extra = result if isinstance(result, tuple) else (result,)
        if not part.exists():
            raise PaftaError(f"{tool.title} çıktı dosyasını oluşturmadı.")
        os.replace(part, final)
    except OSError as exc:
        raise PaftaError(f"Çıktı yazılamadı: {final}\n{exc}") from exc
    finally:
        part.unlink(missing_ok=True)
        Path(f"{part}.aux.xml").unlink(missing_ok=True)
    out = core.open_raster(final)
    out.name = name or final.stem
    if tool.ramp:
        out.raster_ramp, out.raster_reverse = rastertools.RAMPS[tool.ramp]
    layers = [out]
    for gdf in extra:
        if gdf is not None and (isinstance(gdf, Layer) or len(gdf)):
            layers.append(gdf if isinstance(gdf, Layer) else Layer(f"{source.name} - En ucuz yol" if source else tool.title, gdf))
    return layers


def _layers(result, name):
    if result is None:
        return []
    items = result if isinstance(result, (list, tuple)) else [result]
    out = []
    for r in items:
        if not isinstance(r, Layer):
            if not hasattr(r, "columns"):
                raise PaftaError(f"Araç katman yerine {type(r).__name__} döndürdü.")
            if not len(r):
                raise PaftaError("Sonuç boş: bu ayarlarla hiç nesne oluşmadı.")
            r = Layer(name if len(items) == 1 else f"{name} {len(out) + 1}", r)
        out.append(r)
    return out


def free_path(folder, stem, ext=".tif"):
    """Klasörde kullanılmayan bir dosya yolu."""
    stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in stem).strip("_") or "sonuc"
    n, path = 1, Path(folder) / f"{stem}{ext}"
    while path.exists():
        n += 1
        path = Path(folder) / f"{stem}_{n}{ext}"
    return str(path)


def batch(tool_id, values, key, items, folder, report=lambda n, total, text: None):
    """Aracı `key` parametresinin her değeri için çalıştırır; biri başarısız olursa diğerleri sürer.

    `items`: katmanlar ya da dosya yolları. Raster sonuçlar `folder` içine yazılır.
    (katmanlar, [(ad, hata)]) döndürür."""
    tool, done, failed = get(tool_id), [], []
    for n, item in enumerate(items, 1):
        label = item.name if isinstance(item, Layer) else Path(item).name
        report(n, len(items), label)
        try:
            layer = item if isinstance(item, Layer) else open_any(item)
            path = free_path(folder, f"{layer.name}_{tool.suffix}") if tool.suffix else None
            done += execute(tool_id, {**values, key: layer}, path)
        except PaftaError as exc:
            failed.append((label, str(exc)))
        except Exception as exc:
            failed.append((label, f"{type(exc).__name__}: {exc}"))
    return done, failed


def open_any(path, sublayer=None):
    if core.is_raster(path):
        return core.open_raster(path)
    if sublayer is None:
        subs = core.list_sublayers(path)
        if len(subs) > 1:
            raise PaftaError(f"{Path(path).name} içinde {len(subs)} katman var. Hangisinin açılacağını belirt: "
                             + ", ".join(n for n, _ in subs))
    return core.open_vector(path, sublayer)
