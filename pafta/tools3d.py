"""3B araçlarının tanımları. Biçim rastertools.py ile aynıdır."""
from datetime import date
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from . import citymodel, cloud, cloudnet, core, ifcmodel, network, surface, symbology
from .core import Layer, PaftaError

DEM = ("dem", "Yükseklik rasteri", "raster", None)
CLOUD = ("cloud", "Nokta bulutu (.las, .laz)", "cloud", None)
LAZ = ("file", "Çıktı (.laz ya da .las)", "file", ".laz")
CLASS = "Sınıflar: 2 zemin, 3-5 bitki, 6 bina, 7 ve 18 gürültü, 9 su."


def _tin(v, path):
    out = Layer("TIN", surface.tin(v["points"], v["field"], v["lines"], v["line_field"], v["boundary"], v["longest"]))
    out.graduate("ortalama_z", n=7, ramp="Arazi")
    out.width = 0.3
    return out


def _tin_raster(v, path):
    surface.tin_raster(v["points"], path, v["cell"], v["field"], v["lines"], v["line_field"], v["boundary"])


def _volume(v, path):
    table = surface.volume(v["dem"], path, v["other"], v["level"], v["areas"], v["name"])
    out = Layer("Kazı ve dolgu", table)
    out.fill, out.width = 0.0, 2.0
    return None, out


def _profile(v, path):
    return Layer("Kesit", surface.profile(v["lines"], [d for d in (v["dem"], v["dem2"]) if d is not None], v["step"], v["name"]))


def _sight(v, path):
    names = [network.labels(v[k].subset(), v[f]) for k, f in (("eyes", "ename"), ("targets", "tname"))]
    lines, *blocks = surface.sight(v["dem"], v["eyes"].subset(), v["targets"].subset(), v["eye"], v["height"], *names)
    out = Layer("Görüş hattı", lines)
    out.width, out.cat_field, out.cats = 2.5, "durum", [["görünür", "#2e9e4f"], ["görünmez", "#d0402b"]]
    found = [out]
    if blocks:
        found.append(Layer("Görüşü kesen noktalar", blocks[0]))
    return found


def _viewshed(v, path):
    surface.viewshed(v["dem"], path, v["eyes"].subset(), v["eye"], v["height"], v["reach"])


def _sunshine(v, path):
    surface.sunshine(v["dem"], path, v["day"], v["what"], v["every"])


def _z(v, path):
    return Layer(f"{v['layer'].name} (Z)", surface.add_z(v["layer"], v["dem"], v["offset"]))


def _model(what):
    return lambda v, path: cloud.model(v["cloud"].path, path, v["cell"], what, v["gap"])


def _write(fn):
    """Nokta bulutu yazan araç: var olan dosyaya dokunmaz, sonucu haritaya ekler."""
    def run(v, path):
        out = Path(v["file"])
        if not v["file"].strip():
            raise PaftaError("Çıktı dosyasını seç.")
        if out.suffix.lower() not in cloud.EXT:
            out = out.with_name(out.name + ".laz")
        if out.exists():
            raise PaftaError(f"{out.name} zaten var. Üzerine yazılmaz, başka bir ad seç.")
        if not out.parent.is_dir():
            raise PaftaError(f"Klasör yok: {out.parent}")
        fn(v, str(out))
        layer = core.open_vector(out)
        if fn in (_classify, _smart):
            layer.cat_field = "sınıf"
            layer.cats = [[str(k), cloud.COLORS.get(k, "#9aa3ad")] for k in sorted(layer.gdf["sınıf"].unique())]
            layer.grad = None
        return layer
    return run


def _classify(v, out):
    cloud.classify(v["cloud"].path, out, v["cell"], v["slope"], v["window"], v["height"], v["plants"])


def _smart(v, out):
    cloudnet.classify(v["cloud"].path, out, v["confidence"], v["plants"], lambda t: core.progress[0](t))


def _extract(v, out):
    cloud.extract(v["cloud"].path, out, v["classes"], v["area"], v["every"])


def _set_crs(v, out):
    cloud.set_crs(v["cloud"].path, out, v["crs"])


def _buildings(v, path):
    out = Layer("Binalar", cloud.buildings(v["cloud"].path, v["cell"], v["least"]))
    out.color = "#c2703a"
    return out


def _copc(v, path):
    out = Path(v["file"])
    if not v["file"].strip():
        raise PaftaError("Çıktı dosyasını seç.")
    out = out if out.suffix.lower() in cloud.EXT else out.with_name(out.name + ".laz")
    core.progress[0]("Alana düşen noktalar okunuyor…")
    cloud.copc(v["source"], out, v["area"], v["spacing"])
    return core.open_vector(out)


def _cityjson(v, path):
    out = Path(v["file"])
    if not v["file"].strip():
        raise PaftaError("Çıktı dosyasını seç.")
    if out.suffix.lower() != ".json":
        out = out.with_name(out.name + ".city.json")
    if not out.is_absolute() or not out.parent.is_dir():
        raise PaftaError("Çıktı dosyasının tam yolunu yaz.")
    citymodel.write(v["layer"], out, v["height"] or v["fixed"], v["dem"])
    return core.open_vector(out)


def _ifc(v, path):
    crs = core.parse_crs(v["crs"])
    if crs is None or not crs.is_projected:
        raise PaftaError("Metre birimli bir koordinat sistemi yaz. Örnek: 5254")
    return ifcmodel.open_model(v["file"], crs, (v["x"], v["y"], v["z"]), v["turn"], lambda t: core.progress[0](t))


def _summary(v, path):
    return Layer(f"{Path(v['cloud'].path).stem} özeti", cloud.summary(v["cloud"].path))


CELL = ("cell", "Hücre boyutu (veri birimi)", "number", 1.0)
GAP = ("gap", "Doldurulacak en büyük boşluk (m)", "number", 20.0)
P = [("points", "Noktalar (ya da Z'li katman)", "vector", None), ("field", "Yükseklik alanı", "number_field:points", "Geometrinin Z değeri"),
     ("lines", "Kırık hatlar", "roads", "Yok"), ("line_field", "Kırık hat yükseklik alanı", "number_field:lines", "Geometrinin Z değeri"),
     ("boundary", "Sınır", "polygons", "Yok")]

# kimlik: (grup, ad, not, parametreler, işlev, raster eki, renk)
TOOLS = {
    "tin": ("Yüzey", "TIN oluştur", "Noktalardan üçgen ağı kurar. Kırık hatlar (dere, sırt, şev) üçgenleri yönlendirir.",
            [*P, ("longest", "En uzun kenar (m, 0: sınırsız)", "number", 0.0)], _tin, None, None),
    "tin_raster": ("Yüzey", "TIN'den yükseklik rasteri", "Noktalardan TIN kurup düzgün hücreli yükseklik rasterine çevirir.",
                   [*P, ("cell", "Hücre boyutu (m)", "number", 5.0)], _tin_raster, "tin", "terrain"),
    "volume": ("Yüzey", "Kazı ve dolgu hacmi", "Yüzeyi tasarım rasteriyle ya da sabit bir kotla karşılaştırır. Artı değer dolgu, eksi değer kazıdır.",
               [("dem", "Mevcut yüzey", "raster", None), ("other", "Tasarım yüzeyi", "raster", "Sabit kot kullan"), ("level", "Sabit kot (m)", "number", 0.0),
                ("areas", "Hesap alanları", "polygons", "Bütün yüzey"), ("name", "Alan adı", "field:areas", "Sıra numarası")], _volume, "fark", "diverging"),
    "profile": ("Yüzey", "Kesit tablosu", "Çizgi boyunca uzaklık ve yükseklik. Grafiği için 3B menüsündeki Kesit penceresini kullan.",
                [("lines", "Hatlar", "roads", None), DEM, ("dem2", "İkinci yüzey", "raster", "Yok"), ("step", "Örnek aralığı (m, 0: kendiliğinden)", "number", 0.0),
                 ("name", "Hat adı", "field:lines", "Sıra numarası")], _profile, None, None),
    "add_z": ("Yüzey", "Yüzeyden yükseklik ata", "Her köşeye yükseklik rasterinden Z değeri verir.",
              [("layer", "Katman", "vector", None), DEM, ("offset", "Eklenecek yükseklik (m)", "number", 0.0)], _z, None, None),
    "measures": ("Yüzey", "3B uzunluk ve alan", "Z değerli çizgilerin gerçek uzunluğunu, alanların yüzey alanını hesaplar.",
                 [("layer", "Z değerli katman", "vector", None)], lambda v, p: Layer(f"{v['layer'].name} 3B ölçü", surface.measures(v["layer"])), None, None),
    "sight": ("Görünürlük", "Görüş hattı", "Her gözlemciden her hedefe görünen ve görünmeyen bölümleri çizer. Yerin eğriliği ve kırılma hesaba katılır.",
              [DEM, ("eyes", "Gözlemciler", "points", None), ("targets", "Hedefler", "points", None), ("eye", "Göz yüksekliği (m)", "number", 1.7),
               ("height", "Hedef yüksekliği (m)", "number", 0.0), ("ename", "Gözlemci adı", "field:eyes", "Sıra numarası"),
               ("tname", "Hedef adı", "field:targets", "Sıra numarası")], _sight, None, None),
    "viewshed": ("Görünürlük", "Görünür alan", "Her hücreyi kaç gözlemcinin gördüğünü verir.",
                 [DEM, ("eyes", "Gözlemciler", "points", None), ("eye", "Göz yüksekliği (m)", "number", 1.7), ("height", "Hedef yüksekliği (m)", "number", 0.0),
                  ("reach", "En uzak görüş (m, 0: sınırsız)", "number", 0.0)], _viewshed, "gorunur", None),
    "sunshine": ("Görünürlük", "Güneşlenme", "Bir gündeki doğrudan güneş. Arazinin gölgesi hesaba katılır, bulut ve yansıyan ışık katılmaz.",
                 [DEM, ("day", "Gün (gün.ay.yıl)", "text", f"21.06.{date.today().year}"),
                  ("what", "Sonuç", "choice", [("Güneş alan saat", "hours"), ("Enerji (kWh/m²)", "energy")]), ("every", "Hesap aralığı (saat)", "number", 0.5)],
                 _sunshine, "gunes", "heat"),
    "cloud_summary": ("LiDAR", "Nokta bulutu özeti", "Sınıf başına nokta sayısı, yükseklik aralığı ve yoğunluk. " + CLASS, [CLOUD], _summary, None, None),
    "cloud_classify": ("LiDAR", "Zemini sınıfla", "Zemin noktalarını ayırıp yeni dosyaya yazar. Pencere en geniş binadan büyük olmalı. Su ve gürültü sınıfları korunur.",
                       [CLOUD, CELL, ("slope", "Arazi eğimi (0,15 = %15)", "number", 0.15), ("window", "En geniş bina (m)", "number", 18.0),
                        ("height", "Zemin payı (m)", "number", 0.5), ("plants", "Kalanları yüksekliğe göre bitki sınıflarına ayır", "check", False), LAZ],
                       _write(_classify), None, None),
    "cloud_smart": ("LiDAR", "Hazır model: nokta bulutunu sınıfla", "Örnek gerekmez. Zemin, bitki, bina, su ve köprü noktalarını ayırıp yeni dosyaya yazar (IGN Fransa, FRACTAL). "
                    "Uçaktan alınmış, metrekarede 10-40 noktalı bulutlar için eğitildi; renkli ve kızılötesili bulutta daha doğrudur.",
                    [CLOUD, ("plants", "Bitkiyi yüksekliğine göre ayır (3, 4, 5)", "check", True), ("confidence", "En az güven (%, 0: hepsi)", "number", 0.0), LAZ],
                    _write(_smart), None, None),
    "cloud_dtm": ("LiDAR", "Arazi modeli (zemin)", "Zemin sınıfındaki noktalardan yükseklik rasteri. Zemin ayrılmamışsa önce “Zemini sınıfla” aracını çalıştır.",
                  [CLOUD, CELL, GAP], _model("dtm"), "arazi", "terrain"),
    "cloud_dsm": ("LiDAR", "Yüzey modeli (bina ve ağaç dahil)", "Her hücredeki en yüksek nokta. Gürültü sınıfları alınmaz.", [CLOUD, CELL, GAP], _model("dsm"), "yuzey", "terrain"),
    "cloud_height": ("LiDAR", "Zeminden yükseklik modeli", "Yüzey modeli eksi arazi modeli: bina ve ağaç yükseklikleri.", [CLOUD, CELL, GAP], _model("height"), "boy", "heat"),
    "cloud_density": ("LiDAR", "Nokta yoğunluğu", "Birim alana düşen nokta sayısı.", [CLOUD, CELL, GAP], _model("density"), "yogunluk", "heat"),
    "cloud_buildings": ("LiDAR", "Bina tabanlarını çıkar", "Bina sınıfındaki (6) noktalardan taban alanı ve yükseklik üretir. Sonuç 3B sahnede yükseltilmiş görünür.",
                        [CLOUD, CELL, ("least", "En küçük bina (m²)", "number", 20.0)], _buildings, None, None),
    "cloud_extract": ("LiDAR", "Nokta bulutunu kes ve süz", "Sınıfa ve alana göre süzüp yeni dosyaya yazar. " + CLASS,
                      [CLOUD, ("classes", "Sınıflar (virgülle; boş: hepsi)", "text", ""), ("area", "Alan", "polygons", "Bütün dosya"),
                       ("every", "Kaç noktada bir alınsın", "number", 1.0), LAZ], _write(_extract), None, None),
    "cloud_copc": ("LiDAR", "Büyük buluttan alan al (COPC)", "Bilgisayardaki ya da internetteki .copc.laz dosyasının yalnızca çalışma alanına düşen noktalarını okur; dosyanın tamamı inmez.",
                   [("source", "Dosya yolu ya da internet adresi", "text", ""), ("area", "Çalışma alanı", "polygons", None), ("spacing", "Nokta aralığı (dosya birimi, 0: hepsi)", "number", 0.0), LAZ],
                   _copc, None, None),
    "city_write": ("Kent modeli", "Binaları CityJSON olarak yaz", "Düz bina alanlarını yükselterek ya da 3B yüzeyleri olduğu gibi CityJSON 2.0 dosyasına yazar.",
                   [("layer", "Binalar", "polygons", None), ("height", "Yükseklik alanı (m ya da kat)", "number_field:layer", "Sabit yükseklik kullan"), ("fixed", "Sabit yükseklik (m)", "number", 6.0),
                    ("dem", "Taban yüksekliği", "raster", "Sıfır kotu"), ("file", "Çıktı (.city.json)", "file", "CityJSON (*.city.json *.json)")], _cityjson, None, None),
    "city_ifc": ("Kent modeli", "IFC modelini yerine oturt", "Konumu yazılmamış ya da yanlış yazılmış yapı modelini açar. Modelin sıfır noktasının haritadaki yerini ve kuzeyden dönüklüğünü ver.",
                 [("file", "Yapı modeli", "open", "IFC (*.ifc)"), ("crs", "EPSG kodu", "text", "5254"), ("x", "Sıfır noktası doğu (m)", "number", 0.0), ("y", "Sıfır noktası kuzey (m)", "number", 0.0),
                  ("z", "Sıfır noktası kotu (m)", "number", 0.0), ("turn", "Dönüklük (derece, saat yönünün tersine)", "number", 0.0)], _ifc, None, None),
    "cloud_crs": ("LiDAR", "Nokta bulutuna koordinat sistemi yaz", "Sistemi yazılmamış dosya için. Koordinatlar değişmez.",
                  [CLOUD, ("crs", "EPSG kodu", "text", "5254"), LAZ], _write(_set_crs), None, None),
}
