"""Arazi ve afet menüsündeki araçların tanımları. RASTERS rastertools.py, TOOLS nettools.py biçimindedir."""
import geopandas as gpd
import pandas as pd

from . import flood, risk, terrain
from .core import Layer, PaftaError

DEM = ("r", "Yükseklik rasteri", "raster", None)
SEA = ("sea", "Deniz düzeyi (boşsa yok)", "text", "")
WATER = ("r", "Su baskını rasteri", "raster", None)
NOTE = "Hesap durgun su içindir: akış hızı, süre ve kanal kapasitesi hesaba katılmaz; resmî taşkın haritası yerine geçmez."


def _choices(d):
    return [(k, v) for k, v in d.items()]


def _sea(v, key="sea"):
    text = str(v[key]).strip().replace(",", ".")
    try:
        return float(text) if text else None
    except ValueError as exc:
        raise PaftaError("Deniz düzeyi bir sayı olmalı ya da boş bırakılmalı.") from exc


def _table(name, frame):
    return Layer(name, gpd.GeoDataFrame(frame, geometry=[None] * len(frame)))


def _level(v):
    found = flood._need(v["r"])
    text = str(v["level"]).strip().replace(",", ".")
    if not text:
        return v["r"].water if v["r"].water is not None else flood.suggest(found)[0]
    try:
        return float(text)
    except ValueError as exc:
        raise PaftaError("Su düzeyi bir sayı olmalı.") from exc


def _factor(v, key, name):
    if v[key + "map"] is not None:
        return v[key + "map"]
    if v[key] <= 0:
        raise PaftaError(f"{name} değerini yaz ya da rasterini seç. Bu değer bölgeye göre değişir, bu yüzden hazır değer konmadı.")
    return v[key]


def _erosion(v, path):
    c = v["cmap"] if v["cmap"] is not None else v["c"] if v["c"] > 0 else None
    return risk.soil_loss(v["ls"], path, _factor(v, "r", "Yağış (R)"), _factor(v, "k", "Toprak (K)"), c, v["p"], v["ndvi"], v["out"] == "sınıf")


def _landslide(v, path):
    out, table, rows = risk.landslide(v["factors"], v["slides"], path, v["method"], int(v["bins"]), v["test"], v["out"] == "sınıf")
    found = pd.DataFrame({"ölçü": [r[0] for r in rows], "değer": [round(float(r[1]), 3) for r in rows]})
    return out, _table("Heyelan etkenleri", table), _table("Heyelan doğruluğu", found)


def _levels(v):
    start, stop = v["start"], v["stop"]
    if stop <= start:
        _, start, stop, _ = flood.suggest(flood._need(v["r"]))
    step = v["step"] if v["step"] > 0 else max(.01, round((stop - start) / 20, 2))
    return _table("Su düzeyi çizelgesi", flood.levels(v["r"], start, stop, step, v["things"], v["amount"]))


OUT = ("out", "Sonuç", "choice", [("Değer haritası", "değer"), ("Sınıf haritası", "sınıf")])
RASTERS = {
    "landforms": ("Arazi biçimi", "Yer şekilleri (geomorfon)", "Araziyi zirve, sırt, yamaç, vadi gibi on yer şekline ayırır.",
                  [DEM, ("reach", "Bakış uzaklığı (m)", "number", 500.0), ("flat", "Düz sayılan açı (°)", "number", 1.0), ("skip", "Yakındaki pürüzü yok say (m)", "number", 0.0)],
                  lambda v, p: terrain.landforms(v["r"], p, v["reach"], v["flat"], v["skip"]), "yer_sekli", None),
    "flow_index": ("Arazi biçimi", "Islaklık, akarsu gücü ve LS", "Suyun nerede toplanacağını ya da aşındıracağını gösterir. LS, erozyon hesabının eğim çarpanıdır.",
                   [DEM, ("kind", "İndeks", "choice", _choices(terrain.FLOW)), ("longest", "LS: en uzun yamaç (m, 0 sınırsız)", "number", 120.0), SEA],
                   lambda v, p: terrain.flow_index(v["r"], p, v["kind"], _sea(v), v["longest"]), "indeks", "water"),
    "ruggedness": ("Arazi biçimi", "Engebelilik", "Her hücrenin sekiz komşusundan yükseklik farkı (m).", [DEM, ("kind", "Ölçü", "choice", _choices(terrain.ROUGH))],
                   lambda v, p: terrain.ruggedness(v["r"], p, v["kind"]), "engebe", "heat"),
    "rising": ("Su baskını", "Su baskını hazırla (deniz, göl, baraj)", "Su kaynağından yükselen suyun her yere hangi kotta ulaşacağını hesaplar. Sonra su düzeyi çubuğuyla istediğin kotu izlersin. " + NOTE,
               [DEM, ("source", "Su kaynağı (kıyı, göl, taşma noktası)", "vector", "Bütün alçak yerler"), ("now", "Bugünkü su kotu (denizin kendisini saymamak için)", "text", "")],
               lambda v, p: flood.rising(v["r"], p, v["source"], _sea(v, "now")), "baskin", None),
    "river": ("Su baskını", "Dere taşkını hazırla (HAND)", "Derenin yatağından kaç metre yükselince suyun nereye varacağını hesaplar. " + NOTE,
              [DEM, ("streams", "Akarsu katmanı", "vector", "Yükseklikten bul"), ("cells", "Akarsu için en az birikim (hücre)", "number", 1000.0), SEA],
              lambda v, p: flood.river(v["r"], p, int(v["cells"]), _sea(v), v["streams"]), "dere", None),
    "depth": ("Su baskını", "Su derinliği rasteri", "Seçilen düzeydeki su derinliğini metre olarak yazar.", [WATER, ("level", "Su düzeyi (boşsa ekrandaki)", "text", "")],
              lambda v, p: flood.depth(v["r"], p, _level(v)), "derinlik", "water"),
    "erosion": ("Erozyon ve heyelan", "Toprak kaybı (RUSLE)", "Yıllık toprak kaybı (ton/hektar) = R·K·LS·C·P. R ve K'yi bölgenin toprak ve yağış verisinden al. LS rasterini “Islaklık, akarsu gücü ve LS” aracı üretir.",
                [("ls", "LS rasteri", "raster", None), ("r", "Yağış çarpanı R (MJ·mm/ha·saat·yıl)", "number", 0.0), ("rmap", "R rasteri", "raster", "Yok, üstteki sayı"),
                 ("k", "Toprak çarpanı K (t·ha·saat/ha·MJ·mm)", "number", 0.0), ("kmap", "K rasteri", "raster", "Yok, üstteki sayı"),
                 ("ndvi", "Bitki örtüsü: NDVI rasteri", "raster", "Yok"), ("cmap", "Bitki örtüsü: C rasteri", "raster", "Yok"), ("c", "Bitki örtüsü: sabit C", "number", 0.2),
                 ("p", "Koruma önlemi çarpanı P", "number", 1.0), OUT], _erosion, "toprak_kaybi", "heat"),
    "landslide": ("Erozyon ve heyelan", "Heyelan duyarlılığı", "Bilinen heyelanlarla etkenler arasındaki ilişkiyi öğrenir ve bütün alana uygular. Başarıyı, öğrenmede kullanmadığı heyelanlarda ölçer (AUC: 0,5 rastgele, 1 kusursuz). Tarama amaçlıdır; zemin etüdü yerine geçmez.",
                  [("factors", "Etkenler (eğim, bakı, jeoloji…)", "rasters", None), ("slides", "Bilinen heyelanlar", "vector", None), ("method", "Yöntem", "choice", _choices(risk.METHODS)),
                   ("bins", "Etken başına sınıf", "number", 8.0), ("test", "Denetime ayrılan heyelan (%)", "number", 30.0), OUT], _landslide, "heyelan", "heat"),
}
TOOLS = {
    "ridges": ("Arazi biçimi", "Sırt çizgileri", "Komşu dere havzalarını ayıran su bölümü çizgilerini çıkarır.", [DEM, ("cells", "Ayrıntı: akarsu için en az birikim (hücre)", "number", 1000.0), SEA],
               lambda v: terrain.ridges(v["r"], int(v["cells"]), _sea(v))),
    "subbasins": ("Arazi biçimi", "Alt havzalar", "Akarsu ağının her parçasına su gönderen alanı çizer.", [DEM, ("cells", "Akarsu için en az birikim (hücre)", "number", 1000.0), SEA],
                  lambda v: terrain.subbasins(v["r"], int(v["cells"]), _sea(v))),
    "levels": ("Su baskını", "Su düzeyi çizelgesi", "Her düzey için su altında kalan alanı, hacmi ve etkilenen nesne sayısını yazar. Baraj için kot-alan-hacim çizelgesidir.",
               [WATER, ("start", "Başlangıç düzeyi (m)", "number", 0.0), ("stop", "Bitiş düzeyi (0: kendin seç)", "number", 0.0), ("step", "Adım (m, 0: kendin seç)", "number", 0.0),
                ("things", "Etkilenecek nesneler (bina, yol)", "vector", "Yok"), ("amount", "Toplanacak alan (nüfus gibi)", "number_field:things", "Yok")], _levels),
    "extent": ("Su baskını", "Su altında kalan alan", "Seçilen düzeydeki su yüzeyini alan olarak çizer.", [WATER, ("level", "Su düzeyi (boşsa ekrandaki)", "text", "")],
               lambda v: flood.extent(v["r"], _level(v))),
    "affected": ("Su baskını", "Etkilenen nesneler", "Suya değen bina, yol ya da parselleri; suyun ulaştığı düzey ve en büyük derinlikle listeler.",
                 [WATER, ("things", "Nesneler", "vector", None), ("level", "Su düzeyi (boşsa ekrandaki)", "text", "")], lambda v: flood.affected(v["r"], v["things"], _level(v))),
}
