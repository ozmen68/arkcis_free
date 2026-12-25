"""Raster araçlarının tanımları: menü, form ve çalıştırma bilgisi.

Alan türleri tools.py içinde açıklanır. `fn(v, path)`; path yalnızca raster üreten araçlarda verilir."""
from . import climate, core, heights, raster

R = ("r", "Raster", "raster", None)
DEM = ("r", "Yükseklik rasteri", "raster", None)
SEA = ("sea", "Deniz düzeyi (bu yükseklik ve altı denizdir; boş: deniz yok)", "text", "")
CELL = ("cell", "Hücre boyutu (harita birimi)", "cell", None)


def _sea(v):
    text = v["sea"].strip()
    try:
        return core.to_float(text) if text else None
    except ValueError:
        raise core.PaftaError(f"Deniz düzeyi sayı olmalı: {text}") from None


def _choices(names):
    return [(n, n) for n in names]


# anahtar: (grup, başlık, açıklama, alanlar, işlev, çıktı eki, renk rampası)
TOOLS = {
    "calculate": ("Hesap", "Raster hesaplayıcı", "", [("text", "Formül", "formula", "")],
                  lambda v, p: raster.calculate(v["text"], v["rasters"], p), "hesap", None),
    "reclassify": ("Hesap", "Yeniden sınıflandır", "Her satıra bir kural yaz: “0 - 10 = 1”, “5 = 2” ya da “100 - * = yok”. "
                   "Alt sınır dahil, üst sınır hariçtir.", [R, ("text", "Kurallar", "lines", "0 - 100 = 1\n100 - * = 2")],
                   lambda v, p: raster.reclassify(v["r"], p, v["text"]), "sinif", None),
    "focal": ("Hesap", "Komşuluk istatistiği", "Her hücreye çevresindeki hücrelerin istatistiğini yazar.",
              [R, ("stat", "İstatistik", "choice", _choices(raster.FOCAL)), ("radius", "Yarıçap (hücre)", "number", 1),
               ("circle", "Daire biçimli pencere", "check", False)],
              lambda v, p: raster.focal(v["r"], p, v["stat"], v["radius"], v["circle"]), "komsuluk", None),
    "zonal": ("Hesap", "Bölge istatistiği", "Her alan için raster değerlerinin sayı, ortalama, en küçük, en büyük, toplam ve "
              "standart sapmasını tabloya ekler.", [R, ("v", "Alan katmanı", "polygons", None)],
              lambda v, p: raster.zonal(v["r"], v["v"]), None, None),
    "sample": ("Hesap", "Noktalara değer aktar", "Noktanın düştüğü hücrenin değerini tabloya ekler.",
               [R, ("v", "Nokta katmanı", "points", None)], lambda v, p: raster.sample(v["r"], v["v"]), None, None),

    "download": ("Arazi", "Yükseklik verisi indir", "Çalışma alanının yükseklik rasterini internetten alır (Copernicus 30 m, bütün dünya). Ağaç ve bina yükseklikleri dahildir.",
                 [("area", "Çalışma alanı", "polygons", None), ("cell", "Hücre (m)", "number", 30.0)], lambda v, p: heights.fetch(v["area"], p, v["cell"], core.progress[0]), "yukseklik", "terrain"),
    "slope": ("Arazi", "Eğim", "", [DEM, ("unit", "Birim", "choice", _choices(("derece", "yüzde"))),
                                    ("z", "Yükseklik çarpanı", "number", 1.0)],
              lambda v, p: raster.slope(v["r"], p, v["unit"], v["z"]), "egim", "slope"),
    "aspect": ("Arazi", "Bakı", "Yamacın baktığı yön: 0 kuzey, 90 doğu, 180 güney, 270 batı, -1 düz.", [DEM],
               lambda v, p: raster.aspect(v["r"], p), "baki", None),
    "hillshade": ("Arazi", "Gölgeli kabartma", "", [DEM, ("azimuth", "Işık yönü (derece)", "number", 315.0),
                                                     ("altitude", "Işık yüksekliği (derece)", "number", 45.0),
                                                     ("z", "Yükseklik çarpanı", "number", 1.0),
                                                     ("multi", "Çok yönlü ışık", "check", False)],
                  lambda v, p: raster.hillshade(v["r"], p, v["azimuth"], v["altitude"], v["z"], v["multi"]), "kabartma", None),
    "curvature": ("Arazi", "Eğrilik", "Pozitif değer sırt, negatif değer çukurdur.", [DEM],
                  lambda v, p: raster.curvature(v["r"], p), "egrilik", None),
    "contours": ("Arazi", "Eş yükselti eğrileri", "Her beşinci eğri “ana_eğri” alanında işaretlenir.",
                 [DEM, ("interval", "Aralık", "number", 10.0), ("base", "Başlangıç yüksekliği", "number", 0.0),
                  ("smooth", "Yumuşatma (hücre)", "number", 0.0)],
                 lambda v, p: raster.contours(v["r"], v["interval"], v["base"], v["smooth"]), None, None),

    "fill": ("Hidroloji", "Çukurları doldur", "Kapalı çukurları taşma düzeyine kadar doldurur.", [DEM],
             lambda v, p: raster.fill_sinks(v["r"], p), "dolu", None),
    "direction": ("Hidroloji", "Akış yönü", "Kodlar: 1 doğu, 2 güneydoğu, 4 güney, 8 güneybatı, 16 batı, 32 kuzeybatı, "
                  "64 kuzey, 128 kuzeydoğu. Çukurlar kendiliğinden doldurulur.", [DEM],
                  lambda v, p: raster.flow_direction(v["r"], p), "akis_yonu", None),
    "accumulation": ("Hidroloji", "Akış birikimi", "Her hücreye suyu ulaşan hücre sayısı.", [DEM, SEA],
                     lambda v, p: raster.flow_accumulation(v["r"], p, _sea(v)), "birikim", "water"),
    "streams": ("Hidroloji", "Akarsu ağı", "Strahler derecesiyle akarsu çizgileri üretir.",
                [DEM, ("cells", "En az birikim (hücre)", "number", 1000), SEA],
                lambda v, p: raster.streams(v["r"], v["cells"], _sea(v)), None, None),
    "watershed": ("Hidroloji", "Su toplama havzası", "Her çıkış noktasına su gönderen alanı çizer.",
                  [DEM, ("v", "Çıkış noktaları", "points", None), ("snap", "Akarsuya yakalama (hücre)", "number", 3), SEA],
                  lambda v, p: raster.watershed(v["r"], v["v"], int(v["snap"]), _sea(v)), None, None),

    "interpolate": ("Yüzey ve uzaklık", "Noktalardan yüzey (enterpolasyon)", "",
                    [("v", "Nokta katmanı", "points", None), ("field", "Değer alanı", "number_field", None), CELL,
                     ("method", "Yöntem", "choice", _choices(raster.INTERPOLATION)),
                     ("power", "IDW üssü", "number", 2.0), ("n", "Komşu sayısı", "number", 12)],
                    lambda v, p: raster.interpolate(v["v"], p, v["field"], v["cell"], v["method"], v["power"], int(v["n"])),
                    "yuzey", "value"),
    "density": ("Yüzey ve uzaklık", "Nokta yoğunluğu", "Kilometrekare başına yoğunluk.",
                [("v", "Nokta katmanı", "points", None), CELL, ("radius", "Arama yarıçapı", "number", 1000.0),
                 ("field", "Ağırlık alanı", "number_field", "Her nokta 1 sayılsın")],
                lambda v, p: raster.density(v["v"], p, v["cell"], v["radius"], v["field"]), "yogunluk", "slope"),
    "distance": ("Yüzey ve uzaklık", "Uzaklık yüzeyi", "Her hücreye en yakın nesneye olan düz uzaklığı yazar.",
                 [("v", "Katman", "vector", None), CELL, ("margin", "Çevre payı", "number", 1000.0)],
                 lambda v, p: raster.distance(v["v"], p, v["cell"], v["margin"]), "uzaklik", "value"),
    "cost": ("Yüzey ve uzaklık", "Maliyet uzaklığı ve en ucuz yol", "Maliyet rasterinde boş hücrelerden geçilmez. "
             "Hedef katmanı seçilirse yollar ayrı katman olarak eklenir.",
             [("r", "Maliyet rasteri", "raster", None), ("v", "Başlangıç katmanı", "vector", None),
              ("t", "Hedef katmanı", "vector", "Hedef yok")],
             lambda v, p: raster.cost_distance(v["r"], v["v"], p, v["t"]), "maliyet", "value"),

    "climate": ("İklim ve hava", "Döneme göre özetle", "Zamanlı rasterden (NetCDF ya da GRIB) her gün, ay, mevsim ya da yıl için bir harita üretir. Mevsimler aralıkta başlar: Kış 2024, Aralık 2023 - Şubat 2024'tür.",
                [("r", "Zamanlı raster", "raster", None), ("period", "Dönem", "choice", _choices(climate.PERIODS)), ("how", "Değer", "choice", _choices(climate.HOW)),
                 ("anomaly", "Uzun yıllar ortalamasından farkını ver", "check", False)],
                lambda v, p: climate.summarize(v["r"], p, v["period"], v["how"], v["anomaly"], lambda t: core.progress[0](t)), "ozet", None),
    "climate_series": ("İklim ve hava", "Yerlerin zaman serisi", "Her yerin her tarihteki değerini tabloya yazar. Tabloyu Grafik penceresinde çizgi olarak çizebilirsin; alanlarda ortalama alınır.",
                       [("r", "Zamanlı raster", "raster", None), ("v", "Yerler", "vector", None), ("field", "Ad alanı", "field", "Sıra numarası")],
                       lambda v, p: core.Layer(v["r"].name + " - zaman serisi", climate.series(v["r"], v["v"], v["field"], lambda t: core.progress[0](t))), None, None),

    "clip": ("Dönüştür", "Rasteri kes", "", [R, ("v", "Sınır katmanı", "polygons", None)],
             lambda v, p: raster.clip(v["r"], p, v["v"]), "kesik", None),
    "warp": ("Dönüştür", "Raster dönüştür", "Koordinat sistemini ya da hücre boyutunu değiştirir. Boş bırakılan aynı kalır.",
             [R, ("crs", "Hedef EPSG kodu", "text", ""), ("cell", "Hücre boyutu (0: kendiliğinden)", "number", 0.0),
              ("method", "Yöntem", "choice", _choices(raster.METHODS))],
             lambda v, p: raster.warp(v["r"], p, core.parse_crs(v["crs"]) if v["crs"].strip() else None, v["cell"], v["method"]),
             "donusmus", None),
    "polygonize": ("Dönüştür", "Rasterden alana", "Aynı değerdeki komşu hücreleri alana çevirir. Tam sayılı, sınıflı rasterler içindir.",
                   [R, ("merge", "Aynı değerleri tek nesnede topla", "check", False)],
                   lambda v, p: raster.polygonize(v["r"], v["merge"]), None, None),
    "rasterize": ("Dönüştür", "Vektörden rastere", "",
                  [("v", "Katman", "vector", None), ("field", "Değer alanı", "number_field", None), CELL],
                  lambda v, p: raster.rasterize(v["v"], p, v["field"], v["cell"]), "raster", "value"),
}

RAMPS = {"slope": ("Sıcak", False), "water": ("Mavi", False), "value": ("Algısal", False), "index": ("Kırmızı-Yeşil", False),
         "terrain": ("Arazi", False), "heat": ("Sıcak", False), "diverging": ("Kırmızı-Mavi", False)}
