"""Raster araçlarının tanımları: menü, form ve çalıştırma bilgisi.

Alan türleri: raster, points, polygons, vector, fieldof (sayısal alan), rasters (tüm rasterler) ve FormDialog türleri.
`fn(v, path)`; path yalnızca raster üreten araçlarda (out dolu) verilir."""
import os
from pathlib import Path

from . import core, raster

R = ("r", "Raster", "raster", None)
DEM = ("r", "Yükseklik rasteri", "raster", None)
CELL = ("cell", "Hücre boyutu (harita birimi)", "cell", None)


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
    "accumulation": ("Hidroloji", "Akış birikimi", "Her hücreye suyu ulaşan hücre sayısı.", [DEM],
                     lambda v, p: raster.flow_accumulation(v["r"], p), "birikim", "water"),
    "streams": ("Hidroloji", "Akarsu ağı", "Strahler derecesiyle akarsu çizgileri üretir.",
                [DEM, ("cells", "En az birikim (hücre)", "number", 1000)],
                lambda v, p: raster.streams(v["r"], v["cells"]), None, None),
    "watershed": ("Hidroloji", "Su toplama havzası", "Her çıkış noktasına su gönderen alanı çizer.",
                  [DEM, ("v", "Çıkış noktaları", "points", None), ("snap", "Akarsuya yakalama (hücre)", "number", 3)],
                  lambda v, p: raster.watershed(v["r"], v["v"], int(v["snap"])), None, None),

    "interpolate": ("Yüzey ve uzaklık", "Noktalardan yüzey (enterpolasyon)", "",
                    [("v", "Nokta katmanı", "points", None), ("field", "Değer alanı", "fieldof", None), CELL,
                     ("method", "Yöntem", "choice", _choices(raster.INTERPOLATION)),
                     ("power", "IDW üssü", "number", 2.0), ("n", "Komşu sayısı", "number", 12)],
                    lambda v, p: raster.interpolate(v["v"], p, v["field"], v["cell"], v["method"], v["power"], int(v["n"])),
                    "yuzey", "value"),
    "density": ("Yüzey ve uzaklık", "Nokta yoğunluğu", "Kilometrekare başına yoğunluk.",
                [("v", "Nokta katmanı", "points", None), CELL, ("radius", "Arama yarıçapı", "number", 1000.0),
                 ("field", "Ağırlık alanı", "fieldof", "Her nokta 1 sayılsın")],
                lambda v, p: raster.density(v["v"], p, v["cell"], v["radius"], v["field"]), "yogunluk", "slope"),
    "distance": ("Yüzey ve uzaklık", "Uzaklık yüzeyi", "Her hücreye en yakın nesneye olan düz uzaklığı yazar.",
                 [("v", "Katman", "vector", None), CELL, ("margin", "Çevre payı", "number", 1000.0)],
                 lambda v, p: raster.distance(v["v"], p, v["cell"], v["margin"]), "uzaklik", "value"),
    "cost": ("Yüzey ve uzaklık", "Maliyet uzaklığı ve en ucuz yol", "Maliyet rasterinde boş hücrelerden geçilmez. "
             "Hedef katmanı seçilirse yollar ayrı katman olarak eklenir.",
             [("r", "Maliyet rasteri", "raster", None), ("v", "Başlangıç katmanı", "vector", None),
              ("t", "Hedef katmanı", "vector", "Hedef yok")],
             lambda v, p: raster.cost_distance(v["r"], v["v"], p, v["t"]), "maliyet", "value"),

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
                  [("v", "Katman", "vector", None), ("field", "Değer alanı", "fieldof", None), CELL],
                  lambda v, p: raster.rasterize(v["v"], p, v["field"], v["cell"]), "raster", "value"),
}

RAMPS = {"slope": ("Sıcak", False), "water": ("Mavi", False), "value": ("Algısal", False)}


def free_path(folder, stem):
    """Kullanılmayan bir .tif adı."""
    n, path = 1, Path(folder) / f"{stem}.tif"
    while path.exists():
        n += 1
        path = Path(folder) / f"{stem}_{n}.tif"
    return str(path)


def execute(key, values, path=None):
    """Aracı çalıştırır, katman listesi döndürür. Yarım kalan çıktı var olan dosyanın yerini almaz."""
    _, title, _, _, fn, suffix, ramp = TOOLS[key]
    source = values.get("r") or values.get("v")
    base = f"{source.name} - {title}" if source else title
    if not suffix:
        gdf = fn(values, None)
        if not len(gdf):
            raise core.PaftaError("Sonuç boş: bu ayarlarla hiç nesne oluşmadı.")
        return [core.Layer(base, gdf)]
    final = Path(path)
    if final.suffix.lower() not in (".tif", ".tiff"):
        final = final.with_name(final.name + ".tif")
    if not final.parent.is_dir():
        raise core.PaftaError(f"Klasör yok: {final.parent}")
    for layer in [x for x in values.values() if isinstance(x, core.Layer)] + list(values.get("rasters", [])):
        if layer.raster and not layer.online and Path(layer.raster).resolve() == final.resolve():
            raise core.PaftaError("Çıktı, girdi rasterinin üzerine yazılamaz. Başka bir ad seç.")
    part = final.with_name(f".{final.stem}.{os.getpid()}.tif")
    try:
        result = fn(values, str(part))
        extra = None
        if isinstance(result, tuple):
            result, extra = result
        os.replace(part, final)
    except OSError as exc:
        raise core.PaftaError(f"Çıktı yazılamadı: {final}\n{exc}") from exc
    finally:
        part.unlink(missing_ok=True)
        Path(f"{part}.aux.xml").unlink(missing_ok=True)
    out = core.open_raster(final)
    out.name = base if not values.get("rasters") else final.stem
    if ramp:
        out.raster_ramp, out.raster_reverse = RAMPS[ramp]
    layers = [out]
    if extra is not None and len(extra):
        layers.append(core.Layer(f"{source.name} - En ucuz yol", extra))
    return layers
