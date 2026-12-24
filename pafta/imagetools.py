"""Görüntü araçlarının tanımları. Biçim rastertools.py ile aynıdır; "rasters" birden çok raster seçtirir."""
from . import core, imagery

R = ("r", "Görüntü", "raster", None)


def _choices(names):
    return [(n, n) for n in names]


_BANDS = [("blue", "Mavi bant no", "number", 1), ("green", "Yeşil bant no", "number", 2), ("red", "Kırmızı bant no", "number", 3),
          ("nir", "Yakın kızılötesi bant no", "number", 4), ("swir", "Kısa dalga kızılötesi bant no", "number", 5)]

TOOLS = {
    "index": ("Bantlar", "Bant indeksi (NDVI ve diğerleri)", "Yalnızca seçilen indeksin kullandığı bantlar okunur. Örnek: NDVI için kırmızı ve "
              "yakın kızılötesi. Yansıma çarpanı yalnızca SAVI ve EVI içindir; Sentinel-2 için 0,0001 yaz.",
              [R, ("kind", "İndeks", "choice", _choices(imagery.INDICES)), *_BANDS, ("scale", "Yansıma çarpanı", "number", 1.0)],
              lambda v, p: imagery.index(v["r"], p, v["kind"], v, v["scale"]), "indeks", "index"),
    "compose": ("Bantlar", "Bantları birleştir", "Seçilen rasterlerin bütün bantlarını, seçim sırasıyla tek dosyada toplar.",
                [("list", "Rasterler", "rasters", None)], lambda v, p: imagery.compose(v["list"], p), "bantlar", None),
    "extract": ("Bantlar", "Bant seç ve sırala", "", [R, ("text", "Bant numaraları", "text", "3, 2, 1")],
                lambda v, p: imagery.extract(v["r"], p, v["text"]), "secim", None),
    "pca": ("Bantlar", "Temel bileşenler", "Bantlardaki ortak bilgiyi az sayıda banda sıkıştırır.",
            [R, ("count", "Bileşen sayısı", "number", 3)], lambda v, p: imagery.pca(v["r"], p, v["count"]), "bilesen", None),
    "mosaic": ("Birleştir ve iyileştir", "Mozaik", "Komşu görüntüleri tek görüntüde birleştirir. Listede üstte olan öndedir.",
               [("list", "Görüntüler", "rasters", None), ("method", "Örtüşen yerde", "choice", _choices(imagery.MOSAIC))],
               lambda v, p: imagery.mosaic(v["list"], p, v["method"]), "mozaik", None),
    "pansharpen": ("Birleştir ve iyileştir", "Keskinleştir (pankromatik)", "Renkli görüntüyü daha ayrıntılı tek bantlı görüntüyle keskinleştirir.",
                   [("r", "Renkli görüntü", "raster", None), ("pan", "Pankromatik görüntü", "raster", None)],
                   lambda v, p: imagery.pansharpen(v["r"], v["pan"], p), "keskin", None),
    "convolve": ("Birleştir ve iyileştir", "Görüntü süzgeci", "", [R, ("kind", "Süzgeç", "choice", _choices(imagery.KERNELS))],
                 lambda v, p: imagery.convolve(v["r"], p, v["kind"]), "suzgec", None),
    "change": ("Sınıflandır", "Değişim algıla", "İki tarihin ilk bantlarını karşılaştırır; azalan ve artan yerleri işaretler. "
               "İndeks rasterleriyle (NDVI gibi) kullanmak uygundur.",
               [("r", "Önceki", "raster", None), ("after", "Sonraki", "raster", None), ("threshold", "Eşik (standart sapma)", "number", 2.0)],
               lambda v, p: imagery.change(v["r"], v["after"], p, v["threshold"]), "degisim", None),
    "cluster": ("Sınıflandır", "Eğitimsiz sınıflandır", "Benzer pikselleri kendiliğinden gruplar. Sınıf adlarını sonra Görünüm penceresinden verebilirsin.",
                [R, ("classes", "Sınıf sayısı", "number", 6)], lambda v, p: imagery.cluster(v["r"], p, v["classes"]), "kume", None),
    "classify": ("Sınıflandır", "Eğitimli sınıflandır", "Her sınıf için görüntü üzerinde birkaç örnek alan çiz ve sınıf adını bir alana yaz.",
                 [R, ("v", "Örnek alanlar", "vector", None), ("field", "Sınıf alanı", "field", None),
                  ("method", "Yöntem", "choice", _choices(imagery.CLASSIFIERS))],
                 lambda v, p: imagery.classify(v["r"], p, v["v"], v["field"], v["method"]), "sinif", None),
    "accuracy": ("Sınıflandır", "Doğruluk değerlendir", "Hata matrisi, genel doğruluk ve kappa. Eğitimde kullanmadığın örneklerle denetle.",
                 [("r", "Sınıflı raster", "raster", None), ("v", "Gerçek sınıflar", "vector", None), ("field", "Sınıf alanı", "field", None)],
                 lambda v, p: imagery.accuracy(v["r"], v["v"], v["field"]), None, None),
    "segment": ("Sınıflandır", "Görüntüyü parçala", "Benzer komşu pikselleri alanlara çevirir.",
                [R, ("size", "Ortalama parça boyutu (piksel)", "number", 200), ("compact", "Düzgünlük (1-100)", "number", 10)],
                lambda v, p: imagery.segment(v["r"], v["size"], v["compact"]), None, None),
    "infer": ("Sınıflandır", "Derin öğrenme (ONNX)", "Eğitilmiş bir bölütleme modelini çalıştırır. Model (1, bant, satır, sütun) alıp "
              "(1, sınıf, satır, sütun) vermelidir.",
              [R, ("model", "Model dosyası (.onnx)", "text", ""), ("scale", "Piksel çarpanı", "number", round(1 / 255, 8)),
               ("names", "Sınıf adları (virgülle)", "text", "")],
              lambda v, p: imagery.infer(v["r"], p, v["model"].strip().strip('"'), v["scale"], v["names"]), "derin", None),
    "ortho": ("Konumlandır", "Ortofoto (RPC)", "RPC katsayılı uydu görüntüsünü yükseklik verisiyle araziye oturtur.",
              [("r", "Uydu görüntüsü", "raster", None), ("dem", "Yükseklik rasteri", "raster", "Düz arazi say"), ("crs", "Hedef EPSG kodu", "text", "5254"),
               ("cell", "Hücre boyutu (0: kendiliğinden)", "number", 0.0)],
              lambda v, p: imagery.orthorectify(v["r"], p, v["dem"], core.parse_crs(v["crs"]), v["cell"]), "orto", None),
}
