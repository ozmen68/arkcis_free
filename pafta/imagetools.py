"""Görüntü araçlarının tanımları. Biçim rastertools.py ile aynıdır; "rasters" birden çok raster seçtirir."""
from . import classtools, core, deep, imagery, zoo

R = ("r", "Görüntü", "raster", None)


def _choices(names):
    return [(n, n) for n in names]


def _by_class(gdf, name):
    out = core.Layer(name, gdf)
    if len(gdf):
        out.cat_field, out.fill, out.width = "sınıf", 0.35, 1.5
        out.cats = [[n, imagery.COLORS[i % len(imagery.COLORS)]] for i, n in enumerate(sorted(gdf["sınıf"].dropna().astype(str).unique()))]
    return out


def _with_table(result, name):
    return result[0], core.Layer(name, result[1])


def _object_check(v):
    table, marks = deep.object_accuracy(v["v"], v["truth"], v["found_field"], v["field"], v["limit"])
    out = core.Layer("Doğru, yanlış ve kaçan nesneler", marks)
    out.cat_field, out.cats, out.opacity = "durum", [["doğru", "#2e8b57"], ["yanlış", "#d7301f"], ["kaçan", "#e8a317"]], 0.6
    return [core.Layer("Nesne algılama doğruluğu", table), out]


def _band_list(text):
    try:
        got = [int(b) for b in str(text).replace(";", ",").split(",") if b.strip()]
    except ValueError:
        raise core.PaftaError("Bant numaralarını virgülle yaz. Örnek: 1, 2, 3") from None
    if len(got) != 3 or min(got) < 1:
        raise core.PaftaError("Kırmızı, yeşil ve mavi için üç bant numarası yaz. Örnek: 1, 2, 3")
    return got


def _trees(v):
    bands, crown = _band_list(v["bands"]), v["shape"] == "taç sınırı"
    model = zoo.path("agac")
    if crown:
        zoo.path("sinir")      # eksikse uzun hesaptan önce söylensin
    say = lambda t: core.progress[0](t)
    got = deep.detect(v["r"], model, v["confidence"], "kutu", cell=v["cell"], area=v["area"], bands=bands, report=say)
    if crown and len(got):
        from . import outline
        got, _ = outline.refine(v["r"], core.Layer("ağaçlar", got), bands=bands, report=say)
    return _by_class(got, v["r"].name + " - ağaçlar")


def _outlines(v):
    from . import outline
    got, lost = outline.refine(v["r"], v["v"], v["width"], _band_list(v["bands"]), lambda t: core.progress[0](t))
    return core.Layer(v["v"].name + " - sınırlar" + (f" ({lost} nesne çıkarılamadı)" if lost else ""), got)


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
                  ("method", "Yöntem", "choice", _choices(imagery.CLASSIFIERS)), ("other", "Uygulanacak görüntü", "raster", "Aynı görüntü")],
                 lambda v, p: imagery.classify(v["r"], p, v["v"], v["field"], v["method"], v["other"]), "sinif", None),
    "separability": ("Sınıflandır", "Örnek alanları incele", "Sınıfların görüntüde ne kadar ayrıldığını ölçer (Jeffries-Matusita, 0-2). 1,2'nin altındaki çiftler birbirine karışır.",
                     [R, ("v", "Örnek alanlar", "vector", None), ("field", "Sınıf alanı", "field", None)],
                     lambda v, p: classtools.separability(v["r"], v["v"], v["field"]), None, None),
    "classify_objects": ("Sınıflandır", "Parçaları sınıflandır (nesne tabanlı)", "Önce “Görüntüyü parçala” ile parça üret. Renk, doku ve biçimden öğrenir; her sınıftan en az iki parçayı örnekle.",
                         [R, ("seg", "Parçalar", "polygons", None), ("v", "Örnek alanlar", "vector", None), ("field", "Sınıf alanı", "field:v", None),
                          ("method", "Yöntem", "choice", _choices(imagery.CLASSIFIERS))],
                         lambda v, p: _by_class(classtools.classify_objects(v["r"], v["seg"], v["v"], v["field"], v["method"]), v["seg"].name + " - sınıflı"), None, None),
    "class_clean": ("Sınıflı raster", "Sınıflı rasteri temizle", "Tek tük pikselleri çevresindeki çoğunluğa, küçük parçaları komşu sınıfa katar.",
                    [("r", "Sınıflı raster", "raster", None), ("window", "Süzgeç genişliği (tek sayı, 1: süzme)", "number", 3), ("small", "En küçük parça (hücre, 0: elemesin)", "number", 0)],
                    lambda v, p: classtools.clean(v["r"], p, v["window"], v["small"]), "temiz", None),
    "class_merge": ("Sınıflı raster", "Sınıfları birleştir", "Eski ve yeni adları yaz. Örnek: Çam = Orman, Meşe = Orman",
                    [("r", "Sınıflı raster", "raster", None), ("text", "Eski = yeni", "text", "")], lambda v, p: classtools.merge(v["r"], p, v["text"]), "birlesik", None),
    "class_correct": ("Sınıflı raster", "Sınıfları elle düzelt", "Yanlış yerlerin üzerine alan çiz ve doğru sınıfı bir alana yaz.",
                      [("r", "Sınıflı raster", "raster", None), ("v", "Düzeltme alanları", "polygons", None), ("field", "Sınıf alanı", "field", None)],
                      lambda v, p: classtools.correct(v["r"], p, v["v"], v["field"]), "duzeltilmis", None),
    "class_areas": ("Sınıflı raster", "Sınıf alanları", "Her sınıfın alanını hektar, km² ve yüzde olarak verir.", [("r", "Sınıflı raster", "raster", None)],
                    lambda v, p: classtools.areas(v["r"]), None, None),
    "class_changes": ("Sınıflı raster", "Sınıf değişimi", "İki tarihin sınıflı rasterinden neyin neye dönüştüğünü haritalar; hektar matrisi verir.",
                      [("r", "Sınıflı raster (önceki)", "raster", None), ("after", "Sınıflı raster (sonraki)", "raster", None)],
                      lambda v, p: _with_table(classtools.changes(v["r"], v["after"], p), "Değişim matrisi (ha)"), "sinif_degisimi", None),
    "check_points": ("Sınıflandır", "Denetim noktası üret", "Sınıflı rasterin üzerine rastgele nokta koyar. `gerçek` alanını görüntüye bakarak doldur, sonra “Doğruluk değerlendir” aracında kullan.",
                     [("r", "Sınıflı raster", "raster", None), ("count", "Nokta sayısı", "number", 300),
                      ("how", "Dağılım", "choice", _choices(("sınıf alanıyla orantılı", "her sınıfa eşit", "tamamen rastgele")))],
                     lambda v, p: classtools.check_points(v["r"], v["count"], v["how"]), None, None),
    "accuracy": ("Sınıflandır", "Doğruluk değerlendir", "Hata matrisi, genel doğruluk ve kappa. Eğitimde kullanmadığın örneklerle denetle.",
                 [("r", "Sınıflı raster", "raster", None), ("v", "Gerçek sınıflar", "vector", None), ("field", "Sınıf alanı", "field", None)],
                 lambda v, p: imagery.accuracy(v["r"], v["v"], v["field"]), None, None),
    "segment": ("Sınıflandır", "Görüntüyü parçala", "Benzer komşu pikselleri alanlara çevirir.",
                [R, ("size", "Ortalama parça boyutu (piksel)", "number", 200), ("compact", "Düzgünlük (1-100)", "number", 10)],
                lambda v, p: imagery.segment(v["r"], v["size"], v["compact"]), None, None),
    "detect": ("Derin öğrenme", "Nesne algıla", "Pafta'da eğitilen nesne modelini ya da YOLO (ONNX) modelini çalıştırır. Güven 0 ise eğitimde bulunan en iyi eşik kullanılır. "
               "Hücre boyutu YOLO içindir: modelin eğitildiği görüntünün hücresini yaz.",
               [R, ("model", "Model dosyası", "open", "Model (*.onnx)"), ("confidence", "En az güven (%)", "number", 0.0), ("shape", "Sonuç", "choice", _choices(deep.SHAPES)),
                ("area", "Çalışma alanı", "polygons", "Bütün görüntü"), ("cell", "Hücre (m, 0: kendiliğinden)", "number", 0.0), ("names", "Sınıf adları (yabancı model, virgülle)", "text", "")],
               lambda v, p: _by_class(deep.detect(v["r"], v["model"], v["confidence"], v["shape"], v["names"], v["cell"], area=v["area"], report=lambda t: core.progress[0](t)),
                                      v["r"].name + " - nesneler"), None, None),
    "pixels": ("Derin öğrenme", "Piksel sınıflandır", "Pafta'da eğitilen piksel modelini çalıştırır. Bantlar ve hücre boyutu modelden okunur.",
               [R, ("model", "Model dosyası", "open", "Pafta modeli (*.onnx)"), ("confidence", "En az güven (%)", "number", 0.0)],
               lambda v, p: deep.pixels(v["r"], p, v["model"], v["confidence"], report=lambda t: core.progress[0](t)), "derin", None),
    "land": ("Derin öğrenme", "Hazır model: arazi örtüsü", "Örnek gerekmez. Renkli hava ya da drone görüntüsünden bina, yol, su, ağaç ve tarım dahil 15 sınıf çıkarır (IGN Fransa, FLAIR). "
             "Model ilk kullanımda Görüntü > Hazır model kütüphanesi'nden indirilir.",
             [R, ("bands", "Kırmızı, yeşil, mavi bantlar", "text", "1, 2, 3"), ("confidence", "En az güven (%)", "number", 0.0)],
             lambda v, p: deep.pixels(v["r"], p, zoo.path("arazi"), v["confidence"], bands=_band_list(v["bands"]), report=lambda t: core.progress[0](t)), "arazi", None),
    "trees": ("Derin öğrenme", "Hazır model: ağaç bul", "Örnek gerekmez. Renkli hava ya da drone görüntüsünde ağaçları tek tek bulur (Weecology, DeepForest). İstersen kutular ağacın gerçek sınırına çevrilir; "
              "bunun için tıklayarak sınır modeli de inmiş olmalı.",
              [R, ("bands", "Kırmızı, yeşil, mavi bantlar", "text", "1, 2, 3"), ("confidence", "En az güven (%, 0: 30)", "number", 0.0), ("area", "Çalışma alanı", "polygons", "Bütün görüntü"),
               ("shape", "Sonuç", "choice", _choices(("kutu", "taç sınırı"))), ("cell", "Hücre (m, 0: 10 cm)", "number", 0.0)],
              lambda v, p: _trees(v), None, None),
    "outline": ("Derin öğrenme", "Hazır model: nesne sınırlarını çıkar", "Kutu, kaba alan ya da nokta katmanındaki her nesnenin sınırını görüntüden çıkarır (Meta, SAM 2.1). Öznitelikler korunur.",
                [R, ("v", "Kutular, alanlar ya da noktalar", "vector", None), ("bands", "Kırmızı, yeşil, mavi bantlar", "text", "1, 2, 3"),
                 ("width", "Noktalar için yaklaşık nesne boyu (m, 0: kendiliğinden)", "number", 0.0)],
                lambda v, p: _outlines(v), None, None),
    "object_accuracy": ("Derin öğrenme", "Nesne algılama doğruluğu", "Bulunan nesneleri elle çizilmiş gerçeklerle eşler; kesinlik, duyarlılık, F1 ve ortalama kesinlik verir. "
                        "Gerçekler nokta ise içine düştüğü nesne doğru sayılır.",
                        [("v", "Bulunan nesneler", "polygons", None), ("truth", "Gerçek nesneler", "vector", None), ("found_field", "Bulunanın sınıfı", "field:v", "Hepsi tek sınıf"),
                         ("field", "Gerçeğin sınıfı", "field:truth", "Hepsi tek sınıf"), ("limit", "En az örtüşme (%)", "number", 50.0)],
                        lambda v, p: _object_check(v), None, None),
    "infer": ("Derin öğrenme", "Hazır bölütleme modeli (ONNX)", "Başka yazılımda eğitilmiş bölütleme modelini çalıştırır. Model (1, bant, satır, sütun) alıp "
              "(1, sınıf, satır, sütun) vermelidir.",
              [R, ("model", "Model dosyası", "open", "Model (*.onnx)"), ("scale", "Piksel çarpanı", "number", round(1 / 255, 8)),
               ("names", "Sınıf adları (virgülle)", "text", "")],
              lambda v, p: imagery.infer(v["r"], p, v["model"].strip().strip('"'), v["scale"], v["names"]), "derin", None),
    "ortho": ("Konumlandır", "Ortofoto (RPC)", "RPC katsayılı uydu görüntüsünü yükseklik verisiyle araziye oturtur.",
              [("r", "Uydu görüntüsü", "raster", None), ("dem", "Yükseklik rasteri", "raster", "Düz arazi say"), ("crs", "Hedef EPSG kodu", "text", "5254"),
               ("cell", "Hücre boyutu (0: kendiliğinden)", "number", 0.0)],
              lambda v, p: imagery.orthorectify(v["r"], p, v["dem"], core.parse_crs(v["crs"]), v["cell"]), "orto", None),
}
