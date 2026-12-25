"""Görüntü araçlarının tanımları. Biçim rastertools.py ile aynıdır; "rasters" birden çok raster seçtirir."""
import re
from pathlib import Path

import geopandas as gpd
import numpy as np

from . import buildings, catalog, changes, classtools, core, deep, fields, imagery, insar, sar, satellite, spectra, spectrallib, wordfind, zoo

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


def _moving(v):
    out = core.Layer(v["r"].name + " - hareketli bölgeler", insar.zones(v["r"], v["limit"], v["least"]))
    out.cat_field, out.cats, out.opacity = "tür", [["çökme ya da uzaklaşma", "#a50026"], ["yükselme ya da yaklaşma", "#313695"]], 0.6
    return out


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


def _words(v):
    got = core.Layer(f"Bulunan: {v['text'].strip()}", wordfind.find(v["r"], v["text"], v["size"], v["confidence"], "sınır" if v["shape"].startswith("sınır") else "kare", v["area"], _band_list(v["bands"]), _say))
    got.color, got.opacity = "#d6409f", .55
    got.label_field = "nesne"
    return got


def _cars(v):
    got = deep.detect(v["r"], zoo.path("arac"), v["confidence"], "kutu", cell=v["cell"], area=v["area"], bands=_band_list(v["bands"]), report=lambda t: core.progress[0](t))
    if len(got):        # araç olamayacak kadar küçük kutular (tabela, bank, park işareti)
        got = got[np.maximum(got["en_m"], got["boy_m"]) >= v["least"]].reset_index(drop=True)
    return _by_class(got, v["r"].name + " - araçlar")


def _buildings(v):
    got = buildings.find(v["r"], zoo.path("bina"), v["confidence"], v["least"], v["split"] == "ayır", v["right"] == "dik açılı", v["area"], _band_list(v["bands"]), v["cell"],
                         lambda t: core.progress[0](t))
    out = core.Layer(v["r"].name + " - binalar", got)
    out.color, out.fill, out.width = "#e0a100", 0.3, 1.5
    return out


def _building_change(v):
    got = buildings.compare(v["before"], v["after"], zoo.path("bina"), v["confidence"], v["least"], v["slip"], v["area"], _band_list(v["bands"]), v["cell"], lambda t: core.progress[0](t))
    if v["show"] == "yalnızca değişenler":
        got = got[got["durum"] != "aynı"].reset_index(drop=True)
    out = core.Layer("Bina değişimi", got)
    out.cat_field, out.cats = "durum", [[k, c] for k, c in buildings.STATES.items() if k in set(got["durum"])]
    out.fill, out.width = .35, 1.8
    return out


def _outlines(v):
    from . import outline
    got, lost = outline.refine(v["r"], v["v"], v["width"], _band_list(v["bands"]), lambda t: core.progress[0](t))
    return core.Layer(v["v"].name + " - sınırlar" + (f" ({lost} nesne çıkarılamadı)" if lost else ""), got)


def _unmix(v, p):
    if v["v"] is not None and not v["field"]:
        raise core.PaftaError("Malzeme adlarının yazılı olduğu alanı seç.")
    return _spectral(spectra.unmix(v["r"], p, v["v"], v["field"], v["count"]), v["r"].name + " - malzeme tayfları")


def _series(v):
    table, brief = catalog.series(v["v"], v["kind"], v["start"], v["end"], v["name"], v["clear"], _say)
    return table, core.Layer(table.name + " - özet", gpd.GeoDataFrame(brief, geometry=[None] * len(brief)))


def _mosaic(v, p):
    area = catalog.region(v["area"])
    days = catalog.search(area, v["start"], v["end"], v["clouds"], 5, _say)
    return catalog.composite(days, area, p, int(v["most"]), v["cell"], report=_say)


def _say(text):
    core.progress[0](text)


def _change(v, p):
    """Şiddet rasteri, çıktının yanına kendi adıyla yazılır."""
    p = Path(p)
    stem = re.sub(r"^\.(.+)\.\d+$", r"\1", p.stem)
    second = next(q for q in (p.with_name(f"{stem}_siddet{i or ''}.tif") for i in range(999)) if not q.exists())
    try:
        return changes.detect(v["r"], v["after"], str(p), v["method"], v["strict"], v["least"], v["size"], second, _say)
    except Exception:
        second.unlink(missing_ok=True)
        raise


def _spectral(result, name):
    return result[0], core.Layer(name, result[1])


_META = ("scene", "Sahnenin metaveri dosyası", "open", "Landsat (*_MTL.txt) ya da Sentinel-2 (MTD_MSIL*.xml) (*.txt *.xml)")
_SAR = ("r", "Radar görüntüsü", "raster", None)
_START, _END = ("start", "Başlangıç tarihi", "text", "01.06.2025"), ("end", "Bitiş tarihi", "text", "31.08.2025")
_AREA = ("area", "Çalışma alanı", "polygons", None)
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
    "change_multi": ("Değişim", "Gelişmiş değişim algılama", "Aynı bantları taşıyan iki tarihin bütün bantlarını karşılaştırır. IR-MAD, iki görüntünün ışık ve pus farkından etkilenmez. "
                     "Radar için log oranını seç. Sınıflı haritanın yanında değişim şiddeti de çıkar. CVA genelde en sade haritayı verir.",
                     [("r", "Önceki", "raster", None), ("after", "Sonraki", "raster", None), ("method", "Yöntem", "choice", _choices((changes.METHODS[1], changes.METHODS[0], changes.METHODS[2]))), ("strict", "Kesinlik (%, 0: kendiliğinden)", "number", 99.9),
                      ("least", "En küçük değişim (piksel)", "number", 10.0), ("size", "Radar için pencere", "number", 5.0)], _change, "degisim", None),
    "equalize": ("Değişim", "Işınımı eşitle", "Sonraki görüntünün renklerini, değişmeyen yerlere bakarak öncekine uydurur. Tarihleri karşılaştırmadan ya da mozaikten önce yararlıdır.",
                 [("r", "Örnek alınacak görüntü", "raster", None), ("after", "Uydurulacak görüntü", "raster", None)], lambda v, p: changes.equalize(v["r"], v["after"], p), "esit", None),
    "trend": ("Değişim", "Zaman serisi eğilimi", "Dört ya da daha çok tarihte her pikselin artış ya da azalış eğilimini bulur (Mann-Kendall ve Sen eğimi). Listeyi eskiden yeniye sırala.",
              [("list", "Tarihler (eskiden yeniye)", "rasters", None), ("strict", "Anlamlılık (%)", "number", 95.0)], lambda v, p: changes.trend(v["list"], p, v["strict"]), "egilim", None),
    "clearest": ("Uydu arşivi", "En açık günü indir (Sentinel-2)", "Tarih aralığında alanda en az bulut olan günü bulur ve internetten indirir. Günlere bakarak seçmek için Görüntü > Uydu görüntüsü bul.",
                 [_AREA, _START, _END, ("kind", "Bantlar", "choice", _choices(catalog.KINDS)), ("mask", "Bulutlu yerleri boş bırak", "check", True), ("cell", "Hücre (m)", "number", 10.0)],
                 lambda v, p: catalog.clearest(catalog.region(v["area"]), v["start"], v["end"], p, v["kind"], v["mask"], v["cell"], _say), "sentinel2", None),
    "mosaic_clear": ("Uydu arşivi", "Bulutsuz görüntü (Sentinel-2)", "Tarih aralığındaki en açık günlerin bulutsuz piksellerini birleştirir. Her yerin değeri, o yerin açık günlerdeki ortancasıdır.",
                     [_AREA, _START, _END, ("clouds", "Günde en çok bulut (%)", "number", 70.0), ("most", "En çok gün", "number", 8), ("cell", "Hücre (m)", "number", 10.0)],
                     _mosaic, "bulutsuz", None),
    "series": ("Uydu arşivi", "İndeks zaman grafiği (Sentinel-2)", "Her tarla ya da nokta için indeksin günlere göre değerini uydu arşivinden ölçer ve grafiğini açar. “düzgün” sütunu bulut artıklarından arındırılmış eğridir.",
               [("v", "Tarlalar, alanlar ya da noktalar (en çok 50)", "vector", None), ("name", "Adı taşıyan alan", "field", "Sıra numarası"), ("kind", "İndeks", "choice", _choices(imagery.INDICES)),
                ("start", "Başlangıç tarihi", "text", "01.01.2025"), ("end", "Bitiş tarihi", "text", "31.12.2025"), ("clear", "Nesnenin en az açık kısmı (%)", "number", 70.0)],
               lambda v, p: _series(v), None, None),
    "fields": ("Uydu arşivi", "Hazır model: tarla sınırlarını çıkar", "Yalnızca alan ve yıl ister; yılın dört mevsimlik görüntüsünü arşivden kendisi alır ve tarlaları tek tek çizer (Fields of The World). Sonuç kadastro sınırı değildir.",
               [_AREA, ("year", "Yıl", "number", 2025), ("least", "En küçük tarla (m²)", "number", 1000.0)], lambda v, p: fields.find(v["area"], v["year"], v["least"], _say), None, None),
    "reflectance": ("Uydu hazırlama", "Atmosferik düzeltme (Landsat, Sentinel-2)", "İndirilen sahneyi tek dosyada yüzey yansımasına (0-1) çevirir; bulut ve gölgeyi boş bırakır. "
                    "Yüzey yansıması ürünlerinde (Landsat L2SP, Sentinel-2 L2A) yalnızca katsayılar uygulanır.",
                    [_META, ("method", "Yöntem", "choice", _choices(satellite.METHODS)), ("mask", "Bulut ve gölge", "choice", [("boş bırak", True), ("olduğu gibi bırak", False)]),
                     ("area", "Çalışma alanı", "polygons", "Bütün sahne")], lambda v, p: satellite.reflectance(v["scene"], p, v["method"], v["mask"], v["area"], _say), "yansima", None),
    "dark": ("Uydu hazırlama", "Karanlık nesne düzeltmesi (herhangi görüntü)", "Metaveri dosyası olmayan görüntüde pus etkisini azaltır: her banttaki en karanlık yerin yansıması %1 sayılır.",
             [R, ("gain", "Çarpan", "number", 1.0), ("offset", "Eklenen", "number", 0.0), ("sun", "Güneş yüksekliği (derece, 90: düzeltme yok)", "number", 90.0)],
             lambda v, p: satellite.dark_object(v["r"], p, v["gain"], v["offset"], v["sun"]), "duzeltilmis", None),
    "heat": ("Uydu hazırlama", "Yüzey sıcaklığı (Landsat)", "Isıl banttan yer yüzeyinin sıcaklığını °C olarak hesaplar; bitki örtüsüne göre yayma gücü düzeltilir.",
             [_META, ("mask", "Bulut ve gölge", "choice", [("boş bırak", True), ("olduğu gibi bırak", False)])], lambda v, p: satellite.temperature(v["scene"], p, v["mask"], _say), "sicaklik", None),
    "sharpen": ("Birleştir ve iyileştir", "Gelişmiş keskinleştirme", "Renkli görüntüye pankromatik bandın ayrıntısını ekler. Uyarlamalı Gram-Schmidt renkleri çoğu zaman en iyi korur.",
                [("r", "Renkli görüntü", "raster", None), ("pan", "Pankromatik görüntü", "raster", None), ("method", "Yöntem", "choice", _choices(satellite.SHARPEN))],
                lambda v, p: satellite.sharpen(v["r"], v["pan"], p, v["method"]), "keskin", None),
    "sharpen_check": ("Birleştir ve iyileştir", "Keskinleştirme kalitesi", "Sonucu aslıyla karşılaştırır: ERGAS ve renk açısı küçük, korelasyon 1'e yakın olmalı.",
                      [("r", "Renkli görüntü (aslı)", "raster", None), ("sharp", "Keskinleştirilmiş görüntü", "raster", None)],
                      lambda v, p: core.Layer("Keskinleştirme kalitesi", satellite.sharpen_quality(v["r"], v["sharp"])), None, None),
    "s1": ("Radar", "Sentinel-1 hazırla", "GRD ürününü kalibre eder, ısıl gürültüyü düşer ve haritaya oturtur. Zip'i aç, .SAFE klasöründeki manifest.safe dosyasını seç. "
           "Dağların kayması ve yamaç parlaklığı yükseklik verisiyle düzeltilir; raster seçmezsen Copernicus 30 m verisi internetten alınır.",
           [("scene", "manifest.safe", "open", "Sentinel-1 (manifest.safe)"), ("kind", "Değer", "choice", _choices(sar.KINDS)), ("cell", "Hücre (m)", "number", 20.0),
            ("area", "Çalışma alanı", "polygons", "Bütün görüntü"), ("relief", "Arazi düzeltmesi", "choice", _choices(sar.RELIEF)), ("dem", "Yükseklik rasteri (deniz seviyesinden)", "raster", "İnternetten al")],
           lambda v, p: sar.sentinel1(v["scene"], p, v["kind"], v["cell"], v["area"], relief=v["relief"], dem=v["dem"], report=_say), "radar", None),
    "despeckle": ("Radar", "Benek süz", "Radar görüntüsündeki tanecikli gürültüyü azaltır. Bakı sayısı 0 ise görüntüden bulunur.",
                  [_SAR, ("kind", "Süzgeç", "choice", [(k, k) for k in (sar.FILTERS[1], sar.FILTERS[0], *sar.FILTERS[2:])]), ("size", "Pencere (tek sayı)", "number", 7.0), ("looks", "Bakı sayısı", "number", 0.0)],
                  lambda v, p: sar.despeckle(v["r"], p, v["kind"], v["size"], v["looks"], _say), "suzulmus", None),
    "despeckle_time": ("Radar", "Çok tarihli benek süz", "Aynı yerin birden çok tarihini birlikte süzer; ayrıntı daha iyi korunur. Doğrusal güç değerleri ister; her tarih bir bant olur.",
                       [("list", "Tarihler", "rasters", None), ("size", "Pencere", "number", 7.0)], lambda v, p: sar.temporal(v["list"], p, v["size"]), "cok_tarih", None),
    "db": ("Radar", "dB'ye çevir", "", [_SAR, ("back", "Yön", "choice", [("doğrusal güçten dB'ye", False), ("dB'den doğrusal güce", True)])], lambda v, p: sar.decibel(v["r"], p, v["back"]), "db", None),
    "radar_mix": ("Radar", "Radar bileşimi ve bitki indeksi", "İki kutuplu görüntüden VV, VH, oran (dB) ve radar bitki indeksi bantlarını üretir; ilk üçü renkli gösterime uygundur.",
                  [_SAR], lambda v, p: sar.composite(v["r"], p), "bilesim", None),
    "water": ("Radar", "Su ve taşkın alanı", "Durgun su radar görüntüsünde karanlıktır. Eşik 0 ise görüntüden bulunur; kullanılan eşik dB olarak dosyada saklanır. Radar gölgesi ve asfalt da su sanılabilir.",
              [_SAR, ("band", "Bant (VV önerilir)", "number", 1.0), ("threshold", "Eşik (dB, 0: kendiliğinden)", "number", 0.0), ("least", "En küçük alan (piksel)", "number", 30.0)],
              lambda v, p: sar.water(v["r"], p, v["band"], v["threshold"], v["least"]), "su", None),
    "spectral_match": ("Hiperspektral", "Tayf eşleştirerek sınıflandır", "Her pikseli tayfı en çok benzeyen örnek sınıfa verir. Açı yöntemi gölge ve ışık farkından etkilenmez.",
                       [R, ("v", "Örnek alanlar", "vector", None), ("field", "Sınıf alanı", "field", None), ("method", "Ölçü", "choice", _choices(spectra.MATCH)), ("limit", "En büyük açı (derece) ya da fark, 0: sınırsız", "number", 0.0)],
                       lambda v, p: spectra.match(v["r"], p, v["v"], v["field"], v["method"], v["limit"]), "tayf", None),
    "spectral_seek": ("Hiperspektral", "Hedef malzeme ara", "Örneği verilen malzemenin her pikselde ne kadar bulunduğunu hesaplar; her sınıf bir bant olur, 1'e yakın değer güçlü eşleşmedir.",
                      [R, ("v", "Hedef örnekleri", "vector", None), ("field", "Ad alanı", "field", None), ("method", "Yöntem", "choice", _choices(spectra.SEEK))],
                      lambda v, p: spectra.seek(v["r"], p, v["v"], v["field"], v["method"]), "hedef", None),
    "library_map": ("Hiperspektral", "Tayf kitaplığıyla malzeme haritası", "Örnek gerekmez. Her pikselin ışık soğurma çukurlarını USGS kitaplığındaki mineral, bitki ve insan yapımı örneklerle karşılaştırır. "
                    "Dalga boyu bilgisi olan, atmosferi düzeltilmiş (yansıtma) görüntü ister. Bir pikselde yalnızca en baskın malzeme yazılır; sonuç adaydır, arazide doğrulanmalıdır.",
                    [R, ("group", "Aranan", "choice", _choices(spectrallib.GROUPS)), ("only", "Yalnızca bunlar (virgülle, boş: hepsi)", "text", ""),
                     ("span", "Dalga boyu", "choice", _choices(spectrallib.RANGES)), ("least", "En az uyum (%)", "number", 90.0)],
                    lambda v, p: _with_table(spectrallib.identify(v["r"], p, v["group"], v["only"], v["span"], v["least"], _say), v["r"].name + " - malzemeler"), "malzeme", None),
    "library_match": ("Hiperspektral", "Örnek alanı kitaplıkta tanı", "Çizdiğin alanların ortalama tayfına kitaplıkta en çok benzeyen malzemeleri uyum sırasıyla listeler.",
                      [R, ("v", "Örnek alanlar", "vector", None), ("field", "Ad alanı", "field", None), ("group", "Aranan", "choice", _choices(spectrallib.GROUPS)),
                       ("span", "Dalga boyu", "choice", _choices(spectrallib.RANGES))],
                      lambda v, p: core.Layer(v["v"].name + " - kitaplık eşleşmesi", spectrallib.candidates(v["r"], v["v"], v["field"], v["group"], v["span"])), None, None),
    "library_table": ("Hiperspektral", "Kitaplık tayflarını tabloya al", "Seçtiğin malzemelerin tayflarını tablo olarak açar; grafik penceresinde çizebilirsin.",
                      [("only", "Malzemeler (virgülle)", "text", "Kaolinit, Alünit, Kalsit")],
                      lambda v, p: core.Layer("Kitaplık tayfları", spectrallib.table(v["only"])), None, None),
    "insar_open": ("Zemin hareketi", "InSAR ürününü aç", "Hazır InSAR sonucundan zemin hareketini santimetre olarak çıkarır (ASF HyP3 ya da COMET LiCSAR; zip'i ya da içindeki bir .tif'i seç). "
                   "Artı değer uyduya yaklaşma ya da yükselme, eksi değer uzaklaşma ya da çökmedir. Düşey seçenek, hareketin tümünün düşey olduğunu varsayar. Hava etkisi birkaç santimetrelik yanlış hareket gösterebilir.",
                   [("file", "Ürün", "open", "InSAR ürünü (*.zip *.tif)"), ("value", "Sonuç", "choice", _choices(insar.VALUES)), ("least", "En az güvenilirlik (koherans, 0-1)", "number", .3),
                    ("still", "Hareketsiz yer (sıfır noktası)", "vector", "Ürünün kendi noktası"), ("flat", "Görüntü boyunca giden eğikliği çıkar", "check", False)],
                   lambda v, p: insar.open_product(v["file"].strip().strip('"'), p, v["value"], v["least"], v["still"], v["flat"]), "hareket", None),
    "insar_split": ("Zemin hareketi", "Düşey ve doğu-batı hareketi ayır", "Aynı yerin yükselen ve alçalan geçiş ürünlerini birleştirir: 1. bant düşey, 2. bant doğu-batı hareket (cm). "
                    "Kuzey-güney hareket uydudan neredeyse görülmez ve sıfır sayılır. İki ürünün tarihleri birbirine yakın olmalı.",
                    [("up", "Birinci ürün", "open", "InSAR ürünü (*.zip *.tif)"), ("down", "İkinci ürün (öteki geçiş yönü)", "open", "InSAR ürünü (*.zip *.tif)"),
                     ("least", "En az güvenilirlik (koherans, 0-1)", "number", .3), ("still", "Hareketsiz yer (sıfır noktası)", "vector", "Ürünlerin kendi noktası")],
                    lambda v, p: insar.split(v["up"].strip().strip('"'), v["down"].strip().strip('"'), p, v["least"], v["still"]), "dusey_dogu", None),
    "insar_places": ("Zemin hareketi", "Yerlere göre hareket özeti", "Bina, mahalle, yol ya da nokta başına ortalama, en az ve en çok hareketi (cm) ve güvenilir piksel oranını yazar. Tarihleri biliniyorsa yıllık hızı da ekler; "
                     "tek çiftten gelen yıllık hız kaba bir tahmindir.",
                     [("r", "Hareket rasteri", "raster", None), ("v", "Yerler", "vector", None), ("field", "Ad alanı", "field", "Sıra numarası"), ("wide", "Çevresindeki pay (m, 0: yok)", "number", 0.0)],
                     lambda v, p: core.Layer(v["v"].name + " - zemin hareketi", insar.places(v["r"], v["v"], v["field"], v["wide"])), None, None),
    "insar_zones": ("Zemin hareketi", "Hareketli bölgeleri çiz", "Hareketi eşiği aşan yerleri alan olarak çizer; çökenler ve yükselenler ayrı yazılır.",
                    [("r", "Hareket rasteri", "raster", None), ("limit", "Eşik (cm)", "number", 3.0), ("least", "En küçük alan (m²)", "number", 10000.0)],
                    lambda v, p: _moving(v), None, None),
    "unmix": ("Hiperspektral", "Karışık pikselleri çöz", "Her pikselde malzemelerin payını (0-1) bulur. Örnek seçilmezse saf malzemeler görüntüden çıkarılır; tayfları tablo olarak eklenir.",
              [R, ("v", "Malzeme örnekleri", "vector", "Görüntüden bul"), ("field", "Ad alanı", "field", "Seçilmedi"), ("count", "Malzeme sayısı (örnek yoksa)", "number", 4.0)],
              lambda v, p: _unmix(v, p), "paylar", None),
    "mnf": ("Hiperspektral", "Gürültüyü ayır (MNF)", "Bantları sinyal/gürültü oranına göre sıralı bileşenlere çevirir; ilk bileşenler bilgiyi taşır.",
            [R, ("count", "Bileşen sayısı", "number", 5.0)], lambda v, p: spectra.mnf(v["r"], p, v["count"]), "mnf", None),
    "anomaly": ("Hiperspektral", "Sıra dışı pikselleri bul (RX)", "Çevrenin genel tayfına benzemeyen yerleri öne çıkarır; örnek gerekmez.", [R], lambda v, p: spectra.anomaly(v["r"], p), "siradisi", None),
    "continuum": ("Hiperspektral", "Sürekliliği gider", "Tayfı üst sargısına böler; minerallerin ve bitkinin soğurma çukurları karşılaştırılabilir olur.", [R], lambda v, p: spectra.continuum(v["r"], p), "sureklilik", None),
    "spectrum": ("Hiperspektral", "Tayf tablosu", "Örnek alanların ortalama tayfını tabloya yazar. Tabloyu Grafik penceresinde çizgi olarak çizebilirsin.",
                 [R, ("v", "Örnek alanlar", "vector", None), ("field", "Sınıf alanı", "field", None)], lambda v, p: core.Layer(v["r"].name + " - tayflar", spectra.spectrum(v["r"], v["v"], v["field"])), None, None),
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
    "buildings": ("Derin öğrenme", "Hazır model: bina bul", "Örnek gerekmez. Renkli hava, drone ya da yüksek çözünürlüklü uydu görüntüsünden bina tabanlarını tek tek çıkarır (HOT, DINOv3). "
                  "En iyi sonuç 30-50 cm hücreli görüntüdedir.",
                  [R, ("bands", "Kırmızı, yeşil, mavi bantlar", "text", "1, 2, 3"), ("confidence", "En az güven (%, düşürürsen daha çok bina bulur)", "number", 50.0),
                   ("least", "En küçük bina (m²)", "number", 20.0), ("split", "Bitişik binalar", "choice", _choices(("ayır", "birleşik bırak"))),
                   ("right", "Sınırlar", "choice", _choices(("dik açılı", "görüntüdeki gibi"))), ("area", "Çalışma alanı", "polygons", "Bütün görüntü"),
                   ("cell", "Hücre (m, 0: 30 cm)", "number", 0.0)],
                  lambda v, p: _buildings(v), None, None),
    "building_change": ("Derin öğrenme", "Hazır model: bina değişimi", "Aynı yerin iki tarihli görüntüsünde yeni yapılan, yok olan ve büyüyüp küçülen binaları bulur; örnek gerekmez. "
                        "Sonuç adaydır: “değişmiş” ve “denetle” yazanlarda yanlış uyarı çoktur, haritada bak. Eğik çekilmiş görüntülerde kayma payını artır. Ayakta duran hasarlı binayı göstermez.",
                        [("before", "Önceki görüntü", "raster", None), ("after", "Sonraki görüntü", "raster", None), ("bands", "Kırmızı, yeşil, mavi bantlar", "text", "1, 2, 3"),
                         ("confidence", "En az güven (%)", "number", 50.0), ("least", "En küçük bina (m²)", "number", 30.0), ("slip", "Görüntüler arasındaki en büyük kayma (m)", "number", 4.0),
                         ("show", "Sonuç", "choice", _choices(("yalnızca değişenler", "bütün binalar"))), ("area", "Çalışma alanı", "polygons", "Bütün görüntü"), ("cell", "Hücre (m, 0: 30 cm)", "number", 0.0)],
                        lambda v, p: _building_change(v), None, None),
    "square": ("Derin öğrenme", "Bina sınırlarını dik açılı yap", "Görüntüden ya da LiDAR'dan çıkan girintili bina sınırlarını binanın ana yönüne dik ve paralel kenarlara çevirir. Öznitelikler korunur.",
               [("v", "Binalar", "polygons", None), ("tolerance", "Tolerans (m): bundan küçük girinti ve çıkıntı silinir", "number", 1.0)],
               lambda v, p: core.Layer(v["v"].name + " - dik açılı", buildings.regularize(v["v"], v["tolerance"])), None, None),
    "trees": ("Derin öğrenme", "Hazır model: ağaç bul", "Örnek gerekmez. Renkli hava ya da drone görüntüsünde ağaçları tek tek bulur (Weecology, DeepForest). İstersen kutular ağacın gerçek sınırına çevrilir; "
              "bunun için tıklayarak sınır modeli de inmiş olmalı.",
              [R, ("bands", "Kırmızı, yeşil, mavi bantlar", "text", "1, 2, 3"), ("confidence", "En az güven (%, 0: 30)", "number", 0.0), ("area", "Çalışma alanı", "polygons", "Bütün görüntü"),
               ("shape", "Sonuç", "choice", _choices(("kutu", "taç sınırı"))), ("cell", "Hücre (m, 0: 10 cm)", "number", 0.0)],
              lambda v, p: _trees(v), None, None),
    "cars": ("Derin öğrenme", "Hazır model: araç bul", "Örnek gerekmez. Drone ve hava görüntüsünde otomobilleri ve ağır taşıtları tek tek bulur. Görüntünün hücresi 15 cm ya da daha ince olmalı.",
             [R, ("bands", "Kırmızı, yeşil, mavi bantlar", "text", "1, 2, 3"), ("confidence", "En az güven (%, 0: 40)", "number", 0.0), ("least", "En küçük uzunluk (m)", "number", 3.3),
              ("area", "Çalışma alanı", "polygons", "Bütün görüntü"), ("cell", "Hücre (m, 0: 12,5 cm)", "number", 0.0)],
             lambda v, p: _cars(v), None, None),
    "words": ("Derin öğrenme", "Hazır model: yazıyla bul", "Örnek gerekmez. Yazdığın nesneyi renkli görüntüde arar: “tekne”, “tenis kortu, havuz” gibi. Sonuçlar adaydır, tek tek gözden geçir. "
              "Bina, ağaç ve otomobil için kendi modelleri daha doğrudur. Sınır çizmek için tıklayarak sınır modeli de inmiş olmalı.",
              [R, ("text", "Aranan (virgülle birden çok; Türkçe ya da İngilizce)", "text", "tekne"), ("size", "Nesnenin yaklaşık boyu (m, 0: söze göre)", "number", 0.0),
               ("confidence", "En az uyum (%, 0: 65)", "number", 0.0), ("shape", "Sonuç", "choice", _choices(("yerini kareyle işaretle", "sınırını çizmeyi dene (yavaş)"))), ("area", "Çalışma alanı", "polygons", "Bütün görüntü"),
               ("bands", "Kırmızı, yeşil, mavi bantlar", "text", "1, 2, 3")],
              lambda v, p: _words(v), None, None),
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
