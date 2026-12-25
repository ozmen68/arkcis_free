"""Ölçme ve imar menüsündeki araçların tanımları. Biçim nettools.py ile aynıdır."""
import geopandas as gpd
import numpy as np
import pandas as pd

from . import core, sketch, survey, zoning
from .core import Layer, PaftaError

TM = "Yaygın kodlar: TUREF 3° dilimleri 5253 (TM27), 5254 (TM30), 5255 (TM33), 5256 (TM36), 5257 (TM39), 5258 (TM42), 5259 (TM45)."


def _choices(d):
    return [(k, v) for k, v in d.items()]


def _table(name, frame):
    return Layer(name, gpd.GeoDataFrame(frame, geometry=[None] * len(frame)))


def _summary(name, rows):
    return _table(name, pd.DataFrame({"kalem": pd.array([r[0] for r in rows], dtype="string"), "değer": [round(r[1], 7 if "DOPO" in r[0] else 4) for r in rows], "birim": pd.array([r[2] for r in rows], dtype="string")}))


def _read(v):
    path = v["file"].strip().strip('"')
    if not path:
        raise PaftaError("Nokta dosyasını seç.")
    try:
        g = survey.read_points(path, v["order"])
    except OSError as exc:
        raise PaftaError(f"Dosya açılamadı: {exc}") from exc
    g = g.set_crs(core.parse_crs(v["crs"]))
    return sketch.mark_layer(path.replace("\\", "/").rsplit("/", 1)[-1], g, "nokta", "#b3261e")


def _write(v):
    path = v["file"].strip().strip('"')
    if not path:
        raise PaftaError("Yazılacak dosyayı seç.")
    survey.write_points(v["layer"], path, v["name"], v["code"], v["height"], v["order"])


def _corners(v):
    points, table = survey.corners(v["layer"], v["name"], v["prefix"].strip(), int(max(1, v["first"])))
    return [sketch.mark_layer(f"{v['layer'].name} - köşe noktaları", points, "nokta"), _table(f"{v['layer'].name} - koordinat özet çizelgesi", table)]


def _transform(v):
    fit, table, crs = survey.match(v["old"], v["oname"], v["new"], v["nname"], v["method"], v["skip"])
    name = v["layer"].name if v["layer"] is not None else v["old"].name
    out = [_table(f"{name} - ortak noktalar", table), _summary(f"{name} - dönüşüm sonucu", fit.summary())]
    if v["layer"] is not None:
        l = Layer(f"{name} - dönüştürülmüş", survey.apply(fit, v["layer"], crs))
        l.color, l.label_field = v["layer"].color, v["layer"].label_field
        out.insert(0, l)
    return out


def _split(v):
    g = survey.split_layer(v["layer"], v["areas"], v["how"], v["road"], v["name"], v["flip"])
    out = Layer(f"{v['layer'].name} - ifraz", g)
    out.label_field = "yeni_parsel"
    return out


def _merge(v):
    g, table = survey.merge_parcels(v["layer"], v["name"], v["new"].strip())
    out = Layer(f"{v['layer'].name} - tevhid", g)
    out.label_field = "yeni_parsel"
    return [out, _table(f"{v['layer'].name} - tevhid alan çizelgesi", table)]


def _zoning(v):
    table, rows, zone, ada = zoning.share(v["parcels"], v["boundary"], v["blocks"], v["name"], v["deed"], v["tolerance"], v["before"], v["owner"])
    out = [_summary("Düzenleme özet cetveli", rows)]
    cols = [c for c in table.columns if c != "geometry" and not (c == "tapu_alanı" and not v["deed"]) and not (c == "önceki_oran" and not v["before"])]
    share = Layer("Ortaklık payı çizelgesi", table[[*cols, "geometry"]])
    share.color, share.fill = "#8a8f98", .12
    share.visible = not v["spread"]
    if v["spread"]:
        new, book = zoning.distribute(table, zone, ada, rows, v["least"], v["ada"], v["rows"], int(max(1, v["first"])), v["by_owner"])
        lots = Layer("Yeni imar parselleri", new)
        lots.label_expr, lots.fill = "[ada] + '/' + [parsel]", .35
        out = [lots, _table("Dağıtım cetveli", book), *out]
    return [*out[:1], share, *out[1:]]


def _dimension(v):
    return sketch.dimension_layer(f"{v['layer'].name} - ölçüler", sketch.dimensions(v["layer"], v["away"], v["side"], int(min(4, max(0, v["digits"]))), v["least"]))


def _ties(v):
    lines, marks, short = sketch.ties(v["points"], v["name"], v["refs"], int(min(8, max(2, v["count"]))), v["reach"])
    return [sketch.mark_layer("Röper noktaları", marks, "röper", "#0b5cad", "üçgen"),
            sketch.dimension_layer("Röper ölçüleri" + (f" ({len(short)} noktada röper eksik)" if short else ""), lines)]


def _sketch(v):
    return sketch.draw(v["layer"], v["name"], v["kind"], v["refs"], int(min(8, max(2, v["count"]))), v["reach"], v["away"])


def _parallel(v):
    return Layer(f"{v['layer'].name} - paralel", survey.parallel(v["layer"], v["distance"], v["side"], int(min(100, max(1, v["count"])))))


ORDER = [("Ad, Y (sağa), X (yukarı), Z", "yx"), ("Ad, X (yukarı), Y (sağa), Z", "xy")]
PARCEL = ("layer", "Parsel katmanı", "polygons", None)
CHECK = "Sonuç bir ön hesaptır; tescil dosyasını yetkili harita mühendisi hazırlar."

TOOLS = {
    "read": ("Nokta ve ölçü", "Nokta listesi aç (NCN, TXT, CSV)", "Her satır: ad, iki koordinat, isteğe bağlı kot ve kod. Netcad NCN dosyaları da açılır. " + TM,
             [("file", "Dosya", "open", "Nokta listesi (*.ncn *.txt *.csv *.xyz *.asc *.dat)"), ("order", "Sütun sırası", "choice", _choices(survey.ORDERS)), ("crs", "Koordinat sistemi (EPSG)", "text", "5254")], _read),
    "write": ("Nokta ve ölçü", "Nokta listesi yaz (NCN)", "Nokta katmanını ad, koordinat, kot ve kod sütunlarıyla yazar.",
              [("layer", "Nokta katmanı", "points", None), ("name", "Nokta adı alanı", "field", "Sıra numarası"), ("code", "Kod alanı", "field", "Yok"), ("height", "Kot alanı", "number_field", "Geometrideki Z"),
               ("order", "Sütun sırası", "choice", ORDER), ("file", "Dosya", "file", "Nokta listesi (*.ncn *.txt)")], _write),
    "corners": ("Nokta ve ölçü", "Koordinat özet çizelgesi", "Parsel köşelerini numaralar; kenar, semt (grad) ve alanı tabloya yazar. Ortak köşeler tek numara alır.",
                [PARCEL, ("name", "Parsel adı alanı", "field", "Sıra numarası"), ("prefix", "Nokta adının önü", "text", "P."), ("first", "İlk numara", "number", 1.0)], _corners),
    "transform": ("Nokta ve ölçü", "Ortak noktalarla dönüştür", "ED50, ITRF ya da yerel sistemler arasında, iki sistemde de koordinatı bilinen noktalarla dönüşüm yapar. Uyuşumsuz noktaları işaretler; dışarıda bıraktığın noktalar denetim noktası olur. Kotlar değişmez.",
                  [("old", "Ortak noktalar, eski sistem", "points", None), ("oname", "Nokta adı", "field:old", None), ("new", "Ortak noktalar, yeni sistem", "points", None), ("nname", "Nokta adı", "field:new", None),
                   ("layer", "Dönüştürülecek katman", "vector", "Yalnızca hesapla"), ("method", "Yöntem", "choice", _choices(survey.METHODS)), ("skip", "Dışarıda bırakılacak noktalar", "text", "")], _transform),
    "dimension": ("Nokta ve ölçü", "Kenarları ölçülendir", "Her kenarın uzunluğunu ölçü çizgisiyle yazar. Komşu parsellerin ortak kenarı bir kez ölçülür.",
                  [("layer", "Çizgi ya da alan katmanı", "vector", None), ("side", "Ölçü çizgisi", "choice", _choices(sketch.SIDES)), ("away", "Kenardan uzaklık (m)", "number", 1.5), ("digits", "Ondalık", "number", 2.0),
                   ("least", "Bundan kısa kenarları atla (m)", "number", 0.0)], _dimension),
    "ties": ("Nokta ve ölçü", "Röper ölçüleri", "Her noktanın bina, direk ve duvar köşelerine uzaklığını, çevresine iyi dağılan köşeler seçerek yazar.",
             [("points", "Röperlenecek noktalar", "points", None), ("name", "Nokta adı", "field:points", "Sıra numarası"), ("refs", "Sabit nesneler", "vector", None), ("count", "Nokta başına röper", "number", 3.0), ("reach", "En fazla uzaklık (m)", "number", 50.0)], _ties),
    "parallel": ("Nokta ve ölçü", "Paralel çiz", "Çizginin yönüne göre sağına, soluna ya da iki yanına paralel çizgi çizer. Alanlarda sınırın dışına ya da içine çizer.",
                 [("layer", "Çizgi ya da alan katmanı", "vector", None), ("distance", "Uzaklık (m)", "number", 5.0), ("side", "Yan", "choice", _choices(survey.PARALLEL)), ("count", "Çizgi sayısı", "number", 1.0)], _parallel),
    "sketch": ("Parsel", "Kroki hazırla", "Seçili parselin köşe noktalarını, ölçülerini ve çıktıya hazır A4 sayfasını oluşturur. Aplikasyon krokisinde köşe koordinatları, röperli krokide sabit nesnelere uzaklıklar yazılır. " + CHECK,
               [PARCEL, ("name", "Parsel adı alanı", "field:layer", "Yok"), ("kind", "Tür", "choice", [("Aplikasyon krokisi", "aplikasyon"), ("Röperli kroki", "röper")]), ("place", "İl, ilçe, mahalle", "text", ""),
                ("title", "Başlık (boşsa türün adı)", "text", ""), ("away", "Ölçü çizgisinin uzaklığı (m)", "number", 1.5), ("refs", "Sabit nesneler (röperli krokide)", "vector", "Yok"), ("count", "Köşe başına röper", "number", 3.0),
                ("reach", "Röpere en fazla uzaklık (m)", "number", 50.0)], _sketch),
    "split": ("Parsel", "İfraz: alana göre böl", "Alanları ; ile ayır: 500; 750; kalan. Eşit bölmek için: 4 eşit. Seçim varsa yalnızca seçili parselleri böler. " + CHECK,
              [PARCEL, ("areas", "Alanlar (m²)", "text", "2 eşit"), ("how", "Bölme yönü", "choice", [(c, c) for c in (*survey.CUTS[1:], survey.CUTS[0])]), ("road", "Yol katmanı", "vector", "Yok"),
               ("name", "Parsel adı alanı", "field:layer", "Sıra numarası"), ("flip", "Öteki uçtan başla", "check", False)], _split),
    "merge": ("Parsel", "Tevhid: parselleri birleştir", "Bitişik parselleri tek parsel yapar ve alan çizelgesini verir. Seçim varsa yalnızca seçili parselleri birleştirir. " + CHECK,
              [PARCEL, ("name", "Parsel adı alanı", "field", "Sıra numarası"), ("new", "Yeni parselin adı", "text", "")], _merge),
    "zoning": ("Parsel", "18. madde uygulaması", "Ortaklık payını hesaplar, parselleri eski yerlerine yakın imar adalarına dağıtır, cetvelleri verir. Sınırın içinde olup ada olmayan her yer kamu alanı sayılır. " + CHECK,
               [("parcels", "Kadastro parselleri", "polygons", None), ("boundary", "Düzenleme sınırı", "polygons", None), ("blocks", "İmar adaları", "polygons", None),
                ("name", "Parsel adı alanı", "field:parcels", "Sıra numarası"), ("owner", "Malik alanı", "field:parcels", "Yok"), ("deed", "Tapu alanı (m²)", "number_field:parcels", "Haritadan hesapla"),
                ("tolerance", "Tapu alanında kabul edilen fark (%)", "number", 2.0), ("before", "Önceden kesilen oran alanı (%)", "number_field:parcels", "Yok"), ("spread", "Adalara dağıt", "check", True),
                ("least", "En küçük parsel (m²)", "number", 250.0), ("rows", "Ada düzeni", "choice", _choices(zoning.ROWS)), ("ada", "Ada numarası alanı", "field:blocks", "101'den başlat"),
                ("first", "İlk ada numarası", "number", 101.0), ("by_owner", "Aynı malikin yerlerini adada birleştir", "check", False)], _zoning),
}
